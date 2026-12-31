mod api;
mod bench;
mod daemon;
mod notify;

use anyhow::Result;
use camface_cluster::refiner::{rebuild_cluster_vectors, run_refinement_pass};
use camface_core::AppConfig;
use camface_store::Store;
use clap::{Parser, Subcommand};
use log::{LevelFilter, Log, Metadata, Record, info};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

struct SimpleLogger;
impl Log for SimpleLogger {
    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        meta.level() <= LevelFilter::Info
    }
    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("[{}] {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

#[derive(Parser)]
#[command(name = "camface", about = "Low-footprint CPU-only face monitoring system")]
struct Cli {
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run monitoring daemon and embedded management UI
    Run,
    /// Print storage stats and active configuration summary
    Status,
    /// List face clusters
    Clusters {
        #[arg(long)]
        unlabeled: bool,
    },
    /// Label a cluster with a person's name
    Label { cluster_id: i64, name: String },
    /// Merge source cluster into destination cluster
    Merge { dst_id: i64, src_id: i64 },
    /// Split a face sample into a new unlabeled cluster
    Split { sample_id: i64 },
    /// Mark a cluster as ignored
    Ignore { cluster_id: i64 },
    /// Remove a person label
    DeletePerson { name: String },
    /// Run Chinese Whispers refinement pass
    Refine,
    /// Send a test desktop notification
    NotifyTest,
    /// Purge old unlabeled clusters and their crops
    Purge {
        #[arg(long, default_value_t = 14)]
        older_than_days: u64,
    },
    /// Benchmark inference latency and RSS/HWM on this host
    Bench {
        #[arg(long, default_value_t = 20)]
        iters: usize,
    },
}

fn main() -> Result<()> {
    let _ = log::set_logger(&SimpleLogger);
    log::set_max_level(LevelFilter::Info);

    let cli = Cli::parse();
    let cfg = AppConfig::load(cli.config.as_deref())?;
    cfg.validate()?;

    match cli.command {
        Commands::Run => {
            let shared = daemon::SharedState::new(cfg.clone());
            let http_shared = Arc::clone(&shared);
            let http_handle = thread::spawn(move || {
                if let Err(e) = api::run_http_server(http_shared) {
                    log::error!("HTTP server error: {e:#}");
                }
            });

            let res = daemon::run_capture_loop(Arc::clone(&shared));
            shared.shutdown.store(true, Ordering::Release);
            let _ = http_handle.join();
            res
        }
        Commands::Status => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let st = store.stats()?;
            println!("DB: {}", cfg.storage.db_path.display());
            println!("Primary camera: {} -> fallback: {:?}", cfg.camera.primary_name, cfg.camera.fallback_names);
            println!("Persons: {} | Active clusters: {} | Unlabeled: {}", st.persons, st.active_clusters, st.unlabeled_clusters);
            println!("Samples: {} | Ambiguous: {} | Merge suggestions: {}", st.total_samples, st.ambiguous_samples, st.pending_suggestions);
            println!("Crops disk usage: {:.2} MB / {} MB", st.disk_bytes as f64 / (1024.0 * 1024.0), cfg.storage.max_disk_mb);
            Ok(())
        }
        Commands::Clusters { unlabeled } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let rows = store.list_clusters(unlabeled)?;
            if rows.is_empty() {
                println!("No clusters found.");
            }
            for c in rows {
                let lbl = c.person_name.as_deref().unwrap_or("<unlabeled>");
                println!("#{}  {:20}  samples={}  state={}", c.id, lbl, c.sample_count, c.state);
            }
            Ok(())
        }
        Commands::Label { cluster_id, name } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let pid = store.label_cluster(cluster_id, &name)?;
            rebuild_cluster_vectors(&store, cluster_id, cfg.clustering.max_sub_centroids)?;
            println!("Labeled cluster #{cluster_id} as '{name}' (person_id={pid})");
            Ok(())
        }
        Commands::Merge { dst_id, src_id } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            store.merge_clusters(dst_id, src_id)?;
            rebuild_cluster_vectors(&store, dst_id, cfg.clustering.max_sub_centroids)?;
            println!("Merged cluster #{src_id} into #{dst_id}");
            Ok(())
        }
        Commands::Split { sample_id } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let cid = store.split_sample(sample_id, None)?;
            rebuild_cluster_vectors(&store, cid, cfg.clustering.max_sub_centroids)?;
            println!("Moved sample #{sample_id} to new cluster #{cid}");
            Ok(())
        }
        Commands::Ignore { cluster_id } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            store.ignore_cluster(cluster_id)?;
            println!("Ignored cluster #{cluster_id}");
            Ok(())
        }
        Commands::DeletePerson { name } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            if store.delete_person_by_name(&name)? {
                println!("Removed person label '{name}'");
            } else {
                println!("Person '{name}' not found");
            }
            Ok(())
        }
        Commands::Refine => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let count = run_refinement_pass(&store, 512, &cfg.clustering)?;
            println!("Refinement complete: {count} merge suggestion(s)");
            Ok(())
        }
        Commands::NotifyTest => {
            notify::send_desktop_notification(
                "CaM Test Alert",
                "Desktop notification delivery is working.",
                None,
                cfg.notifications.expire_ms,
            );
            // Allow detached notify-send thread to finish before process exits.
            thread::sleep(std::time::Duration::from_millis(500));
            info!("sent test notification");
            Ok(())
        }
        Commands::Purge { older_than_days } => {
            let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
            let n = store.purge_old_unlabeled(older_than_days)?;
            println!("Purged {n} unlabeled cluster(s) older than {older_than_days} day(s)");
            Ok(())
        }
        Commands::Bench { iters } => bench::run_bench(&cfg, iters),
    }
}
