use crate::daemon::SharedState;
use anyhow::{Context, Result};
use camface_cluster::refiner::{rebuild_cluster_vectors, run_refinement_pass};
use camface_store::Store;
use log::{info, warn};
use serde::Deserialize;
use serde_json::json;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Component;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const UI_HTML: &str = include_str!("ui.html");

pub fn run_http_server(shared: Arc<SharedState>) -> Result<()> {
    let server = Server::http(&shared.cfg.server.bind)
        .map_err(|e| anyhow::anyhow!("failed to bind HTTP server on {}: {e}", shared.cfg.server.bind))?;
    info!("management UI listening on http://{}", shared.cfg.server.bind);

    let store = Store::open(&shared.cfg.storage.db_path, &shared.cfg.storage.crops_dir)
        .context("failed to open store for HTTP API")?;

    while !shared.shutdown.load(Ordering::Relaxed) {
        let req = match server.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                warn!("HTTP recv error: {e}");
                continue;
            }
        };

        let url = req.url().split('?').next().unwrap_or("/").to_string();
        if url == "/api/preview.mjpg" && req.method() == &Method::Get {
            let shared_cl = Arc::clone(&shared);
            thread::spawn(move || serve_mjpeg(req, shared_cl));
            continue;
        }

        if let Err(e) = handle_request(req, &shared, &store) {
            warn!("API request error on {url}: {e:#}");
        }
    }
    Ok(())
}

fn handle_request(mut req: Request, shared: &SharedState, store: &Store) -> Result<()> {
    let method = req.method().clone();
    let path = req.url().split('?').next().unwrap_or("/").to_string();
    let query = req.url().split('?').nth(1).unwrap_or("").to_string();

    if method == Method::Get && (path == "/" || path == "/index.html") {
        let hdr = Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap();
        let resp = Response::from_string(UI_HTML).with_header(hdr);
        let _ = req.respond(resp);
        return Ok(());
    }

    if method == Method::Get && path == "/api/status" {
        let snap = shared.status.lock().map(|s| s.clone()).unwrap_or_default();
        let stats = store.stats()?;
        return respond_json(
            req,
            200,
            &json!({
                "runtime": snap,
                "storage": stats,
                "config": {
                    "t_high": shared.cfg.clustering.t_high,
                    "t_low": shared.cfg.clustering.t_low,
                    "t_cw": shared.cfg.clustering.t_cw,
                    "max_disk_mb": shared.cfg.storage.max_disk_mb,
                    "cooldown_secs": shared.cfg.notifications.cooldown_secs,
                    "notifications_enabled": shared.cfg.notifications.enabled,
                }
            }),
        );
    }

    if method == Method::Get && path == "/api/persons" {
        return respond_json(req, 200, &store.list_persons()?);
    }

    if method == Method::Get && path == "/api/clusters" {
        let unlabeled = query.contains("unlabeled=1") || query.contains("unlabeled=true");
        return respond_json(req, 200, &store.list_clusters(unlabeled)?);
    }

    if method == Method::Get && path == "/api/review" {
        let ambiguous = store.list_ambiguous_samples(80)?;
        let suggestions = store.list_merge_suggestions()?;
        return respond_json(
            req,
            200,
            &json!({ "ambiguous": ambiguous, "suggestions": suggestions }),
        );
    }

    if method == Method::Get && path == "/api/sightings" {
        return respond_json(req, 200, &store.list_sightings(100)?);
    }

    if method == Method::Get && path == "/api/live_faces" {
        let faces = shared
            .live_faces
            .lock()
            .map(|f| f.clone())
            .unwrap_or_default();
        return respond_json(req, 200, &faces);
    }

    if method == Method::Get && let Some(rest) = path.strip_prefix("/api/crops/") {
        return serve_crop(req, &store.crops_dir, rest);
    }

    if method == Method::Get
        && let Some(id_str) = path.strip_prefix("/api/clusters/")
        && let Ok(cid) = id_str.parse::<i64>()
    {
        return respond_json(req, 200, &store.list_cluster_samples(cid)?);
    }

    if method == Method::Post && path == "/api/refine" {
        let dim = shared
            .status
            .lock()
            .map(|s| s.embedder_dim)
            .unwrap_or(512)
            .max(1);
        let found = run_refinement_pass(store, dim, &shared.cfg.clustering)?;
        shared.reload_clusters.store(true, Ordering::Release);
        return respond_json(req, 200, &json!({ "ok": true, "suggestions": found }));
    }

    if method == Method::Post
        && let Some(rest) = path.strip_prefix("/api/clusters/")
        && let Some((id_str, action)) = rest.split_once('/')
        && let Ok(cid) = id_str.parse::<i64>()
    {
        return match action {
            "label" => {
                #[derive(Deserialize)]
                struct Body { name: String }
                let body: Body = read_json(&mut req)?;
                let pid = store.label_cluster(cid, &body.name)?;
                rebuild_cluster_vectors(store, cid, shared.cfg.clustering.max_sub_centroids)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true, "person_id": pid }))
            }
            "ignore" => {
                store.ignore_cluster(cid)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            "delete" => {
                store.delete_cluster(cid)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            _ => respond_json(req, 404, &json!({ "error": "unknown cluster action" })),
        };
    }

    if method == Method::Post && path == "/api/clusters/merge" {
        #[derive(Deserialize)]
        struct Body { dst_id: i64, src_id: i64 }
        let body: Body = read_json(&mut req)?;
        store.merge_clusters(body.dst_id, body.src_id)?;
        rebuild_cluster_vectors(store, body.dst_id, shared.cfg.clustering.max_sub_centroids)?;
        shared.reload_clusters.store(true, Ordering::Release);
        return respond_json(req, 200, &json!({ "ok": true }));
    }

    if method == Method::Post
        && let Some(rest) = path.strip_prefix("/api/persons/")
        && let Some((id_str, action)) = rest.split_once('/')
        && let Ok(pid) = id_str.parse::<i64>()
    {
        return match action {
            "rename" => {
                #[derive(Deserialize)]
                struct Body { name: String }
                let body: Body = read_json(&mut req)?;
                store.rename_person(pid, &body.name)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            "notify" => {
                #[derive(Deserialize)]
                struct Body { enabled: bool }
                let body: Body = read_json(&mut req)?;
                store.set_person_notify(pid, body.enabled)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            "delete" => {
                store.delete_person(pid)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            _ => respond_json(req, 404, &json!({ "error": "unknown person action" })),
        };
    }

    if method == Method::Post
        && let Some(rest) = path.strip_prefix("/api/samples/")
        && let Some((id_str, action)) = rest.split_once('/')
        && let Ok(sid) = id_str.parse::<i64>()
    {
        return match action {
            "split" => {
                #[derive(Deserialize)]
                struct Body { target_cluster: Option<i64> }
                let body: Body = read_json(&mut req).unwrap_or(Body { target_cluster: None });
                let cid = store.split_sample(sid, body.target_cluster)?;
                rebuild_cluster_vectors(store, cid, shared.cfg.clustering.max_sub_centroids)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true, "cluster_id": cid }))
            }
            "discard" => {
                store.discard_sample(sid)?;
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            _ => respond_json(req, 404, &json!({ "error": "unknown sample action" })),
        };
    }

    if method == Method::Post
        && let Some(rest) = path.strip_prefix("/api/suggestions/")
        && let Some((id_str, action)) = rest.split_once('/')
        && let Ok(sid) = id_str.parse::<i64>()
    {
        return match action {
            "accept" => {
                if let Some((dst, _src)) = store.resolve_suggestion(sid, true)? {
                    rebuild_cluster_vectors(store, dst, shared.cfg.clustering.max_sub_centroids)?;
                }
                shared.reload_clusters.store(true, Ordering::Release);
                respond_json(req, 200, &json!({ "ok": true }))
            }
            "dismiss" => {
                let _ = store.resolve_suggestion(sid, false)?;
                respond_json(req, 200, &json!({ "ok": true }))
            }
            _ => respond_json(req, 404, &json!({ "error": "unknown suggestion action" })),
        };
    }

    respond_json(req, 404, &json!({ "error": "not found" }))
}

fn serve_crop(req: Request, crops_dir: &std::path::Path, rel: &str) -> Result<()> {
    let rel_path = std::path::Path::new(rel);
    // Reject path traversal and absolute paths strictly.
    if rel_path.is_absolute()
        || !rel_path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return respond_json(req, 400, &json!({ "error": "invalid crop path" }));
    }
    let full = crops_dir.join(rel_path);
    match fs::read(&full) {
        Ok(bytes) => {
            let hdr = Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap();
            let cache = Header::from_bytes(&b"Cache-Control"[..], &b"max-age=3600"[..]).unwrap();
            let resp = Response::from_data(bytes).with_header(hdr).with_header(cache);
            let _ = req.respond(resp);
        }
        Err(_) => {
            let _ = req.respond(Response::empty(StatusCode(404)));
        }
    }
    Ok(())
}

fn serve_mjpeg(req: Request, shared: Arc<SharedState>) {
    struct ClientGuard(Arc<SharedState>);
    impl Drop for ClientGuard {
        fn drop(&mut self) {
            self.0.preview_clients.fetch_sub(1, Ordering::AcqRel);
        }
    }
    shared.preview_clients.fetch_add(1, Ordering::AcqRel);
    let _guard = ClientGuard(Arc::clone(&shared));

    let mut writer = req.into_writer();
    let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
    if writer.write_all(header.as_bytes()).is_err() {
        return;
    }

    let mut seq = 0u64;
    while !shared.shutdown.load(Ordering::Relaxed) {
        let Some((new_seq, jpeg)) = shared.wait_next_preview(seq, Duration::from_secs(2)) else {
            continue;
        };
        seq = new_seq;
        let part = format!(
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
            jpeg.len()
        );
        if writer.write_all(part.as_bytes()).is_err()
            || writer.write_all(&jpeg).is_err()
            || writer.write_all(b"\r\n").is_err()
            || writer.flush().is_err()
        {
            break;
        }
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(req: &mut Request) -> Result<T> {
    let mut body = Vec::new();
    req.as_reader().take(65_536).read_to_end(&mut body)?;
    Ok(serde_json::from_slice(&body)?)
}

fn respond_json<T: serde::Serialize>(req: Request, status: u16, value: &T) -> Result<()> {
    let body = serde_json::to_string(value)?;
    let hdr = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    let resp = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(hdr);
    let _ = req.respond(resp).or_else(|e| {
        if e.kind() == io::ErrorKind::BrokenPipe {
            Ok(())
        } else {
            Err(e)
        }
    });
    Ok(())
}
