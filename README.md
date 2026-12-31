# CaM — Low-Footprint CPU-Only Face Monitoring System

A lightweight, always-on face capture, clustering, labeling, and re-identification daemon written in **Rust** using **`ort` (`load-dynamic`)** against system `libonnxruntime.so.1.23`.

- **CPU-only** (no local GPU or remote GPU required; leverages AVX-512 VNNI on Intel Tiger Lake).
- **W100 default camera** (`640×480` YUYV) with **automatic fallback** to **HP HD Camera** (`640×480` MJPG via pure-Rust `zune-jpeg`) or any other V4L2 capture node — plus periodic probing to switch back when W100 returns.
- **Zero OpenCV, zero Python at runtime, zero Node/Electron, zero separate DB daemon.**
- **Motion-gated low-FPS sampling** (free Y-plane sampling on YUYV).
- **Hybrid clustering**: dual-threshold online matching with diverse sub-centroids + periodic deterministic Chinese Whispers refinement (non-destructive merge suggestions).
- **Simple embedded management UI** on `http://127.0.0.1:8765` (lazy MJPEG preview encodes JPEG frames only while viewed).
- **Debounced desktop notifications** via `notify-send` with captured face crop thumbnails.

## Quick Start

1. **Download ONNX models** (`det_2.5g.onnx` + `edgeface_s_gamma_05.onnx`, ~17.2 MB total):
   ```bash
   bash scripts/download_models.sh
   ```
2. **Create configuration**:
   ```bash
   cp config.example.toml config.toml
   ```
3. **Build release binary**:
   *(Because `/mnt/windows_d` is an NTFS/`fuseblk` mount where compiled binaries and build scripts cannot execute directly, point `CARGO_TARGET_DIR` at a native Linux filesystem.)*
   ```bash
   CARGO_TARGET_DIR="$HOME/.cache/camface-target" cargo build --release
   mkdir -p ~/.local/bin
   cp "$HOME/.cache/camface-target/release/camface" ~/.local/bin/camface
   ```
4. **Benchmark latency & memory on your host**:
   ```bash
   ~/.local/bin/camface bench --config config.toml
   ```
5. **Run daemon & open UI**:
   ```bash
   ~/.local/bin/camface run --config config.toml
   # Open http://127.0.0.1:8765
   ```

## CLI Commands

```bash
camface run --config config.toml
camface status --config config.toml
camface clusters --unlabeled --config config.toml
camface label <cluster_id> "Alice" --config config.toml
camface merge <dst_id> <src_id> --config config.toml
camface split <sample_id> --config config.toml
camface ignore <cluster_id> --config config.toml
camface delete-person "Alice" --config config.toml
camface refine --config config.toml
camface notify-test --config config.toml
camface purge --older-than-days 14 --config config.toml
camface bench --iters 20 --config config.toml
```

## Run as a Low-Priority Background Service (`systemd --user`)

```bash
mkdir -p ~/.local/bin ~/.config/systemd/user
cp "$HOME/.cache/camface-target/release/camface" ~/.local/bin/camface
cp packaging/camface.service ~/.config/systemd/user/camface.service
systemctl --user daemon-reload
systemctl --user enable --now camface.service
systemctl --user status camface.service
```

Default unit limits keep desktop usage completely unaffected: `Nice=10`, `IOSchedulingClass=idle`, `CPUQuota=30%`, `MemoryHigh=96M`, `MemoryMax=160M`.
