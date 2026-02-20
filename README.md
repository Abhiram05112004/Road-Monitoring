# Road Damage Monitor

Real-time road damage detection using a **4-class U-Net** model.  
Detects **potholes**, **vertical cracks**, and **horizontal cracks** from camera or video input.

Runs on **Desktop** (PyTorch) and **Raspberry Pi 4B** (ONNX Runtime).

---

## Project Structure

| File | Description |
|------|-------------|
| `road_monitor.py` | Main script — U-Net model, inference, GPS, overlay, CLI (desktop + Pi) |
| `pi_collector.py` | Lightweight Pi-optimised script — camera capture, ONNX inference, JSONL logging |
| `best_model (9).pth` | Trained PyTorch checkpoint (IoU 0.86, Dice 0.91) |
| `best_model (9)_int8.onnx` | ONNX INT8 (quantized) — default model for inference |
| `requirements.txt` | Desktop dependencies (PyTorch, OpenCV) |
| `requirements_pi.txt` | Raspberry Pi dependencies (ONNX Runtime, no PyTorch) |
| `road images/` | Sample annotated road images and result JSONs |

---

## Installation

### Desktop (Windows / Linux)

```bash
pip install -r requirements.txt
```

### Raspberry Pi 4B

```bash
pip install -r requirements_pi.txt
```

---

## Usage — `road_monitor.py` (Desktop)

This is the full-featured script with all modes.

### Single Image

```bash
python road_monitor.py image "road images/photo.jpg" --show
```

Outputs an annotated PNG and a JSON file with detection metadata.

### Live Webcam / Dashcam

```bash
python road_monitor.py live
python road_monitor.py live --save                # save video + JSONL log
python road_monitor.py live --gps COM3 --save     # with GPS dongle
```

Press **Q** / **ESC** / **Ctrl+C** to stop.

### Video File

```bash
python road_monitor.py video dashcam.mp4 --show
```

### Demo (Image Slideshow)

```bash
python road_monitor.py demo "road images"
```

Cycles through images in a folder with arrow-key navigation.

### Export Model to ONNX

```bash
python road_monitor.py export --model "best_model (9).pth"
```

Produces `best_model (9).onnx` for Pi deployment.

### Manual GPS Coordinates

```bash
python road_monitor.py image photo.jpg --lat 18.52 --lon 73.85 --show
```

### GPU Acceleration

```bash
python road_monitor.py live --device cuda
```

---

## Usage — `pi_collector.py` (Raspberry Pi)

Optimised for headless Pi operation. Captures video, runs ONNX inference, and saves results to JSONL.

### Live Camera

```bash
python pi_collector.py live --headless
python pi_collector.py live --headless --save   # save annotated video
python pi_collector.py live --headless --gps auto
```

Notes for Raspberry Pi usage:

- Default model: `best_model (9)_int8.onnx` (smaller, quantized ONNX for Pi CPU).
- Default Pi input resolution: `--input-size 128` (balanced speed & accuracy).
- Default minimum reported pothole area: `--min-area 0.0195` m².
- To see annotated frames on a connected display or desktop, use `--show`.
- For faster but lower-accuracy operation, use `--fast` (reduces input to 96, lowers capture size, and increases frame skip).
- Use `--ort-threads 4` to tune ONNX Runtime threads on Raspberry Pi 4B (the script defaults this when appropriate).
- For debugging missed detections, run with `--debug` to save raw frames and a colourised class-map PNG when no detections are present.

### Video File

```bash
python pi_collector.py video dashcam.mp4
```

### Export (same as road_monitor.py)

```bash
python pi_collector.py export --model "best_model (9).pth"
```

---

## Raspberry Pi Deployment

### Step 1 — Export ONNX on Desktop

```bash
python road_monitor.py export --model "best_model (9).pth"
```

### Step 2 — Copy to Pi

```bash
scp "best_model (9)_int8.onnx" pi_collector.py requirements_pi.txt pi@<PI_IP>:~/road_monitor/
```

### Step 3 — Install & Run on Pi

```bash
cd ~/road_monitor
pip install -r requirements_pi.txt
python pi_collector.py live --headless
```

---

## Performance Tuning (Pi)

| Flag | Effect | Speedup |
|------|--------|---------|
| `--model *.onnx` | ONNX Runtime (no PyTorch) | 2–4× |
| `--input-size 128` | Smaller input resolution | ~3× |
| `--skip 2` | Process every 2nd frame | 2× |
| `--skip 3` | Process every 3rd frame | 3× |
| `--headless` | No display window | ~15% |
| `--cap-width 320 --cap-height 240` | Lower capture resolution | ~10% |

### Expected FPS on Pi 4B

| Configuration | FPS |
|---------------|-----|
| ONNX 256×256, skip 1 | ~3–4 |
| ONNX 256×256, skip 2 | ~6–8 |
| ONNX 128×128, skip 1 | ~8–10 |
| ONNX 128×128, skip 2 | ~12–16 |

---

## CLI Options Reference

### Common Options (both scripts)

| Option | Default | Description |
|--------|---------|-------------|
| `--model <path>` | `best_model (9)_int8.onnx` | Model checkpoint (.pth) or ONNX (.onnx) |
| `--device cpu\|cuda` | `cpu` | Inference device |
| `--input-size <N>` | `128` | Model input resolution |
| `--skip <N>` | `1` | Process every Nth frame |
| `--headless` | off | Disable display window |
| `--cap-width <N>` | `640` | Camera capture width |
| `--cap-height <N>` | `480` | Camera capture height |
| `--gps <port>` | none | GPS serial port (COM3 / auto / /dev/serial0) |
| `--gps-baud <N>` | `9600` | GPS baud rate |
| `--cam-height <m>` | `1.2` | Camera mounting height (metres) |
| `--cam-fov <deg>` | `70` | Camera horizontal field-of-view |
| `--min-area <m²>` | `0.0195` | Minimum pothole area to report |
| `--save` | off | Save annotated output |
| `--show` | off | Display window |
| `--out <path>` | auto | Custom output path |

### road_monitor.py Only

| Option | Description |
|--------|-------------|
| `--lat <float>` | Manual latitude (for image mode) |
| `--lon <float>` | Manual longitude (for image mode) |

---

## Output

| Mode | Output Files |
|------|-------------|
| `image` | Annotated PNG + JSON metadata |
| `live` | JSONL log (always) + annotated video (with `--save`) |
| `video` | JSONL log + annotated video |
| `demo` | Display only (no files) |
| `export` | ONNX model file |

All detection data (pothole locations, areas in m², GPS coordinates, per-class pixel counts) is saved to JSON/JSONL. The visual overlay is minimal — colour masks + centroid dots.

---

## Overlay Colours

| Colour | Class |
|--------|-------|
| Red | Pothole |
| Yellow | Vertical crack |
| Blue | Horizontal crack |
