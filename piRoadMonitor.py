"""
Pi Collector — Road Damage Edge Device (Pi 4B)
=================================================
Runs on Raspberry Pi 4B.  Captures video from USB camera / picamera2,
runs U-Net inference via ONNX Runtime, and logs detections to JSONL.

Usage:
    python piRoadMonitor.py live
    python piRoadMonitor.py live --gps auto --skip 2
    python piRoadMonitor.py video dashcam.mp4 --save

Requirements:
    pip install opencv-python-headless numpy onnxruntime pyserial picamera2
"""

from __future__ import annotations
import argparse, json, math, os, sys, time, threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, TextIO

import cv2
import numpy as np
import onnxruntime as ort

try:
    from picamera2 import Picamera2
    HAS_PICAM = True
except ImportError:
    Picamera2 = None  # type: ignore
    HAS_PICAM = False


def _is_raspberry_pi() -> bool:
    try:
        with open("/proc/device-tree/model", "r") as f:
            return "raspberry pi" in f.read().lower()
    except Exception:
        return False

IS_PI = _is_raspberry_pi()


# ═══════════════════════════════════════════════════════════════════════════
#  1.  Constants
# ═══════════════════════════════════════════════════════════════════════════

IMG_SIZE = 256     # overridden by --input-size
# Pre-computed CHW normalization constants (filled after IMG_SIZE is known)
_MEAN_CHW: Optional[np.ndarray] = None
_INV_STD_CHW: Optional[np.ndarray] = None

def _init_norm_constants():
    """Pre-compute CHW mean/invstd so preprocess avoids per-frame reshaping."""
    global _MEAN_CHW, _INV_STD_CHW
    _MEAN_CHW = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    _INV_STD_CHW = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(3, 1, 1)

DAMAGE_CLASSES = {1: "pothole", 2: "vertical_crack", 3: "horizontal_crack"}

COLORS = {
    1: (0,   0, 255),   # pothole       → RED
    2: (0, 255, 255),   # vertical crack→ YELLOW
    3: (255, 0,   0),   # horiz crack   → BLUE
}


# ═══════════════════════════════════════════════════════════════════════════
#  3.  Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PotholeInfo:
    id: int
    area_px: int
    area_m2: float
    centroid: tuple
    track_id: int = 0

@dataclass
class Result:
    class_map: np.ndarray
    per_class_px: Dict[str, int]
    confidence: float = 0.0
    potholes: List[PotholeInfo] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
#  4.  Pothole Tracker
# ═══════════════════════════════════════════════════════════════════════════

class PotholeTracker:
    """Multi-cue tracker: mask-IoU + centroid + area ratio."""

    def __init__(self, iou_thresh: float = 0.15,
                 centroid_radius_px: int = 120,
                 area_ratio_thresh: float = 0.4,
                 max_age: int = 20,
                 count_zone_top_frac: float = 0.60):
        self.iou_thresh = iou_thresh
        self.centroid_radius = centroid_radius_px
        self.area_ratio_thresh = area_ratio_thresh
        self.max_age = max_age
        self.count_zone_frac = count_zone_top_frac
        self._next_id = 1
        self._tracks: Dict[int, dict] = {}
        self.total_unique = 0

    @staticmethod
    def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
        if m1.shape != m2.shape:
            return 0.0
        inter = int(np.count_nonzero(m1 & m2))
        union = int(np.count_nonzero(m1 | m2))
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _area_ratio(a: int, b: int) -> float:
        return min(a, b) / max(a, b) if max(a, b) > 0 else 0.0

    def update(self, potholes: List[PotholeInfo],
               class_map: np.ndarray) -> List[PotholeInfo]:
        h_frame, w_frame = class_map.shape[:2]
        pothole_mask_full = (class_map == 1).astype(np.uint8)
        num_l, labels = cv2.connectedComponents(pothole_mask_full, connectivity=8)

        inst_masks: List[np.ndarray] = []
        for p in potholes:
            cx, cy = p.centroid
            lbl_at_c = labels[min(cy, h_frame - 1), min(cx, w_frame - 1)]
            if lbl_at_c > 0:
                m = (labels == lbl_at_c).astype(np.uint8)
            else:
                m = np.zeros_like(pothole_mask_full)
            inst_masks.append(m)

        used_tracks: set = set()
        matched_potholes: set = set()

        # Pass 1: IoU matching
        scores = []
        for pi, (p, pmask) in enumerate(zip(potholes, inst_masks)):
            for tid, t in self._tracks.items():
                iou = self._mask_iou(pmask, t["mask"])
                if iou >= self.iou_thresh:
                    scores.append((iou, pi, tid))
        scores.sort(key=lambda x: -x[0])
        for iou, pi, tid in scores:
            if pi in matched_potholes or tid in used_tracks:
                continue
            self._assign(potholes[pi], tid, inst_masks[pi])
            used_tracks.add(tid)
            matched_potholes.add(pi)

        # Pass 2: centroid + area fallback
        for pi, p in enumerate(potholes):
            if pi in matched_potholes:
                continue
            cx, cy = p.centroid
            best_tid, best_score = None, float("inf")
            for tid, t in self._tracks.items():
                if tid in used_tracks:
                    continue
                d = ((cx - t["cx"]) ** 2 + (cy - t["cy"]) ** 2) ** 0.5
                ar = self._area_ratio(p.area_px, t["area_px"])
                if d <= self.centroid_radius and ar >= self.area_ratio_thresh:
                    if d < best_score:
                        best_score = d
                        best_tid = tid
            if best_tid is not None:
                self._assign(p, best_tid, inst_masks[pi])
                used_tracks.add(best_tid)
                matched_potholes.add(pi)

        # Pass 3: register NEW
        for pi, p in enumerate(potholes):
            if pi in matched_potholes:
                continue
            _, cy = p.centroid
            in_zone = cy < h_frame * self.count_zone_frac
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                "cx": float(p.centroid[0]), "cy": float(p.centroid[1]),
                "area_px": p.area_px, "area_m2": p.area_m2,
                "mask": inst_masks[pi], "age": 0, "frame_h": h_frame,
                "counted": in_zone,
            }
            if in_zone:
                self.total_unique += 1
            p.track_id = tid

        # Age-out old tracks
        to_remove = []
        for tid, t in self._tracks.items():
            if tid not in used_tracks:
                t["age"] += 1
                if t["age"] > self.max_age:
                    to_remove.append(tid)
        for tid in to_remove:
            del self._tracks[tid]

        return potholes

    def _assign(self, p: PotholeInfo, tid: int, mask: np.ndarray):
        t = self._tracks[tid]
        cx, cy = p.centroid
        t["cx"] = 0.6 * cx + 0.4 * t["cx"]
        t["cy"] = 0.6 * cy + 0.4 * t["cy"]
        t["area_px"] = p.area_px
        t["area_m2"] = p.area_m2
        t["mask"] = mask
        t["age"] = 0
        p.track_id = tid

        h_frame = t.get("frame_h", 480)
        if not t.get("counted", False) and cy < h_frame * self.count_zone_frac:
            t["counted"] = True
            self.total_unique += 1

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
        self.total_unique = 0


# ═══════════════════════════════════════════════════════════════════════════
#  5.  Threaded Camera Capture (eliminates frame-grab blocking)
# ═══════════════════════════════════════════════════════════════════════════

class ThreadedCapture:
    """Grabs frames in a background thread so inference and capture overlap."""

    def __init__(self, source, cap_w: int = 640, cap_h: int = 480):
        self._cap = None
        self._picam = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Try picamera2 first on Pi
        if HAS_PICAM and isinstance(source, int):
            try:
                self._picam = Picamera2()
                config = self._picam.create_preview_configuration(
                    main={"size": (cap_w, cap_h), "format": "RGB888"})
                self._picam.configure(config)
                self._picam.start()
                time.sleep(0.5)
                print(f"  Using picamera2 ({cap_w}x{cap_h})")
            except Exception as e:
                print(f"  picamera2 failed ({e}), falling back to OpenCV")
                self._picam = None

        if self._picam is None:
            if isinstance(source, int):
                if IS_PI or sys.platform != "win32":
                    backends = [("V4L2", cv2.CAP_ANY)]
                else:
                    backends = [("DSHOW", cv2.CAP_DSHOW),
                                ("MSMF", cv2.CAP_MSMF),
                                ("ANY", cv2.CAP_ANY)]
                for bname, bid in backends:
                    print(f"  Trying camera {source} with {bname}...", end=" ")
                    c = cv2.VideoCapture(source, bid)
                    if c.isOpened():
                        c.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
                        c.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
                        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimise latency
                        ok = False
                        for _ in range(10):
                            ok, _ = c.read()
                            if ok: break
                            time.sleep(0.1)
                        if ok:
                            print("OK")
                            self._cap = c
                            break
                        else:
                            print("opened but can't grab frames")
                            c.release()
                    else:
                        print("failed")
            else:
                self._cap = cv2.VideoCapture(source)

        if self._cap is None and self._picam is None:
            sys.exit(
                "Cannot open any camera!\n\n"
                "Options:\n"
                "  1. Phone as webcam: install DroidCam on phone + PC, then retry\n"
                "  2. IP camera: python piRoadMonitor.py live --path http://PHONE_IP:8080/video\n"
                "  3. Video file: python piRoadMonitor.py video <file.mp4>\n"
            )

    def start(self):
        """Start background grab thread."""
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def _grab_loop(self):
        while self._running:
            if self._picam is not None:
                arr = self._picam.capture_array()
                f = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                ok, f = self._cap.read()
                if not ok or f is None:
                    time.sleep(0.005)
                    continue
            with self._lock:
                self._frame = f

    def read(self):
        """Return the latest frame (non-blocking)."""
        with self._lock:
            return self._frame

    def release(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()
        if self._picam:
            try:
                self._picam.stop()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
#  5b.  Real-world area + Detector (optimised for Pi 4B)
# ═══════════════════════════════════════════════════════════════════════════

def _gsd(cam_height: float, hfov_deg: float, frame_width_px: int) -> float:
    ground_w = 2.0 * cam_height * math.tan(math.radians(hfov_deg / 2.0))
    return ground_w / frame_width_px


class RoadDamageDetector:
    """ONNX Runtime detector optimised for Pi 4B."""

    def __init__(self, model_path: str,
                 cam_height: float = 1.2, hfov_deg: float = 70.0,
                 input_size: int = 256, min_area_m2: float = 0.0225,
                 ort_threads: Optional[int] = None):
        global IMG_SIZE
        IMG_SIZE = input_size
        _init_norm_constants()

        self.cam_height = cam_height
        self.hfov_deg = hfov_deg
        self.min_area_m2 = min_area_m2

        if not model_path.lower().endswith(".onnx"):
            sys.exit(f"Pi deployment requires an ONNX model, got: {model_path}\n"
                     f"  Export on desktop first: python road_monitor.py export --model <path.pth>")

        # Allow overriding number of ONNX intra-op threads for tuning
        n_threads = ort_threads if ort_threads is not None else (4 if IS_PI else (os.cpu_count() or 4))
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = n_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL  # less overhead on Pi
        self._session = ort.InferenceSession(model_path, opts,
                                             providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

        # Pre-allocate reusable buffer for preprocessing
        self._buf = np.empty((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)

        print(f"  Loaded ONNX model: {model_path}")
        print(f"  Input: {IMG_SIZE}x{IMG_SIZE}  |  Classes: 4  |  Threads: {n_threads}")
        print(f"  Camera: height={cam_height}m  hfov={hfov_deg}°")
        print(f"  Min pothole area: {min_area_m2} m²\n")

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """Optimised: in-place ops, pre-allocated buffer, skip cvtColor."""
        img = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE))
        # BGR→RGB via numpy slice (faster than cvtColor on small images)
        rgb = img[:, :, ::-1]
        # Transpose to CHW and normalise into pre-allocated buffer
        chw = rgb.transpose(2, 0, 1).astype(np.float32)
        chw *= (1.0 / 255.0)
        np.subtract(chw, _MEAN_CHW, out=self._buf[0])
        self._buf[0] *= _INV_STD_CHW
        return self._buf

    def _infer(self, x: np.ndarray):
        return self._session.run(None, {self._input_name: x})[0]

    def predict(self, bgr: np.ndarray, need_fullres: bool = True) -> Result:
        """Run inference.  Set need_fullres=False in headless mode on Pi
        to skip the expensive full-resolution resize."""
        h, w = bgr.shape[:2]
        x = self._preprocess(bgr)
        logits = self._infer(x)          # (1, 4, H, W)

        cmap_small = np.argmax(logits[0], axis=0).astype(np.uint8)

        # --- Confidence: simplified max-probability (faster than full softmax) ---
        dmg_mask_small = cmap_small > 0
        if np.any(dmg_mask_small):
            max_logit = np.max(logits[0], axis=0)
            conf = float(np.mean(max_logit[dmg_mask_small]))
            # Normalise logit to 0-1 range roughly via sigmoid
            conf = 1.0 / (1.0 + math.exp(-conf)) if abs(conf) < 20 else (1.0 if conf > 0 else 0.0)
        else:
            conf = 0.0

        # --- Postprocess on SMALL map (fast!) then scale to full res ---
        sx, sy = w / IMG_SIZE, h / IMG_SIZE

        # Ground sampling distance at full-frame resolution (metres/pixel)
        gsd_full = _gsd(self.cam_height, self.hfov_deg, w)
        px_to_m2_full = gsd_full * gsd_full

        # Per-class pixel areas: count on small map, scale to full-res pixel counts,
        # then convert to m² using full-frame GSD. This keeps area estimates
        # consistent when `IMG_SIZE` changes (e.g. 96, 128, 256).
        scale_factor = sx * sy  # area scale from small → full
        areas = {}
        for cid, name in DAMAGE_CLASSES.items():
            areas[name] = int(np.count_nonzero(cmap_small == cid) * scale_factor)

        # Pothole detection on SMALL map (avoids expensive full-res connectedComponents)
        pothole_small = (cmap_small == 1).astype(np.uint8)
        potholes: List[PotholeInfo] = []

        if pothole_small.any():
            num_labels, labels_s, stats_s, centroids_s = cv2.connectedComponentsWithStats(
                pothole_small, connectivity=8)
            pid = 0
            for lbl in range(1, num_labels):
                area_small = int(stats_s[lbl, cv2.CC_STAT_AREA])
                if area_small < 4:  # ~25px at full res for 128px input
                    continue
                area_full = int(area_small * scale_factor)
                # Compute area in m² using full-resolution GSD
                area_m2 = round(area_full * px_to_m2_full, 4)
                if area_m2 < self.min_area_m2:
                    continue
                pid += 1
                cx = int(centroids_s[lbl][0] * sx)
                cy = int(centroids_s[lbl][1] * sy)
                potholes.append(PotholeInfo(
                    id=pid, area_px=area_full, area_m2=area_m2, centroid=(cx, cy)))

        # Only resize class_map to full resolution when needed (for overlay)
        if need_fullres:
            class_map = cv2.resize(cmap_small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            class_map = cmap_small

        return Result(class_map=class_map, per_class_px=areas,
                      confidence=conf, potholes=potholes)


# ═══════════════════════════════════════════════════════════════════════════
#  6.  GPS (lightweight NMEA parser for NEO-7M)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class GpsFix:
    lat: float
    lon: float
    speed_kmh: Optional[float] = None
    timestamp_utc: Optional[str] = None


class GpsReader:
    """Reads NMEA from serial GPS (e.g. NEO-7M).  Runs in a background
    thread so serial I/O never blocks the inference loop."""

    PI_SERIAL_PORTS = ["/dev/ttyUSB0", "/dev/ttyACM0",
                       "/dev/serial0", "/dev/ttyS0", "/dev/ttyAMA0"]

    def __init__(self, port: Optional[str] = None, baud: int = 9600,
                 file_path: Optional[str] = None):
        self._port = port; self._baud = baud; self._file = file_path
        self._ser = None; self._fh: Optional[TextIO] = None
        self._last: Optional[GpsFix] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self):
        if self._port:
            import serial
            if self._port.lower() == "auto":
                for candidate in self.PI_SERIAL_PORTS:
                    try:
                        self._ser = serial.Serial(candidate, self._baud, timeout=1.5)
                        print(f"  GPS: opened {candidate}")
                        return
                    except (serial.SerialException, OSError):
                        continue
                raise RuntimeError(
                    "GPS auto-detect failed. Tried: " + ", ".join(self.PI_SERIAL_PORTS))
            else:
                self._ser = serial.Serial(self._port, self._baud, timeout=1.5)
        elif self._file:
            self._fh = open(self._file, "r", encoding="utf-8", errors="ignore")

    def start_background(self):
        """Start a background thread to continuously parse GPS."""
        self._running = True
        self._thread = threading.Thread(target=self._bg_loop, daemon=True)
        self._thread.start()

    def _bg_loop(self):
        while self._running:
            fix = self._read_sync(max_lines=5)
            if fix:
                with self._lock:
                    self._last = fix
            time.sleep(0.1)  # 10 Hz polling

    def wait_for_fix(self, timeout_s: float = 10.0) -> Optional[GpsFix]:
        t0 = time.time()
        print(f"  Waiting for GPS fix (up to {timeout_s:.0f}s)...", end="", flush=True)
        while time.time() - t0 < timeout_s:
            fix = self._read_sync(max_lines=10)
            if fix:
                with self._lock:
                    self._last = fix
                print(f" OK  ({fix.lat:.6f}, {fix.lon:.6f})")
                return fix
            time.sleep(0.5)
        print(" timeout (no fix yet, will keep trying)")
        return None

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._ser:
            self._ser.close(); self._ser = None
        if self._fh:
            self._fh.close();  self._fh = None

    def read(self, max_lines: int = 5) -> Optional[GpsFix]:
        """Non-blocking: return latest cached fix from background thread."""
        with self._lock:
            return self._last

    def _read_sync(self, max_lines: int = 5) -> Optional[GpsFix]:
        """Synchronous read (used internally)."""
        fix = None
        for _ in range(max_lines):
            line = self._readline().strip()
            if not line.startswith("$"): continue
            if not self._checksum_ok(line): continue
            if "*" in line: line = line.split("*")[0]
            f = line.split(",")
            tag = f[0].upper()
            if tag.endswith("RMC"):
                fix = self._parse_rmc(f)
            elif tag.endswith("GGA"):
                fix = self._parse_gga(f)
        return fix

    def _readline(self) -> str:
        if self._ser:
            raw = self._ser.readline()
            return raw.decode("ascii", errors="ignore") if raw else ""
        if self._fh:
            line = self._fh.readline()
            if line: return line
            self._fh.seek(0); time.sleep(0.05)
        return ""

    @staticmethod
    def _checksum_ok(s: str) -> bool:
        s = s.strip()
        if not s.startswith("$"): return False
        if "*" not in s: return True
        body, cs = s[1:].split("*", 1)
        try:
            expected = int(cs[:2], 16)
        except ValueError:
            return False
        calc = 0
        for c in body: calc ^= ord(c)
        return calc == expected

    @staticmethod
    def _ll(lat_s, lat_h, lon_s, lon_h):
        if not all([lat_s, lat_h, lon_s, lon_h]): return None
        def c(v, h, d):
            r = float(v[:d]) + float(v[d:]) / 60.0
            return -r if h.upper() in "SW" else r
        try:
            return c(lat_s, lat_h, 2), c(lon_s, lon_h, 3)
        except (ValueError, IndexError):
            return None

    @classmethod
    def _parse_rmc(cls, f):
        if len(f) < 10 or f[2].upper() != "A": return None
        pos = cls._ll(f[3], f[4], f[5], f[6])
        if not pos: return None
        spd = None
        if f[7]:
            try:
                spd = float(f[7]) * 1.852
            except (ValueError, IndexError):
                pass
        ts = f"{f[9]} {f[1]}Z" if f[1] and f[9] and len(f[9]) == 6 else None
        return GpsFix(pos[0], pos[1], spd, ts)

    @classmethod
    def _parse_gga(cls, f):
        if len(f) < 7: return None
        try:
            if int(f[6] or "0") <= 0: return None
        except (ValueError, IndexError):
            return None
        pos = cls._ll(f[2], f[3], f[4], f[5])
        return GpsFix(pos[0], pos[1]) if pos else None


# ═══════════════════════════════════════════════════════════════════════════
#  7.  Drawing / overlay (minimal — just colour masks)
# ═══════════════════════════════════════════════════════════════════════════

def draw_overlay(frame: np.ndarray, result: Result,
                 alpha: float = 0.4) -> np.ndarray:
    """Colour-mask overlay only — all data goes to JSON."""
    out = frame.copy()
    cmap = result.class_map
    colour = out.copy()
    for cid, bgr in COLORS.items():
        colour[cmap == cid] = bgr
    dmg = cmap > 0
    out[dmg] = cv2.addWeighted(colour, alpha, frame, 1 - alpha, 0)[dmg]
    for p in result.potholes:
        cx, cy = p.centroid
        cv2.circle(out, (cx, cy), 4, (0, 255, 255), -1)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  8.  Helper functions
# ═══════════════════════════════════════════════════════════════════════════

def _pothole_record(p, gps: Optional[GpsFix] = None) -> dict:
    rec = {"id": p.id, "area_m2": p.area_m2, "area_px": p.area_px,
           "centroid": list(p.centroid)}
    if p.track_id:
        rec["track_id"] = p.track_id
    if gps:
        rec["lat"] = gps.lat
        rec["lon"] = gps.lon
    return rec


def _make_gps(args) -> Optional[GpsReader]:
    if not args.gps: return None
    g = GpsReader(port=args.gps, baud=getattr(args, "gps_baud", 9600))
    try:
        g.open()
    except Exception as e:
        print(f"  WARNING: GPS open failed: {e}")
        return None
    print(f"  GPS: {args.gps}")
    g.wait_for_fix(timeout_s=10)
    g.start_background()   # GPS now runs in its own thread
    return g


# ═══════════════════════════════════════════════════════════════════════════
#  9.  MODE: Live (webcam / dashcam)
# ═══════════════════════════════════════════════════════════════════════════

def mode_live(args, detector):
    skip = max(1, getattr(args, 'skip', 1))
    cap_w = getattr(args, 'cap_width', 640)
    cap_h = getattr(args, 'cap_height', 480)

    source = args.path if args.path else 0
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    # --- Threaded camera capture (overlaps grab + inference) ---
    tcap = ThreadedCapture(source, cap_w, cap_h)
    tcap.start()
    time.sleep(0.3)  # let first frame arrive

    gps_reader = _make_gps(args)

    writer, jf = None, None
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    jf = open(f"live_{ts_str}.jsonl", "w", encoding="utf-8")
    print(f"  JSON log -> live_{ts_str}.jsonl")
    if skip > 1:
        print(f"  Frame skip: process 1 every {skip} frames")

    tracker = PotholeTracker()
    save_video = args.save
    print("--- LIVE MONITORING (Ctrl-C to quit) ---\n")
    fc, fps = 0, 0.0
    fps_log: deque = deque(maxlen=30)

    try:
        drop_count = 0
        # decide whether to show annotated frames: show if user requested --show
        # or if using fast preset (developer requested live feedback) unless headless
        do_show = getattr(args, 'show', False) or (getattr(args, 'fast', False) and not getattr(args, 'headless', False))
        if do_show:
            cv2.namedWindow("Pi Collector", cv2.WINDOW_NORMAL)

        while True:
            frame = tcap.read()
            if frame is None:
                drop_count += 1
                if drop_count > 100:
                    print("\nToo many dropped frames -- camera lost.")
                    break
                time.sleep(0.005)
                continue
            drop_count = 0
            fc += 1

            if skip > 1 and fc % skip != 1:
                continue

            t_start = time.perf_counter()

            gps = gps_reader.read() if gps_reader else None
            # If we're showing frames or saving video, request full-resolution
            # class_map from the detector so overlays align with the frame.
            result = detector.predict(frame, need_fullres=(save_video or do_show))
            result.potholes = tracker.update(result.potholes, result.class_map)

            dt = time.perf_counter() - t_start
            fps_log.append(dt)
            fps = len(fps_log) / sum(fps_log) if fps_log else 0.0

            # prepare annotated frame when needed for saving or showing
            annotated = None
            if save_video or do_show:
                annotated = draw_overlay(frame, result)

            if save_video and annotated is not None:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(f"live_{ts_str}.mp4",
                                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(annotated)

            if do_show and annotated is not None:
                cv2.imshow("Pi Collector", annotated)
                # break on 'q' or ESC
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("\nUser requested exit (q/ESC)")
                    break

            # Debug dump: if requested, and no potholes detected, save raw frame
            # and upscaled class_map so we can inspect what the model sees.
            if getattr(args, 'debug', False) and len(result.potholes) == 0:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname_f = f"debug_frame_{ts}_{fc}.jpg"
                cv2.imwrite(fname_f, frame)
                # ensure class_map is full resolution for inspection
                cmap_vis = result.class_map
                if cmap_vis.ndim == 2 and cmap_vis.shape != frame.shape[:2]:
                    cmap_vis = cv2.resize(cmap_vis, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                # map classes to colours for visibility
                vis = np.zeros((cmap_vis.shape[0], cmap_vis.shape[1], 3), dtype=np.uint8)
                for cid, col in COLORS.items():
                    vis[cmap_vis == cid] = col
                fname_c = f"debug_cmap_{ts}_{fc}.png"
                cv2.imwrite(fname_c, vis)

            rec = {"frame": fc, "time": datetime.now().isoformat(),
                   "per_class_px": result.per_class_px,
                   "total_damage_px": sum(result.per_class_px.values()),
                   "confidence": result.confidence,
                   "fps": round(fps, 1),
                   "potholes_in_frame": len(result.potholes),
                   "total_unique_potholes": tracker.total_unique,
                   "potholes": [_pothole_record(p, gps) for p in result.potholes]}
            if gps: rec["gps"] = {"lat": gps.lat, "lon": gps.lon}
            jf.write(json.dumps(rec) + "\n")

            if fc % 30 == 0:
                print(f"  frame {fc}  |  FPS: {fps:.1f}")

    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        tcap.release()
        if writer: writer.release()
        if jf: jf.close()
        if gps_reader: gps_reader.close()
        try:
            cv2.destroyWindow("Pi Collector")
        except Exception:
            pass

    print(f"Processed {fc} frames  |  Avg FPS: {fps:.1f}  |  Total unique potholes: {tracker.total_unique}")


# ═══════════════════════════════════════════════════════════════════════════
#  10.  MODE: Video file
# ═══════════════════════════════════════════════════════════════════════════

def mode_video(args, detector):
    cap = cv2.VideoCapture(args.path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.path}")

    skip = max(1, getattr(args, 'skip', 1))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    gps_reader = _make_gps(args)

    writer, jf = None, None
    out_vid = args.out or os.path.splitext(args.path)[0] + "_annotated.mp4"
    log_path = os.path.splitext(out_vid)[0] + ".jsonl"

    jf = open(log_path, "w", encoding="utf-8")
    print(f"  JSON log -> {log_path}")
    if skip > 1:
        print(f"  Frame skip: process 1 every {skip} frames")
    if total_frames > 0:
        print(f"  Total frames in source: {total_frames}")

    tracker = PotholeTracker()
    fc, processed = 0, 0
    fps_times: deque = deque(maxlen=30)
    t0 = time.time()
    print(f"Processing {args.path} ...")

    # decide whether to show annotated frames: show if user requested --show
    # or if using fast preset (live feedback) unless headless
    do_show = getattr(args, 'show', False) or (getattr(args, 'fast', False) and not getattr(args, 'headless', False))
    if do_show:
        cv2.namedWindow("Pi Collector", cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            fc += 1

            if skip > 1 and fc % skip != 1:
                continue

            t_frame = time.perf_counter()
            gps = gps_reader.read() if gps_reader else None
            result = detector.predict(frame)
            result.potholes = tracker.update(result.potholes, result.class_map)
            processed += 1

            dt_frame = time.perf_counter() - t_frame
            fps_times.append(dt_frame)
            cur_fps = len(fps_times) / sum(fps_times) if fps_times else 0.0

            annotated = draw_overlay(frame, result)

            if args.save:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_in, (w, h))
                writer.write(annotated)

            if do_show:
                cv2.imshow("Pi Collector", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("\nUser requested exit (q/ESC)")
                    break

            # Debug dump for video mode: save raw frame and upscaled class_map
            # when no potholes were detected and --debug is set.
            if getattr(args, 'debug', False) and len(result.potholes) == 0:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname_f = f"debug_frame_{ts}_{fc}.jpg"
                cv2.imwrite(fname_f, frame)
                cmap_vis = result.class_map
                if cmap_vis.ndim == 2 and cmap_vis.shape != frame.shape[:2]:
                    cmap_vis = cv2.resize(cmap_vis, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                vis = np.zeros((cmap_vis.shape[0], cmap_vis.shape[1], 3), dtype=np.uint8)
                for cid, col in COLORS.items():
                    vis[cmap_vis == cid] = col
                fname_c = f"debug_cmap_{ts}_{fc}.png"
                cv2.imwrite(fname_c, vis)

            if jf:
                rec = {"frame": fc, "per_class_px": result.per_class_px,
                       "total_damage_px": sum(result.per_class_px.values()),
                       "confidence": result.confidence,
                       "fps": round(cur_fps, 1),
                       "potholes_in_frame": len(result.potholes),
                       "total_unique_potholes": tracker.total_unique,
                       "potholes": [_pothole_record(p, gps) for p in result.potholes]}
                if gps: rec["gps"] = {"lat": gps.lat, "lon": gps.lon}
                jf.write(json.dumps(rec) + "\n")

            if processed % 30 == 0:
                pct = f" ({100*fc/total_frames:.0f}%)" if total_frames else ""
                print(f"  frame {fc}{pct}  |  FPS: {cur_fps:.1f}")
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        cap.release()
        if writer: writer.release()
        if jf: jf.close()
        if gps_reader: gps_reader.close()
        if do_show:
            try:
                cv2.destroyWindow("Pi Collector")
            except Exception:
                pass

    dt = time.time() - t0
    avg_fps = processed / dt if dt > 0 else 0
    print(f"Done -- {processed} frames processed in {dt:.1f}s  |  Avg FPS: {avg_fps:.1f}  -> {out_vid}")
    print(f"Total unique potholes: {tracker.total_unique}")


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Pi Collector — Road Damage Edge Device (ONNX)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
                epilog="""Examples:
    python piRoadMonitor.py live
    python piRoadMonitor.py live --model model.onnx --skip 2
    python piRoadMonitor.py live --gps auto
    python piRoadMonitor.py video dashcam.mp4 --save

Workflow:
    1. Pi captures road video with camera + GPS
    2. Runs U-Net ONNX inference, saves detections to JSONL
    3. Results are saved locally on the Pi""",
    )

    p.add_argument("mode", choices=["live", "video"],
                   help="live | video")
    p.add_argument("path", nargs="?", default=None,
                   help="Video path (for video mode) or camera index (for live, default 0)")

    # Default to INT8 ONNX model for inference (smaller, faster file)
    default_model = "best_model (9)_int8.onnx"
    default_size = 128 if IS_PI else 256

    p.add_argument("--model", default=default_model, help="ONNX model path")

    p.add_argument("--input-size", type=int, default=default_size,
                   help="Model input resolution (Pi default: 128 for balanced speed/quality)")
    p.add_argument("--skip", type=int, default=1,
                   help="Process every Nth frame (1=all, 2=half, 3=third…)")

    p.add_argument("--cap-width", type=int, default=640, help="Camera capture width")
    p.add_argument("--cap-height", type=int, default=480, help="Camera capture height")
    p.add_argument("--fast", action="store_true", help="Apply fast settings for higher FPS (smaller input, lower resolution)")
    p.add_argument("--ort-threads", type=int, default=None,
                   help="Override ONNX Runtime threads (useful for tuning on Pi)")
    p.add_argument("--show", action="store_true", help="Display annotated frames in a window")
    p.add_argument("--headless", action="store_true", help="No display window (headless)")
    p.add_argument("--debug", action="store_true", help="Save debug frames and class_map PNG when no detections")

    p.add_argument("--gps", default=None,
                   help="GPS serial port ('auto' or /dev/serial0 on Pi, COM3 on Windows)")
    p.add_argument("--gps-baud", type=int, default=9600, help="GPS baud rate (default 9600)")

    p.add_argument("--cam-height", type=float, default=1.2,
                   help="Camera mounting height in metres (default 1.2 m)")
    p.add_argument("--cam-fov", type=float, default=70.0,
                   help="Camera horizontal field-of-view in degrees (default 70)")
    p.add_argument("--min-area", type=float, default=0.0195,
                   help="Min pothole area in m² to report (default 0.0195)")

    p.add_argument("--save", action="store_true", help="Save annotated output video")
    p.add_argument("--out", default=None, help="Custom output path")

    args = p.parse_args()

    # Apply fast preset for higher FPS when requested
    if args.fast:
        print("Applying fast preset: smaller model input, lower capture resolution, fewer frames")
        # smaller input size for faster inference
        args.input_size = 96
        # process fewer frames
        args.skip = max(2, args.skip)
        # reduce capture resolution
        args.cap_width = min(320, args.cap_width)
        args.cap_height = min(240, args.cap_height)
        # default ONNX threads for fast preset (Pi 4B)
        if args.ort_threads is None:
            args.ort_threads = 4

    # Default to 4 ONNX threads on Raspberry Pi 4B for better CPU utilization
    if IS_PI and args.ort_threads is None:
        args.ort_threads = 4

    print(f"\n{'='*50}")
    print("  Pi Collector — Road Damage Monitor")
    print(f"  Mode: {args.mode}")
    if IS_PI:
        print("  Platform: Raspberry Pi")
    print(f"{'='*50}\n")

    print("Loading model...")
    detector = RoadDamageDetector(
        args.model,
        cam_height=args.cam_height,
        hfov_deg=args.cam_fov,
        input_size=args.input_size,
        min_area_m2=args.min_area,
        ort_threads=args.ort_threads,
    )

    if args.mode == "live":
        mode_live(args, detector)
    elif args.mode == "video":
        if not args.path:
            p.error("video mode requires a path:  piRoadMonitor.py video <path>")
        args.save = True
        mode_video(args, detector)


if __name__ == "__main__":
    main()
