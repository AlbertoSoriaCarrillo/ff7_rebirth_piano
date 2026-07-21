import csv
import threading
from datetime import datetime

import cv2
import numpy as np


class PerfTracker:
    def __init__(self, alpha=0.12):
        self.alpha = alpha
        self.avg = {}
        self.frame_count = 0
        self.samples = {}

    def update(self, stage, ms):
        prev = self.avg.get(stage)
        self.avg[stage] = ms if prev is None else (self.alpha * ms + (1.0 - self.alpha) * prev)
        self.samples.setdefault(stage, []).append(float(ms))

    def get(self, stage, default=0.0):
        return self.avg.get(stage, default)

    def min(self, stage, default=0.0):
        vals = self.samples.get(stage, [])
        return min(vals) if vals else default

    def max(self, stage, default=0.0):
        vals = self.samples.get(stage, [])
        return max(vals) if vals else default

    def p95(self, stage, default=0.0):
        vals = self.samples.get(stage, [])
        if not vals:
            return default
        return float(np.percentile(np.array(vals, dtype=np.float64), 95))


class BenchLogger:
    def __init__(self, enabled, log_dir):
        self.enabled = enabled
        self.log_dir = log_dir
        self.fh = None
        self.writer = None
        if not enabled:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.log_dir / f"ff7_benchmark_{ts}.csv"
        self.fh = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.fh)
        self.writer.writerow([
            "frame",
            "ts_ms",
            "grab_ms",
            "bgra_to_bgr_ms",
            "left_ms",
            "right_ms",
            "overlay_ms",
            "waitkey_ms",
            "input_ms",
            "cyan_l_ms",
            "yellow_l_ms",
            "fire_l_ms",
            "cyan_r_ms",
            "yellow_r_ms",
            "fire_r_ms",
            "sleep_ms",
            "frame_total_ms",
            "fps",
        ])
        print(f"[INFO] Benchmark log: {path}")

    def write(self, row):
        if self.writer is None:
            return
        self.writer.writerow(row)

    def close(self):
        if self.fh:
            self.fh.flush()
            self.fh.close()
            self.fh = None


class NoteEventLogger:
    def __init__(self, enabled, log_dir, clock_ms):
        self.enabled = enabled
        self.log_dir = log_dir
        self.clock_ms = clock_ms
        self.fh = None
        self.writer = None
        self.lock = threading.Lock()
        if not enabled:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"ff7_note_events_{ts}.csv"
        self.fh = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.fh)
        self.writer.writerow([
            "ts_ms",
            "event",
            "wheel",
            "direction",
            "sector_idx",
            "keys",
            "prog",
            "pred_prog",
            "velocity_prog_s",
            "outer",
            "support",
            "cyan_score",
            "reason",
            "detect_to_due_ms",
            "hold_ms",
            "actual_delay_ms",
            "frame_fps",
            "frame_index",
            "note_id",
        ])
        print(f"[INFO] Note event log: {self.path}")

    def log(self, event, **data):
        if self.writer is None:
            return
        row = [
            f"{self.clock_ms():.3f}",
            event,
            data.get("wheel", ""),
            data.get("direction", ""),
            data.get("sector_idx", ""),
            " ".join(data.get("keys", []) or []),
            f"{data.get('prog', 0.0):.3f}",
            f"{data.get('pred_prog', 0.0):.3f}",
            f"{data.get('velocity', 0.0):.3f}",
            f"{data.get('outer', 0.0):.3f}",
            data.get("support", ""),
            data.get("cyan_score", ""),
            data.get("reason", ""),
            f"{data.get('detect_to_due_ms', 0.0):.3f}",
            f"{data.get('hold_ms', 0.0):.3f}",
            f"{data.get('actual_delay_ms', 0.0):.3f}",
            f"{data.get('frame_fps', 0.0):.3f}",
            data.get("frame_index", ""),
            data.get("note_id", ""),
        ]
        with self.lock:
            self.writer.writerow(row)

    def close(self):
        if self.fh:
            with self.lock:
                self.fh.flush()
                self.fh.close()
            self.fh = None
            self.writer = None


class VideoRecorder:
    def __init__(self, enabled, log_dir, width, height, fps):
        self.enabled = enabled
        self.log_dir = log_dir
        self.width = width
        self.height = height
        self.fps = fps
        self.writer = None
        self.path = None
        if enabled:
            self.start()

    @property
    def is_recording(self):
        return self.writer is not None

    def start(self):
        if self.writer is not None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"ff7_vision_capture_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
        if not writer.isOpened():
            print("[WARN] Failed to start video recording.")
            self.path = None
            return
        self.writer = writer
        print(f"[INFO] Video recording started: {self.path}")

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            if self.path:
                print(f"[INFO] Video recording saved: {self.path}")
            self.path = None


class SnapshotWriter:
    def __init__(self, max_queue):
        self.max_queue = max_queue
        self.cv = threading.Condition()
        self.queue = []
        self.running = False
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, name="ff7-snapshot-writer", daemon=True)
        self.thread.start()

    def stop(self):
        with self.cv:
            self.running = False
            self.cv.notify_all()
        if self.thread:
            self.thread.join(timeout=2.0)
            self.thread = None

    def enqueue(self, path, image, params=None):
        self.start()
        with self.cv:
            if len(self.queue) >= self.max_queue:
                self.queue.pop(0)
            self.queue.append((path, image, params or []))
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while self.running and not self.queue:
                    self.cv.wait()
                if not self.running and not self.queue:
                    return
                path, image, params = self.queue.pop(0)
            cv2.imwrite(str(path), image, params)
