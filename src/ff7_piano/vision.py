import time
import math
import collections
import os
import random
import threading
import heapq
import itertools
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
import mss
import keyboard
from pynput.keyboard import Controller
from .config import (
    prop_bool,
    prop_float,
    prop_int,
    prop_int_list,
    prop_str,
    prop_tuple_float,
    prop_tuple_int,
)
from .core.mappings import LEFT_STICK_KEYS, RIGHT_STICK_KEYS, DIRECTIONS, POSITION
from .vision_telemetry import (
    BenchLogger,
    NoteEventLogger,
    PerfTracker,
    SnapshotWriter,
    VideoRecorder,
)
from . import vision_overlay
from . import vision_detection

# ===== Config rapida =====
MON_IDX = prop_int("vision.mon_idx", 1)
SCREEN_W, SCREEN_H = 1920, 1080

POSITION_Y = prop_float("vision.position_y", 0.468)

LEFT_CENTER_PCT = prop_tuple_float("vision.left_center_pct", (0.188, POSITION_Y))
RIGHT_CENTER_PCT = prop_tuple_float("vision.right_center_pct", (0.3955, POSITION_Y))
RADIUS_PX = prop_int("vision.radius_px", 153)

LEFT_KEYS = LEFT_STICK_KEYS
RIGHT_KEYS = RIGHT_STICK_KEYS

# ---- Sector (cian) ----
CYA_HSV_LOW = prop_tuple_int("vision.cya_hsv_low", (80, 60, 160))
CYA_HSV_HIGH = prop_tuple_int("vision.cya_hsv_high", (110, 255, 255))
CYA_HSV_LOW_ARR = np.array(CYA_HSV_LOW, dtype=np.uint8)
CYA_HSV_HIGH_ARR = np.array(CYA_HSV_HIGH, dtype=np.uint8)
CYA_HSV_RELAXED_LOW_ARR = np.array(
    (max(60, CYA_HSV_LOW[0] - 20), CYA_HSV_LOW[1], CYA_HSV_LOW[2]),
    dtype=np.uint8,
)
CYA_HSV_RELAXED_HIGH_ARR = np.array(
    (min(130, CYA_HSV_HIGH[0] + 20), CYA_HSV_HIGH[1], CYA_HSV_HIGH[2]),
    dtype=np.uint8,
)
MIN_CYAN_SCORE = prop_int("vision.min_cyan_score", 150)
GRACE_MS_AFTER_SECTOR = prop_int("vision.grace_ms_after_sector", 120)

# ---- Corona radial (donde medimos) ----
BRIGHT_INNER_RHO = prop_float("vision.bright_inner_rho", 0.85)
BRIGHT_OUTER_RHO = prop_float("vision.bright_outer_rho", 0.95)
WHEEL_Y_SCALE = prop_float("vision.wheel_y_scale", 1.00)

# ---- Disparo + control temporal ----
TRIGGER_ABOVE = prop_float("vision.trigger_above", 0.55)
ARM_BELOW = prop_float("vision.arm_below", 0.30)
COOLDOWN_MS = prop_int("vision.cooldown_ms", 70)
DIR_COOLDOWN_MS = prop_int("vision.dir_cooldown_ms", 70)
SAME_DIR_LATE_BLOCK_MS = prop_int("vision.same_dir_late_block_ms", 300)
SAME_DIR_LATE_BLOCK_PROG = prop_float("vision.same_dir_late_block_prog", 0.85)
KEY_HOLD_S = prop_float("vision.key_hold_s", 0.12)
KEY_HOLD_JITTER_MS = prop_int("vision.key_hold_jitter_ms", 0)
HUMAN_REACTION_MS = prop_int("vision.human_reaction_ms", 0)
HUMAN_REACTION_JITTER_MS = prop_int("vision.human_reaction_jitter_ms", 0)
LATENCY_COMPENSATION_MS = prop_int("vision.latency_compensation_ms", prop_int("vision.pipeline_latency_ms", 75))
TRIGGER_PROG = prop_float("vision.trigger_progress", prop_float("vision.trigger_prog", 0.45))
LATENCY_MS = prop_int("vision.latency_ms", 0)
MIN_SECTOR_STABLE_MS = prop_int("vision.min_sector_stable_ms", 12)
PROGRESS_EMA_ALPHA = prop_float("vision.progress_ema_alpha", 0.35)
USE_PREDICTION_TRIGGER = prop_bool("vision.use_prediction_trigger", True)
FIRE_ON_SENSOR_GREEN = prop_bool("vision.fire_on_sensor_green", False)
HIT_PROG_LOW = prop_float("vision.hit_prog_low", 0.52)
HIT_PROG_HIGH = prop_float("vision.hit_prog_high", 0.90)
HIT_REARM_BELOW = prop_float("vision.hit_rearm_below", 0.20)
REARM_DROP = prop_float("vision.rearm_drop", 0.22)
PREDICTION_MIN_PROGRESS = prop_float("vision.prediction_min_progress", HIT_PROG_LOW)
LEFT_TRIGGER_PROG = prop_float("vision.left_trigger_progress", TRIGGER_PROG)
RIGHT_TRIGGER_PROG = prop_float("vision.right_trigger_progress", TRIGGER_PROG)
LEFT_LATENCY_COMPENSATION_MS = prop_int("vision.left_latency_compensation_ms", LATENCY_COMPENSATION_MS)
RIGHT_LATENCY_COMPENSATION_MS = prop_int("vision.right_latency_compensation_ms", LATENCY_COMPENSATION_MS)
LEFT_PREDICTION_MIN_PROGRESS = prop_float("vision.left_prediction_min_progress", PREDICTION_MIN_PROGRESS)
RIGHT_PREDICTION_MIN_PROGRESS = prop_float("vision.right_prediction_min_progress", PREDICTION_MIN_PROGRESS)
REARM_LOST_FRAMES = max(1, prop_int("vision.rearm_lost_frames", 3))
SAME_DIR_REARM_MIN_MS = prop_int("vision.same_dir_rearm_min_ms", 300)
REARM_WRAP_HIGH = prop_float("vision.rearm_wrap_high", 0.74)
REARM_WRAP_LOW = prop_float("vision.rearm_wrap_low", 0.30)
REARM_WRAP_MIN_MS = prop_int("vision.rearm_wrap_min_ms", 140)
MIN_HIT_CONFIRM_FRAMES = prop_int("vision.min_hit_confirm_frames", 1)
MIN_PROG_RISE = prop_float("vision.min_prog_rise", 0.015)
USE_EDGE_TRIGGER = prop_bool("vision.use_edge_trigger", False)
SECTOR_HIST_LEN = max(1, prop_int("vision.sector_hist_len", 2))
CYAN_SECTOR_REL_RATIO = prop_float("vision.cyan_sector_rel_ratio", 0.35)
USE_SECTOR_STABLE_GATE = prop_bool("vision.use_sector_stable_gate", False)
PROCESS_ALL_SECTORS = prop_bool("vision.process_all_sectors", False)

# ---- Detector de borde exterior (Hue+S+V) ----
YEL_H_LOW = prop_int("vision.yel_h_low", 24)
YEL_H_HIGH = prop_int("vision.yel_h_high", 52)
YEL_S_MIN = prop_int("vision.yel_s_min", 185)
YEL_V_MIN = prop_int("vision.yel_v_min", 200)
YEL_MIN_ABS_INTENSITY = prop_int("vision.yel_min_abs_intensity", 190)
YEL_BLUR = prop_bool("vision.yel_blur", False)
YEL_USE_TEMPORAL = prop_bool("vision.yel_use_temporal", True)
YEL_DELTA_MIN = prop_int("vision.yel_delta_min", 18)
OUTER_HIT_FRAC = prop_float("vision.outer_hit_frac", 0.045)
OUTER_ARM_FRAC = prop_float("vision.outer_arm_frac", 0.03)
COMPUTE_OUTER_METRICS = prop_bool("vision.compute_outer_metrics", False)
ANGLE_OFFSET_DEG = prop_float("vision.angle_offset_deg", prop_float("vision.sector_angle_offset_deg", 90.0))

SHOW_DEBUG = prop_bool("vision.show_debug", True)
SHOW_RADAR = prop_bool("vision.show_radar", True)
TARGET_FPS = prop_int("vision.target_fps", 60)
CAPTURE_MODE = prop_str("vision.capture_mode", "roi").strip().lower()
CAPTURE_MARGIN_PX = prop_int("vision.capture_margin_px", 24)
BENCHMARK_HUD = prop_bool("vision.benchmark_hud", True)
BENCHMARK_LOG = prop_bool("vision.benchmark_log", True)
BENCHMARK_LOG_DIR = Path(prop_str("paths.benchmark_log_dir", "benchmark_logs"))
BENCHMARK_LOG_EVERY_N_FRAMES = prop_int("vision.benchmark_log_every_n_frames", 1)
BENCHMARK_SUMMARY_FILE = BENCHMARK_LOG_DIR / "summary.txt"
EVENT_LOG_ENABLED = prop_bool("vision.event_log_enabled", True)
VIDEO_RECORD_ENABLED = prop_bool("vision.video_record_enabled", False)
VIDEO_RECORD_FPS = prop_float("vision.video_record_fps", 30.0)
PRESS_SHOTS_ENABLED = prop_bool("vision.press_shots_enabled", True)
PRESS_SHOTS_DIR = Path(prop_str("paths.press_shots_dir", "benchmark_logs/press_shots"))
TIMELINE_SHOTS_ENABLED = prop_bool("vision.timeline_shots_enabled", False)
TIMELINE_SHOTS_INTERVAL_MS = max(10, prop_int("vision.timeline_shots_interval_ms", 100))
TIMELINE_SHOTS_DIR = Path(prop_str("paths.timeline_shots_dir", "benchmark_logs/timeline_shots"))
TIMELINE_SHOTS_JPEG_QUALITY = min(100, max(1, prop_int("vision.timeline_shots_jpeg_quality", 88)))
MAX_SNAPSHOT_QUEUE = max(1, prop_int("vision.snapshot_queue_max", 120))
RADAR_FLASH_MS = prop_int("vision.radar_flash_ms", 160)
RADAR_COLOR_IDLE_L = prop_tuple_int("vision.radar_color_idle_l", (0, 255, 0))
RADAR_COLOR_IDLE_R = prop_tuple_int("vision.radar_color_idle_r", (0, 200, 0))
RADAR_COLOR_FIRE = prop_tuple_int("vision.radar_color_fire", (0, 80, 255))
BUTTON_TAP_S = prop_float("vision.button_tap_s", 0.08)
TRIANGLE_TRIGGER_KEY = prop_str("vision.triangle_trigger_key", "t")
CROSS_TRIGGER_KEY = prop_str("vision.cross_trigger_key", "x")
INPUT_BACKEND = prop_str("vision.input_backend", "auto").strip().lower()
FORCE_RELEASE_BEFORE_PRESS = prop_bool("vision.force_release_before_press", True)
FORCE_PRESS_ON_DETECT = prop_bool("vision.force_press_on_detect", True)
PRE_PRESS_RELEASE_GAP_MS = prop_int("vision.pre_press_release_gap_ms", 0)
EXPECTED_FOREGROUND_CONTAINS = prop_str("vision.expected_foreground_contains", "").strip()
INPUT_DEBUG = prop_bool("vision.input_debug", False)
VERBOSE_LOGS = prop_bool("vision.verbose_logs", False)

kb = Controller()
SAMPLE_RHOS = np.linspace(BRIGHT_INNER_RHO, BRIGHT_OUTER_RHO, max(5, prop_int("vision.sample_rho_count", 30)))
SPREAD_OFFSETS = prop_int_list("vision.spread_offsets", range(-9, 10, 3))
MIN_PROGRESS_SUPPORT = prop_int("vision.min_progress_support", 3)
PROGRESS_RHO_PERCENTILE = prop_float("vision.progress_rho_percentile", 75.0)
YELLOW_PROGRESS_METHOD = prop_str("vision.yellow_progress_method", "mask").strip().lower()
YELLOW_SECTOR_HALF_WIDTH_DEG = prop_float("vision.yellow_sector_half_width_deg", 22.5)
YELLOW_MIN_PIXELS = prop_int("vision.yellow_min_pixels", 8)
SENSOR_RHO_HALF_WIDTH = prop_float("vision.sensor_rho_half_width", 0.010)
SENSOR_ANGLE_HALF_WIDTH_DEG = prop_float("vision.sensor_angle_half_width_deg", 7.0)
SENSOR_MIN_PIXELS = prop_int("vision.sensor_min_pixels", 2)
DETECTION_CONFIG = vision_detection.DetectionConfig(
    cya_hsv_low=CYA_HSV_LOW,
    cya_hsv_high=CYA_HSV_HIGH,
    cya_hsv_low_arr=CYA_HSV_LOW_ARR,
    cya_hsv_high_arr=CYA_HSV_HIGH_ARR,
    cya_hsv_relaxed_low_arr=CYA_HSV_RELAXED_LOW_ARR,
    cya_hsv_relaxed_high_arr=CYA_HSV_RELAXED_HIGH_ARR,
    bright_inner_rho=BRIGHT_INNER_RHO,
    bright_outer_rho=BRIGHT_OUTER_RHO,
    wheel_y_scale=WHEEL_Y_SCALE,
    angle_offset_deg=ANGLE_OFFSET_DEG,
    yel_h_low=YEL_H_LOW,
    yel_h_high=YEL_H_HIGH,
    yel_s_min=YEL_S_MIN,
    yel_v_min=YEL_V_MIN,
    yel_min_abs_intensity=YEL_MIN_ABS_INTENSITY,
    yel_blur=YEL_BLUR,
    yel_use_temporal=YEL_USE_TEMPORAL,
    yel_delta_min=YEL_DELTA_MIN,
    sample_rhos=SAMPLE_RHOS,
    spread_offsets=tuple(int(x) for x in SPREAD_OFFSETS),
    min_progress_support=MIN_PROGRESS_SUPPORT,
    progress_rho_percentile=PROGRESS_RHO_PERCENTILE,
    yellow_progress_method=YELLOW_PROGRESS_METHOD,
    yellow_sector_half_width_deg=YELLOW_SECTOR_HALF_WIDTH_DEG,
    yellow_min_pixels=YELLOW_MIN_PIXELS,
    sensor_rho_half_width=SENSOR_RHO_HALF_WIDTH,
    sensor_angle_half_width_deg=SENSOR_ANGLE_HALF_WIDTH_DEG,
    sensor_min_pixels=SENSOR_MIN_PIXELS,
)

SENDINPUT_AVAILABLE = False
_sendinput_warned = False
_focus_warned = False
_gamepad_warned = False
_gamepad = None
_input_stats = {"press": 0, "release": 0, "fail": 0, "sendinput_fail": 0}
event_logger = None
input_scheduler = None
snapshot_writer = None
press_shots_run_dir = None
CURRENT_FRAME_INDEX = 0
CURRENT_FPS_EST = 0.0
timeline_shots_enabled = TIMELINE_SHOTS_ENABLED

if os.name == "nt":
    try:
        import ctypes
        from ctypes import wintypes

        _user32 = ctypes.WinDLL("user32", use_last_error=True)
        _MAPVK_VK_TO_VSC = 0
        _INPUT_KEYBOARD = 1
        _KEYEVENTF_KEYUP = 0x0002
        _KEYEVENTF_SCANCODE = 0x0008
        _ULONG_PTR = wintypes.WPARAM

        class _KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", _ULONG_PTR),
            ]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [("ki", _KEYBDINPUT)]

        class _INPUT(ctypes.Structure):
            _anonymous_ = ("u",)
            _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

        _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
        _user32.SendInput.restype = wintypes.UINT
        _user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
        _user32.MapVirtualKeyW.restype = wintypes.UINT
        _user32.GetForegroundWindow.argtypes = ()
        _user32.GetForegroundWindow.restype = wintypes.HWND
        _user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
        _user32.GetWindowTextLengthW.restype = ctypes.c_int
        _user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        _user32.GetWindowTextW.restype = ctypes.c_int
        SENDINPUT_AVAILABLE = True
    except Exception:
        SENDINPUT_AVAILABLE = False


def _vk_from_key_name(key_name):
    if not key_name:
        return None
    if len(key_name) == 1:
        ch = key_name.upper()
        if ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
            return ord(ch)
    specials = {
        "space": 0x20,
        "enter": 0x0D,
        "tab": 0x09,
        "esc": 0x1B,
    }
    return specials.get(key_name.lower())


def _sendinput_key_event(key_name, key_up):
    if not SENDINPUT_AVAILABLE:
        return False
    vk = _vk_from_key_name(key_name)
    if vk is None:
        return False
    scan = int(_user32.MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC))
    if scan == 0:
        return False
    flags = _KEYEVENTF_SCANCODE | (_KEYEVENTF_KEYUP if key_up else 0)
    inp = _INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0, scan, flags, 0, 0))
    sent = int(_user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
    return sent == 1


def get_foreground_window_title():
    if not SENDINPUT_AVAILABLE:
        return ""
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = int(_user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def warn_if_focus_mismatch():
    global _focus_warned
    if _focus_warned or (not EXPECTED_FOREGROUND_CONTAINS):
        return
    title = get_foreground_window_title()
    if not title:
        return
    if EXPECTED_FOREGROUND_CONTAINS.lower() not in title.lower():
        print(
            f"[WARN] Focus actual: '{title}'. "
            f"Para que el juego reciba teclas, la ventana activa debe contener '{EXPECTED_FOREGROUND_CONTAINS}'."
        )
        _focus_warned = True


def monotonic_ms():
    return time.perf_counter() * 1000.0


def pump_opencv_events():
    poll_key = getattr(cv2, "pollKey", None)
    if poll_key is not None:
        return poll_key()
    return cv2.waitKey(1)


def _get_backend_order():
    b = INPUT_BACKEND
    if b in ("auto", "all", "both"):
        return ("sendinput", "keyboard", "pynput")
    if b in ("gamepad", "vgamepad", "ds4"):
        return ("gamepad", "keyboard")
    if b in ("gamepad_keyboard", "hybrid"):
        return ("gamepad", "keyboard")
    if b == "sendinput":
        return ("sendinput",)
    if b == "keyboard":
        return ("keyboard",)
    if b == "pynput":
        return ("pynput",)
    return ("keyboard", "pynput")


def _uses_gamepad_backend():
    return "gamepad" in _get_backend_order()


def _ensure_gamepad():
    global _gamepad, _gamepad_warned
    if _gamepad is not None:
        return _gamepad
    try:
        import vgamepad as vg
        _gamepad = vg.VDS4Gamepad()
        _gamepad.update()
        print("[INFO] Virtual DS4 gamepad ready (vgamepad).")
        return _gamepad
    except Exception as exc:
        if not _gamepad_warned:
            print(f"[WARN] vgamepad no disponible, usando fallback de teclado: {exc}")
            _gamepad_warned = True
        return None


def _gamepad_set_stick(wheel, direction):
    gamepad = _ensure_gamepad()
    if gamepad is None:
        return False
    x_val, y_val = POSITION[direction]
    if wheel == "L":
        gamepad.left_joystick_float(x_value_float=float(x_val), y_value_float=float(y_val))
    else:
        gamepad.right_joystick_float(x_value_float=float(x_val), y_value_float=float(y_val))
    gamepad.update()
    _input_stats["press"] += 1
    return True


def _gamepad_release_stick(wheel):
    gamepad = _ensure_gamepad()
    if gamepad is None:
        return False
    if wheel == "L":
        gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
    else:
        gamepad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
    gamepad.update()
    _input_stats["release"] += 1
    return True


def _gamepad_tap_button(button_name, hold_s):
    gamepad = _ensure_gamepad()
    if gamepad is None:
        return False
    try:
        import vgamepad as vg
        buttons = {
            "triangle": vg.DS4_BUTTONS.DS4_BUTTON_TRIANGLE,
            "cross": vg.DS4_BUTTONS.DS4_BUTTON_CROSS,
            "x": vg.DS4_BUTTONS.DS4_BUTTON_CROSS,
        }
        button = buttons.get(button_name.lower())
        if button is None:
            return False
        gamepad.press_button(button=button)
        gamepad.update()
        time.sleep(hold_s)
        gamepad.release_button(button=button)
        gamepad.update()
        return True
    except Exception as exc:
        global _gamepad_warned
        if not _gamepad_warned:
            print(f"[WARN] vgamepad button failed, usando fallback de teclado: {exc}")
            _gamepad_warned = True
        return False


def _send_press_key(key_name):
    global _sendinput_warned
    any_ok = False
    for backend in _get_backend_order():
        if backend == "sendinput":
            ok = _sendinput_key_event(key_name, key_up=False)
            if ok:
                any_ok = True
            else:
                _input_stats["sendinput_fail"] += 1
                if INPUT_DEBUG and not _sendinput_warned:
                    print(f"[WARN] SendInput press failed for key='{key_name}'.")
                    _sendinput_warned = True
        elif backend == "keyboard":
            try:
                keyboard.press(key_name)
                any_ok = True
            except Exception:
                pass
        elif backend == "pynput":
            try:
                kb.press(key_name)
                any_ok = True
            except Exception:
                pass
    if any_ok:
        _input_stats["press"] += 1
    else:
        _input_stats["fail"] += 1
    return any_ok


def _send_release_key(key_name):
    global _sendinput_warned
    any_ok = False
    for backend in _get_backend_order():
        if backend == "sendinput":
            ok = _sendinput_key_event(key_name, key_up=True)
            if ok:
                any_ok = True
            else:
                _input_stats["sendinput_fail"] += 1
                if INPUT_DEBUG and not _sendinput_warned:
                    print(f"[WARN] SendInput release failed for key='{key_name}'.")
                    _sendinput_warned = True
        elif backend == "keyboard":
            try:
                keyboard.release(key_name)
                any_ok = True
            except Exception:
                pass
        elif backend == "pynput":
            try:
                kb.release(key_name)
                any_ok = True
            except Exception:
                pass
    if any_ok:
        _input_stats["release"] += 1
    else:
        _input_stats["fail"] += 1
    return any_ok


class InputScheduler:
    def __init__(self, event_logger=None):
        self.event_logger = event_logger
        self.cv = threading.Condition()
        self.heap = []
        self.seq = itertools.count()
        self.running = False
        self.thread = None
        self.held_by_wheel = {}
        self.press_id_by_wheel = {}
        self.note_id = itertools.count(1)
        self.state_lock = threading.Lock()

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, name="ff7-input-scheduler", daemon=True)
        self.thread.start()

    def stop(self):
        with self.cv:
            self.running = False
            self.heap.clear()
            self.cv.notify_all()
        if self.thread:
            self.thread.join(timeout=1.0)
            self.thread = None
        with self.state_lock:
            for wheel, (keys, _press_id) in list(self.held_by_wheel.items()):
                if _uses_gamepad_backend():
                    _gamepad_release_stick(wheel)
                for key in keys:
                    _send_release_key(key)
            self.held_by_wheel.clear()

    def schedule_press(self, wheel, direction, keys, detect_ms, due_ms, hold_ms, metadata):
        note_id = next(self.note_id)
        action = {
            "type": "press",
            "wheel": wheel,
            "direction": direction,
            "keys": list(keys),
            "detect_ms": detect_ms,
            "due_ms": due_ms,
            "hold_ms": hold_ms,
            "metadata": dict(metadata or {}),
            "note_id": note_id,
        }
        if due_ms <= detect_ms:
            self._do_press(action)
            return note_id
        self._push(due_ms, action)
        return note_id

    def _push(self, due_ms, action):
        with self.cv:
            heapq.heappush(self.heap, (due_ms, next(self.seq), action))
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while self.running and not self.heap:
                    self.cv.wait()
                if not self.running and not self.heap:
                    return
                due_ms, _seq, action = self.heap[0]
                now = monotonic_ms()
                wait_ms = due_ms - now
                if wait_ms > 0:
                    self.cv.wait(wait_ms / 1000.0)
                    continue
                heapq.heappop(self.heap)

            if action["type"] == "press":
                self._do_press(action)
            elif action["type"] == "release":
                self._do_release(action)

    def _do_press(self, action):
        with self.state_lock:
            wheel = action["wheel"]
            keys = action["keys"]
            if _uses_gamepad_backend():
                old = self.held_by_wheel.get(wheel)
                if old:
                    _gamepad_release_stick(wheel)
                    if PRE_PRESS_RELEASE_GAP_MS > 0:
                        time.sleep(PRE_PRESS_RELEASE_GAP_MS / 1000.0)
                ok = _gamepad_set_stick(wheel, action["direction"])
                if not ok and INPUT_BACKEND in ("gamepad", "vgamepad", "ds4"):
                    for key in keys:
                        _send_release_key(key)
                    for key in keys:
                        _send_press_key(key)
                elif INPUT_BACKEND in ("gamepad_keyboard", "hybrid"):
                    for key in keys:
                        _send_release_key(key)
                    for key in keys:
                        _send_press_key(key)

                press_id = next(self.seq)
                self.held_by_wheel[wheel] = (keys, press_id)
                self.press_id_by_wheel[wheel] = press_id
                actual_ms = monotonic_ms()
                release_action = {
                    "type": "release",
                    "wheel": wheel,
                    "keys": keys,
                    "press_id": press_id,
                    "note_id": action["note_id"],
                    "metadata": action["metadata"],
                }
                self._push(actual_ms + action["hold_ms"], release_action)

                if self.event_logger:
                    meta = action["metadata"]
                    self.event_logger.log(
                        "press",
                        wheel=wheel,
                        direction=action["direction"],
                        keys=keys,
                        detect_to_due_ms=action["due_ms"] - action["detect_ms"],
                        hold_ms=action["hold_ms"],
                        actual_delay_ms=actual_ms - action["detect_ms"],
                        note_id=action["note_id"],
                        **meta,
                    )
                return

            old = self.held_by_wheel.get(wheel)
            if old:
                old_keys, _old_press_id = old
                for key in old_keys:
                    _send_release_key(key)

            for key in keys:
                _send_release_key(key)
            for key in keys:
                _send_press_key(key)

            press_id = next(self.seq)
            self.held_by_wheel[wheel] = (keys, press_id)
            self.press_id_by_wheel[wheel] = press_id
            actual_ms = monotonic_ms()
            release_action = {
                "type": "release",
                "wheel": wheel,
                "keys": keys,
                "press_id": press_id,
                "note_id": action["note_id"],
                "metadata": action["metadata"],
            }
            self._push(actual_ms + action["hold_ms"], release_action)

            if self.event_logger:
                meta = action["metadata"]
                self.event_logger.log(
                    "press",
                    wheel=wheel,
                    direction=action["direction"],
                    keys=keys,
                    detect_to_due_ms=action["due_ms"] - action["detect_ms"],
                    hold_ms=action["hold_ms"],
                    actual_delay_ms=actual_ms - action["detect_ms"],
                    note_id=action["note_id"],
                    **meta,
                )

    def _do_release(self, action):
        with self.state_lock:
            wheel = action["wheel"]
            held = self.held_by_wheel.get(wheel)
            if not held:
                return
            keys, press_id = held
            if press_id != action["press_id"]:
                return
            if _uses_gamepad_backend():
                _gamepad_release_stick(wheel)
                for key in keys:
                    _send_release_key(key)
                self.held_by_wheel.pop(wheel, None)

                if self.event_logger:
                    meta = action["metadata"]
                    self.event_logger.log(
                        "release",
                        wheel=wheel,
                        keys=keys,
                        note_id=action["note_id"],
                        **meta,
                    )
                return

            for key in keys:
                _send_release_key(key)
            self.held_by_wheel.pop(wheel, None)

            if self.event_logger:
                meta = action["metadata"]
                self.event_logger.log(
                    "release",
                    wheel=wheel,
                    keys=keys,
                    note_id=action["note_id"],
                    **meta,
                )


def init_screen():
    global SCREEN_W, SCREEN_H
    sct = mss.mss()
    idx = MON_IDX if (1 <= MON_IDX < len(sct.monitors)) else 1
    mon = sct.monitors[idx]
    SCREEN_W, SCREEN_H = mon["width"], mon["height"]
    print(f"[INFO] Monitor {idx}: {SCREEN_W}x{SCREEN_H} (left={mon['left']}, top={mon['top']})")
    return sct, mon

def pct_to_px(p): return int(p[0]*SCREEN_W), int(p[1]*SCREEN_H)


def build_capture_region(mon):
    if CAPTURE_MODE not in ("roi", "wheels", "wheel"):
        region = {"top": mon["top"], "left": mon["left"], "width": mon["width"], "height": mon["height"]}
        return region, (0, 0)

    centers = [pct_to_px(LEFT_CENTER_PCT), pct_to_px(RIGHT_CENTER_PCT)]
    margin = max(0, CAPTURE_MARGIN_PX)
    x1 = max(0, min(c[0] for c in centers) - RADIUS_PX - margin)
    y1 = max(0, min(c[1] for c in centers) - RADIUS_PX - margin)
    x2 = min(SCREEN_W, max(c[0] for c in centers) + RADIUS_PX + margin)
    y2 = min(SCREEN_H, max(c[1] for c in centers) + RADIUS_PX + margin)
    region = {
        "top": mon["top"] + y1,
        "left": mon["left"] + x1,
        "width": max(1, x2 - x1),
        "height": max(1, y2 - y1),
    }
    print(
        f"[INFO] Capture mode=roi region={region['width']}x{region['height']} "
        f"origin=({x1},{y1})"
    )
    return region, (x1, y1)


def jittered_ms(base_ms, jitter_ms, min_ms=0.0):
    if jitter_ms <= 0:
        return max(min_ms, float(base_ms))
    return max(min_ms, float(base_ms) + random.uniform(-jitter_ms, jitter_ms))


def press_keys_now(keys, state, now_ms, hold_ms):
    # Non-blocking press/release to avoid freezing frame processing.
    # Force-release previous held keys so repeated notes become discrete pulses.
    if FORCE_RELEASE_BEFORE_PRESS:
        # Ensure a real key edge for repeated/overlapping notes:
        # release anything pending and also the same keys we are about to press.
        to_release = set(state.pending_release) | set(keys)
        for k in to_release:
            _send_release_key(k)
        state.pending_release = []
        state.release_due_ms = 0.0
    for k in keys:
        _send_press_key(k)
    state.pending_release = list(keys)
    state.release_due_ms = now_ms + hold_ms
    return True


def enqueue_key_press(keys, state, now_ms, direction="", metadata=None):
    reaction_ms = jittered_ms(HUMAN_REACTION_MS, HUMAN_REACTION_JITTER_MS)
    hold_ms = jittered_ms(KEY_HOLD_S * 1000.0, KEY_HOLD_JITTER_MS, min_ms=10.0)
    due_ms = now_ms + reaction_ms
    if input_scheduler is not None:
        note_id = input_scheduler.schedule_press(
            state.name,
            direction,
            keys,
            now_ms,
            due_ms,
            hold_ms,
            metadata or {},
        )
        return due_ms, hold_ms, note_id
    press_keys_now(keys, state, now_ms, hold_ms)
    return True


def process_pending_input(state, now_ms):
    if state.pending_release and now_ms >= state.release_due_ms:
        for k in state.pending_release:
            _send_release_key(k)
        state.pending_release = []
        state.release_due_ms = 0.0


def tap_single_key(key_name, hold_s=BUTTON_TAP_S):
    _send_press_key(key_name)
    time.sleep(hold_s)
    _send_release_key(key_name)


def run_input_self_test():
    print("[TEST] Input self-test: all L/R directions")
    for wheel in ("L", "R"):
        for direction in DIRECTIONS:
            run_direction_test(wheel, direction, hold_s=0.18, gap_s=0.08)


def run_direction_test(wheel, direction, hold_s=None, gap_s=0.0):
    wheel = wheel.upper()
    direction = direction.upper()
    keymap = LEFT_KEYS if wheel == "L" else RIGHT_KEYS if wheel == "R" else None
    if keymap is None:
        raise ValueError("wheel must be L or R")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}")
    keys = keymap[direction]
    hold_s = KEY_HOLD_S if hold_s is None else hold_s
    print(f"[TEST] wheel={wheel} dir={direction} keys={'+'.join(keys)} hold={hold_s:.3f}s")
    if _uses_gamepad_backend() and _ensure_gamepad() is not None:
        _gamepad_release_stick(wheel)
        print(f"[TEST] wheel={wheel} CENTER")
        _gamepad_set_stick(wheel, direction)
        time.sleep(hold_s)
        _gamepad_release_stick(wheel)
        print(f"[TEST] wheel={wheel} CENTER")
        if gap_s > 0:
            time.sleep(gap_s)
        return
    for key in keys:
        _send_release_key(key)
    for key in keys:
        _send_press_key(key)
    time.sleep(hold_s)
    for key in keys:
        _send_release_key(key)
    if gap_s > 0:
        time.sleep(gap_s)


def save_press_snapshot(
    frame,
    state,
    dir_name,
    reason,
    prog,
    pred_prog,
    outer_frac,
    support_count,
    roi_rect,
    note_id="",
    frame_index=0,
):
    if not PRESS_SHOTS_ENABLED:
        return
    global snapshot_writer, press_shots_run_dir
    out_dir = press_shots_run_dir or PRESS_SHOTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    total = left_state.fire_count + right_state.fire_count + 1
    x1, y1, x2, y2 = roi_rect
    out = frame.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 255), 2)
    lines = [
        f"SHOT n={total:03d} note_id={note_id} frame={frame_index}",
        f"wheel={state.name} dir={dir_name} reason={reason}",
        f"prog={prog:.3f} pred={pred_prog:.3f} out={outer_frac:.3f} sup={support_count}",
        f"counts L={left_state.fire_count} R={right_state.fire_count}",
    ]
    y = max(28, min(out.shape[0] - 88, y1 - 82))
    for line in lines:
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 240, 255), 2, cv2.LINE_AA)
        y += 24
    filename = (
        f"{total:04d}_id{note_id}_{state.name}_{dir_name}_{reason}_"
        f"frame{frame_index:06d}_p{prog:.3f}_pred{pred_prog:.3f}_{ts}.jpg"
    )
    if snapshot_writer is None:
        snapshot_writer = SnapshotWriter(MAX_SNAPSHOT_QUEUE)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 92]
    snapshot_writer.enqueue(out_dir / filename, out, params)


def save_timeline_snapshot(frame, frame_index, fps, frame_total_ms):
    if not timeline_shots_enabled:
        return
    global snapshot_writer
    TIMELINE_SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    total = left_state.fire_count + right_state.fire_count
    out = frame.copy()
    lines = [
        f"TIMELINE {ts} frame={frame_index} fps={fps:.1f} frame_ms={frame_total_ms:.1f}",
        f"presses total={total} L={left_state.fire_count} R={right_state.fire_count}",
        f"L dir={left_state.current_dir or '-'} p={left_state.last_progress:.2f} out={left_state.last_outer_frac:.2f}",
        f"R dir={right_state.current_dir or '-'} p={right_state.last_progress:.2f} out={right_state.last_outer_frac:.2f}",
    ]
    y = 28
    for line in lines:
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 80), 2, cv2.LINE_AA)
        y += 24
    filename = f"{ts}_frame{frame_index:06d}_fps{fps:.1f}_press{total:04d}.jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), TIMELINE_SHOTS_JPEG_QUALITY]
    if snapshot_writer is None:
        snapshot_writer = SnapshotWriter(MAX_SNAPSHOT_QUEUE)
    snapshot_writer.enqueue(TIMELINE_SHOTS_DIR / filename, out, params)


def capture_bbox(center, radius):
    cx, cy = center; r = radius
    x1, y1 = max(0, cx-r), max(0, cy-r)
    x2, y2 = min(SCREEN_W, cx+r), min(SCREEN_H, cy+r)
    return x1,y1,x2,y2


def capture_bbox_in_frame(center, radius, frame_shape):
    cx, cy = center
    r = radius
    h, w = frame_shape[:2]
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r), min(h, cy + r)
    return x1, y1, x2, y2

def polar_masks(h, w, r_in, r_out, center=None):
    return vision_detection.polar_masks(h, w, r_in, r_out, DETECTION_CONFIG, center)


def polar_geometry(h, w, center=None):
    return vision_detection.polar_geometry(h, w, DETECTION_CONFIG, center)


def angular_distance_deg(a, b):
    return vision_detection.angular_distance_deg(a, b)


def sector_ring_map(h, w, r_in, r_out, center=None):
    return vision_detection.sector_ring_map(h, w, r_in, r_out, DETECTION_CONFIG, center)


def line_sample_points(h, w, cx, cy, sector_idx):
    return vision_detection.line_sample_points(h, w, cx, cy, sector_idx, DETECTION_CONFIG)


def sensor_points(h, w, cx, cy, sector_idx, trigger_prog):
    return vision_detection.sensor_points(h, w, cx, cy, sector_idx, trigger_prog, DETECTION_CONFIG)


def yellow_sensor_at_progress_ctx(ctx, sector_idx, trigger_prog):
    return vision_detection.yellow_sensor_at_progress_ctx(
        ctx,
        sector_idx,
        trigger_prog,
        DETECTION_CONFIG,
    )


def cyan_sector_scores(hsv):
    return vision_detection.cyan_sector_scores(hsv, DETECTION_CONFIG)


def best_cyan_sector(hsv):
    return vision_detection.best_cyan_sector(hsv, DETECTION_CONFIG, DIRECTIONS)


def prepare_yellow_context(hsv, prev_combined=None):
    return vision_detection.prepare_yellow_context(
        hsv,
        prev_combined,
        DETECTION_CONFIG,
        COMPUTE_OUTER_METRICS,
        USE_EDGE_TRIGGER,
        SHOW_DEBUG,
    )


def yellow_progress_in_sector_ctx(ctx, sector_idx):
    return vision_detection.yellow_progress_in_sector_ctx(ctx, sector_idx, DETECTION_CONFIG)

def empty_sector_metric(idx):
    return {
        "prog": 0.0,
        "pred_prog": 0.0,
        "velocity": 0.0,
        "outer": 0.0,
        "mid_deg": idx * 45.0,
        "rho_peak": BRIGHT_OUTER_RHO,
        "support": 0,
        "cyan_score": 0,
        "dbg_outer": None,
        "track": False,
        "sensor_green": False,
        "sensor_hits": 0,
        "hot": False,
        "trigger_gate": False,
        "hit_edge": False,
        "crossing_trigger": False,
    }


class StickState:
    def __init__(self, name):
        self.name = name
        self.last_fire_ms = 0
        self.dir_last_ms = {d: 0 for d in DIRECTIONS}
        self.sector_hist = collections.deque(maxlen=SECTOR_HIST_LEN)
        self.last_sector_idx = None
        self.sector_since_ms = 0
        self.current_dir = None
        self.current_idx = None
        self.fired = False
        self.last_progress = 0.0
        self.last_outer_frac = 0.0
        self.last_seen_time = 0.0
        self.last_skip_signature = None
        self.prev_ema = 0.0
        self.ema = 0.0
        self.pending_dir = None
        self.pending_due_ms = 0
        self.pending_reason = ""
        self.pending_prog = 0.0
        self.pending_outer = 0.0
        self.pending_support = 0
        self.pending_release = []
        self.release_due_ms = 0.0
        self.outer_armed = True
        self.ema_armed = True
        self.hit_armed = True
        self.hit_confirm_frames = 0
        self.prev_prog = 0.0
        self.was_in_hit_window = False
        self.out_of_window_frames = 0
        self.lost_track_frames = 0
        self.prev_combined = None
        self.hit_armed_by_sector = [True] * 8
        self.hit_confirm_by_sector = [0] * 8
        self.prev_prog_by_sector = [0.0] * 8
        self.prev_pred_prog_by_sector = [0.0] * 8
        self.prev_prog_ms_by_sector = [0.0] * 8
        self.velocity_by_sector = [0.0] * 8
        self.prev_track_by_sector = [False] * 8
        self.in_window_prev_by_sector = [False] * 8
        self.out_frames_by_sector = [0] * 8
        self.outer_armed_by_sector = [True] * 8
        self.flash_until_ms = 0.0
        self.fire_count = 0
        self.detect_count = 0
        self.emit_count = 0
        self.drop_count = 0
        self.last_event = None
        self.last_timing = {"cyan": 0.0, "yellow": 0.0, "fire": 0.0}

    def can_fire(self, dir_name, now_ms):
        if now_ms - self.last_fire_ms < COOLDOWN_MS: return False
        if now_ms - self.dir_last_ms.get(dir_name, 0) < DIR_COOLDOWN_MS: return False
        return True

    def is_late_same_dir_duplicate(self, dir_name, now_ms, progress):
        elapsed_ms = now_ms - self.dir_last_ms.get(dir_name, 0)
        return (
            elapsed_ms < SAME_DIR_LATE_BLOCK_MS
            and progress >= SAME_DIR_LATE_BLOCK_PROG
        )

    def record_fire(self, dir_name, now_ms):
        self.last_fire_ms = now_ms
        self.dir_last_ms[dir_name] = now_ms
        self.flash_until_ms = now_ms + RADAR_FLASH_MS
        self.fire_count += 1

left_state  = StickState("L")
right_state = StickState("R")


def log_state_change(state, message):
    if not VERBOSE_LOGS:
        return
    print(f"[STATE] wheel={state.name} {message}")


def log_skip(state, reason, dir_name="", progress=0.0, score=0):
    if not VERBOSE_LOGS:
        return
    signature = (reason, dir_name, round(progress, 2), int(score))
    if state.last_skip_signature == signature:
        return
    state.last_skip_signature = signature
    print(f"[SKIP] wheel={state.name} dir={dir_name or '-'} motivo={reason} progress={progress:.2f} score={score}")


def reset_wheel_note_state(state, reason, now_ms):
    was_active = state.current_dir is not None or state.fired
    if was_active:
        log_state_change(state, f"reset reason={reason} prev_dir={state.current_dir} fired={state.fired}")
    state.current_dir = None
    state.current_idx = None
    state.fired = False
    state.last_progress = 0.0
    state.last_outer_frac = 0.0
    state.lost_track_frames = 0
    state.prev_track_by_sector = [False] * 8
    state.last_seen_time = now_ms
    if was_active:
        state.last_skip_signature = None


def reset_sector_tracking(state, idx):
    state.prev_prog_by_sector[idx] = 0.0
    state.prev_pred_prog_by_sector[idx] = 0.0
    state.prev_prog_ms_by_sector[idx] = 0.0
    state.velocity_by_sector[idx] = 0.0
    state.prev_track_by_sector[idx] = False
    state.in_window_prev_by_sector[idx] = False
    state.out_frames_by_sector[idx] = 0
    state.outer_armed_by_sector[idx] = True
    state.hit_armed_by_sector[idx] = True
    state.hit_confirm_by_sector[idx] = 0


def process_wheel(frame, center_pct, is_left, origin=(0, 0)):
    state = left_state if is_left else right_state
    keymap = LEFT_KEYS if is_left else RIGHT_KEYS
    color  = (0,255,255) if is_left else (0,200,255)
    wheel_start = monotonic_ms()
    trigger_prog = LEFT_TRIGGER_PROG if is_left else RIGHT_TRIGGER_PROG
    latency_comp_ms = LEFT_LATENCY_COMPENSATION_MS if is_left else RIGHT_LATENCY_COMPENSATION_MS
    prediction_min_progress = (
        LEFT_PREDICTION_MIN_PROGRESS if is_left else RIGHT_PREDICTION_MIN_PROGRESS
    )
    cyan_ms = 0.0
    yellow_ms = 0.0
    fire_ms = 0.0

    # ROI
    cx_global, cy_global = pct_to_px(center_pct)
    cx, cy = cx_global - origin[0], cy_global - origin[1]
    x1,y1,x2,y2 = capture_bbox_in_frame((cx,cy), RADIUS_PX, frame.shape)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return frame
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Sector detectado y estabilizado
    cyan_t0 = monotonic_ms()
    dir_name_instant, sector_idx_instant, cyan_score, cyan_mask, cyan_scores = best_cyan_sector(hsv)
    cyan_ms = monotonic_ms() - cyan_t0
    state.sector_hist.append(sector_idx_instant)
    stab_idx = max(set(state.sector_hist), key=state.sector_hist.count)
    dir_stab = DIRECTIONS[stab_idx]

    now = monotonic_ms()
    process_pending_input(state, now)
    if state.last_sector_idx != sector_idx_instant:
        state.last_sector_idx = sector_idx_instant
        state.sector_since_ms = now
    if state.current_idx != stab_idx:
        reset_sector_tracking(state, stab_idx)

    # By default only the active cyan sector is evaluated; all-sector mode is for heavy diagnostics.
    min_cyan = 60 if (now - state.sector_since_ms) <= GRACE_MS_AFTER_SECTOR else MIN_CYAN_SCORE
    max_cyan = int(np.max(cyan_scores)) if len(cyan_scores) else 0
    rel_thr = int(max_cyan * CYAN_SECTOR_REL_RATIO)
    cyan_sector_thr = max(12, min(min_cyan, rel_thr))

    yellow_t0 = monotonic_ms()
    yctx = prepare_yellow_context(hsv, state.prev_combined)
    metrics = [empty_sector_metric(idx) for idx in range(8)]
    indices_to_process = range(8) if PROCESS_ALL_SECTORS else [stab_idx]
    for idx in indices_to_process:
        prog, outer_frac, dbg_outer, mid_deg, rho_peak, support_count = yellow_progress_in_sector_ctx(yctx, idx)
        prev_prog = state.prev_prog_by_sector[idx]
        prev_pred_prog = state.prev_pred_prog_by_sector[idx]
        prev_ms = state.prev_prog_ms_by_sector[idx]
        if prev_ms:
            dt_s = max(0.001, (now - prev_ms) / 1000.0)
            raw_velocity = (prog - prev_prog) / dt_s
            state.velocity_by_sector[idx] = (0.35 * raw_velocity) + (0.65 * state.velocity_by_sector[idx])
        else:
            raw_velocity = 0.0
            state.velocity_by_sector[idx] = 0.0
        velocity = state.velocity_by_sector[idx]
        predicted_prog = max(
            0.0,
            min(1.25, prog + (velocity * ((latency_comp_ms + HUMAN_REACTION_MS) / 1000.0))),
        )
        in_hit_window = HIT_PROG_LOW <= prog <= HIT_PROG_HIGH
        predicted_in_hit_window = HIT_PROG_LOW <= predicted_prog <= HIT_PROG_HIGH
        prediction_allowed = prog >= prediction_min_progress
        entering_hit = in_hit_window and (not state.in_window_prev_by_sector[idx])
        actual_crossing_trigger = prev_prog < trigger_prog <= prog
        min_progress_trigger = (
            USE_PREDICTION_TRIGGER
            and prediction_allowed
            and prev_prog < prediction_min_progress <= prog
            and predicted_prog >= trigger_prog
        )
        crossing_trigger = (
            prediction_allowed
            and ((prev_pred_prog < trigger_prog <= predicted_prog) or min_progress_trigger)
            if USE_PREDICTION_TRIGGER
            else actual_crossing_trigger
        )

        if in_hit_window:
            state.out_frames_by_sector[idx] = 0
        else:
            state.out_frames_by_sector[idx] += 1
        if (prog <= HIT_REARM_BELOW) or (state.out_frames_by_sector[idx] >= 2):
            state.hit_armed_by_sector[idx] = True

        actual_sensor_hit = state.hit_armed_by_sector[idx] and actual_crossing_trigger
        hit_window = (
            state.hit_armed_by_sector[idx] and entering_hit
            if USE_PREDICTION_TRIGGER
            else actual_sensor_hit
        )
        hit_edge = (
            USE_EDGE_TRIGGER
            and state.outer_armed_by_sector[idx]
            and (outer_frac >= OUTER_HIT_FRAC)
            and (prog >= HIT_PROG_LOW)
            and (prog <= HIT_PROG_HIGH)
        )
        predicted_hit = (
            USE_PREDICTION_TRIGGER
            and prediction_allowed
            and predicted_in_hit_window
            and velocity >= -0.25
        )
        hit_stable = (prog <= HIT_PROG_HIGH) and (
            hit_window or hit_edge or crossing_trigger or predicted_hit
        )

        cyan_ok = (max_cyan >= 12) and (int(cyan_scores[idx]) >= cyan_sector_thr)
        support_ok = support_count >= MIN_PROGRESS_SUPPORT
        sensor_track = cyan_ok and support_ok
        sensor_green, sensor_hits = yellow_sensor_at_progress_ctx(yctx, idx, trigger_prog)
        sensor_green = cyan_ok and sensor_green
        trigger_gate = cyan_ok and support_ok and hit_stable

        if outer_frac <= OUTER_ARM_FRAC:
            state.outer_armed_by_sector[idx] = True

        state.prev_prog_by_sector[idx] = prog
        state.in_window_prev_by_sector[idx] = in_hit_window
        metrics[idx] = {
            "prog": prog,
            "pred_prog": predicted_prog,
            "velocity": velocity,
            "outer": outer_frac,
            "mid_deg": mid_deg,
            "rho_peak": rho_peak,
            "support": support_count,
            "cyan_score": int(cyan_scores[idx]),
            "dbg_outer": dbg_outer,
            "track": sensor_track,
            "sensor_green": sensor_green,
            "sensor_hits": sensor_hits,
            "hot": False,
            "trigger_gate": trigger_gate,
            "hit_edge": hit_edge,
            "crossing_trigger": crossing_trigger,
        }
        state.prev_pred_prog_by_sector[idx] = predicted_prog
        state.prev_prog_ms_by_sector[idx] = now
    yellow_ms = monotonic_ms() - yellow_t0

    fired_idxs = []
    fire_t0 = monotonic_ms()
    active_idx = stab_idx
    active_dir = DIRECTIONS[active_idx]
    active_score = int(cyan_scores[active_idx]) if len(cyan_scores) else 0
    active_m = metrics[active_idx]
    keys = keymap.get(active_dir, [])
    cyan_active_ok = (max_cyan >= 12) and (active_score >= cyan_sector_thr)

    if not cyan_active_ok:
        reset_wheel_note_state(state, "no_active_cyan", now)
        log_skip(state, "low_score", active_dir, active_m["prog"], active_score)
    else:
        if state.current_idx != active_idx:
            reset_wheel_note_state(state, "dir_change", now)
            state.current_idx = active_idx
            state.current_dir = active_dir
            state.fired = False
            state.last_progress = active_m["prog"]
            state.last_outer_frac = active_m["outer"]
            log_state_change(state, f"active dir={active_dir} sector={active_idx} score={active_score}")

        state.last_seen_time = now
        green_edge = active_m["sensor_green"] and (not state.prev_track_by_sector[active_idx])
        trigger_ready = (
            green_edge and bool(keys)
            if FIRE_ON_SENSOR_GREEN
            else active_m["track"] and active_m["trigger_gate"] and bool(keys)
        )
        active_m["hot"] = trigger_ready and (not state.fired or FIRE_ON_SENSOR_GREEN)

        if VERBOSE_LOGS:
            print(
                f"[DETECT] wheel={state.name} dir={active_dir} score={active_score} "
                f"progress={active_m['prog']:.2f} pred={active_m['pred_prog']:.2f}"
            )

        if active_m["track"]:
            state.lost_track_frames = 0
        else:
            state.lost_track_frames += 1

        progress_reset = active_m["prog"] <= HIT_REARM_BELOW
        same_dir_elapsed = (now - state.last_fire_ms) >= SAME_DIR_REARM_MIN_MS
        wrap_elapsed = (now - state.last_fire_ms) >= REARM_WRAP_MIN_MS
        progress_wrapped = (
            state.last_progress >= REARM_WRAP_HIGH
            and active_m["prog"] <= REARM_WRAP_LOW
            and wrap_elapsed
        )
        lost_long_enough = state.lost_track_frames >= REARM_LOST_FRAMES
        # Do not rearm just because the measured radius jitters while the same cyan
        # sector remains active. Rearm only when the note is gone, or when a same-dir
        # repeated note visibly wraps from the outer area back to the inner area.
        if state.fired and ((same_dir_elapsed and lost_long_enough and progress_reset) or progress_wrapped):
            state.fired = False
            state.last_skip_signature = None
            log_state_change(
                state,
                f"rearm dir={active_dir} progress={active_m['prog']:.2f} "
                f"reset={progress_reset} lost_frames={state.lost_track_frames} wrap={progress_wrapped}",
            )

        if FIRE_ON_SENSOR_GREEN:
            if not keys:
                log_skip(state, "no_keys", active_dir, active_m["prog"], active_score)
            elif not active_m["sensor_green"]:
                log_skip(state, "waiting_sensor_green", active_dir, active_m["prog"], active_score)
            elif not green_edge:
                log_skip(state, "waiting_green_edge", active_dir, active_m["prog"], active_score)
            elif trigger_ready:
                fire_reason = "green"
                state.detect_count += 1
                metadata = {
                    "sector_idx": active_idx,
                    "prog": active_m["prog"],
                    "pred_prog": active_m["pred_prog"],
                    "velocity": active_m["velocity"],
                    "outer": active_m["outer"],
                    "support": active_m["support"],
                    "cyan_score": active_score,
                    "reason": fire_reason,
                    "frame_fps": CURRENT_FPS_EST,
                    "frame_index": CURRENT_FRAME_INDEX,
                }
                scheduled = enqueue_key_press(keys, state, now, active_dir, metadata)
                if isinstance(scheduled, tuple):
                    due_ms, hold_ms, note_id = scheduled
                else:
                    due_ms, hold_ms, note_id = now, KEY_HOLD_S * 1000.0, ""
                if event_logger:
                    event_logger.log(
                        "detect",
                        wheel=state.name,
                        direction=active_dir,
                        keys=keys,
                        detect_to_due_ms=due_ms - now,
                        hold_ms=hold_ms,
                        note_id=note_id,
                        **metadata,
                    )
                save_press_snapshot(
                    frame,
                    state,
                    active_dir,
                    fire_reason,
                    active_m["prog"],
                    active_m["pred_prog"],
                    active_m["outer"],
                    active_m["support"],
                    (x1, y1, x2, y2),
                    note_id=note_id,
                    frame_index=CURRENT_FRAME_INDEX,
                )
                state.record_fire(active_dir, now)
                state.fired = True
                state.emit_count += 1
                fired_idxs.append(active_idx)
                active_m["hot"] = True
                if VERBOSE_LOGS:
                    print(
                        f"[FIRE] wheel={state.name} dir={active_dir} keys={'+'.join(keys)} "
                        f"reason=green progress={active_m['prog']:.2f} time={now:.0f}"
                    )
        elif state.fired:
            log_skip(state, "already_fired", active_dir, active_m["prog"], active_score)
        elif not keys:
            log_skip(state, "no_keys", active_dir, active_m["prog"], active_score)
        elif not active_m["track"]:
            log_skip(state, "low_score", active_dir, active_m["prog"], active_score)
        elif active_m["prog"] > HIT_PROG_HIGH:
            log_skip(state, "late_progress", active_dir, active_m["prog"], active_score)
        elif USE_PREDICTION_TRIGGER and active_m["prog"] < prediction_min_progress:
            log_skip(state, "early_progress", active_dir, active_m["prog"], active_score)
        elif (not USE_PREDICTION_TRIGGER) and active_m["prog"] < trigger_prog:
            log_skip(state, "low_progress", active_dir, active_m["prog"], active_score)
        elif USE_PREDICTION_TRIGGER and active_m["pred_prog"] < trigger_prog:
            log_skip(state, "low_progress", active_dir, active_m["prog"], active_score)
        elif state.is_late_same_dir_duplicate(active_dir, now, active_m["prog"]):
            log_skip(state, "same_dir_late_duplicate", active_dir, active_m["prog"], active_score)
        elif not state.can_fire(active_dir, now):
            log_skip(state, "cooldown", active_dir, active_m["prog"], active_score)
        elif trigger_ready:
            fire_reason = "edge" if active_m["hit_edge"] else "trigger"
            state.detect_count += 1
            metadata = {
                "sector_idx": active_idx,
                "prog": active_m["prog"],
                "pred_prog": active_m["pred_prog"],
                "velocity": active_m["velocity"],
                "outer": active_m["outer"],
                "support": active_m["support"],
                "cyan_score": active_score,
                "reason": fire_reason,
                "frame_fps": CURRENT_FPS_EST,
                "frame_index": CURRENT_FRAME_INDEX,
            }
            scheduled = enqueue_key_press(keys, state, now, active_dir, metadata)
            if isinstance(scheduled, tuple):
                due_ms, hold_ms, note_id = scheduled
            else:
                due_ms, hold_ms, note_id = now, KEY_HOLD_S * 1000.0, ""
            if event_logger:
                event_logger.log(
                    "detect",
                    wheel=state.name,
                    direction=active_dir,
                    keys=keys,
                    detect_to_due_ms=due_ms - now,
                    hold_ms=hold_ms,
                    note_id=note_id,
                    **metadata,
                )
            save_press_snapshot(
                frame,
                state,
                active_dir,
                fire_reason,
                active_m["prog"],
                active_m["pred_prog"],
                active_m["outer"],
                active_m["support"],
                (x1, y1, x2, y2),
                note_id=note_id,
                frame_index=CURRENT_FRAME_INDEX,
            )
            state.record_fire(active_dir, now)
            state.fired = True
            state.emit_count += 1
            fired_idxs.append(active_idx)
            active_m["hot"] = True
            if VERBOSE_LOGS:
                print(
                    f"[FIRE] wheel={state.name} dir={active_dir} keys={'+'.join(keys)} "
                    f"progress={active_m['prog']:.2f} pred={active_m['pred_prog']:.2f} "
                    f"hold={hold_ms:.0f} time={now:.0f}"
                )
        else:
            log_skip(state, "low_progress", active_dir, active_m["prog"], active_score)

        state.prev_track_by_sector[active_idx] = active_m["sensor_green"]
        state.last_progress = active_m["prog"]
        state.last_outer_frac = active_m["outer"]
    fire_ms = monotonic_ms() - fire_t0
    state.last_timing = {
        "cyan": cyan_ms,
        "yellow": yellow_ms,
        "fire": fire_ms,
        "total": monotonic_ms() - wheel_start,
    }

    display_idx = fired_idxs[-1] if fired_idxs else active_idx
    display_m = metrics[display_idx]
    prog = display_m["prog"]
    outer_frac = display_m["outer"]
    support_count = display_m["support"]
    mid_deg = display_m["mid_deg"]
    rho_peak = display_m["rho_peak"]
    dbg_outer = display_m["dbg_outer"]

    state.ema = PROGRESS_EMA_ALPHA*prog + (1.0-PROGRESS_EMA_ALPHA)*state.ema
    state.prev_combined = yctx["combined"]

    # Overlays
    if SHOW_DEBUG:
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        cv2.putText(
            frame,
            f"{'L' if is_left else 'R'} {DIRECTIONS[display_idx]} p={prog:.2f} ema={state.ema:.2f} out={outer_frac:.2f} sup={support_count} hit={display_m.get('sensor_hits', 0)}",
                    (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cx_roi, cy_roi = x1+(x2-x1)//2, y1+(y2-y1)//2
        r_in  = int(RADIUS_PX * BRIGHT_INNER_RHO)
        r_out = int(RADIUS_PX * BRIGHT_OUTER_RHO)
        axes_in = (r_in, max(1, int(r_in * WHEEL_Y_SCALE)))
        axes_out = (r_out, max(1, int(r_out * WHEEL_Y_SCALE)))
        cv2.ellipse(frame, (cx_roi,cy_roi), axes_in, 0, 0, 360, (0,255,0), 1)
        cv2.ellipse(frame, (cx_roi,cy_roi), axes_out, 0, 0, 360, (255,0,0), 1)
        cm = cv2.cvtColor(cv2.resize(cyan_mask,(120,120)), cv2.COLOR_GRAY2BGR)
        om = cv2.cvtColor(cv2.resize(dbg_outer,(120,120)), cv2.COLOR_GRAY2BGR)
        # Muestra debug fuera de cada rueda: L a la izquierda, R a la derecha.
        if is_left:
            ox1 = max(0, x1 - 130)
        else:
            ox1 = min(max(0, x2 + 10), max(0, frame.shape[1] - 120))
        ox2 = min(frame.shape[1], ox1 + 120)
        oy1 = y1
        oy2 = min(frame.shape[0], oy1 + 120)
        oy3 = min(frame.shape[0], oy1 + 250)
        oy4 = min(frame.shape[0], oy1 + 130)
        if oy2 - oy1 == 120 and ox2 - ox1 == 120:
            frame[oy1:oy2, ox1:ox2] = cm
        if oy3 - oy4 == 120 and ox2 - ox1 == 120:
            frame[oy4:oy3, ox1:ox2] = om

        # Centro angular del sector detectado y radio teorico de disparo.
        center_theta = math.radians(90.0 - (display_idx * 45.0))
        sector_r = int(BRIGHT_OUTER_RHO * min(x2 - x1, y2 - y1) / 2.0)
        sector_end = (
            int(cx_roi + sector_r * math.cos(center_theta)),
            int(cy_roi - (sector_r * WHEEL_Y_SCALE) * math.sin(center_theta)),
        )
        cv2.line(frame, (cx_roi, cy_roi), sector_end, (0, 255, 255), 1, cv2.LINE_AA)
        trigger_rho = BRIGHT_INNER_RHO + ((BRIGHT_OUTER_RHO - BRIGHT_INNER_RHO) * trigger_prog)
        trigger_r = int(trigger_rho * min(x2 - x1, y2 - y1) / 2.0)
        trigger_point = (
            int(cx_roi + trigger_r * math.cos(center_theta)),
            int(cy_roi - (trigger_r * WHEEL_Y_SCALE) * math.sin(center_theta)),
        )
        cv2.circle(frame, trigger_point, 5, (255, 255, 255), 1, cv2.LINE_AA)
        if fired_idxs:
            cv2.circle(frame, trigger_point, 7, (0, 80, 255), 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"fire {now:.0f}ms",
                (trigger_point[0] + 8, trigger_point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 80, 255),
                1,
                cv2.LINE_AA,
            )

        vision_overlay.draw_sector_sensors(
            frame,
            (x1, y1, x2, y2),
            metrics,
            trigger_prog,
            fired_idxs,
            DIRECTIONS,
            BRIGHT_INNER_RHO,
            BRIGHT_OUTER_RHO,
            WHEEL_Y_SCALE,
            FIRE_ON_SENSOR_GREEN,
        )

    if SHOW_RADAR:
        idle_color = RADAR_COLOR_IDLE_L if is_left else RADAR_COLOR_IDLE_R
        radar_color = RADAR_COLOR_FIRE if now <= state.flash_until_ms else idle_color
        vision_overlay.draw_radar(
            frame,
            (x1, y1, x2, y2),
            mid_deg,
            rho_peak,
            radar_color,
            WHEEL_Y_SCALE,
        )

    return frame

def draw_hud(frame):
    msg = (f"L=({LEFT_CENTER_PCT[0]:.3f},{LEFT_CENTER_PCT[1]:.3f})  "
           f"R=({RIGHT_CENTER_PCT[0]:.3f},{RIGHT_CENTER_PCT[1]:.3f})  "
           f"RADIUS={RADIUS_PX}  EMAthr={TRIGGER_ABOVE:.2f}/{ARM_BELOW:.2f}  "
           f"OUTERthr={OUTER_HIT_FRAC:.2f}/{OUTER_ARM_FRAC:.2f}  "
           f"HITw={HIT_PROG_LOW:.2f}-{HIT_PROG_HIGH:.2f}  "
           f"TRIG L/R={LEFT_TRIGGER_PROG:.2f}/{RIGHT_TRIGGER_PROG:.2f}  "
           f"PREDmin L/R={LEFT_PREDICTION_MIN_PROGRESS:.2f}/{RIGHT_PREDICTION_MIN_PROGRESS:.2f}  "
           f"GREEN={'fire' if FIRE_ON_SENSOR_GREEN else 'view'}  "
           f"PRED={'on' if USE_PREDICTION_TRIGGER else 'off'}  "
           f"LATC L/R={LEFT_LATENCY_COMPENSATION_MS}/{RIGHT_LATENCY_COMPENSATION_MS}ms  "
           f"ANG={ANGLE_OFFSET_DEG:.1f}  "
           f"EDGE={'on' if USE_EDGE_TRIGGER else 'off'}  "
           f"SENS=8 cyanR={CYAN_SECTOR_REL_RATIO:.2f}  "
           f"rho=({BRIGHT_INNER_RHO:.2f},{BRIGHT_OUTER_RHO:.2f})  "
           f"LAT={LATENCY_MS}ms  REACT={HUMAN_REACTION_MS}+/-{HUMAN_REACTION_JITTER_MS}ms  "
           f"HOLD={KEY_HOLD_S:.3f}s+/-{KEY_HOLD_JITTER_MS}ms  "
           f"IN={INPUT_BACKEND} rel={'on' if FORCE_RELEASE_BEFORE_PRESS else 'off'} "
           f"force={'on' if FORCE_PRESS_ON_DETECT else 'off'}")
    vision_overlay.draw_hud_text(frame, msg)


def draw_benchmark_hud(frame, perf, fps):
    total_fires = left_state.fire_count + right_state.fire_count
    total_detect = left_state.detect_count + right_state.detect_count
    total_emit = left_state.emit_count + right_state.emit_count
    total_drop = left_state.drop_count + right_state.drop_count
    lines = [
        f"FPS={fps:.1f} target={TARGET_FPS}",
        f"presses total={total_fires}  L={left_state.fire_count}  R={right_state.fire_count}",
        f"detect={total_detect} emit={total_emit} drop={total_drop}",
        f"input p/r/f/sf={_input_stats['press']}/{_input_stats['release']}/{_input_stats['fail']}/{_input_stats['sendinput_fail']}",
        f"grab={perf.get('grab'):.2f}ms  cvt={perf.get('cvt'):.2f}ms",
        f"L={perf.get('left'):.2f}ms  R={perf.get('right'):.2f}ms",
        f"L c/y/f={left_state.last_timing.get('cyan',0):.2f}/{left_state.last_timing.get('yellow',0):.2f}/{left_state.last_timing.get('fire',0):.2f}ms",
        f"R c/y/f={right_state.last_timing.get('cyan',0):.2f}/{right_state.last_timing.get('yellow',0):.2f}/{right_state.last_timing.get('fire',0):.2f}ms",
        f"ovr={perf.get('overlay'):.2f}ms  input={perf.get('input'):.2f}ms  sleep={perf.get('sleep'):.2f}ms",
        f"frame={perf.get('frame'):.2f}ms",
    ]
    vision_overlay.draw_benchmark_lines(frame, lines)


def print_benchmark_summary(perf):
    if perf.frame_count == 0:
        print("[BENCH] No se registraron frames.")
        return

    lines = []
    lines.append("\n=== Benchmark Summary ===")
    lines.append(
        f"[BENCH] frames={perf.frame_count} "
        f"fps(avg/min/max)={perf.get('fps'):.2f}/{perf.min('fps'):.2f}/{perf.max('fps'):.2f}"
    )
    lines.append(
        f"[BENCH] presses(total/L/R)="
        f"{left_state.fire_count + right_state.fire_count}/{left_state.fire_count}/{right_state.fire_count}"
    )
    lines.append(
        f"[BENCH] detect/emit/drop="
        f"{left_state.detect_count + right_state.detect_count}/"
        f"{left_state.emit_count + right_state.emit_count}/"
        f"{left_state.drop_count + right_state.drop_count}"
    )
    lines.append(
        f"[BENCH] input_press/release/fail="
        f"{_input_stats['press']}/{_input_stats['release']}/{_input_stats['fail']}"
    )
    lines.append(f"[BENCH] input_sendinput_fail={_input_stats['sendinput_fail']}")
    stages = [
        ("grab", "Grab"),
        ("cvt", "BGRA->BGR"),
        ("left", "Wheel L"),
        ("right", "Wheel R"),
        ("cyan_l", "Cyan L"),
        ("yellow_l", "Yellow L"),
        ("fire_l", "Fire L"),
        ("cyan_r", "Cyan R"),
        ("yellow_r", "Yellow R"),
        ("fire_r", "Fire R"),
        ("overlay", "Overlay"),
        ("waitkey", "WaitKey"),
        ("input", "Input"),
        ("sleep", "Sleep"),
        ("frame", "Frame"),
    ]
    for key, label in stages:
        lines.append(
            f"[BENCH] {label:10s} avg={perf.get(key):6.2f}ms "
            f"p95={perf.p95(key):6.2f}ms min={perf.min(key):6.2f}ms max={perf.max(key):6.2f}ms"
        )
    for line in lines:
        print(line)

    BENCHMARK_LOG_DIR.mkdir(parents=True, exist_ok=True)
    with BENCHMARK_SUMMARY_FILE.open("a", encoding="utf-8") as fh:
        fh.write(f"[RUN] {datetime.now().isoformat(timespec='seconds')}\n")
        for line in lines:
            fh.write(f"{line}\n")
    print(f"[INFO] Summary saved: {BENCHMARK_SUMMARY_FILE}")


def reset_press_counters():
    for st in (left_state, right_state):
        st.fire_count = 0
        st.detect_count = 0
        st.emit_count = 0
        st.drop_count = 0
        st.pending_release = []
        st.release_due_ms = 0.0
    _input_stats["press"] = 0
    _input_stats["release"] = 0
    _input_stats["fail"] = 0
    _input_stats["sendinput_fail"] = 0
    print("[INFO] Counters reset (presses/detect/emit/drop)")

def main():
    global SHOW_DEBUG, SHOW_RADAR, LEFT_CENTER_PCT, RIGHT_CENTER_PCT, RADIUS_PX, BENCHMARK_HUD, BENCHMARK_LOG, PRESS_SHOTS_ENABLED
    global timeline_shots_enabled
    global event_logger, input_scheduler, snapshot_writer, press_shots_run_dir, CURRENT_FRAME_INDEX, CURRENT_FPS_EST
    sct, mon = init_screen()
    mon_region, capture_origin = build_capture_region(mon)
    print("ESC salir | TAB debug | R radar")
    print(
        "F1/F2 Lx  F3/F4 Ly  F5/F6 radio | F7/F8 Rx  F9/F10 Ry | "
        "0 reset counters | B benchmark HUD | N benchmark log | V video rec | P press shots | C timeline shots | F12 input test | "
        f"{TRIANGLE_TRIGGER_KEY.upper()} triangle | {CROSS_TRIGGER_KEY.upper()} cross"
    )
    if FIRE_ON_SENSOR_GREEN:
        print("[INFO] Sensores: gris=inactivo, verde=dispara al aparecer, naranja=tecla disparada")
    else:
        print("[INFO] Sensores: verde=activo, rojo=zona de disparo, naranja=tecla disparada")
    print(
        f"[INFO] Input mode: backend={INPUT_BACKEND} sendinput={'on' if SENDINPUT_AVAILABLE else 'off'} "
        f"force_press={'on' if FORCE_PRESS_ON_DETECT else 'off'}"
    )
    if EXPECTED_FOREGROUND_CONTAINS:
        print(f"[INFO] Expected foreground title contains: '{EXPECTED_FOREGROUND_CONTAINS}'")
    if PRESS_SHOTS_ENABLED:
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        press_shots_run_dir = PRESS_SHOTS_DIR / f"run_{run_ts}"
        press_shots_run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Press snapshots enabled: {press_shots_run_dir}")
    if timeline_shots_enabled:
        print(
            f"[INFO] Timeline screenshots every {TIMELINE_SHOTS_INTERVAL_MS}ms: {TIMELINE_SHOTS_DIR}"
        )
    target_frame_ms = 1000.0 / float(TARGET_FPS)
    perf = PerfTracker()
    logger = BenchLogger(BENCHMARK_LOG, BENCHMARK_LOG_DIR)
    event_logger = NoteEventLogger(EVENT_LOG_ENABLED, BENCHMARK_LOG_DIR, monotonic_ms)
    input_scheduler = InputScheduler(event_logger)
    input_scheduler.start()
    if _uses_gamepad_backend():
        _ensure_gamepad()
    snapshot_writer = SnapshotWriter(MAX_SNAPSHOT_QUEUE)
    recorder = VideoRecorder(
        VIDEO_RECORD_ENABLED,
        BENCHMARK_LOG_DIR,
        SCREEN_W,
        SCREEN_H,
        VIDEO_RECORD_FPS,
    )
    last_timeline_shot_ms = 0.0

    try:
        while True:
            frame_start = monotonic_ms()
            CURRENT_FRAME_INDEX = perf.frame_count + 1
            CURRENT_FPS_EST = perf.get("fps", 0.0)
            now_loop = frame_start
            process_pending_input(left_state, now_loop)
            process_pending_input(right_state, now_loop)

            t0 = monotonic_ms()
            img = np.array(sct.grab(mon_region))
            t1 = monotonic_ms()
            frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            t2 = monotonic_ms()

            frame = process_wheel(frame, LEFT_CENTER_PCT,  True, capture_origin)
            t3 = monotonic_ms()
            frame = process_wheel(frame, RIGHT_CENTER_PCT, False, capture_origin)
            t4 = monotonic_ms()

            if SHOW_DEBUG:
                draw_hud(frame)
                if BENCHMARK_HUD:
                    frame_ms_so_far = max(0.001, t4 - frame_start)
                    fps_so_far = 1000.0 / frame_ms_so_far
                    draw_benchmark_hud(frame, perf, fps_so_far)
                cv2.imshow("FF7 Piano Vision", frame)

            if timeline_shots_enabled and (frame_start - last_timeline_shot_ms >= TIMELINE_SHOTS_INTERVAL_MS):
                frame_ms_so_far = max(0.001, t4 - frame_start)
                fps_so_far = 1000.0 / frame_ms_so_far
                save_timeline_snapshot(frame, CURRENT_FRAME_INDEX, fps_so_far, frame_ms_so_far)
                last_timeline_shot_ms = frame_start

            if recorder.is_recording:
                recorder.write(frame)
            t5 = monotonic_ms()
            if SHOW_DEBUG:
                pump_opencv_events()
            t6 = monotonic_ms()

            if keyboard.is_pressed("esc"):
                break
            if keyboard.is_pressed("tab"): SHOW_DEBUG = not SHOW_DEBUG; time.sleep(0.25)
            if keyboard.is_pressed("r"):   SHOW_RADAR  = not SHOW_RADAR;  time.sleep(0.25)
            if keyboard.is_pressed("0"):   reset_press_counters(); time.sleep(0.25)
            if keyboard.is_pressed(TRIANGLE_TRIGGER_KEY):
                if not (_uses_gamepad_backend() and _gamepad_tap_button("triangle", BUTTON_TAP_S)):
                    tap_single_key(TRIANGLE_TRIGGER_KEY)
                print("[INFO] Manual button: TRIANGLE")
                time.sleep(0.2)
            if keyboard.is_pressed(CROSS_TRIGGER_KEY):
                if not (_uses_gamepad_backend() and _gamepad_tap_button("cross", BUTTON_TAP_S)):
                    tap_single_key(CROSS_TRIGGER_KEY)
                print("[INFO] Manual button: CROSS")
                time.sleep(0.2)
            if keyboard.is_pressed("b"):   BENCHMARK_HUD = not BENCHMARK_HUD; time.sleep(0.25)
            if keyboard.is_pressed("v"):
                if recorder.is_recording:
                    recorder.stop()
                else:
                    recorder.start()
                time.sleep(0.25)
            if keyboard.is_pressed("p"):
                PRESS_SHOTS_ENABLED = not PRESS_SHOTS_ENABLED
                if PRESS_SHOTS_ENABLED and press_shots_run_dir is None:
                    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    press_shots_run_dir = PRESS_SHOTS_DIR / f"run_{run_ts}"
                    press_shots_run_dir.mkdir(parents=True, exist_ok=True)
                print(
                    f"[INFO] Press snapshots {'enabled' if PRESS_SHOTS_ENABLED else 'disabled'}: "
                    f"{press_shots_run_dir or PRESS_SHOTS_DIR}"
                )
                time.sleep(0.25)
            if keyboard.is_pressed("c"):
                timeline_shots_enabled = not timeline_shots_enabled
                print(
                    f"[INFO] Timeline screenshots {'enabled' if timeline_shots_enabled else 'disabled'}: "
                    f"{TIMELINE_SHOTS_DIR}"
                )
                time.sleep(0.25)
            if keyboard.is_pressed("f12"):
                warn_if_focus_mismatch()
                run_input_self_test()
                time.sleep(0.25)
            if keyboard.is_pressed("n"):
                BENCHMARK_LOG = not BENCHMARK_LOG
                logger.close()
                logger = BenchLogger(BENCHMARK_LOG, BENCHMARK_LOG_DIR)
                time.sleep(0.25)

            step = 0.005
            if   keyboard.is_pressed("f1"): LEFT_CENTER_PCT  = (max(0.0, LEFT_CENTER_PCT[0]-step), LEFT_CENTER_PCT[1])
            elif keyboard.is_pressed("f2"): LEFT_CENTER_PCT  = (min(1.0, LEFT_CENTER_PCT[0]+step), LEFT_CENTER_PCT[1])
            elif keyboard.is_pressed("f3"): LEFT_CENTER_PCT  = (LEFT_CENTER_PCT[0], max(0.0, LEFT_CENTER_PCT[1]-step))
            elif keyboard.is_pressed("f4"): LEFT_CENTER_PCT  = (LEFT_CENTER_PCT[0], min(1.0, LEFT_CENTER_PCT[1]+step))
            elif keyboard.is_pressed("f5"): RADIUS_PX        = max(60, RADIUS_PX-3)
            elif keyboard.is_pressed("f6"): RADIUS_PX        = min(300, RADIUS_PX+3)
            elif keyboard.is_pressed("f7"): RIGHT_CENTER_PCT = (max(0.0, RIGHT_CENTER_PCT[0]-step), RIGHT_CENTER_PCT[1])
            elif keyboard.is_pressed("f8"): RIGHT_CENTER_PCT = (min(1.0, RIGHT_CENTER_PCT[0]+step), RIGHT_CENTER_PCT[1])
            elif keyboard.is_pressed("f9"): RIGHT_CENTER_PCT = (RIGHT_CENTER_PCT[0], max(0.0, RIGHT_CENTER_PCT[1]-step))
            elif keyboard.is_pressed("f10"):RIGHT_CENTER_PCT = (RIGHT_CENTER_PCT[0], min(1.0, RIGHT_CENTER_PCT[1]+step))
            t7 = monotonic_ms()

            processing_ms = t7 - frame_start
            sleep_ms = max(0.0, target_frame_ms - processing_ms)
            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)
            frame_end = monotonic_ms()
            frame_total_ms = max(0.001, frame_end - frame_start)
            fps = 1000.0 / frame_total_ms

            perf.frame_count += 1
            perf.update("grab", t1 - t0)
            perf.update("cvt", t2 - t1)
            perf.update("left", t3 - t2)
            perf.update("right", t4 - t3)
            perf.update("cyan_l", left_state.last_timing.get("cyan", 0.0))
            perf.update("yellow_l", left_state.last_timing.get("yellow", 0.0))
            perf.update("fire_l", left_state.last_timing.get("fire", 0.0))
            perf.update("cyan_r", right_state.last_timing.get("cyan", 0.0))
            perf.update("yellow_r", right_state.last_timing.get("yellow", 0.0))
            perf.update("fire_r", right_state.last_timing.get("fire", 0.0))
            perf.update("overlay", t5 - t4)
            perf.update("waitkey", t6 - t5)
            perf.update("input", t7 - t6)
            perf.update("sleep", sleep_ms)
            perf.update("frame", frame_total_ms)
            perf.update("fps", fps)

            if logger.writer and (perf.frame_count % BENCHMARK_LOG_EVERY_N_FRAMES == 0):
                logger.write([
                    perf.frame_count,
                    frame_end,
                    f"{t1 - t0:.3f}",
                    f"{t2 - t1:.3f}",
                    f"{t3 - t2:.3f}",
                    f"{t4 - t3:.3f}",
                    f"{t5 - t4:.3f}",
                    f"{t6 - t5:.3f}",
                    f"{t7 - t6:.3f}",
                    f"{left_state.last_timing.get('cyan', 0.0):.3f}",
                    f"{left_state.last_timing.get('yellow', 0.0):.3f}",
                    f"{left_state.last_timing.get('fire', 0.0):.3f}",
                    f"{right_state.last_timing.get('cyan', 0.0):.3f}",
                    f"{right_state.last_timing.get('yellow', 0.0):.3f}",
                    f"{right_state.last_timing.get('fire', 0.0):.3f}",
                    f"{sleep_ms:.3f}",
                    f"{frame_total_ms:.3f}",
                    f"{fps:.3f}",
                ])
    finally:
        if input_scheduler:
            input_scheduler.stop()
        if snapshot_writer:
            snapshot_writer.stop()
        recorder.stop()
        print_benchmark_summary(perf)
        if event_logger:
            event_logger.close()
        logger.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
