import functools
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    cya_hsv_low: tuple[int, int, int]
    cya_hsv_high: tuple[int, int, int]
    cya_hsv_low_arr: np.ndarray
    cya_hsv_high_arr: np.ndarray
    cya_hsv_relaxed_low_arr: np.ndarray
    cya_hsv_relaxed_high_arr: np.ndarray
    bright_inner_rho: float
    bright_outer_rho: float
    wheel_y_scale: float
    angle_offset_deg: float
    yel_h_low: int
    yel_h_high: int
    yel_s_min: int
    yel_v_min: int
    yel_min_abs_intensity: int
    yel_blur: bool
    yel_use_temporal: bool
    yel_delta_min: int
    sample_rhos: np.ndarray
    spread_offsets: tuple[int, ...]
    min_progress_support: int
    progress_rho_percentile: float
    yellow_progress_method: str
    yellow_sector_half_width_deg: float
    yellow_min_pixels: int
    sensor_rho_half_width: float
    sensor_angle_half_width_deg: float
    sensor_min_pixels: int


@functools.lru_cache(maxsize=128)
def _polar_masks_cached(h, w, r_in, r_out, cx, cy, wheel_y_scale):
    y_grid, x_grid = np.ogrid[:h, :w]
    dy = (y_grid - cy) / wheel_y_scale
    dx = x_grid - cx
    dist = np.sqrt(dx**2 + dy**2)
    ring = (dist >= r_in) & (dist <= r_out)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
    return ring, ang


def polar_masks(h, w, r_in, r_out, cfg, center=None):
    if center is None:
        cx, cy = w // 2, h // 2
    else:
        cx, cy = center
    return _polar_masks_cached(h, w, r_in, r_out, cx, cy, cfg.wheel_y_scale)


@functools.lru_cache(maxsize=128)
def _polar_geometry_cached(h, w, cx, cy, wheel_y_scale, angle_offset_deg):
    y_grid, x_grid = np.ogrid[:h, :w]
    dy = (y_grid - cy) / wheel_y_scale
    dx = x_grid - cx
    dist = np.sqrt(dx**2 + dy**2)
    rho = dist / max(1.0, (min(h, w) / 2.0))
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    compass = (ang + angle_offset_deg) % 360.0
    return rho.astype(np.float32), compass.astype(np.float32)


def polar_geometry(h, w, cfg, center=None):
    if center is None:
        cx, cy = w // 2, h // 2
    else:
        cx, cy = center
    return _polar_geometry_cached(h, w, cx, cy, cfg.wheel_y_scale, cfg.angle_offset_deg)


def angular_distance_deg(a, b):
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


@functools.lru_cache(maxsize=128)
def _sector_ring_map_cached(h, w, r_in, r_out, cx, cy, wheel_y_scale, angle_offset_deg):
    ring, ang = _polar_masks_cached(h, w, r_in, r_out, cx, cy, wheel_y_scale)
    compass = (ang + angle_offset_deg) % 360.0
    sector_idx_map = ((compass + 22.5) // 45).astype(np.int8) % 8
    return ring, sector_idx_map


def sector_ring_map(h, w, r_in, r_out, cfg, center=None):
    if center is None:
        cx, cy = w // 2, h // 2
    else:
        cx, cy = center
    return _sector_ring_map_cached(
        h,
        w,
        r_in,
        r_out,
        cx,
        cy,
        cfg.wheel_y_scale,
        cfg.angle_offset_deg,
    )


@functools.lru_cache(maxsize=128)
def _line_sample_points_cached(h, w, cx, cy, sector_idx, spread_offsets, sample_rhos, wheel_y_scale):
    mid_deg = sector_idx * 45.0
    radius_base = min(h, w) / 2.0
    groups = []
    for d in spread_offsets:
        theta = math.radians(90.0 - (mid_deg + d))
        xs = []
        ys = []
        rhos = []
        for rho in sample_rhos:
            r = int(rho * radius_base)
            x = int(cx + r * math.cos(theta))
            y = int(cy - (r * wheel_y_scale) * math.sin(theta))
            if 0 <= x < w and 0 <= y < h:
                xs.append(x)
                ys.append(y)
                rhos.append(rho)
        groups.append(
            (
                np.asarray(ys, dtype=np.intp),
                np.asarray(xs, dtype=np.intp),
                np.asarray(rhos, dtype=np.float32),
            )
        )
    return tuple(groups)


def line_sample_points(h, w, cx, cy, sector_idx, cfg):
    return _line_sample_points_cached(
        h,
        w,
        cx,
        cy,
        int(sector_idx),
        tuple(int(x) for x in cfg.spread_offsets),
        tuple(float(x) for x in cfg.sample_rhos),
        cfg.wheel_y_scale,
    )


@functools.lru_cache(maxsize=128)
def _sensor_points_cached(
    h,
    w,
    cx,
    cy,
    sector_idx,
    trigger_prog,
    wheel_y_scale,
    angle_offset_deg,
    bright_inner_rho,
    bright_outer_rho,
    sensor_rho_half_width,
    sensor_angle_half_width_deg,
):
    rho, compass = _polar_geometry_cached(h, w, cx, cy, wheel_y_scale, angle_offset_deg)
    mid_deg = sector_idx * 45.0
    trigger_rho = bright_inner_rho + ((bright_outer_rho - bright_inner_rho) * trigger_prog)
    radial = np.abs(rho - trigger_rho) <= sensor_rho_half_width
    angular = angular_distance_deg(compass, mid_deg) <= sensor_angle_half_width_deg
    ys, xs = np.nonzero(radial & angular)
    return ys.astype(np.intp), xs.astype(np.intp)


def sensor_points(h, w, cx, cy, sector_idx, trigger_prog, cfg):
    return _sensor_points_cached(
        h,
        w,
        cx,
        cy,
        int(sector_idx),
        float(trigger_prog),
        cfg.wheel_y_scale,
        cfg.angle_offset_deg,
        cfg.bright_inner_rho,
        cfg.bright_outer_rho,
        cfg.sensor_rho_half_width,
        cfg.sensor_angle_half_width_deg,
    )


def yellow_sensor_at_progress_ctx(ctx, sector_idx, trigger_prog, cfg):
    h = ctx["h"]
    w = ctx["w"]
    cx = ctx["cx"]
    cy = ctx["cy"]
    h_channel = ctx["H"]
    s_channel = ctx["S"]
    v_channel = ctx["V"]
    delta = ctx["delta"]
    ys, xs = sensor_points(h, w, cx, cy, sector_idx, trigger_prog, cfg)
    if len(ys) == 0:
        return False, 0
    h_vals = h_channel[ys, xs]
    s_vals = s_channel[ys, xs]
    v_vals = v_channel[ys, xs]
    mask = (
        (h_vals >= cfg.yel_h_low)
        & (h_vals <= cfg.yel_h_high)
        & (s_vals >= cfg.yel_s_min)
        & (v_vals >= cfg.yel_v_min)
    )
    if delta is not None:
        moving = mask & (delta[ys, xs] >= cfg.yel_delta_min)
        if np.count_nonzero(moving) >= cfg.sensor_min_pixels:
            mask = moving
    hits = int(np.count_nonzero(mask))
    if hits < cfg.sensor_min_pixels:
        relaxed = (
            (h_vals >= 22)
            & (h_vals <= 54)
            & (s_vals >= 150)
            & (v_vals >= 185)
        )
        hits = int(np.count_nonzero(relaxed))
    return hits >= cfg.sensor_min_pixels, hits


def cyan_sector_scores(hsv, cfg):
    mask = cv2.inRange(hsv, cfg.cya_hsv_low_arr, cfg.cya_hsv_high_arr)
    if np.count_nonzero(mask) < 50:
        mask = cv2.inRange(hsv, cfg.cya_hsv_relaxed_low_arr, cfg.cya_hsv_relaxed_high_arr)
    h, w = mask.shape
    ring, sector_idx_map = sector_ring_map(h, w, int(0.40 * min(h, w) / 2), int(0.75 * min(h, w) / 2), cfg)
    valid = (mask > 0) & ring
    if np.count_nonzero(valid) == 0:
        return np.zeros(8, dtype=np.int32), mask
    scores = np.bincount(sector_idx_map[valid].ravel(), minlength=8)
    return scores.astype(np.int32), mask


def best_cyan_sector(hsv, cfg, directions):
    scores, mask = cyan_sector_scores(hsv, cfg)
    idx = int(np.argmax(scores))
    return directions[idx], idx, int(scores[idx]), mask, scores


def prepare_yellow_context(
    hsv,
    prev_combined,
    cfg,
    compute_outer_metrics,
    use_edge_trigger,
    show_debug,
):
    h, w, _ = hsv.shape
    h_channel = hsv[:, :, 0]
    if cfg.yel_blur:
        s_channel = cv2.GaussianBlur(hsv[:, :, 1], (3, 3), 0)
        v_channel = cv2.GaussianBlur(hsv[:, :, 2], (3, 3), 0)
    else:
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
    combined = cv2.addWeighted(v_channel, 0.7, s_channel, 0.3, 0.0)
    delta = None
    if (
        cfg.yel_use_temporal
        and prev_combined is not None
        and isinstance(prev_combined, np.ndarray)
        and prev_combined.shape == combined.shape
    ):
        delta = cv2.subtract(combined, prev_combined)

    need_outer = compute_outer_metrics or use_edge_trigger or show_debug
    if need_outer:
        ring_outer, sector_idx_map_outer = sector_ring_map(
            h,
            w,
            int(cfg.bright_outer_rho * min(h, w) / 2) - 2,
            int(cfg.bright_outer_rho * min(h, w) / 2) + 2,
            cfg,
        )
        yel = (
            (h_channel >= cfg.yel_h_low)
            & (h_channel <= cfg.yel_h_high)
            & (s_channel >= cfg.yel_s_min)
            & (v_channel >= cfg.yel_v_min)
        )
        if np.count_nonzero(yel) < 8:
            yel = (
                (h_channel >= 22)
                & (h_channel <= 54)
                & (s_channel >= 150)
                & (v_channel >= 185)
            )

        dbg = np.zeros((h, w), np.uint8)
        dbg[yel] = 120
        dbg[yel & ring_outer] = 200
    else:
        ring_outer = None
        yel = None
        sector_idx_map_outer = None
        dbg = np.zeros((h, w), np.uint8)

    return {
        "h": h,
        "w": w,
        "cx": w // 2,
        "cy": h // 2,
        "H": h_channel,
        "S": s_channel,
        "V": v_channel,
        "combined": combined,
        "delta": delta,
        "yel": yel,
        "ring_outer": ring_outer,
        "sector_idx_map_outer": sector_idx_map_outer,
        "dbg": dbg,
    }


def yellow_progress_in_sector_ctx(ctx, sector_idx, cfg):
    h = ctx["h"]
    w = ctx["w"]
    cx = ctx["cx"]
    cy = ctx["cy"]
    h_channel = ctx["H"]
    s_channel = ctx["S"]
    v_channel = ctx["V"]
    combined = ctx["combined"]
    delta = ctx["delta"]
    mid_deg = sector_idx * 45.0

    def yellow_mask(h_low, h_high, s_min, v_min):
        return (
            (h_channel >= h_low)
            & (h_channel <= h_high)
            & (s_channel > s_min)
            & (v_channel > v_min)
            & (combined >= cfg.yel_min_abs_intensity)
        )

    def collect_line_samples(h_low, h_high, s_min, v_min):
        out = []
        for ys, xs, rhos in line_sample_points(h, w, cx, cy, sector_idx, cfg):
            if len(rhos) == 0:
                continue
            h_vals = h_channel[ys, xs]
            s_vals = s_channel[ys, xs]
            v_vals = v_channel[ys, xs]
            intensities = combined[ys, xs].astype(np.int32)
            valid = (
                (h_vals >= h_low)
                & (h_vals <= h_high)
                & (s_vals > s_min)
                & (v_vals > v_min)
                & (intensities >= cfg.yel_min_abs_intensity)
            )
            if delta is not None:
                d_vals = delta[ys, xs].astype(np.int32)
                valid &= d_vals >= cfg.yel_delta_min
                scores = intensities + (2 * d_vals)
            else:
                scores = intensities
            if np.any(valid):
                valid_idx = np.flatnonzero(valid)
                best_idx = valid_idx[int(np.argmax(scores[valid]))]
                out.append((float(rhos[best_idx]), int(scores[best_idx])))
        return out

    def mask_progress(h_low, h_high, s_min, v_min):
        rho, compass = polar_geometry(h, w, cfg, (cx, cy))
        radial = (rho >= cfg.bright_inner_rho) & (rho <= cfg.bright_outer_rho)
        sector = angular_distance_deg(compass, mid_deg) <= cfg.yellow_sector_half_width_deg
        yel = yellow_mask(h_low, h_high, s_min, v_min)
        mask = radial & sector & yel
        if delta is not None:
            moving = mask & (delta >= cfg.yel_delta_min)
            if np.count_nonzero(moving) >= cfg.yellow_min_pixels:
                mask = moving
        count = int(np.count_nonzero(mask))
        if count < cfg.yellow_min_pixels:
            return None
        rhos = (rho[mask] - cfg.bright_inner_rho) / (cfg.bright_outer_rho - cfg.bright_inner_rho)
        rhos = np.clip(rhos, 0.0, 1.0)
        q = float(np.clip(cfg.progress_rho_percentile, 0.0, 100.0))
        prog_val = float(np.percentile(rhos, q))
        rho_peak_val = cfg.bright_inner_rho + (prog_val * (cfg.bright_outer_rho - cfg.bright_inner_rho))
        return prog_val, rho_peak_val, count

    mask_result = None
    if cfg.yellow_progress_method != "line":
        mask_result = mask_progress(cfg.yel_h_low, cfg.yel_h_high, cfg.yel_s_min, cfg.yel_v_min)
        if mask_result is None:
            mask_result = mask_progress(18, 58, 110, 135)

    if mask_result is not None:
        prog, rho_peak, support_count = mask_result
    else:
        samples = collect_line_samples(cfg.yel_h_low, cfg.yel_h_high, cfg.yel_s_min, cfg.yel_v_min)
        if not samples:
            samples = collect_line_samples(18, 58, 110, 135)

        support_count = len(samples)
        if support_count < cfg.min_progress_support:
            prog = 0.0
            rho_peak = cfg.bright_inner_rho
        else:
            rhos = np.array([s[0] for s in samples], dtype=np.float32)
            q = float(np.clip(cfg.progress_rho_percentile, 0.0, 100.0))
            rho_peak = float(np.percentile(rhos, q))
            prog = (rho_peak - cfg.bright_inner_rho) / (cfg.bright_outer_rho - cfg.bright_inner_rho)
            prog = max(0.0, min(1.0, prog))

    if ctx["sector_idx_map_outer"] is not None:
        sector = ctx["sector_idx_map_outer"] == sector_idx
        outer_hits = np.count_nonzero(ctx["yel"] & ctx["ring_outer"] & sector)
        outer_total = np.count_nonzero(ctx["ring_outer"] & sector)
        outer_frac = (outer_hits / outer_total) if outer_total else 0.0
    else:
        outer_frac = 0.0
    return prog, outer_frac, ctx["dbg"], mid_deg, rho_peak, support_count
