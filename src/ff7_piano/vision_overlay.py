import math

import cv2


def draw_radar(frame, roi_rect, mid_deg, rho_peak, color, wheel_y_scale):
    x1, y1, x2, y2 = roi_rect
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w // 2, y1 + h // 2
    r = int(rho_peak * min(h, w) / 2.0)
    theta = math.radians(90.0 - mid_deg)
    x_end = int(cx + r * math.cos(theta))
    y_end = int(cy - (r * wheel_y_scale) * math.sin(theta))
    cv2.line(frame, (cx, cy), (x_end, y_end), color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x_end, y_end), 4, color, -1, cv2.LINE_AA)


def draw_sector_sensors(
    frame,
    roi_rect,
    metrics,
    trigger_prog,
    fired_idxs,
    directions,
    bright_inner_rho,
    bright_outer_rho,
    wheel_y_scale,
    fire_on_sensor_green,
):
    x1, y1, x2, y2 = roi_rect
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w // 2, y1 + h // 2
    trigger_rho = bright_inner_rho + ((bright_outer_rho - bright_inner_rho) * trigger_prog)
    r = int(trigger_rho * min(h, w) / 2.0)
    label_r = int((bright_outer_rho * min(h, w) / 2.0) + 18)
    fired = set(fired_idxs or [])
    for idx, metric in enumerate(metrics):
        theta = math.radians(90.0 - (idx * 45.0))
        px = int(cx + r * math.cos(theta))
        py = int(cy - (r * wheel_y_scale) * math.sin(theta))
        lx = int(cx + label_r * math.cos(theta))
        ly = int(cy - (label_r * wheel_y_scale) * math.sin(theta))
        color = (70, 70, 70)
        if metric.get("sensor_green"):
            color = (0, 210, 0)
        if metric.get("hot") and not fire_on_sensor_green:
            color = (0, 0, 255)
        if idx in fired:
            color = (0, 165, 255)
        cv2.circle(frame, (px, py), 7, (10, 10, 10), 2, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)
        cv2.line(frame, (px - 7, py), (px + 7, py), color, 1, cv2.LINE_AA)
        cv2.line(frame, (px, py - 7), (px, py + 7), color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            directions[idx],
            (lx - 10, ly + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (10, 10, 10),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            directions[idx],
            (lx - 10, ly + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_hud_text(frame, message):
    cv2.putText(frame, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 220, 220), 2)


def draw_benchmark_lines(frame, lines):
    y = 70
    for line in lines:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 255, 90), 2)
        y += 24
