"""纯 OpenCV 鱼群检测（无 ok-nte 依赖，可离线验证）。

被 fish_event_task.py 引用；也可独立用于录制帧分析。
"""

import cv2
import numpy as np

DEFAULTS = {
    "roi_y0": 0.10, "roi_y1": 0.68, "roi_x0": 0.03, "roi_x1": 0.97,
    "g_min": 130, "g_minus_r": 45, "g_minus_b": 12,
    "area_min": 25, "area_max": 700,
    "w_min": 5, "w_max": 55, "h_min": 5, "h_max": 45,
}


def detect_highlight_fish(frame, config=None):
    """检测海面鲜绿色高亮鱼，返回 [(x,y,w,h,score),...] 原图像素坐标。"""
    det = dict(DEFAULTS)
    if config:
        det.update(config)
    if frame is None:
        return []
    h, w = frame.shape[:2]
    y0, y1 = int(h * det["roi_y0"]), int(h * det["roi_y1"])
    x0, x1 = int(w * det["roi_x0"]), int(w * det["roi_x1"])
    roi = frame[y0:y1, x0:x1]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    mask = (
        (g > det["g_min"])
        & (g - r > det["g_minus_r"])
        & (g - b > det["g_minus_b"])
    ).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if not (det["area_min"] <= area <= det["area_max"]):
            continue
        if not (det["w_min"] <= ww <= det["w_max"]):
            continue
        if not (det["h_min"] <= hh <= det["h_max"]):
            continue
        ratio = ww / max(1, hh)
        if not (0.35 <= ratio <= 6.0):
            continue
        fill = area / (ww * hh)
        if fill < 0.18:
            continue
        cands.append((x + x0, y + y0, ww, hh, round(area * fill, 1)))

    cands.sort(key=lambda t: -t[4])
    kept = []
    for c in cands:
        cx, cy = c[0] + c[2] / 2, c[1] + c[3] / 2
        if any(
            abs(cx - (k[0] + k[2] / 2)) < 28 and abs(cy - (k[1] + k[3] / 2)) < 28
            for k in kept
        ):
            continue
        kept.append(c)
    return kept
