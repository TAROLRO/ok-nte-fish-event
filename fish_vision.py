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

# 钓鱼场景技能盘：左下角，按键 Q / W / E（2026-12-02 录制帧 HoughCircles
# 精确标定：Q(207,1238) r79 粉环、W(436,1240) r72、E(665,1240)）。
# 注意：大世界右下角另有一套 R/E/Q 通用技能盘，与钓鱼无关，别搞混。
# 就绪 = 图标清晰纯白；冷却中 = 灰遮罩+白色倒计时数字。
SKILL_CENTERS = {"q": (207, 1238), "w": (436, 1240), "e": (665, 1240)}
SKILL_READY_WHITE = 12.0   # 纯白像素占比阈值(%)，实测就绪 20~34%，冷却 0~5%

# --- 粉环（当前装备的渔具）检测 -------------------------------------------
# 2026-12-08 离线标定（tools/probe_ring_calib.py，manual_run_01 帧）：
#   粉环位于半径 85~94px 的环带上，环上粉色像素占比 93%，
#   颜色 BGR ≈ (152, 100, 234)。
# 判别力验证（tools/probe_ring_verify.py，542 帧）：
#   检出 Q39/W23/E13 等分布，**多键同时命中 0 次**，
#   模糊地带（10~30%）仅 2 帧（切换动画中间态）。
# 因此粉环是「当前渔具」的可靠信号，可用于切换后确认。
RING_R_MIN, RING_R_MAX = 85, 95
RING_PINK_PCT = 30.0      # 环带粉色占比阈值(%)，实测命中 93%，留足余量
RING_PINK_R_MIN = 180
RING_PINK_B_MIN = 110
RING_PINK_RG_MIN = 45
RING_PINK_BG_MIN = 20

# 技能冷却（秒）：Q=2s（鱼叉，主输出）、W=5s（渔网）、E=10s（大招）。
SKILL_CD = {"q": 2.0, "w": 5.0, "e": 10.0}
# 释放优先级：与官方 FishFrenzyTask 一致，E（10s 大招）> W（5s 渔网）> Q（2s）
SKILL_ORDER = ("e", "w", "q")

# 反应余量：仅在拿不到图标就绪状态、退回软计时兜底时使用。
SKILL_CD_MARGIN = 0.2


def choose_weapon(now, ready_at, allowed=("q", "w", "e"), cd=None, current=None,
                  ready_keys=None):
    """挑选一个可以发射的渔具，返回 (键名 或 None, 需等待秒数)。

    Q/W/E 是「切换渔具」键，发射靠左键；每个渔具发射后各自进入 CD。
    纯逻辑、无副作用，便于离线单测。
      * ready_keys 不为 None 时（来自 detect_ready_skills 的图标就绪检测），
        只按真实 UI 状态判断就绪，并按 E > W > Q 的优先级取第一个；
      * ready_keys 为 None 时退回旧的就绪时间表（兜底路径），优先级相同；
      * 全不就绪返回 (None, 最近就绪等待时间)。
    """
    cd = cd or SKILL_CD
    keys = [k for k in SKILL_ORDER if k in allowed]
    if ready_keys is not None:
        ready = [k for k in keys if k in ready_keys]
    else:
        ready = [k for k in keys if now >= ready_at.get(k, 0.0)]
    if ready:
        return ready[0], 0.0
    waits = [max(0.0, ready_at.get(k, 0.0) - now) for k in keys]
    return None, (min(waits) if waits else 0.0)


def detect_ready_skills(frame_bgr, white_threshold=SKILL_READY_WHITE):
    """返回就绪的技能键列表，如 ['q','w']（按 Q/W/E 顺序）。

    判据：圆盘中心区域的纯白图标像素占比。就绪时图标是清晰纯白，
    冷却时叠加灰遮罩+数字，纯白像素骤降。2026-12-02 实测：
      就绪 white% ≈ 20~34；冷却 white% ≈ 0~5。
    """
    if frame_bgr is None:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    ready = []
    for key, (cx, cy) in SKILL_CENTERS.items():
        # 按帧实际尺寸缩放（模板基于 2560x1439）
        sx, sy = w / 2560.0, h / 1439.0
        x, y = int(cx * sx), int(cy * sy)
        r = int(70 * sx)
        patch = gray[max(0, y - int(38 * sy)):min(h, y + int(22 * sy)),
                     max(0, x - r):min(w, x + r)]
        if patch.size == 0:
            continue
        white_pct = float((patch > 200).mean()) * 100
        if white_pct >= white_threshold:
            ready.append(key)
    return ready


def detect_current_weapon(frame_bgr, threshold=RING_PINK_PCT):
    """返回 (当前装备的渔具键 或 None, {键: 环带粉色占比%})。

    判据：技能盘圆心外 85~95px 环带上的粉色像素占比。
    实测命中时约 93%，非当前渔具为 0%，判别边界清晰（542 帧 0 次多键命中）。
    返回 None = 没检测到粉环（非钓鱼场景 / 切换动画中间态 / 界面被遮挡）。
    """
    if frame_bgr is None:
        return None, {}
    h, w = frame_bgr.shape[:2]
    sx, sy = w / 2560.0, h / 1439.0
    scores = {}
    for key, (cx, cy) in SKILL_CENTERS.items():
        x, y = int(cx * sx), int(cy * sy)
        pts = []
        for r in range(RING_R_MIN, RING_R_MAX + 1):
            for deg in range(0, 360, 4):
                a = np.deg2rad(deg)
                px = int(x + r * sx * np.cos(a))
                py = int(y + r * sy * np.sin(a))
                if 0 <= px < w and 0 <= py < h:
                    pts.append(frame_bgr[py, px])
        if not pts:
            scores[key] = 0.0
            continue
        arr = np.array(pts, dtype=np.int16)
        b, g, rr = arr[:, 0], arr[:, 1], arr[:, 2]
        pink = (
            (rr > RING_PINK_R_MIN)
            & (b > RING_PINK_B_MIN)
            & (rr - g > RING_PINK_RG_MIN)
            & (b - g > RING_PINK_BG_MIN)
        )
        scores[key] = float(pink.mean()) * 100
    best = max(scores, key=lambda k: scores[k])
    if scores[best] >= threshold:
        return best, scores
    return None, scores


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
