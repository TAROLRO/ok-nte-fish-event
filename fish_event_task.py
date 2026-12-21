"""渔获大作战 · 自动捕捞与提交 (ok-script 自定义任务).

当前流程（v1.1.x，2026-12-02 实机校准）：

  起点：钓鱼椅子/准备面板 -> F -> 开始捕鱼
    -> 循环：检测海面绿色高亮鱼 -> 按真实CD选就绪渔具(Q2s/W5s/E10s)
             -> 切渔具 -> 左键发射
    -> 一轮结束（弹「获得」结算）-> [可选]归流鱼舱切页 -> 一键出售 -> 确认
    -> 读都市活力，为 0 则中断；否则下一轮

关键机制（用户确认 + 录制帧验证）：
  * Q/W/E 是「切换渔具」键，鼠标左键才是发射；切换动画需要时间，
    按完键要等粉环移过去（Q0.26s/W0.38s/E0.28s）再点左键，否则点击被吞。
  * 三个渔具各自独立冷却，切换本身不进 CD；调度只选就绪的，不全就绪就等。
  * 场景判定只认右下角独占文字「捕获数」，且连续 3 次读不到才判一轮结束。
  * 可捕获目标 = 海面带鲜绿色高亮的鱼（12-40px），海浪青白色需排除。
  * 卖鱼界面是【归流鱼舱】(非「渔获市场」)，侧边栏第 2 项切页后一键出售。
    ⚠ v1.1.2 修正：sidebar_cang 由 (0.053,0.334) 改为 (0.096,0.383)，
    原值落在图标空隙里会静默点空，页面停在渔获市场导致卖鱼整段失效。
  * 鱼舱为空时界面只有「暂未获得鱼」，**没有一键出售按钮**，此时安全放弃。
  * 右上角「N/700」是当周都市活力，卖出会消耗，耗尽即中断；默认不自动卖。

配置与坐标全部外置在 fish_event_profile.json，详见 README.md。

两种启动路径：
  * MCP run_task(file_path)  -> 直接 run()
  * ok-nte GUI 任务           -> run()
也可通过 run_code 提交本文件的 `ProbeFishEventTask` 做纯观测诊断（只报告不点击）。
"""

import json
import os
import re
import time
from datetime import datetime

import cv2
import numpy as np

from ok import Logger, TaskDisabledException
from src.tasks.BaseNTETask import BaseNTETask
from src.tasks.NTEOneTimeTask import NTEOneTimeTask

import importlib
import fish_vision as _fish_vision

# ok-nte 的 run_task 复用进程模块缓存；改过 fish_vision 后强制重载，
# 否则会拿到旧版本（2026-12-02 实测 ImportError: detect_ready_skills）。
_fish_vision = importlib.reload(_fish_vision)
detect_highlight_fish = _fish_vision.detect_highlight_fish
detect_ready_skills = _fish_vision.detect_ready_skills
detect_current_weapon = _fish_vision.detect_current_weapon
choose_weapon = _fish_vision.choose_weapon

logger = Logger.get_logger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_NAME = "fish_event_profile.json"
# 官方 FishFrenzyTask 的右下角确认弹窗区域（归一化）。
RIGHT_BOTTOM_CONFIRM_BOX = (0.905, 0.807, 0.983, 0.927)


def _load_profile():
    path = os.path.join(HERE, PROFILE_NAME)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        logger.error(f"fish_event profile load failed: {exc}")
        return {}


PROFILE = _load_profile()


# ---------------------------------------------------------------------------
# 任务主体
# ---------------------------------------------------------------------------
class FishEventTask(NTEOneTimeTask, BaseNTETask):
    CONF_TARGET_CATCH = "目标捕获数"
    CONF_ROUNDS = "捕捞轮数"
    CONF_FIRE_INTERVAL = "发射间隔(秒)"
    CONF_AUTO_SUBMIT = "结束后自动提交渔获"
    CONF_WEAPON_MODE = "渔具切换"
    CONF_OBSERVE_ONLY = "仅观察(不点击)"
    CONF_DEBUG_LOG = "调试日志"

    WEAPON_AUTO = "自动（按CD用QWE）"
    WEAPON_Q = "只用 Q（2s）"
    WEAPON_W = "只用 W（5s）"
    WEAPON_E = "只用 E（10s）"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "渔获大作战·自动捕捞"
        self.description = "自动进入活动、瞄准高亮鱼捕捞，并在结束后快捷提交渔获"
        self.group_name = "都市闲趣"
        self.add_rounds_config(default=1)
        self.default_config.update(
            {
                self.CONF_TARGET_CATCH: 60,
                self.CONF_ROUNDS: 1,
                self.CONF_FIRE_INTERVAL: 0.35,
                # 默认关闭：卖出会消耗该周都市活力额度、且一期鱼池有限，
                # 误卖就没有鱼可抓了。需要卖时在面板手动勾选。
                self.CONF_AUTO_SUBMIT: False,
                self.CONF_WEAPON_MODE: self.WEAPON_AUTO,
                self.CONF_OBSERVE_ONLY: False,
                self.CONF_DEBUG_LOG: False,
            }
        )
        self.config_description.update(
            {
                self.CONF_TARGET_CATCH: "累计捕获达到该数量后停止本轮（0=不按数量停）",
                self.CONF_ROUNDS: "重复捕捞轮数（0=无限，直到手动停止）",
                self.CONF_FIRE_INTERVAL: "两次发射之间的最小间隔；技能好了才打得上",
                self.CONF_AUTO_SUBMIT: "本轮结束后打开【归流鱼舱】一键出售（会消耗都市活力额度，慎用）",
                self.CONF_WEAPON_MODE: "自动=按 Q2s/W5s/E10s 的CD选就绪技能(推荐)；指定=仅该键就绪时才发射",
                self.CONF_OBSERVE_ONLY: "只检测与记录，不发射不点击（用于标定）",
                self.CONF_DEBUG_LOG: "输出逐帧检测数量等调试信息",
            }
        )
        self.config_type.update(
            {
                self.CONF_WEAPON_MODE: {
                    "type": "drop_down",
                    "options": [
                        self.WEAPON_AUTO,
                        self.WEAPON_Q,
                        self.WEAPON_W,
                        self.WEAPON_E,
                    ],
                }
            }
        )
        # group_icon 在不同 ok-nte 版本里路径不同，非必需，缺失时忽略。
        try:
            from src.ui.task_icons import Icon

            self.group_icon = Icon.GAME
        except (ImportError, AttributeError):
            pass

        self._last_fire = 0.0
        self._current_weapon = None   # 当前装备的渔具（粉环位置）
        self._skill_ready_at = {"q": 0.0, "w": 0.0, "e": 0.0}
        self._fire_guard_until = {"q": 0.0, "w": 0.0, "e": 0.0}
        self._observe_stats = {
            "frames": 0, "fish_frames": 0, "fish_total": 0,
            "fires": 0, "waits": 0, "fire_q": 0, "fire_w": 0, "fire_e": 0,
            "confirm_retry": 0, "fire_unconfirmed": 0,
        }

    # ------------------------------------------------------------------
    # MCP run_task 要求这两个钩子；GUI 路径不用它们。
    def reset_to_start(self):
        """MCP hook：不在这里按 ESC。

        2026-12-01 实测踩坑：在活动面板里连按 ESC 会把面板关掉，
        导致随后的 do_run 找不到「渔获大作战」条目。复位交给 do_run
        里的 _enter_from_activity 自己判断处理。
        """
        return True

    def verify_start_state(self):
        assert self.executor is not None, "executor 未初始化"
        return True

    def run(self):
        super().run()
        try:
            return self.do_run()
        except TaskDisabledException:
            raise
        except Exception as exc:
            self.screenshot("fish_event_error")
            self.log_error("FishEventTask error", exc)
            raise

    def do_run(self):
        p = PROFILE
        observe = bool(self.config.get(self.CONF_OBSERVE_ONLY, False))
        self.log_info("=== 渔获大作战 启动 ===")
        self.log_info(f"模式: {'仅观察' if observe else '自动'}  目标捕获: {self.config.get(self.CONF_TARGET_CATCH)}")

        # 起点改为「钓鱼椅子」页面（准备面板），不再从活动页进入——
        # 官方没给活动页传送，点击后仍要手动跑过来。
        if not self._in_fishing_scene():
            if not self._enter_from_chair():
                raise TaskDisabledException(
                    "未能进入钓鱼场景。请站在钓鱼椅子旁（出现 F 捕鱼提示）"
                    "或停在「捕鱼准备」面板后重新启动任务"
                )

        self.start_rounds()
        stop_reason = None
        try:
            while self.has_remaining_rounds():
                if not self.begin_round():
                    break
                self.log_round_info("开始一轮捕捞")
                self._fish_one_round(observe)

                if self.config.get(self.CONF_AUTO_SUBMIT) and not observe:
                    # 每轮结束都卖一遍；卖鱼函数内部读卖前/卖后都市活力，
                    # 体力为 0 即中断（用户要求）。
                    result = self._submit_catch()
                    pre = result.get("stamina_pre")
                    post = result.get("stamina_post")
                    self.log_info(f"都市活力: 卖前={pre} 卖后={post}")
                    if post == 0 or pre == 0:
                        stop_reason = "都市活力已耗尽(0)，停止任务"
                        self.log_warning(stop_reason)
                        self.stop_rounds(reason=stop_reason)
                        break
                self.add_success()
                self.log_info(f"第 {self._round_state.index} 轮完成")

                # 下一轮：回到钓鱼场景（卖鱼后在准备面板，点开始捕鱼）
                if self.has_remaining_rounds() and not self._in_fishing_scene():
                    if not self._enter_from_chair():
                        self.log_warning("无法再次进入钓鱼场景，结束")
                        break
        finally:
            self.finish_rounds()
        self.info_set("当前阶段", "任务结束")
        self.log_info(f"=== 完成 === 统计: {self._observe_stats}")
        if stop_reason:
            self.info_set("停止原因", stop_reason)

    # ------------------------------------------------------------------
    # 场景判定
    # ------------------------------------------------------------------
    def _in_fishing_scene(self):
        """钓鱼场景判定：只认钓鱼界面右下角独有的「捕获数」文字。

        2026-12-01 实测踩坑记录：
          * 「大片青色海面」→ 普通大世界海滩也命中，误进捕捞循环；
          * 「圆盘粉色描边 + 鱼桶蓝色」→ 手机菜单/角色立绘也命中，误判。
        只有「捕获数」是钓鱼场景的独占文字，OCR 稳定可读（实测读到 0->7）。
        """
        texts = self.ocr() or []
        return any("捕获数" in str(getattr(x, "name", x)) for x in texts)

    def _ocr_has(self, keyword, timeout=3):
        deadline = time.time() + timeout
        while time.time() < deadline:
            # 注意：不要在 run_task 实例里调 next_frame()——它会清空 frame，
            # 导致 OCR 读到空画面（2026-12-01 实测）。用 sleep 等动画稳定。
            texts = self.ocr() or []
            for box in texts:
                name = str(getattr(box, "name", box))
                if keyword in name:
                    return box
            self.sleep(0.3)
        return None

    def _handle_right_bottom_confirm(self):
        """复用官方 FishFrenzyTask 的右下角确认弹窗处理。

        捕鱼/结算过程中偶尔会弹出右下角确认按钮，不点掉会挡住后续操作。
        官方做法：固定区域 (0.905, 0.807, 0.983, 0.927) 内找确认图标并点击。
        """
        try:
            box = self.box_of_screen(*RIGHT_BOTTOM_CONFIRM_BOX, name="fish_confirm")
            btn = self.find_confirm(box=box)
            if not btn:
                return False
            self.log_info("检测到右下角确认弹窗，点击确认")
            try:
                self.wait_click_confirm(range=box)
            except Exception:
                self.click_box(btn, after_sleep=0.5, move=True)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"right-bottom confirm check failed: {exc}")
            return False

    def _enter_from_chair(self):
        """从钓鱼椅子进入：F -> 捕鱼准备面板 -> 开始捕鱼。

        起点要求（用户指定）：站在钓鱼椅子旁（出现 F 捕鱼提示），
        或已停在「捕鱼准备」面板。活动页点击后仍需手动跑过来，
        官方没有直达传送，所以脚本不再从活动页进入。
        """
        p = PROFILE
        # 已在准备面板 -> 直接点开始捕鱼
        # 还在大世界椅子旁 -> 先按 F 打开准备面板
        anchors = p.get("anchors", {})
        start = anchors.get("start_fishing", [0.875, 0.880])
        for attempt in range(5):
            if self._in_fishing_scene():
                self.log_info("已在钓鱼场景")
                return True
            # 面板有开门动画，先等它稳定再判断，避免 OCR 没读到就按 F
            # 把刚打开的面板又关掉（来回震荡，2026-12-02 修复）。
            self.sleep(1.2 if attempt == 0 else 0.6)
            if self._ocr_has("开始捕鱼", timeout=2):
                # 固定坐标更稳：OCR box 中心偏按钮左上边缘，曾只 hover
                self.log_info(f"准备面板已开，点击开始捕鱼 @归一化{start}")
                self.operate_click(start[0], start[1], interval=1,
                                   name="开始捕鱼", restore_cursor=False)
                self.sleep(2.0)
                if self._in_fishing_scene():
                    self.log_info("已进入钓鱼场景")
                    return True
                continue
            # 不在准备面板：按 F 尝试打开（需站在椅子旁）
            self.send_key("f", interval=1)
            self.sleep(1.5)
        return False

    # ------------------------------------------------------------------
    # 捕捞主循环
    # ------------------------------------------------------------------
    def _fish_one_round(self, observe=False):
        cfg = self.config
        p = PROFILE
        fire_interval = float(cfg.get(self.CONF_FIRE_INTERVAL, 0.35))
        target = int(cfg.get(self.CONF_TARGET_CATCH, 60))
        timeout = float(p.get("round_timeout", 180))
        deadline = time.time() + timeout
        last_count = 0
        stall_since = time.time()

        miss = 0
        last_scene_at = 0.0
        last_count_at = 0.0
        self._confirm_check_at = 0.0
        while time.time() < deadline:
            now = time.time()
            # 官方 FishFrenzyTask：右下角出现确认弹窗时先点掉再继续开火。
            if (
                not observe
                and now - getattr(self, "_confirm_check_at", 0.0) >= 0.6
            ):
                self._confirm_check_at = now
                if self._handle_right_bottom_confirm():
                    self.sleep(0.3)
                    continue
            # 场景判定是全屏 OCR，逐帧跑会把开火节奏拖到几百毫秒；
            # 每 0.7s 检查一次，持续读不到才判本轮结束。
            if now - last_scene_at >= 0.7:
                last_scene_at = now
                if not self._in_fishing_scene():
                    # 防抖：OCR 单帧抖动很常见（光效遮挡「捕获数」），
                    # 连续 3 次读不到才判定本轮真正结束（弹「获得」结算）。
                    miss += 1
                    if miss >= 3:
                        if not observe and self._handle_right_bottom_confirm():
                            miss = 0
                            self.sleep(0.5)
                            continue
                        self.log_info("已离开钓鱼场景，本轮结束")
                        break
                    self.sleep(0.15)
                    continue
                miss = 0

            frame = self.frame
            fish = detect_highlight_fish(frame, p) if frame is not None else []
            stats = self._observe_stats
            stats["frames"] += 1
            if fish:
                stats["fish_frames"] += 1
                stats["fish_total"] += len(fish)

            if cfg.get(self.CONF_DEBUG_LOG) and stats["frames"] % 10 == 0:
                self.log_info(
                    f"检测: 帧{stats['frames']} 鱼{len(fish)} 累计有色帧{stats['fish_frames']}"
                )

            # 读取右下捕获数（同样节流，避免占住开火窗口）
            count = None
            if now - last_count_at >= 0.8:
                last_count_at = now
                count = self._read_catch_count()
            if count is not None and count > last_count:
                self.log_info(f"捕获数 {last_count} -> {count}")
                last_count = count
                stall_since = time.time()
            elif target and last_count >= target:
                self.log_info(f"达到目标捕获数 {target}")
                break

            # 长时间无新增则继续等（鱼可能暂时不在高亮状态）
            if time.time() - stall_since > p.get("stall_timeout", 45):
                self.log_warning("长时间无捕获，检查场景状态")
                break

            if fish and not observe:
                now = time.time()
                if now - self._last_fire >= fire_interval:
                    # 图标就绪优先（E > W > Q）；拿不到 UI 读数才退回 CD 计时
                    weapon, wait = self._pick_ready_weapon(now, frame)
                    if weapon is None:
                        stats["waits"] = stats.get("waits", 0) + 1
                        # 少量等待保持响应（图标就绪后立即再查）
                        self.sleep(min(max(wait, 0.05), 0.2))
                        continue
                    # 选择得分最高的鱼（离得近/高亮强）
                    x, y, ww, hh, score = fish[0]
                    cx, cy = int(x + ww / 2), int(y + hh / 2)
                    # 1) 切换到该渔具，并**确认粉环真的移过去**。
                    #    v1.1.4：切换未确认到位时不发射——盲点左键只会被
                    #    切换动画吞掉，白白浪费一次 CD 窗口（v1.1.3 空放率
                    #    Q 46~58% / W 64~73% / E 67%）。
                    if not self._equip_weapon(weapon):
                        stats["switch_miss"] = stats.get("switch_miss", 0) + 1
                        continue
                    # 2) 切换确认后再取一次帧：鱼可能已经游走，重新检测取最新位置
                    frame2 = self.frame
                    if frame2 is not None:
                        fish2 = detect_highlight_fish(frame2, p)
                        if fish2:
                            x, y, ww, hh, score = fish2[0]
                            cx, cy = int(x + ww / 2), int(y + hh / 2)
                    # 3) 左键发射（Q/W/E 只管切换，这一下才是真正的攻击）
                    self.operate_click(
                        cx / frame.shape[1], cy / frame.shape[0],
                        name=f"发射捕鱼({weapon.upper()})", restore_cursor=False,
                    )
                    # 4) CD 必须从**点击完成时刻**起算，不能用切换前的 now。
                    #    v1.1.3 用 now，导致记录的 CD 起点比真实发射早约 0.3s，
                    #    日志实测 Q 两次点击间隔最短仅 1.938s < 真实 CD 2.0s，
                    #    这一发必然点在冷却里空放。
                    fired_at = time.time()
                    self._last_fire = fired_at
                    self._mark_fired(weapon, fired_at)
                    self._fire_guard_until[weapon] = fired_at + 0.35
                    stats["fires"] += 1
                    stats[f"fire_{weapon}"] = stats.get(f"fire_{weapon}", 0) + 1
                    # 5) 闭环确认：图标没进冷却 = 被吞了，补点而不是空等 10s
                    self._confirm_fire(
                        weapon,
                        cx / frame2.shape[1] if frame2 is not None else cx / frame.shape[1],
                        cy / frame2.shape[0] if frame2 is not None else cy / frame.shape[0],
                    )
            self.sleep(0.08)

    # 技能冷却（秒）：Q=2s、W=5s、E=10s（钓鱼场景左下角 Q/W/E）。
    SKILL_CD = {"q": 2.0, "w": 5.0, "e": 10.0}
    SKILL_CD_MARGIN = 0.2   # 反应余量，避免卡 CD 边界空按

    def _pick_ready_weapon(self, now, frame=None):
        """挑一个可发射的渔具，返回 (键名, 需等待秒数)。

        机制（2026-12-02 用户确认 + 官方 FishFrenzyTask 做法）：
          * Q/W/E 是「切换渔具」键，左键才是发射；
          * 以「图标当前是否就绪」为准（detect_ready_skills，就绪≈白图标，
            冷却时灰遮罩+数字），不再用软计时推断就绪；
          * 优先级与官方一致：E（10s 大招）> W（5s）> Q（2s）；
          * 图标读数不可用时才退回 Q2/W5/E10 的软计时兜底。
        """
        mode = str(self.config.get(self.CONF_WEAPON_MODE, self.WEAPON_AUTO))
        if mode.startswith("自动"):
            # 兼容旧存档里的「自动轮换 QWE」等历史文案
            allowed = {"q", "w", "e"}
        else:
            key = {self.WEAPON_Q: "q", self.WEAPON_W: "w",
                   self.WEAPON_E: "e"}.get(mode)
            allowed = {key} if key else {"q", "w", "e"}

        if frame is None:
            frame = self.frame
        ready_keys = None
        if frame is not None:
            ready_keys = [
                k for k in detect_ready_skills(frame)
                if now >= self._fire_guard_until.get(k, 0.0)
            ]
            if not ready_keys:
                # 防呆：像素就绪检测全灭但软计时已到点 → 退回计时兜底，
                # 避免图标阈值失配时整个任务一发都不打。
                timer_ready = [
                    k for k in allowed
                    if now >= self._skill_ready_at.get(k, 0.0)
                ]
                if timer_ready:
                    ready_keys = None
        return choose_weapon(
            now, self._skill_ready_at, allowed, self.SKILL_CD,
            current=getattr(self, "_current_weapon", None),
            ready_keys=ready_keys,
        )

    # 切换渔具后到左键发射的间隔（秒）。W（渔网）前摇更长，容易没放出来，
    # 单独给更长的时间（2026-12-02 用户实机反馈调整）。
    # v1.1.4：这些值只作为「粉环确认失败时的兜底等待」，正常路径由
    # _equip_weapon 轮询粉环到位后立即发射，不再盲等固定时长。
    SWITCH_DELAY = {"q": 0.26, "w": 0.38, "e": 0.28}

    # 粉环确认：切换后轮询技能盘，确认粉环真的移到目标渔具再点左键。
    # 实测粉环命中时环带粉色占比 64~93%，非当前渔具 0%，542 帧 0 次多键命中。
    SWITCH_CONFIRM_TIMEOUT = 0.9   # 最长等待粉环到位的秒数
    SWITCH_CONFIRM_POLL = 0.05     # 轮询间隔
    SWITCH_MIN_SETTLE = 0.12       # 切换键按下后的最短稳定时间，早于此粉环还没开始动

    def _equip_weapon(self, key):
        """切换到指定渔具，并**确认粉环真的移过去**后才返回。

        ⚠ Q/W/E 不是「直接发射」，而是「切换渔具」，左键才是发射。
        v1.1.3 及之前只按固定时长盲等（Q0.26/W0.38/E0.28s），
        2026-12-08 三轮实跑日志显示空放率高达 Q 46~58% / W 64~73% / E 67%：
        切换动画没完成就点了左键，点击被切换动作吞掉，表现为「Q/E 没放出来」。

        v1.1.4 改为：按键 -> 最短稳定时间 -> 轮询粉环位置，
        确认目标渔具已带粉环才返回 True；超时仍未到位则返回 False，
        由调用方决定是否仍要发射（避免无限等待卡死）。

        另：v1.1.3 用 `send_key(key, interval=0.2)`，而 ok-script 的 interval
        是**共享的频率限制**（task.check_interval 与 click 共用 last_click_time），
        间隔内会**静默丢弃按键并返回 False**。现改用 action_name 走
        BaseNTETask 自己的按动作名限频，并检查返回值。
        """
        if not key:
            return False
        if getattr(self, "_current_weapon", None) == key:
            return True  # 已经是当前渔具，无需切换

        # 用 action_name 限频（按动作名独立计时），避免与 click 共享
        # last_click_time 导致按键被静默丢弃。
        sent = self.send_key(key, action_name="fish_switch_weapon",
                             interval=0.15, down_time=0.05)
        if not sent:
            self.log_warning(f"切换键 {key.upper()} 未发出（限频），本轮跳过发射")
            return False
        self._current_weapon = key

        # 切换动画需要时间：先给一个最短稳定期，再轮询粉环。
        self.sleep(self.SWITCH_MIN_SETTLE)
        deadline = time.time() + self.SWITCH_CONFIRM_TIMEOUT
        while time.time() < deadline:
            frame = self.frame
            if frame is not None:
                cur, _scores = detect_current_weapon(frame)
                if cur == key:
                    return True
                if cur is not None and cur != key:
                    # 粉环明确停在别的渔具上：切换还没生效，继续等
                    pass
            self.sleep(self.SWITCH_CONFIRM_POLL)

        # 超时：粉环没到位。不重按（无法确认当前渔具，重复按键可能切到别处），
        # 而是清空「当前渔具」缓存，让下一轮循环重新走完整切换流程。
        # 返回 False 让调用方跳过本次发射——盲点左键只会被切换动画吞掉。
        self.log_warning(
            f"粉环未确认移到 {key.upper()}（超时 {self.SWITCH_CONFIRM_TIMEOUT}s），"
            f"本次不发射，下一轮重试"
        )
        self._current_weapon = None
        return False

    def _mark_fired(self, key, fired_at):
        """发射后记录该渔具的冷却（CD 从「发射」起算，不是切换）。

        ⚠ v1.1.4 修正：调用方必须传**左键点击完成时刻**，
        不能传「决定发射的时刻」。v1.1.3 传的是切换前的 now，
        而实际点击发生在切换等待（0.26~0.38s）之后，导致记录的
        CD 起点比真实发射早约 0.3s —— 日志实测 Q 的两次点击间隔
        最短仅 1.938s，**低于 Q 的真实 CD 2.0s**，
        意味着这一发点在冷却中，必然空放。
        """
        if not hasattr(self, "_skill_ready_at"):
            self._skill_ready_at = {"q": 0.0, "w": 0.0, "e": 0.0}
        self._skill_ready_at[key] = fired_at + self.SKILL_CD[key] + self.SKILL_CD_MARGIN

    FIRE_CONFIRM_RETRIES = 2      # 首点后再补点的最大次数
    FIRE_CONFIRM_DELAY = 0.16     # 点击后等图标转入冷却的观察时间

    def _confirm_fire(self, weapon, cx_norm, cy_norm):
        """发射后确认技能图标真的进入冷却（复用官方 click_skill 的闭环思路）。

        官方 BaseChar.click_skill：按下后检查 skill_available() 是否变 False
        （图标变灰/出现冷却数字），没变就继续重试 —— 而不是「点了就算成功」。
        这里同样以「该键不再出现在就绪列表」为成功；如果图标仍亮着，说明
        这一发被切换/前摇吞了，就再补点一次左键（不重记 10 秒 CD）。
        """
        for attempt in range(self.FIRE_CONFIRM_RETRIES + 1):
            self.sleep(self.FIRE_CONFIRM_DELAY)
            frame = self.frame
            if frame is None:
                return True
            if weapon not in detect_ready_skills(frame):
                return True
            if attempt < self.FIRE_CONFIRM_RETRIES:
                self._observe_stats["confirm_retry"] = (
                    self._observe_stats.get("confirm_retry", 0) + 1
                )
                self.operate_click(cx_norm, cy_norm,
                                   name=f"补发捕鱼({weapon.upper()})",
                                   restore_cursor=False)
        self._observe_stats["fire_unconfirmed"] = (
            self._observe_stats.get("fire_unconfirmed", 0) + 1
        )
        self.log_warning(f"{weapon.upper()} 点击后图标仍显示就绪（未确认放开）")
        return False

    def _read_catch_count(self):
        """读右下角捕获数（形如「12 条」）。

        实测小区域 OCR 读不到（字太小）；全屏 OCR 能稳定出「N条 捕获数」。
        这里全屏找右下角（x>0.70, y>0.70）带「条」的 box 取数字，失败再
        退回配置的小区域。
        """
        try:
            boxes = self.ocr() or []
        except Exception:  # noqa: BLE001
            boxes = []
        for b in boxes:
            name = str(getattr(b, "name", ""))
            bx = getattr(b, "x", 0) / 2560.0
            by = getattr(b, "y", 0) / 1439.0
            if bx < 0.70 or by < 0.70:
                continue
            m = re.search(r"(\d+)\s*条", name)
            if m:
                return int(m.group(1))
        # 退回固定小区域
        zone = PROFILE.get("ocr_zones", {}).get("catch_count")
        if zone:
            try:
                text = " ".join(
                    str(getattr(x, "name", x))
                    for x in (self.ocr(*zone, name="catch_count") or [])
                )
                digits = "".join(c for c in text if c.isdigit())
                return int(digits) if digits else None
            except Exception:  # noqa: BLE001
                return None
        return None

    def _read_stamina(self):
        """读右上角「都市活力」（形如 0/700），返回当前值 int 或 None。

        ⚠ 关键：不能全屏直接匹配 `\\d+/\\d+`——渔获市场里有「收购(2/2)」，
        会先命中并返回 2，把体力误判成 2。必须加位置过滤：只认右上角
        （x>0.70 且 y<0.13）的斜杠数字。返回 None = 没读到，不等于 0。
        """
        try:
            boxes = self.ocr() or []
        except Exception:  # noqa: BLE001
            return None
        # 1) 右上角的斜杠数字（最可靠）
        for b in boxes:
            name = str(getattr(b, "name", ""))
            bx = getattr(b, "x", 0) / 2560.0
            by = getattr(b, "y", 0) / 1439.0
            if bx < 0.70 or by > 0.13:
                continue
            m = re.search(r"(\d+)\s*/\s*(\d+)", name)
            if m:
                try:
                    return int(m.group(1))
                except (TypeError, ValueError):
                    continue
        # 2) 退化：全屏找「数字/上限」，上限是三位数（体力上限 700）
        text = " ".join(str(getattr(b, "name", "")) for b in boxes)
        for m in re.finditer(r"(\d+)\s*/\s*(\d{3})", text):
            try:
                return int(m.group(1))
            except (TypeError, ValueError):
                continue
        return None

    # ------------------------------------------------------------------
    # 渔获市场提交
    # ------------------------------------------------------------------
    def _find_confirm_button(self):
        """在确认框里用 OCR 定位「确认」按钮，返回**box 中心**归一化 (x, y) 或 None。

        为什么不用固定坐标：鱼获很多时确认框可能变高，按钮 y 会下移。
        实测 v1.1.2 之前写死的 (0.516, 0.556) 落在鱼的图标行，点空了。

        ⚠ 关键：OCR box 的 x/y 是**左上角**，不是中心。2026-12-08 实测：
          取消 box (957,913,83,53) -> 中心 (0.390, 0.653)
          确认 box (1512,910,93,58) -> 中心 (0.6088, 0.6525)
        用 box 中心点击实测成功（出现「出售成功」）；第二轮整轮实跑用 box 顶边
        y=0.6345 点击则点空、确认框仍在。所以必须取中心。

        只认弹窗中央区域（x 0.45-0.80、y 0.45-0.80）的「确认」，避免误抓。
        """
        try:
            boxes = self.ocr() or []
        except Exception:  # noqa: BLE001
            return None
        for b in boxes:
            name = str(getattr(b, "name", "")).strip()
            if name != "确认":
                continue
            bx = (getattr(b, "x", 0) or 0) / 2560.0
            by = (getattr(b, "y", 0) or 0) / 1439.0
            bw = (getattr(b, "width", 0) or 0) / 2560.0
            bh = (getattr(b, "height", 0) or 0) / 1439.0
            if not (0.45 <= bx <= 0.80 and 0.45 <= by <= 0.80):
                continue
            if bw and not (0.015 <= bw <= 0.12):
                continue
            # x/y 是左上角，取中心才点在按钮上
            return (min(max(bx + bw / 2, 0.0), 1.0), min(max(by + bh / 2, 0.0), 1.0))
        return None

    def _submit_catch(self):
        """结算弹窗 -> 准备面板左下图标 -> 【归流鱼舱】-> 一键出售 -> 确认。

        2026-12-02 实机 OCR 标定（2560x1439）：
          * 界面标题是「归流鱼舱」(344,325)，不是「渔获市场」；
          * 「一键出售」(1430,1288) 会弹确认框，需再点「确认」(1320,800)；
          * 单条「出售」(2100,1278) 是另一颗按钮，别点错；
          * 右上角「0/700」是该周都市活力，卖出会消耗额度。

        2026-12-08 实机修正（v1.1.2）：
          * sidebar_cang 原 (0.053, 0.334) 落在 icon1 与 icon2 之间的空隙，
            点击无效，页面仍停在「渔获市场」——**卖鱼链路会静默失败**。
            实测四个图标 y 中心为 0.2752 / 0.3829 / 0.4899 / 0.5976，
            已改为 icon2 中心 (0.096, 0.383)，实机确认可切到归流鱼舱。
          * 鱼舱为空时界面显示「暂未获得鱼」且**没有一键出售按钮**，
            此时必须直接放弃，不能盲点 sell_confirm（会点到无关区域）。
        """
        p = PROFILE
        anchors = p.get("anchors", {})
        blank = anchors.get("dialog_blank", [0.5, 0.85])
        self.log_info("开始卖鱼流程（归流鱼舱）...")

        # 1) 关闭「获得」结算弹窗：优先点官方右下角确认按钮，找不到再点底部空白
        if not self._handle_right_bottom_confirm():
            self.operate_click(blank[0], blank[1], interval=1, name="关闭获得弹窗")
        self.sleep(1.0)

        # 2) 准备面板 -> 打开鱼舱面板 -> **点侧边栏第二项切到【归流鱼舱】**
        #    2026-12-02 用户反馈：只点「快捷卖鱼」能卖的鱼；必须先切到
        #    归流鱼舱页（左侧竖排第 2 个橙色箱子图标）才能卖全部。
        icon = anchors.get("market_icon", [0.678, 0.876])
        side = anchors.get("sidebar_cang", [0.096, 0.383])
        opened = False
        for attempt in range(3):
            self.operate_click(icon[0], icon[1], interval=1, name="打开鱼舱面板",
                               restore_cursor=False)
            self.sleep(1.2)
            # 切到侧边栏第二项（归流鱼舱）
            self.operate_click(side[0], side[1], interval=1, name="切换归流鱼舱",
                               restore_cursor=False)
            self.sleep(1.0)
            if self._ocr_has("归流鱼舱", timeout=2) or self._ocr_has("一键出售", timeout=1):
                opened = True
                self.log_info(f"归流鱼舱已就绪（第{attempt+1}次）")
                break
        if not opened:
            self.log_warning("未能打开归流鱼舱，跳过卖出")
            return {"success": False, "stamina_pre": None, "stamina_post": None}

        # 2b) 鱼舱为空时没有「一键出售」按钮，只有「暂未获得鱼」+「前往钓鱼」。
        #     此时必须安全放弃：盲点 one_click_sell / sell_confirm 会点到无关区域。
        if not self._ocr_has("一键出售", timeout=2):
            empty = self._ocr_has("暂未获得鱼", timeout=1)
            self.log_warning(
                "归流鱼舱内没有「一键出售」按钮"
                + ("（鱼舱为空：暂未获得鱼），本轮无可卖渔获，跳过卖出" if empty
                   else "，跳过卖出以避免误点")
            )
            return {"success": False, "stamina_pre": None, "stamina_post": None,
                    "skipped": "empty_hold" if empty else "no_sell_button"}

        # 3) 卖前都市活力（右上角 0/700）
        stamina_pre = self._read_stamina()
        self.log_info(f"卖前都市活力: {stamina_pre}")

        # 4) 一键出售 -> 确认框 -> 确认
        sell = anchors.get("one_click_sell", [0.559, 0.895])
        self.operate_click(sell[0], sell[1], interval=1.5, name="一键出售",
                           restore_cursor=False)
        self.sleep(1.0)

        # 确认框：标题「一键出售」+「取消」/「确认」两颗按钮。
        # 2026-12-08 实测：v1.1.2 之前 sell_confirm=(0.516,0.556) 落在**鱼的图标行**，
        # 完全没点到按钮，确认框一直开着 → 卖鱼静默失败。
        # 实测两颗按钮 OCR box（2560x1439）：取消 (957,913,83,53)、确认 (1512,910,93,58)，
        # box 的 x/y 是**左上角**，必须取中心：确认中心 ≈ (0.6088, 0.6525)。
        # 优先 OCR 定位（鱼多时弹窗可能变高），失败退回固定坐标；点完复检，
        # 仍开着就重试一次（单次点空会让确认框卡住）。
        success = None
        for attempt in range(2):
            confirm = self._find_confirm_button()
            if confirm is None:
                confirm = anchors.get("sell_confirm", [0.609, 0.655])
                self.log_info(f"未 OCR 到「确认」按钮，退回固定坐标 {confirm}")
            self.log_info(
                f"点击确认出售 @归一化({confirm[0]:.4f}, {confirm[1]:.4f})"
                f"（第{attempt + 1}次）"
            )
            self.operate_click(confirm[0], confirm[1], interval=2, name="确认出售",
                               restore_cursor=False)
            self.sleep(1.5)
            success = self._ocr_has("出售成功", timeout=3)
            if success:
                break
            # 确认框若还开着，说明点空了，重试
            if not self._ocr_has("点击确认后将一键出售", timeout=1):
                break
            self.log_warning("确认框仍在，重试点击「确认」")

        if success:
            self.log_info("出售成功，归流鱼舱已清空")
        else:
            self.log_warning("未见「出售成功」提示，请人工确认是否已卖出")
            # 确认框可能还开着（点空了），点「取消」安全退出，避免卡在弹窗
            if self._ocr_has("点击确认后将一键出售", timeout=1):
                cancel = anchors.get("sell_cancel", [0.391, 0.655])
                self.log_warning("确认框仍在，点「取消」安全退出")
                self.operate_click(cancel[0], cancel[1], interval=1, name="取消出售",
                                   restore_cursor=False)
                self.sleep(1.0)

        # 5) 关闭结果弹窗 -> 退出鱼舱 -> **再**读卖后都市活力
        #    v1.1.4 修正：v1.1.3 在「出售成功」弹窗还开着时就读右上角 N/700，
        #    弹窗遮挡导致常读到 None，偶尔误读（623 读成 23），使 do_run 里
        #    「体力为 0 即中断」这条安全约束实际从未真正触发过。
        #    现在严格按「点确认 -> 等出售成功 -> 关弹窗 -> 退鱼舱 -> 读体力」顺序。
        self.operate_click(blank[0], blank[1], interval=1, name="关闭结果")
        self.sleep(0.8)
        for _ in range(2):
            if not self._ocr_has("归流鱼舱", timeout=1):
                break
            self.send_key("esc", interval=0.5)
            self.sleep(0.6)

        # 6) 卖后都市活力（此时弹窗已关、鱼舱已退，右上角无遮挡）
        stamina_post = self._read_stamina()
        self.log_info(f"卖后都市活力: {stamina_post}")
        if stamina_post is None:
            self.log_warning(
                "卖后都市活力未读到（弹窗已关闭后仍为 None），"
                "「耗尽即中断」本轮无法判定，请人工确认额度"
            )
        self.log_info("卖鱼流程结束")
        return {"success": bool(success), "stamina_pre": stamina_pre,
                "stamina_post": stamina_post}


# ---------------------------------------------------------------------------
# 观测壳：只检测不点击，用于 MCP 验证
# ---------------------------------------------------------------------------
class ProbeFishEventTask(FishEventTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "渔获大作战·观测"
        self.probe_result = {}

    def run(self):
        frame = self.frame
        if frame is None:
            self.probe_result = {"error": "no frame"}
            return
        fish = detect_highlight_fish(frame, PROFILE)
        texts = self.ocr() or []
        self.probe_result = {
            "frame_shape": list(frame.shape),
            "fish_count": len(fish),
            "fish": [list(f) for f in fish[:10]],
            "ocr": [str(getattr(x, "name", x)) for x in texts],
            "in_scene": self._in_fishing_scene(),
        }
        logger.info(f"probe: {self.probe_result}")


# MCP runner 需要名为 Task 的类（与 rail_beyond 插件一致）
Task = FishEventTask


def __getattr__(name):
    if name == "Task":
        return FishEventTask
    raise AttributeError(name)
