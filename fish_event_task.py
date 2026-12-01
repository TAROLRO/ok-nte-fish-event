"""渔获大作战 · 自动捕捞与提交 (ok-script 自定义任务).

流程（依据 2026-12-01 手操录制逐帧还原，帧数据见录制目录 manual_run_01）：

  活动面板 -> 选中「渔获大作战」-> 前往 -> 传送/跑图到海边钓位
    -> 循环：检测海面绿色高亮鱼 -> 瞄准左键发射 -> 按 Q/W/E 切换渔具
    -> 一轮结束（顶部计数归零）-> 渔获结算弹窗 -> 渔获市场 -> 快捷提交
    -> 关闭 -> 下一轮

关键机制（用户确认 + 录制验证）：
  * Q/W/E 切换渔具模式，鼠标左键发射；技能冷却结束即可攻击；要快。
  * 顶部数字 = 本轮剩余次数/时间；右下 = 累计捕获数。
  * 可捕获目标 = 海面带鲜绿色高亮的鱼（12-40px），海浪是青白色，需排除。
  * 渔获市场「快捷提交」按钮中心约 (2037, 1285) @2560x1439。

配置与坐标全部外置在 fish_event_profile.json。

两种启动路径：
  * MCP run_task(file_path)  -> 直接 run()
  * ok-nte GUI 任务           -> run()
也可通过 run_code 提交本文件的 `ProbeFishEventTask` 做纯观测诊断（只报告不点击）。
"""

import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

from ok import Logger, TaskDisabledException
from src.tasks.BaseNTETask import BaseNTETask
from src.tasks.NTEOneTimeTask import NTEOneTimeTask

from fish_vision import detect_highlight_fish

logger = Logger.get_logger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_NAME = "fish_event_profile.json"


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

    WEAPON_AUTO = "自动轮换 QWE"
    WEAPON_Q = "只用 Q（鱼叉）"
    WEAPON_W = "只用 W（渔网）"
    WEAPON_E = "只用 E（大招）"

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
                self.CONF_AUTO_SUBMIT: True,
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
                self.CONF_AUTO_SUBMIT: "本轮结束后打开渔获市场并点击快捷提交",
                self.CONF_WEAPON_MODE: "Q/W/E 切换；自动轮换按冷却交替使用",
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
        self._weapon_idx = 0
        self._observe_stats = {"frames": 0, "fish_frames": 0, "fish_total": 0, "fires": 0}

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

        # 确认已在钓鱼场景。推荐起点：用户先把游戏停在「渔获大作战」
        # 活动详情页（能看到粉色「前往」按钮），任务从这里接管最稳定。
        if not self._in_fishing_scene():
            if self._on_activity_detail():
                self.log_info("已在渔获大作战详情页，直接进入")
                if not self._enter_from_detail():
                    raise TaskDisabledException("从详情页进入钓鱼场景失败")
            else:
                self.log_info("当前不在钓鱼场景，尝试从活动面板进入")
                if not self._enter_from_activity():
                    raise TaskDisabledException(
                        "未能进入钓鱼场景。请把游戏停在「渔获大作战」活动详情页"
                        "（有粉色「前往」按钮）后重新启动任务"
                    )

        self.start_rounds()
        try:
            while self.has_remaining_rounds():
                if not self.begin_round():
                    break
                self.log_round_info("开始一轮捕捞")
                self._fish_one_round(observe)

                if self.config.get(self.CONF_AUTO_SUBMIT) and not observe:
                    self._submit_catch()
                # 关键：必须 add_success() 结束当前轮，否则 has_active_round
                # 永远为 True，begin_round 每轮都返回 True 导致死循环
                # （2026-12-02 实测踩坑）。
                self.add_success()
                self.log_info(f"第 {self._round_state.index} 轮完成")
        finally:
            self.finish_rounds()
        self.info_set("当前阶段", "任务结束")
        self.log_info(f"=== 完成 === 统计: {self._observe_stats}")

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

    def _on_activity_detail(self):
        """是否已在「渔获大作战」活动详情页（右半屏大标题）。"""
        for box in (self.ocr() or []):
            name = str(getattr(box, "name", ""))
            bx = getattr(box, "x", 0) / 2560
            if "渔获大作战" in name and bx > 0.6:
                return True
        return False

    def _enter_from_detail(self):
        """从活动详情页 -> 前往 -> 地图追踪 -> 钓鱼场景。"""
        p = PROFILE
        anchors = p.get("anchors", {})
        go = anchors.get("activity_go", [0.876, 0.951])
        # 点「前往」，直到离开详情页（出现地图或直接进场景）
        for attempt in range(5):
            self.operate_click(go[0], go[1], interval=1.5, name="活动前往",
                               restore_cursor=False)
            self.sleep(1.2)
            if self._in_fishing_scene() or self._ocr_has("追踪", timeout=1):
                break
        # 地图页 -> 追踪
        deadline = time.time() + p.get("enter_timeout", 110)
        tracked = False
        while time.time() < deadline:
            if self._in_fishing_scene():
                self.log_info("已进入钓鱼场景")
                return True
            if not tracked:
                box = self._ocr_has("追踪", timeout=1)
                if box:
                    try:
                        cx, cy = box.center()
                        self.click(cx, cy, name="地图追踪捕鱼点")
                        self.log_info(f"点击地图追踪 @({cx},{cy})")
                        tracked = True
                        self.sleep(0.6)
                        self.send_key("esc", interval=0.5)  # 关地图开始寻路
                        # 追踪只是设导航点，需要实际跑过去：分段长按 W 前进，
                        # 每段后检查是否已进入钓鱼场景。
                        for _seg in range(12):
                            if self._in_fishing_scene():
                                break
                            self.send_key_down("w")
                            self.sleep(2.0)
                            self.send_key_up("w")
                            self.sleep(0.2)
                    except Exception as exc:  # noqa: BLE001
                        self.log_warning(f"追踪点击失败: {exc}")
            self.sleep(1.0)
        return False

    def _enter_from_activity(self):
        """从活动面板进入。返回是否成功进入钓鱼场景。

        活动面板入口（实机验证）：F5 打开手机菜单 -> 点「活动」图标
        （或 F4 快捷键直开）。F1 打开的是探索指南，不是活动面板。
        """
        p = PROFILE
        anchors = p.get("anchors", {})
        opened = False
        # 若活动面板已打开（左上角「活动」标签 + 左侧列表），直接用，
        # 不再按 F5（它是 toggle，会把面板关掉）。
        if self._ocr_has("限时", timeout=1) and self._ocr_has("活动", timeout=1):
            opened = True
            self.log_info("活动面板已打开，直接定位条目")
        for attempt in range(3) if not opened else range(0):
            # F5 是 toggle：若手机菜单已开，先按 ESC 干净地收掉再开，
            # 避免误把菜单关掉（2026-12-01 实测踩坑）。
            self.send_key("esc", interval=0.5)
            self.sleep(0.4)
            self.send_key(p.get("activity_hotkey", "f5"), interval=1)
            self.sleep(1.2)
            box = self._ocr_has("活动", timeout=3)
            if box:
                # 手机菜单网格里的「活动」图标（第2行第2个）；OCR box 可能
                # 命中标题，故用固定坐标，OCR 仅用于确认菜单已开。
                icon = anchors.get("phone_activity", [0.875, 0.46])
                self.operate_click(icon[0], icon[1], interval=1, name="手机活动图标")
                opened = True
                break
            # F4 兜底
            self.send_key("f4", interval=1)
            self.sleep(1.2)
            if self._ocr_has("活动", timeout=3):
                opened = True
                break
            self.send_key("esc", interval=0.5)
        if not opened:
            self.log_warning("未能打开活动面板（F5/F4 均无效）")
            return False

        # 活动列表有加载动画，刚进入时 OCR 读不到条目；等界面稳定再找。
        self.sleep(1.5)

        # OCR 定位「渔获大作战」条目（在活动列表里稳定可读）。
        # 注意：不主动滚动列表——列表项位置固定，滚动反而会打乱坐标。
        item_box = self._ocr_has("渔获", timeout=4)
        if self.config.get(self.CONF_DEBUG_LOG):
            all_text = [str(getattr(x, "name", "")) for x in (self.ocr() or [])]
            self.log_info(f"[调试] 活动列表 OCR: {all_text}")
        if item_box:
            try:
                cx, cy = item_box.center()
                self.operate_click(
                    cx / 2560, cy / 1440, interval=1, name="活动项:渔获大作战",
                    restore_cursor=False,
                )
                self.log_info(f"点击渔获大作战条目 @({cx},{cy})")
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"OCR 条目点击失败 {exc}，改固定坐标")
                item = anchors.get("activity_item", [0.086, 0.82])
                self.operate_click(item[0], item[1], interval=1, name="活动项:渔获大作战")
        else:
            self.log_warning("OCR 未找到渔获大作战，用固定坐标")
            item = anchors.get("activity_item", [0.086, 0.82])
            self.operate_click(item[0], item[1], interval=1, name="活动项:渔获大作战")
        self.sleep(1.0)

        # 等待详情页切换：左侧列表项消失 + 右半屏出现大标题「渔获大作战」。
        # 注意：列表页左半屏也有这行字，必须用 x>0.6 区分，否则会误判。
        in_detail = False
        for _ in range(8):
            self.sleep(0.6)
            boxes = self.ocr() or []
            for box in boxes:
                name = str(getattr(box, "name", ""))
                bx = getattr(box, "x", 0) / 2560
                if "渔获大作战" in name and bx > 0.6:
                    in_detail = True
                    break
            if in_detail:
                break
        self.log_info(f"详情页判定: {in_detail}")

        # 点右下「前往」。注意：详情页入口在底部大按钮，用固定归一化坐标
        # 最稳（OCR box 点击曾只 hover 未触发）。多试几次并等待。
        go = anchors.get("activity_go", [0.876, 0.951])
        for attempt in range(3):
            self.operate_click(go[0], go[1], interval=2, name="活动前往", restore_cursor=False)
            self.log_info(f"点击前往 第{attempt+1}次")
            self.sleep(1.5)
            if self._in_fishing_scene():
                self.log_info("已进入钓鱼场景")
                return True
        self.log_info("已点击前往，等待传送与跑图...")
        # 等待进入钓鱼场景（传送+跑图最长约 75s）。
        # 中途会经过地图页：「纳库佩达公园捕鱼点」+ 追踪/渔获市场按钮，
        # 需要点「追踪」触发自动寻路到钓位。
        deadline = time.time() + p.get("enter_timeout", 110)
        tracked = False
        while time.time() < deadline:
            if self._in_fishing_scene():
                self.log_info("已进入钓鱼场景")
                return True
            if not tracked:
                track_box = self._ocr_has("追踪", timeout=1)
                if track_box:
                    try:
                        cx, cy = track_box.center()
                        self.operate_click(
                            cx / 2560, cy / 1440, interval=1,
                            name="地图追踪捕鱼点", restore_cursor=False,
                        )
                        self.log_info(f"点击地图追踪 @({cx},{cy})，等待自动寻路")
                        tracked = True
                        # 追踪激活后按钮变「取消追踪」；关闭地图让角色开始寻路。
                        self.sleep(0.6)
                        self.send_key("esc", interval=0.5)
                        self.sleep(0.5)
                        # 详情面板若还开着，再关一层
                        if self._ocr_has("取消追踪", timeout=1):
                            self.send_key("esc", interval=0.5)
                    except Exception as exc:  # noqa: BLE001
                        self.log_warning(f"追踪点击失败: {exc}")
            self.sleep(1.0)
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

        while time.time() < deadline:
            if not self._in_fishing_scene():
                self.log_info("已离开钓鱼场景，本轮结束")
                break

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

            # 读取右下捕获数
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
                    # 选择得分最高的鱼（离得近/高亮强）
                    x, y, ww, hh, score = fish[0]
                    cx, cy = int(x + ww / 2), int(y + hh / 2)
                    self._switch_weapon()
                    self.operate_click(
                        cx / frame.shape[1], cy / frame.shape[0],
                        name="发射捕鱼", restore_cursor=False,
                    )
                    self._last_fire = now
                    stats["fires"] += 1
            self.sleep(0.08)

    def _switch_weapon(self):
        mode = self.config.get(self.CONF_WEAPON_MODE, self.WEAPON_AUTO)
        if mode == self.WEAPON_AUTO:
            keys = ["q", "w", "e"]
            key = keys[self._weapon_idx % 3]
            self._weapon_idx += 1
        elif mode == self.WEAPON_Q:
            key = "q"
        elif mode == self.WEAPON_W:
            key = "w"
        else:
            key = "e"
        self.send_key(key, interval=0.25)

    def _read_catch_count(self):
        p = PROFILE
        zones = p.get("ocr_zones", {})
        zone = zones.get("catch_count")
        if not zone:
            return None
        try:
            result = self.ocr(*zone, name="catch_count")
            text = " ".join(str(getattr(x, "name", x)) for x in (result or []))
            digits = "".join(c for c in text if c.isdigit())
            return int(digits) if digits else None
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # 渔获市场提交
    # ------------------------------------------------------------------
    def _submit_catch(self):
        """关闭「获得」结算 -> 捕鱼准备面板 -> 左下市场图标 -> 快捷提交。

        2026-12-02 实机验证：
          * 按 E 打不开渔获市场（E 是钓鱼场景里的渔具键）；
          * 正确入口是「捕鱼准备」面板左下角的购物篷车图标
            (1735,1260)@2560x1439 -> (0.678,0.876)；
          * 快捷提交按钮 (2053,1290) -> (0.802,0.897)，点击后弹
            「出售成功 / 收入详情」，提交确实生效。
        """
        p = PROFILE
        anchors = p.get("anchors", {})
        blank = anchors.get("dialog_blank", [0.5, 0.85])
        self.log_info("开始渔获提交流程...")

        # 1) 关闭「获得」弹窗（点底部「点击空白区域关闭」）
        if self._ocr_has("点击空白区域关闭", timeout=2) or self._ocr_has("获得", timeout=1):
            self.operate_click(blank[0], blank[1], interval=1, name="关闭获得弹窗")
            self.sleep(1.0)
            self.log_info("已关闭获得弹窗")

        # 2) 此时应在「捕鱼准备」面板；点左下市场图标打开渔获市场
        icon = anchors.get("market_icon", [0.678, 0.876])
        opened = False
        for attempt in range(3):
            self.operate_click(icon[0], icon[1], interval=1, name="渔获市场图标",
                               restore_cursor=False)
            self.sleep(1.2)
            if self._ocr_has("渔获市场", timeout=2):
                opened = True
                self.log_info(f"渔获市场已打开（第{attempt+1}次）")
                break
        if not opened:
            self.log_warning("未能打开渔获市场，跳过提交")
            return False

        # 3) 快捷提交
        submit = anchors.get("quick_submit", [0.802, 0.897])
        self.operate_click(submit[0], submit[1], interval=2, name="快捷提交",
                           restore_cursor=False)
        self.sleep(1.5)
        success = self._ocr_has("出售成功", timeout=3)
        if success:
            self.log_info("出售成功，渔获已提交")
        else:
            self.log_warning("未见「出售成功」提示，请人工确认")

        # 4) 关闭结果弹窗
        self.operate_click(blank[0], blank[1], interval=1, name="关闭提交结果")
        self.log_info("渔获提交流程结束")
        return bool(success)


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
