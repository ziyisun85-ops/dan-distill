"""End-to-end test for wechat_auto_reply.py using synthetic WeChat screenshots + REAL Codex Responses API."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wechat_auto_reply as war
import wechat_vision_mcp as wvm


def _load_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont]:
    try:
        return (
            ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18),
            ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 14),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f


def build_synthetic_window(
    *,
    sessions: list[tuple[str, str, str, bool]],
    open_chat_title: str,
    chat_messages: list[tuple[str, str, bool]],
    search_mode_hits: list[str] | None = None,
) -> np.ndarray:
    """Render a realistic WeChat 4.2 dark-mode frame for RapidOCR + layout detection."""
    img = Image.new("RGB", (896, 648), (30, 30, 31))
    d = ImageDraw.Draw(img)
    font, small = _load_fonts()

    # Sidebar & session list backgrounds matching WeChat 4.2 dark theme
    d.rectangle([7, 32, 67, 638], fill=(45, 45, 46))
    d.rectangle([67, 32, 307, 638], fill=(59, 59, 61))
    d.line([67, 79, 307, 79], fill=(75, 75, 78), width=1)
    d.line([307, 79, 883, 79], fill=(50, 50, 52), width=1)
    d.line([307, 470, 883, 470], fill=(55, 55, 58), width=1)

    if search_mode_hits is not None:
        d.text((82, 92), "联系人", fill=(160, 160, 165), font=small)
        for idx, hit in enumerate(search_mode_hits):
            y = 128 + idx * 56
            d.rectangle([82, y, 120, y + 38], fill=(90, 140, 210))
            d.text((134, y + 6), hit, fill=(235, 235, 235), font=font)
    else:
        for idx, (name, time_str, preview, has_unread) in enumerate(sessions):
            y = 92 + idx * 68
            d.rectangle([82, y, 122, y + 40], fill=(90, 140, 210))
            if has_unread:
                d.ellipse([114, y - 4, 128, y + 10], fill=(235, 65, 65))
            d.text((134, y), name, fill=(235, 235, 235), font=font)
            d.text((252, y + 3), time_str, fill=(160, 160, 165), font=small)
            d.text((134, y + 26), preview, fill=(175, 175, 180), font=small)

    # Chat header
    d.text((330, 44), open_chat_title, fill=(235, 235, 235), font=font)

    # Timestamp pill
    d.text((555, 102), "10:15", fill=(165, 165, 170), font=small)

    # Messages
    y_cur = 138
    for _sender, content, is_self in chat_messages:
        if is_self:
            d.rectangle([580, y_cur, 845, y_cur + 42], fill=(42, 165, 86))
            d.text((594, y_cur + 8), content, fill=(245, 245, 245), font=font)
        else:
            d.rectangle([338, y_cur, 640, y_cur + 42], fill=(50, 50, 54))
            d.text((352, y_cur + 8), content, fill=(235, 235, 235), font=font)
        y_cur += 58

    return np.array(img)


class _SimulatedWeChatUI:
    """Simulates search + open chat + clipboard paste + Alt+S send against WeChatVisionClient."""

    def __init__(self, target_chat_rgb: np.ndarray, initial_rgb: np.ndarray) -> None:
        self.initial_rgb = initial_rgb
        self.target_chat_rgb = target_chat_rgb
        self.current_rgb = initial_rgb
        self.clip = ""
        self.sent_messages: list[str] = []
        self._in_search = False
        self._pasted_in_input = ""
        self._input_focused = False

    def capture(self, _hwnd: int) -> np.ndarray:
        return self.current_rgb

    def focus(self, _hwnd: int) -> None:
        pass

    def get_foreground_window(self) -> int:
        return 99999

    def click(self, x: int, y: int) -> None:
        if self._in_search and y > 80 and x < 310:
            # Clicking search result opens target chat
            self._in_search = False
            self.current_rgb = self.target_chat_rgb
            self._input_focused = False
        elif x > 310 and y > 470:
            self._input_focused = True

    def press(self, _key: str) -> None:
        self._in_search = False

    def scroll(self, _x: int, _y: int, _delta: int) -> None:
        pass

    def set_clipboard(self, text: str) -> None:
        self.clip = text

    def get_clipboard(self) -> str:
        return self.clip

    def hotkey(self, *keys: str) -> None:
        if keys == ("ctrl", "f"):
            self._in_search = True
            self._input_focused = False
        elif keys == ("ctrl", "v"):
            if self._in_search:
                # Show search hit matching pasted text
                self.current_rgb = build_synthetic_window(
                    sessions=[],
                    open_chat_title="工作群",
                    chat_messages=[],
                    search_mode_hits=[self.clip],
                )
            elif self._input_focused:
                self._pasted_in_input = self.clip
        elif keys == ("ctrl", "c"):
            if self._input_focused:
                self.clip = self._pasted_in_input if self._pasted_in_input else wvm._EMPTY_SENTINEL
        elif keys == ("alt", "s"):
            assert self._pasted_in_input, "Attempted to send empty text!"
            self.sent_messages.append(self._pasted_in_input)
            self._pasted_in_input = ""


def main() -> int:
    # 1. Verify config loading & Codex LLM connection
    cfg = war.AutoReplyConfig.from_file(war.DEFAULT_CONFIG_PATH)
    assert cfg.whitelist == ["张小明"], f"Unexpected whitelist: {cfg.whitelist}"
    llm = war.CodexResponsesLLM(cfg.llm)
    print(f"[1/4] Config & LLM ready: model={llm.info['model']} url={llm.info['base_url']} whitelist={cfg.whitelist}")

    # 2. Build synthetic WeChat screen:
    #    - Non-whitelisted contact "老板" has unread red dot (MUST BE IGNORED)
    #    - Whitelisted contact "张小明" has unread red dot (MUST BE REPLIED)
    initial_rgb = build_synthetic_window(
        sessions=[
            ("老板", "10:12", "下午开会", True),
            ("张小明", "10:15", "晚上一起吃火锅吗", True),
        ],
        open_chat_title="老板",
        chat_messages=[("老板", "下午开会", False)],
    )
    hao_chat_rgb = build_synthetic_window(
        sessions=[
            ("张小明", "10:15", "晚上一起吃火锅吗", False),
            ("老板", "10:12", "下午开会", True),
        ],
        open_chat_title="张小明",
        chat_messages=[
            ("我", "刚忙完手头的事", True),
            ("张小明", "晚上一起吃火锅吗", False),
        ],
    )

    sim_ui = _SimulatedWeChatUI(target_chat_rgb=hao_chat_rgb, initial_rgb=initial_rgb)
    orig_get_rect = wvm.win32gui.GetWindowRect
    wvm.win32gui.GetWindowRect = lambda _h: (0, 0, 896, 648)

    try:
        client = wvm.WeChatVisionClient(
            capture_fn=sim_ui.capture,
            find_window_fn=lambda: (99999, "main"),
            ui_ops=sim_ui,
        )
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "state.json"
            replier = war.WeChatAutoReplier(
                config=cfg,
                llm=llm,
                client=client,
                state=war.ReplyStateStore(state_path),
                dry_run=False,
                find_standalone_fn=lambda: [],
            )

            # 3. Run Poll #1: should ignore "老板", read "张小明", call REAL LLM API, and send 1 reply
            events1 = replier.poll_once()
            print("[2/4] Poll #1 events:", json.dumps(events1, ensure_ascii=False))
            assert len(events1) == 1, f"Expected 1 event (only 张小明), got: {events1}"
            ev = events1[0]
            assert ev["contact"] == "张小明"
            assert ev["action"] == "sent"
            assert "火锅" in ev["incoming"]
            assert len(ev["reply"]) > 0
            assert len(sim_ui.sent_messages) == 1
            assert sim_ui.sent_messages[0] == ev["reply"]
            print(f"[3/4] Verified real LLM reply sent to 张小明: 「{ev['reply']}」 (老板 was ignored)")

            # 4. Run Poll #2 with same state & unread still present: should NOT duplicate-send (cooldown/dedupe)
            sim_ui.current_rgb = initial_rgb
            events2 = replier.poll_once()
            print("[4/4] Poll #2 events (dedupe/cooldown check):", json.dumps(events2, ensure_ascii=False))
            assert len(sim_ui.sent_messages) == 1, f"Duplicate send occurred! {sim_ui.sent_messages}"
            assert events2[0]["action"] in ("skipped_cooldown", "skipped_duplicate")

            # 5. Also verify active-chat new message detection when 张小明 is already open (no red dot)
            cfg_no_cd = war.AutoReplyConfig(
                whitelist=["张小明"],
                cooldown_seconds=0.0,
                reply_to_active_chat=True,
                system_prompt=cfg.system_prompt,
                llm=cfg.llm,
            )
            replier2 = war.WeChatAutoReplier(
                config=cfg_no_cd,
                llm=llm,
                client=client,
                state=war.ReplyStateStore(Path(td) / "state2.json"),
                dry_run=False,
                find_standalone_fn=lambda: [],
            )
            sim_ui.current_rgb = hao_chat_rgb
            # First poll sets baseline for already-open chat (no reply to old message)
            ev_base = replier2.poll_once()
            assert ev_base == [], f"Expected baseline only on first active poll, got: {ev_base}"
            # New incoming message arrives while chat stays open (no red dot)
            hao_chat_rgb_2 = build_synthetic_window(
                sessions=[("张小明", "10:16", "七点半行不行", False)],
                open_chat_title="张小明",
                chat_messages=[
                    ("张小明", "晚上一起吃火锅吗", False),
                    ("张小明", "七点半行不行", False),
                ],
            )
            sim_ui.current_rgb = hao_chat_rgb_2
            sim_ui.target_chat_rgb = hao_chat_rgb_2
            ev_active = replier2.poll_once()
            print("[Bonus] Active-chat new message event:", json.dumps(ev_active, ensure_ascii=False))
            assert len(ev_active) == 1 and ev_active[0]["action"] == "sent"
            assert len(sim_ui.sent_messages) == 2

    finally:
        wvm.win32gui.GetWindowRect = orig_get_rect

    print("ALL END-TO-END TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
