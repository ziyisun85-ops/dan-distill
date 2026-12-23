"""Local MCP, synthetic OCR, send-guardrail, and PrintWindow checks. Never opens or reads a real chat."""
import asyncio
import ctypes
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wechat_vision_mcp as wvm

config = tomllib.loads(Path(".codex/config.toml").read_text(encoding="utf8"))["mcp_servers"]["wechat"]
assert config["tools"]["wechat_send_message"]["approval_mode"] == "prompt"


async def handshake() -> None:
    params = StdioServerParameters(command=config["command"], args=config["args"])
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tool_names = {t.name for t in (await session.list_tools()).tools}
        assert set(config["enabled_tools"]) <= tool_names, f"Missing tools: {set(config['enabled_tools']) - tool_names}"
        info = await session.read_resource("wechat://server/info")
        meta = json.loads(info.contents[0].text)
        print("MCP OK", meta["version"], f"({meta.get('backend', 'unknown')})")


asyncio.run(handshake())


def _build_synthetic_wechat_image() -> np.ndarray:
    """Render a synthetic dark-mode WeChat window with fake text for offline OCR self-test."""
    img = Image.new("RGB", (896, 648), (30, 30, 31))
    d = ImageDraw.Draw(img)
    # Sidebar & session list backgrounds matching WeChat 4.2 dark theme
    d.rectangle([7, 32, 67, 638], fill=(45, 45, 46))
    d.rectangle([67, 32, 307, 638], fill=(59, 59, 61))
    d.line([67, 79, 307, 79], fill=(75, 75, 78), width=1)
    d.line([307, 79, 883, 79], fill=(50, 50, 52), width=1)
    d.line([307, 470, 883, 470], fill=(55, 55, 58), width=1)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
        small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 14)
    except Exception:
        font = ImageFont.load_default()
        small = font
    # Fake session row (avatar + red unread dot + text)
    d.rectangle([82, 92, 122, 132], fill=(90, 140, 210))
    d.ellipse([114, 88, 128, 102], fill=(235, 65, 65))
    d.text((134, 92), "测试好友", fill=(235, 235, 235), font=font)
    d.text((255, 95), "09:00", fill=(160, 160, 165), font=small)
    d.text((134, 118), "周五交稿", fill=(175, 175, 180), font=small)
    # Fake chat header + timestamp + message bubble
    d.text((330, 44), "测试好友", fill=(235, 235, 235), font=font)
    d.text((545, 105), "昨天 09:00", fill=(165, 165, 170), font=small)
    d.rectangle([340, 140, 510, 180], fill=(50, 50, 54))
    d.text((352, 148), "周五交稿", fill=(235, 235, 235), font=font)
    return np.array(img)


# 1. Verify real RapidOCR + layout + session & chat parsers on synthetic image
synth_rgb = _build_synthetic_wechat_image()
synth_layout = wvm.detect_layout(synth_rgb, dpi=96)
ocr = wvm._RapidOcrEngine()
sess_crop = synth_rgb[synth_layout.search_bottom : synth_layout.bottom, synth_layout.sidebar_right : synth_layout.session_right]
sess_rows = wvm.parse_session_rows(sess_crop, ocr.recognize(sess_crop, upscale=2.0), synth_layout.scale)
assert any("测试好友" in r["name"] and r["unread"] for r in sess_rows), f"Synthetic session parse failed: {sess_rows}"

chat_crop = synth_rgb[synth_layout.header_bottom + 4 : synth_layout.input_top - 4, synth_layout.session_right + 8 : synth_layout.right - 12]
chat_msgs = wvm.parse_chat_viewport(chat_crop, ocr.recognize(chat_crop, upscale=2.0), scale=synth_layout.scale, friend="测试好友")
assert any("周五交稿" in m["消息内容"] for m in chat_msgs), f"Synthetic chat parse failed: {chat_msgs}"


# 2. Verify send guardrails (duplicate hit, title mismatch, existing draft, pasted mismatch, happy path)
class _FakeUi:
    def __init__(self, *, draft: str, pasted: str, fg_hwnd: int = 12345) -> None:
        self.draft = draft
        self.pasted = pasted
        self.fg_hwnd = fg_hwnd
        self.clip = ""
        self.hotkeys: list[tuple[str, ...]] = []
        self._copy_count = 0

    def focus(self, _hwnd: int) -> None:
        pass

    def get_foreground_window(self) -> int:
        return self.fg_hwnd

    def click(self, _x: int, _y: int) -> None:
        pass

    def press(self, _key: str) -> None:
        pass

    def scroll(self, _x: int, _y: int, _delta: int) -> None:
        pass

    def set_clipboard(self, text: str) -> None:
        self.clip = text

    def get_clipboard(self) -> str:
        return self.clip

    def hotkey(self, *keys: str) -> None:
        self.hotkeys.append(keys)
        if keys == ("ctrl", "c"):
            self._copy_count += 1
            if self._copy_count == 1:
                self.clip = self.draft if self.draft else wvm._EMPTY_SENTINEL
            else:
                self.clip = self.pasted


class _FakeOcr:
    def __init__(self, *, search_hits: list[str], header_title: str) -> None:
        self.search_hits = search_hits
        self.header_title = header_title
        self._call = 0

    def recognize(self, _crop: np.ndarray, *, upscale: float = 2.0) -> list[wvm.OcrBox]:
        self._call += 1
        if self._call == 1:
            return [
                wvm.OcrBox(50, 20 + i * 50, 140, 40 + i * 50, name, 0.99)
                for i, name in enumerate(self.search_hits)
            ]
        return [wvm.OcrBox(20, 10, 120, 32, self.header_title, 0.99)]


orig_get_rect = wvm.win32gui.GetWindowRect
wvm.win32gui.GetWindowRect = lambda _h: (0, 0, 896, 648)
try:
    cases = [
        (["测试", "测试"], "测试", "", "收到", False),  # duplicate contact
        (["测试"], "别人", "", "收到", False),          # header mismatch
        (["测试"], "测试", "未发草稿", "收到", False),  # existing draft
        (["测试"], "测试", "", "内容变化", False),      # pasted mismatch
        (["测试"], "测试", "", "收到", True),           # all guards pass
    ]
    for hits, header, draft, pasted, expected in cases:
        ui = _FakeUi(draft=draft, pasted=pasted)
        fake_ocr = _FakeOcr(search_hits=hits, header_title=header)
        client = wvm.WeChatVisionClient(
            ocr_engine=fake_ocr,
            capture_fn=lambda _h: synth_rgb,
            find_window_fn=lambda: (12345, "main"),
            ui_ops=ui,
        )
        try:
            client.send_messages("测试", ["收到"])
            assert expected, f"Expected failure for case {(hits, header, draft, pasted)}"
        except wvm.WeChatVisionError:
            assert not expected, f"Unexpected failure for case {(hits, header, draft, pasted)}"
        assert ui.hotkeys.count(("alt", "s")) == int(expected)
finally:
    wvm.win32gui.GetWindowRect = orig_get_rect

print("模拟视觉 OCR 读取、回复及拦截检查通过，未读写真实聊天。")

# 3. Real WeChat window + PrintWindow health check (structure only, zero OCR on real chats)
hwnd, state = wvm.find_weixin_window()
if state == "none" or not hwnd:
    raise SystemExit("未检测到可访问的微信主窗口。请在 Windows 桌面打开并登录微信，再启动 WeChat.cmd。")
if state == "login":
    raise SystemExit("检测到微信正停留在登录界面。请先完成微信登录，再启动 WeChat.cmd。")
if state == "minimized":
    raise SystemExit("检测到微信主窗口已最小化或隐藏到托盘。请先恢复微信主窗口，再启动 WeChat.cmd。")

real_rgb = wvm.capture_window_rgb(hwnd)
try:
    dpi = int(ctypes.windll.user32.GetDpiForWindow(hwnd)) or 96
except Exception:
    dpi = 96
layout = wvm.detect_layout(real_rgb, dpi=dpi)
unique_colors = len(set(Image.fromarray(real_rgb).resize((48, 48)).get_flattened_data()))
if unique_colors < 8:
    raise SystemExit("微信窗口抓取画面异常（可能处于最小化或被系统保护），请恢复微信主窗口后重试。")
print(
    f"已检测到微信主窗口（PrintWindow 正常，尺寸 {layout.width}x{layout.height}，"
    f"分区 x={layout.sidebar_right}/{layout.session_right}，无需 UIA）。"
)
