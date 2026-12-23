"""WeChat 4.2+ MCP Server based on PrintWindow + local RapidOCR + guarded UI control.

No DLL injection, no memory reading, no database decryption, and no UIA dependency.
Exposes the same tool names and resource URI as wechat-mcp so WeChat.cmd / Codex /
Claude Code can use it as a drop-in replacement on WeChat 4.2.x+.
"""

import argparse
import contextlib
import ctypes
import functools
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator, Optional, Sequence

import cv2
import numpy as np
import psutil
import pyautogui
import win32api
import win32clipboard
import win32con
import win32gui
import win32process
import win32ui
from PIL import Image
from pydantic import Field

from wechat_mcp.dates import (
    parse_target_date,
    parse_wechat_datetime,
)

try:
    from mcp.server.mcpserver import MCPServer as _ServerClass

    _SDK_MAJOR = 2
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[no-redef]

    _SDK_MAJOR = 1

__version__ = "2.0.0-vision"
SERVER_NAME = "wechat-mcp"

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
本服务器通过 Windows 窗口视觉识别(PrintWindow + 本地 RapidOCR)与受控键鼠操作驱动桌面版微信 4.2+，
无需 UIA 控件树、不注入 DLL、不读取加密数据库。

使用前提：
1. 运行在 Windows 10/11，桌面版微信已启动并登录；
2. 读写操作期间请勿手动操作鼠标键盘或遮挡/最小化微信窗口；
3. 发送前务必向用户展示完整备注/群名和最终正文并获得明确确认。
"""

_EMPTY_SENTINEL = "__WECHAT_VISION_MCP_EMPTY_SENTINEL__"
_SEARCH_STOP_HEADERS = {"聊天记录", "网络结果", "搜一搜", "文章", "视频号", "小程序", "公众号"}
_SEARCH_SKIP_HEADERS = {"联系人", "群聊", "最常使用", "最近使用", "功能", "企业微信联系人", "更多联系人", "更多群聊"}

_RE_TIME_TOKEN = re.compile(
    r"^(?:"
    r"\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}日?(?:\s*\d{1,2}[:：]\d{2})?"
    r"|\d{2}/\d{1,2}/\d{1,2}"
    r"|\d{1,2}月\d{1,2}日(?:\s*(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*\d{1,2}[:：]\d{2})?"
    r"|(?:昨天|昨日|前天|今天|星期[一二三四五六日天]|周[一二三四五六日天])(?:\s*(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*\d{1,2}[:：]\d{2})?"
    r"|(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*\d{1,2}[:：]\d{2}"
    r")$"
)


class WeChatVisionError(RuntimeError):
    error_type = "WeChatVisionError"

    def __init__(self, message: str, *, hint: Optional[str] = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "error",
            "error_type": self.error_type,
            "message": self.message,
        }
        if self.hint:
            payload["hint"] = self.hint
        return payload


class WeChatUnavailable(WeChatVisionError):
    error_type = "WeChatUnavailable"


class WeChatOperationFailed(WeChatVisionError):
    error_type = "WeChatOperationFailed"


@dataclass(frozen=True)
class OcrBox:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str
    score: float

    @property
    def xc(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class WindowLayout:
    width: int
    height: int
    dpi: int
    left: int
    right: int
    top: int
    bottom: int
    sidebar_right: int
    session_right: int
    search_bottom: int
    header_bottom: int
    input_top: int

    @property
    def scale(self) -> float:
        return max(1.0, self.dpi / 96.0)


@contextlib.contextmanager
def _quiet_stdout() -> Iterator[None]:
    original = sys.stdout
    target = sys.stderr if sys.stderr is not None else open(os.devnull, "w", encoding="utf-8")
    try:
        sys.stdout = target
        yield
    finally:
        sys.stdout = original


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _matches_chat_title(actual_title: str, expected_name: str) -> bool:
    actual = _normalize_text(actual_title)
    expected = _normalize_text(expected_name)
    if not actual or not expected:
        return False
    if actual == expected:
        return True
    # Group chat titles often end with member count like "项目群 (12)" or "项目群（12）"
    stripped = re.sub(r"\s*[（(]\s*\d+\s*[）)]\s*$", "", actual).strip()
    return stripped == expected


def _is_time_text(text: str) -> bool:
    cleaned = _normalize_text(text).replace("：", ":")
    return bool(_RE_TIME_TOKEN.match(cleaned))


def _parse_session_date(time_text: str, now: Optional[datetime] = None) -> Optional[date]:
    now = now or datetime.now()
    today = now.date()
    text = _normalize_text(time_text)
    if not text:
        return None
    dt = parse_wechat_datetime(text, now=now)
    if dt is not None:
        return dt.date()
    if "昨天" in text or "昨日" in text:
        return today - timedelta(days=1)
    if "前天" in text:
        return today - timedelta(days=2)
    m = re.match(r"^(?:星期|周)([一二三四五六日天])$", text)
    if m:
        wmap = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
        days_back = (now.weekday() - wmap[m.group(1)]) % 7
        return today - timedelta(days=days_back or 7)
    m2 = re.match(r"^(\d{2})/(\d{1,2})/(\d{1,2})$", text)
    if m2:
        try:
            return date(2000 + int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except ValueError:
            return None
    m3 = re.match(r"^(\d{1,2})/(\d{1,2})$", text)
    if m3:
        try:
            cand = date(today.year, int(m3.group(1)), int(m3.group(2)))
            if cand > today:
                cand = date(today.year - 1, int(m3.group(1)), int(m3.group(2)))
            return cand
        except ValueError:
            return None
    return None


def _within_recent_window(session_day: Optional[date], recent: str, today: Optional[date] = None) -> bool:
    if session_day is None:
        return True
    today = today or date.today()
    days = (today - session_day).days
    if recent == "Today":
        return days <= 0
    if recent == "Yesterday":
        return days <= 1
    if recent == "Week":
        return days <= 7
    if recent == "Month":
        return days <= 31
    return days <= 366


class _RapidOcrEngine:
    def __init__(self) -> None:
        self._ocr: Any = None
        self._lock = threading.Lock()

    def _get_engine(self) -> Any:
        if self._ocr is None:
            with self._lock:
                if self._ocr is None:
                    with _quiet_stdout():
                        from rapidocr_onnxruntime import RapidOCR

                        self._ocr = RapidOCR(use_cls=False)
        return self._ocr

    def recognize(
        self,
        rgb_img: np.ndarray,
        *,
        upscale: float = 2.0,
        max_side: int = 1280,
        max_pixels: int = 850_000,
    ) -> list[OcrBox]:
        if rgb_img.size == 0:
            return []
        h, w = rgb_img.shape[:2]
        if h < 4 or w < 4:
            return []
        eff_scale = float(upscale or 1.0)
        if eff_scale > 1.01:
            # Cap upscale to avoid ONNXRuntime bad allocation on maximized / high-DPI windows
            if max(w, h) * eff_scale > max_side:
                eff_scale = min(eff_scale, max_side / float(max(w, h)))
            if (w * h * eff_scale * eff_scale) > max_pixels:
                eff_scale = min(eff_scale, (max_pixels / float(w * h)) ** 0.5)
        if eff_scale > 1.05:
            resized = cv2.resize(
                rgb_img,
                (max(4, int(round(w * eff_scale))), max(4, int(round(h * eff_scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
            inv_scale = 1.0 / eff_scale
        else:
            resized = rgb_img
            inv_scale = 1.0

        with _quiet_stdout():
            result, _ = self._get_engine()(resized)

        boxes: list[OcrBox] = []
        for item in result or []:
            pts, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            xs = [float(p[0]) * inv_scale for p in pts]
            ys = [float(p[1]) * inv_scale for p in pts]
            boxes.append(OcrBox(min(xs), min(ys), max(xs), max(ys), text, score))
        boxes.sort(key=lambda b: (round(b.yc / 8.0), b.x1))
        return boxes


_MAIN_WINDOW_TITLES = {"微信", "weixin", "wechat"}


def _get_weixin_pids() -> set[int]:
    return {
        p.pid
        for p in psutil.process_iter(["name"])
        if p.info["name"] and p.info["name"].lower() in {"weixin.exe", "wechat.exe"}
    }


def find_weixin_window() -> tuple[int, str]:
    """Return (hwnd, state) where state is 'main', 'login', 'minimized', or 'none'."""
    pids = _get_weixin_pids()
    if not pids:
        return 0, "none"

    visible_main: list[tuple[int, int, int, int, str]] = []
    visible_other: list[tuple[int, int, int, int, str]] = []
    minimized_main: list[int] = []

    def _enum_cb(hwnd: int, _extra: Any) -> None:
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            return
        if pid not in pids:
            return
        cls = win32gui.GetClassName(hwnd)
        if cls not in {"Qt51514QWindowIcon", "WeChatMainWndForPC"}:
            return
        title = win32gui.GetWindowText(hwnd).strip()
        title_low = title.lower()
        is_main_title = title_low in _MAIN_WINDOW_TITLES or cls == "WeChatMainWndForPC"

        vis = bool(win32gui.IsWindowVisible(hwnd))
        iconic = bool(win32gui.IsIconic(hwnd))
        if not vis or iconic:
            if is_main_title:
                minimized_main.append(hwnd)
            return

        l, t, r, b = win32gui.GetWindowRect(hwnd)
        w, h = r - l, b - t
        if w < 180 or h < 180:
            if is_main_title:
                minimized_main.append(hwnd)
            return
        entry = (w * h, w, h, hwnd, title)
        if is_main_title:
            visible_main.append(entry)
        else:
            visible_other.append(entry)

    win32gui.EnumWindows(_enum_cb, None)

    if visible_main:
        visible_main.sort(reverse=True)
        _, w, h, hwnd, _ = visible_main[0]
        if w >= 550 and h >= 420:
            return hwnd, "main"
        return hwnd, "login"

    if minimized_main:
        return minimized_main[0], "minimized"

    if visible_other:
        visible_other.sort(reverse=True)
        _, w, h, hwnd, _ = visible_other[0]
        if w >= 550 and h >= 420:
            return hwnd, "main"
        return hwnd, "login"

    return 0, "none"


def find_standalone_chat_windows() -> list[tuple[int, str]]:
    """Return visible popped-out WeChat standalone chat windows as [(hwnd, title), ...]."""
    pids = _get_weixin_pids()
    if not pids:
        return []

    found: list[tuple[int, int, str]] = []

    def _enum_cb(hwnd: int, _extra: Any) -> None:
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            return
        if pid not in pids:
            return
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        cls = win32gui.GetClassName(hwnd)
        if cls not in {"Qt51514QWindowIcon", "ChatWnd"}:
            return
        title = win32gui.GetWindowText(hwnd).strip()
        if not title or title.lower() in _MAIN_WINDOW_TITLES:
            return
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        w, h = r - l, b - t
        if w < 300 or h < 300:
            return
        found.append((w * h, hwnd, title))

    win32gui.EnumWindows(_enum_cb, None)
    found.sort(reverse=True)
    return [(hwnd, title) for _, hwnd, title in found]


def detect_standalone_layout(rgb: np.ndarray, dpi: int = 96) -> tuple[int, int, int, int, int]:
    """Detect (left, right, header_bottom, input_top, bottom) for a standalone chat window."""
    h, w = rgb.shape[:2]
    scale = max(1.0, dpi / 96.0)
    left = int(10 * scale)
    right = w - int(10 * scale)
    bottom = h - int(10 * scale)

    mid = rgb[:, min(w - 1, int(36 * scale)) : max(int(48 * scale), w - int(36 * scale))]
    header_bottom = int(80 * scale)
    input_top = bottom - int(145 * scale)
    if mid.shape[1] > 20:
        r_lum = mid.mean(axis=(1, 2))
        r_std = mid.std(axis=1).mean(axis=1)
        # Header divider around y = 45..95
        h_lo = min(h - 2, int(42 * scale))
        h_hi = min(h - 2, int(96 * scale))
        for y in range(h_lo, h_hi):
            if abs(float(r_lum[y]) - float(r_lum[y - 1])) > 2.5 and float(r_std[y]) < 4.0:
                header_bottom = y + 1
                break
        # Input divider in lower half
        in_lo = max(header_bottom + int(120 * scale), int(h * 0.45))
        in_hi = max(in_lo + 1, bottom - int(75 * scale))
        bg_lum = float(np.median(r_lum[header_bottom + 10 : min(h, header_bottom + 120)]))
        for y in range(in_hi, in_lo, -1):
            if (
                float(r_std[y]) < 3.5
                and abs(float(r_lum[y]) - bg_lum) > 4.0
                and abs(float(r_lum[y]) - float(r_lum[y - 1])) > 2.5
            ):
                input_top = y
                break
    return left, right, header_bottom, input_top, bottom


def capture_window_rgb(hwnd: int) -> np.ndarray:
    """Capture a window using PrintWindow(PW_RENDERFULLCONTENT=2) as an RGB ndarray."""
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    w, h = r - l, b - t
    if w <= 0 or h <= 0:
        raise WeChatOperationFailed("微信窗口尺寸无效（可能处于最小化状态）。")

    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = None
    save_dc = None
    bmp = None
    try:
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(mfc_dc, w, h)
        save_dc.SelectObject(bmp)
        res = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)
        if not res:
            res = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 0)
        if not res:
            raise WeChatOperationFailed("PrintWindow 抓取微信窗口失败。")
        raw = bmp.GetBitmapBits(True)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
        rgb = np.ascontiguousarray(arr[:, :, :3][:, :, ::-1])
        return rgb
    finally:
        if bmp is not None:
            try:
                win32gui.DeleteObject(bmp.GetHandle())
            except Exception:
                pass
        if save_dc is not None:
            try:
                save_dc.DeleteDC()
            except Exception:
                pass
        if mfc_dc is not None:
            try:
                mfc_dc.DeleteDC()
            except Exception:
                pass
        try:
            win32gui.ReleaseDC(hwnd, hwnd_dc)
        except Exception:
            pass


def detect_layout(rgb: np.ndarray, dpi: int = 96) -> WindowLayout:
    """Dynamically detect sidebar, session list, header, and input box boundaries."""
    h, w = rgb.shape[:2]
    scale = max(1.0, dpi / 96.0)

    y_mid_top = min(h - 1, int(80 * scale))
    y_mid_bot = max(y_mid_top + 10, h - int(60 * scale))
    col_med = np.median(rgb[y_mid_top:y_mid_bot], axis=0).astype(np.int32)
    col_diffs = np.abs(np.diff(col_med, axis=0)).sum(axis=1)

    # Outer drop shadow trim
    left = int(7 * scale)
    for x in range(0, min(25, w // 4)):
        if col_diffs[x] > 12:
            left = x + 1
            break
    right = w - int(7 * scale)
    for x in range(w - 2, max(w - 25, w // 2), -1):
        if col_diffs[x] > 12:
            right = x
            break

    # Sidebar divider (~54..66px from left at 96 DPI), preferring vertically uniform divider columns
    col_std = rgb[y_mid_top:y_mid_bot].std(axis=0).mean(axis=1)
    sb_lo = max(left + int(44 * scale), 30)
    sb_hi = min(left + int(68 * scale), w // 3)
    if sb_hi > sb_lo:
        sb_diffs = col_diffs[sb_lo:sb_hi].astype(np.float32)
        sb_std = np.minimum(col_std[sb_lo:sb_hi], col_std[sb_lo + 1 : sb_hi + 1]).astype(np.float32)
        sb_scores = sb_diffs / (1.0 + sb_std * 0.5)
        sb_idx = sb_lo + int(np.argmax(sb_scores))
        sidebar_right = sb_idx + 1 if col_diffs[sb_idx] > 8 else left + int(60 * scale)
    else:
        sidebar_right = left + int(60 * scale)

    # Session list right divider (~180..420px from sidebar_right), preferring uniform divider columns
    se_lo = min(w - 2, sidebar_right + int(160 * scale))
    se_hi = min(w - 2, max(se_lo + 10, int(w * 0.52)))
    if se_hi > se_lo:
        # Score = color jump penalized by vertical variance (real pane splitters are vertically uniform)
        window_diffs = col_diffs[se_lo:se_hi].astype(np.float32)
        window_std = np.minimum(col_std[se_lo:se_hi], col_std[se_lo + 1 : se_hi + 1]).astype(np.float32)
        scores = window_diffs / (1.0 + window_std * 0.5)
        se_idx = se_lo + int(np.argmax(scores))
        session_right = se_idx + 1 if col_diffs[se_idx] > 8 else sidebar_right + int(240 * scale)
    else:
        session_right = sidebar_right + int(240 * scale)

    # Top edge under shadow (and below Windows titlebar on maximized windows)
    top = int(32 * scale)
    sess_slice = rgb[:, min(w - 1, sidebar_right + int(10 * scale)) : min(w, session_right - int(10 * scale))]
    if sess_slice.shape[1] > 10:
        row_lum = sess_slice.mean(axis=(1, 2))
        row_std = sess_slice.std(axis=1).mean(axis=1)
        top_hits: list[int] = []
        for y in range(2, min(55, h // 4)):
            if abs(float(row_lum[y]) - float(row_lum[y - 1])) > 6.0 and float(row_std[y]) < 4.0:
                top_hits.append(y)
        if top_hits:
            # Maximized Windows 11 frames have an outer border at y~8 and the actual client area below the titlebar at y~40
            client_hits = [y for y in top_hits if y >= int(20 * scale)]
            top = client_hits[0] if client_hits else top_hits[0]
        # Search bar bottom divider (uniform horizontal line below search box)
        search_bottom = top + int(47 * scale)
        lo_y = min(h - 2, top + int(28 * scale))
        hi_y = min(h - 2, top + int(70 * scale))
        for y in range(lo_y, hi_y):
            if abs(float(row_lum[y]) - float(row_lum[y - 1])) > 3.0 and float(row_std[y]) < 3.5:
                search_bottom = y + 1
    else:
        search_bottom = top + int(47 * scale)

    bottom = h - int(10 * scale)
    header_bottom = search_bottom

    # Right pane horizontal dividers (chat header & input box)
    chat_x1 = min(w - 1, session_right + int(16 * scale))
    chat_x2 = max(chat_x1 + 10, right - int(16 * scale))
    right_slice = rgb[:, chat_x1:chat_x2]
    input_top = bottom - int(175 * scale)
    if right_slice.shape[1] > 20:
        r_lum = right_slice.mean(axis=(1, 2))
        r_std = right_slice.std(axis=1).mean(axis=1)
        # Header divider on right pane
        h_lo = min(h - 2, top + int(26 * scale))
        h_hi = min(h - 2, top + int(75 * scale))
        for y in range(h_lo, h_hi):
            if abs(float(r_lum[y]) - float(r_lum[y - 1])) > 2.5 and float(r_std[y]) < 3.5:
                header_bottom = y + 1
                break
        # Input box divider in lower half of right pane
        in_lo = max(header_bottom + int(120 * scale), int(h * 0.45))
        in_hi = max(in_lo + 1, bottom - int(80 * scale))
        bg_lum = float(np.median(r_lum[header_bottom + 10 : min(h, header_bottom + 120)]))
        best_y = None
        for y in range(in_hi, in_lo, -1):
            if float(r_std[y]) < 3.0 and abs(float(r_lum[y]) - bg_lum) > 4.0 and abs(float(r_lum[y]) - float(r_lum[y - 1])) > 3.0:
                best_y = y
                break
        if best_y is not None:
            input_top = best_y

    return WindowLayout(
        width=w,
        height=h,
        dpi=dpi,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        sidebar_right=sidebar_right,
        session_right=session_right,
        search_bottom=search_bottom,
        header_bottom=header_bottom,
        input_top=input_top,
    )


def _get_clipboard_text() -> str:
    win32clipboard.OpenClipboard()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            return str(win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT))
        return ""
    finally:
        win32clipboard.CloseClipboard()


def _set_clipboard_text(text: str) -> None:
    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardText(text, win32con.CF_UNICODETEXT)
    finally:
        win32clipboard.CloseClipboard()


def _bring_to_foreground(hwnd: int) -> None:
    if win32gui.IsIconic(hwnd):
        try:
            flags = win32gui.GetWindowPlacement(hwnd)[0]
        except Exception:
            flags = 0
        cmd = win32con.SW_SHOWMAXIMIZED if (flags & win32con.WPF_RESTORETOMAXIMIZED) else win32con.SW_RESTORE
        win32gui.ShowWindow(hwnd, cmd)
        time.sleep(0.45)
    try:
        fg = win32gui.GetForegroundWindow()
        if fg == hwnd:
            return
        cur_tid = win32api.GetCurrentThreadId()
        fg_tid = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            try:
                win32process.AttachThreadInput(fg_tid, cur_tid, True)
                attached = True
            except Exception:
                attached = False
        try:
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
        finally:
            if attached:
                try:
                    win32process.AttachThreadInput(fg_tid, cur_tid, False)
                except Exception:
                    pass
    except Exception:
        # Alt key nudge helps Windows allow SetForegroundWindow
        try:
            pyautogui.press("alt")
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
    time.sleep(0.25)


def _detect_session_row_bands(sess_rgb: np.ndarray, scale: float) -> list[tuple[int, int]]:
    """Locate session rows by finding avatar vertical spans on the left side of the session list."""
    h, w = sess_rgb.shape[:2]
    if h < 40 or w < 80:
        return []
    av_x1 = int(10 * scale)
    av_x2 = min(w, int(56 * scale))
    av_strip = sess_rgb[:, av_x1:av_x2].astype(np.float32)
    bg = np.median(sess_rgb[:, max(0, w - int(18 * scale)) : w], axis=(0, 1)).astype(np.float32)
    row_diff = np.abs(av_strip - bg).mean(axis=(1, 2))
    active = row_diff > 10.0

    bands: list[tuple[int, int]] = []
    start: Optional[int] = None
    min_h = int(24 * scale)
    pad = int(10 * scale)
    for y, is_on in enumerate(active):
        if is_on and start is None:
            start = y
        elif not is_on and start is not None:
            if y - start >= min_h:
                bands.append((max(0, start - pad), min(h, y + pad)))
            start = None
    if start is not None and h - start >= min_h:
        bands.append((max(0, start - pad), h))

    # Split overly tall merged bands (e.g. selected row highlight touching adjacent avatar)
    row_pitch = int(64 * scale)
    refined: list[tuple[int, int]] = []
    for y1, y2 in bands:
        span = y2 - y1
        if span > int(row_pitch * 1.65):
            count = max(2, int(round(span / row_pitch)))
            step = span / count
            for i in range(count):
                refined.append((int(y1 + i * step), int(y1 + (i + 1) * step)))
        else:
            refined.append((y1, y2))
    return refined


def _row_has_unread_red_dot(sess_rgb: np.ndarray, y1: int, y2: int, scale: float) -> bool:
    h, w = sess_rgb.shape[:2]
    patch = sess_rgb[max(0, y1) : min(h, y2), 0 : min(w, int(68 * scale))]
    if patch.size == 0:
        return False
    r = patch[:, :, 0].astype(np.int32)
    g = patch[:, :, 1].astype(np.int32)
    b = patch[:, :, 2].astype(np.int32)
    red_mask = (r > 195) & (g < 95) & (b < 95) & ((r - g) > 110)
    return int(red_mask.sum()) >= max(10, int(12 * scale * scale))


def parse_session_rows(
    sess_rgb: np.ndarray,
    boxes: Sequence[OcrBox],
    scale: float,
) -> list[dict[str, Any]]:
    """Parse OCR boxes in the session pane into structured session entries."""
    h, w = sess_rgb.shape[:2]
    bands = _detect_session_row_bands(sess_rgb, scale)
    if not bands:
        # Fallback: cluster OCR boxes into ~64px rows
        row_pitch = max(48, int(64 * scale))
        bands = [(y, min(h, y + row_pitch)) for y in range(0, h, row_pitch)]

    text_left_min = int(48 * scale)
    time_x_min = w * 0.62
    sessions: list[dict[str, Any]] = []

    for y1, y2 in bands:
        row_boxes = [b for b in boxes if y1 <= b.yc <= y2 and b.x2 > text_left_min]
        if not row_boxes:
            continue
        mid_y = (y1 + y2) / 2.0
        top_boxes = sorted([b for b in row_boxes if b.yc <= mid_y + 4 * scale], key=lambda b: b.x1)
        bot_boxes = sorted([b for b in row_boxes if b.yc > mid_y + 4 * scale], key=lambda b: b.x1)

        if not top_boxes:
            top_boxes = sorted(row_boxes, key=lambda b: b.x1)
            bot_boxes = []

        last_time = ""
        name_parts: list[str] = []
        for idx, b in enumerate(top_boxes):
            if idx == len(top_boxes) - 1 and b.x1 >= time_x_min and _is_time_text(b.text):
                last_time = b.text
            elif b.x1 >= w * 0.72 and _is_time_text(b.text):
                last_time = b.text
            else:
                name_parts.append(b.text)

        name = " ".join(name_parts).strip()
        if not name:
            continue
        last_message = " ".join(b.text for b in bot_boxes).strip()
        has_unread = _row_has_unread_red_dot(sess_rgb, y1, y2, scale)
        sessions.append(
            {
                "name": name,
                "last_time": last_time,
                "last_message": last_message,
                "unread": has_unread,
                "y_center": (y1 + y2) / 2.0,
            }
        )
    return sessions


def _is_green_self_bubble(chat_rgb: np.ndarray, box: OcrBox) -> bool:
    h, w = chat_rgb.shape[:2]
    x1 = max(0, int(box.x1) - 6)
    y1 = max(0, int(box.y1) - 6)
    x2 = min(w, int(box.x2) + 6)
    y2 = min(h, int(box.y2) + 6)
    patch = chat_rgb[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    r = patch[:, :, 0].astype(np.int32)
    g = patch[:, :, 1].astype(np.int32)
    b = patch[:, :, 2].astype(np.int32)
    # Light-mode green (~149,236,105) or dark-mode green (~42,165,86 / ~60,180,100)
    green_mask = (g > r + 25) & (g > b + 20) & (g > 90)
    return float(green_mask.mean()) > 0.18


def parse_chat_viewport(
    chat_rgb: np.ndarray,
    boxes: Sequence[OcrBox],
    *,
    scale: float,
    friend: str,
    group_members: Optional[Sequence[str]] = None,
    now: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    """Convert OCR boxes in the chat message viewport into ordered message dicts."""
    if not boxes:
        return []
    h, w = chat_rgb.shape[:2]
    now = now or datetime.now()
    member_set = {m.strip() for m in (group_members or []) if m and m.strip()}

    # Group boxes into visual lines by y coordinate
    sorted_boxes = sorted(boxes, key=lambda b: (b.yc, b.x1))
    lines: list[list[OcrBox]] = []
    line_tol = max(10.0, 12.0 * scale)
    for b in sorted_boxes:
        if lines and abs(b.yc - lines[-1][0].yc) <= line_tol:
            lines[-1].append(b)
        else:
            lines.append([b])

    current_time_str = ""
    current_time_dt: Optional[datetime] = None
    pending_sender: Optional[str] = None
    raw_items: list[dict[str, Any]] = []

    for line in lines:
        line.sort(key=lambda b: b.x1)
        text = " ".join(b.text for b in line).strip()
        if not text:
            continue
        lx1 = min(b.x1 for b in line)
        lx2 = max(b.x2 for b in line)
        ly1 = min(b.y1 for b in line)
        ly2 = max(b.y2 for b in line)
        lxc = (lx1 + lx2) / 2.0

        # Centered timestamp pill
        if abs(lxc - w / 2.0) < w * 0.16 and _is_time_text(text):
            current_time_str = text
            current_time_dt = parse_wechat_datetime(text, now=now)
            pending_sender = None
            continue

        # Determine speaker side: green bubble OR strongly right-aligned
        merged_box = OcrBox(lx1, ly1, lx2, ly2, text, 1.0)
        is_self = _is_green_self_bubble(chat_rgb, merged_box) or (lx1 > w * 0.45 and lx2 > w * 0.78)

        # In group chats, a short standalone left-aligned line matching a known member
        if not is_self and member_set and text in member_set:
            pending_sender = text
            continue

        sender = "我" if is_self else (pending_sender or friend)

        # Merge wrapped multi-line bubbles of the same sender
        if (
            raw_items
            and raw_items[-1]["_side"] == ("self" if is_self else "other")
            and raw_items[-1]["消息发送人"] == sender
            and raw_items[-1]["消息发送时间"] == current_time_str
            and (ly1 - raw_items[-1]["_y2"]) <= 18.0 * scale
        ):
            raw_items[-1]["消息内容"] += "\n" + text
            raw_items[-1]["_y2"] = ly2
        else:
            raw_items.append(
                {
                    "消息发送人": sender,
                    "消息发送时间": current_time_str,
                    "消息类型": "文本",
                    "消息内容": text,
                    "时间ISO": current_time_dt.isoformat(timespec="minutes") if current_time_dt else None,
                    "_side": "self" if is_self else "other",
                    "_y2": ly2,
                }
            )
            pending_sender = None

    return [
        {k: v for k, v in item.items() if not k.startswith("_")}
        for item in raw_items
    ]


def merge_overlapping_messages(older_page: list[dict[str, Any]], newer_acc: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepend an older scrolled page before accumulated newer messages, removing overlap."""
    if not older_page:
        return newer_acc
    if not newer_acc:
        return list(older_page)

    def _sig(m: dict[str, Any]) -> tuple[str, str]:
        return (str(m.get("消息发送人", "")), _normalize_text(str(m.get("消息内容", ""))))

    old_sigs = [_sig(m) for m in older_page]
    new_sigs = [_sig(m) for m in newer_acc]

    max_k = min(len(old_sigs), len(new_sigs))
    overlap = 0
    for k in range(max_k, 0, -1):
        if old_sigs[-k:] == new_sigs[:k]:
            overlap = k
            break

    if overlap == 0:
        # Partial match fallback: if last item of older matches within first 3 of newer
        for idx in range(min(3, len(new_sigs))):
            if old_sigs[-1] == new_sigs[idx]:
                return list(older_page[:-1]) + list(newer_acc[idx:])

    return list(older_page[: len(older_page) - overlap]) + list(newer_acc)


class WeChatVisionClient:
    """Drop-in WeChat 4.2+ client powered by PrintWindow + RapidOCR + guarded UI."""

    def __init__(
        self,
        *,
        ocr_engine: Optional[Any] = None,
        capture_fn: Optional[Callable[[int], np.ndarray]] = None,
        find_window_fn: Optional[Callable[[], tuple[int, str]]] = None,
        ui_ops: Optional[Any] = None,
    ) -> None:
        self._ocr = ocr_engine or _RapidOcrEngine()
        self._capture_fn = capture_fn or capture_window_rgb
        self._find_window_fn = find_window_fn or find_weixin_window
        self._ui = ui_ops
        self._lock = threading.RLock()

    def _require_main_window(self) -> tuple[int, np.ndarray, WindowLayout]:
        hwnd, state = self._find_window_fn()
        if state == "none" or not hwnd:
            raise WeChatUnavailable(
                "未检测到正在运行的微信桌面版主窗口。",
                hint="请先打开并登录 Windows 电脑版微信，再重试。",
            )
        if state == "login":
            raise WeChatUnavailable(
                "检测到微信正停留在登录界面，尚未登录。",
                hint="请先在微信窗口完成登录，再重试。",
            )
        if state == "minimized":
            raise WeChatUnavailable(
                "检测到微信主窗口已最小化或隐藏到系统托盘。",
                hint="请点击任务栏/托盘恢复微信主窗口（保持未最小化），或将目标联系人聊天窗口独立弹出。",
            )
        rgb = self._capture_fn(hwnd)
        try:
            dpi = int(ctypes.windll.user32.GetDpiForWindow(hwnd)) or 96
        except Exception:
            dpi = 96
        layout = detect_layout(rgb, dpi=dpi)
        return hwnd, rgb, layout

    def _window_to_screen(self, hwnd: int, rel_x: float, rel_y: float) -> tuple[int, int]:
        l, t, _, _ = win32gui.GetWindowRect(hwnd)
        return int(round(l + rel_x)), int(round(t + rel_y))

    def _click_rel(self, hwnd: int, rel_x: float, rel_y: float) -> None:
        sx, sy = self._window_to_screen(hwnd, rel_x, rel_y)
        if self._ui is not None:
            self._ui.click(sx, sy)
        else:
            pyautogui.click(sx, sy)

    def _hotkey(self, *keys: str) -> None:
        if self._ui is not None:
            self._ui.hotkey(*keys)
        else:
            pyautogui.hotkey(*keys)

    def _press(self, key: str) -> None:
        if self._ui is not None:
            self._ui.press(key)
        else:
            pyautogui.press(key)

    def _scroll_at_rel(self, hwnd: int, rel_x: float, rel_y: float, delta: int) -> None:
        sx, sy = self._window_to_screen(hwnd, rel_x, rel_y)
        if self._ui is not None:
            self._ui.scroll(sx, sy, delta)
        else:
            pyautogui.moveTo(sx, sy)
            win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)

    def _get_clip(self) -> str:
        if self._ui is not None:
            return str(self._ui.get_clipboard())
        return _get_clipboard_text()

    def _set_clip(self, text: str) -> None:
        if self._ui is not None:
            self._ui.set_clipboard(text)
        else:
            _set_clipboard_text(text)

    def _foreground_hwnd(self) -> int:
        if self._ui is not None:
            return int(self._ui.get_foreground_window())
        return int(win32gui.GetForegroundWindow())

    def _focus_window(self, hwnd: int) -> None:
        if self._ui is not None:
            self._ui.focus(hwnd)
        else:
            _bring_to_foreground(hwnd)

    def _verify_chat_header(self, hwnd: int, layout: WindowLayout, expected_name: str) -> str:
        rgb = self._capture_fn(hwnd)
        s = layout.scale
        header_x1 = layout.session_right + int(4 * s)
        header_x2 = min(layout.right - int(48 * s), layout.session_right + int(360 * s))
        header_crop = rgb[
            layout.top : layout.header_bottom,
            header_x1 : max(header_x1 + int(40 * s), header_x2),
        ]
        if header_crop.size > 0:
            pad = int(20 * s)
            bg = tuple(int(v) for v in header_crop[0, -1])
            header_crop = cv2.copyMakeBorder(header_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)
        boxes = self._ocr.recognize(header_crop, upscale=2.0)
        title = " ".join(b.text for b in boxes).strip()
        if not _matches_chat_title(title, expected_name):
            raise WeChatOperationFailed(
                f"当前打开的聊天标题「{title or '未知'}」与目标「{expected_name}」不一致，已停止操作。",
                hint="请确认微信备注或群名完全准确，且没有被弹窗遮挡。",
            )
        return title

    def _open_chat_by_search(self, hwnd: int, layout: WindowLayout, to_user: str) -> tuple[WindowLayout, str]:
        """Search to_user via Ctrl+F, verify unique exact match, open chat, and verify header."""
        target = _normalize_text(to_user)
        if not target:
            raise ValueError("to_user 不能为空")

        self._focus_window(hwnd)
        if self._foreground_hwnd() != hwnd:
            raise WeChatOperationFailed("无法将微信窗口切换到前台，已停止操作。")

        s = layout.scale
        # Click search box and use Ctrl+F
        self._click_rel(hwnd, layout.sidebar_right + 90 * s, layout.top + 22 * s)
        time.sleep(0.15)
        self._hotkey("ctrl", "f")
        time.sleep(0.2)
        self._hotkey("ctrl", "a")
        self._set_clip(target)
        self._hotkey("ctrl", "v")
        time.sleep(0.85)

        rgb = self._capture_fn(hwnd)
        layout = detect_layout(rgb, dpi=layout.dpi)
        sess_crop = rgb[
            layout.search_bottom : layout.bottom,
            layout.sidebar_right : layout.session_right,
        ]
        boxes = self._ocr.recognize(sess_crop, upscale=2.0)

        # Find exact matches above the "聊天记录" section
        stop_y: Optional[float] = None
        for b in boxes:
            norm = _normalize_text(b.text)
            if norm in _SEARCH_STOP_HEADERS:
                stop_y = b.y1
                break

        exact_hits: list[OcrBox] = []
        for b in boxes:
            if stop_y is not None and b.yc >= stop_y:
                continue
            norm = _normalize_text(b.text)
            if norm in _SEARCH_SKIP_HEADERS:
                continue
            if _matches_chat_title(norm, target):
                # Avoid counting wrapped duplicate line from same row
                if not exact_hits or abs(b.yc - exact_hits[-1].yc) > 28 * s:
                    exact_hits.append(b)

        if len(exact_hits) == 0:
            self._press("esc")
            raise WeChatOperationFailed(
                f"搜索结果中未找到与「{target}」完全匹配的联系人或群聊。",
                hint="请确认提供的是完整的微信备注或群名。",
            )
        if len(exact_hits) > 1:
            self._press("esc")
            raise WeChatOperationFailed(
                f"搜索结果中存在 {len(exact_hits)} 个与「{target}」重名的对象，已停止操作。",
                hint="请先在微信中区分备注名，避免误读或误发。",
            )

        hit = exact_hits[0]
        click_x = layout.sidebar_right + min(hit.xc, (layout.session_right - layout.sidebar_right) * 0.65)
        click_y = layout.search_bottom + hit.yc
        self._click_rel(hwnd, click_x, click_y)
        time.sleep(0.6)

        rgb_after = self._capture_fn(hwnd)
        layout_after = detect_layout(rgb_after, dpi=layout.dpi)
        header_title = self._verify_chat_header(hwnd, layout_after, target)
        return layout_after, header_title

    def get_recent_sessions(self, recent: str = "Today", *, chat_only: bool = False) -> dict[str, Any]:
        aliases = {
            "today": "Today", "今天": "Today",
            "yesterday": "Yesterday", "昨天": "Yesterday",
            "week": "Week", "本周": "Week", "最近一周": "Week",
            "month": "Month", "本月": "Month", "最近一月": "Month",
            "year": "Year", "今年": "Year",
        }
        norm_recent = aliases.get(str(recent or "Today").strip().lower(), str(recent or "Today").strip())
        if norm_recent not in {"Today", "Yesterday", "Week", "Month", "Year"}:
            norm_recent = "Today"

        with self._lock:
            hwnd, rgb, layout = self._require_main_window()
            sess_crop = rgb[
                layout.search_bottom : layout.bottom,
                layout.sidebar_right : layout.session_right,
            ]
            boxes = self._ocr.recognize(sess_crop, upscale=2.0)
            rows = parse_session_rows(sess_crop, boxes, layout.scale)

        today = date.today()
        items: list[dict[str, Any]] = []
        for row in rows:
            if chat_only and not row["last_message"]:
                continue
            sday = _parse_session_date(row["last_time"])
            if not _within_recent_window(sday, norm_recent, today=today):
                continue
            items.append(
                {
                    "name": row["name"],
                    "last_time": row["last_time"],
                    "last_message": row["last_message"],
                    "unread": row["unread"],
                }
            )

        return {
            "status": "success",
            "backend": "vision-ocr",
            "recent": norm_recent,
            "count": len(items),
            "sessions": items,
            "note": "仅基于当前微信可见会话列表 OCR 识别，未自动滚动或保存记录。",
        }

    def check_new_messages(self) -> dict[str, Any]:
        with self._lock:
            hwnd, rgb, layout = self._require_main_window()
            sess_crop = rgb[
                layout.search_bottom : layout.bottom,
                layout.sidebar_right : layout.session_right,
            ]
            boxes = self._ocr.recognize(sess_crop, upscale=2.0)
            rows = parse_session_rows(sess_crop, boxes, layout.scale)

        unread: dict[str, Any] = {}
        for row in rows:
            if row["unread"]:
                unread[row["name"]] = {
                    "last_time": row["last_time"],
                    "last_message": row["last_message"],
                    "unread": True,
                }
        return {
            "status": "success",
            "backend": "vision-ocr",
            "count": len(unread),
            "sessions": unread,
            "note": "基于当前可见会话列表红点检测与 OCR 识别。",
        }

    def get_chat_history(
        self,
        friend: str,
        target_date: Any,
        *,
        max_messages: Optional[int] = None,
        save_json: bool = False,
        folder_path: Optional[str] = None,
        search_pages: Optional[int] = None,
        group_members: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        target = parse_target_date(target_date)
        max_pages = max(4, min(30, int((max_messages or 200) / 15) + 4))

        with self._lock:
            hwnd, _, layout = self._require_main_window()
            layout, header_title = self._open_chat_by_search(hwnd, layout, friend)
            s = layout.scale

            accumulated: list[dict[str, Any]] = []
            prev_fp: Optional[bytes] = None
            reached_before_target = False
            reached_top = False
            pages_scanned = 0

            for page_idx in range(max_pages):
                rgb = self._capture_fn(hwnd)
                chat_crop = rgb[
                    layout.header_bottom + int(4 * s) : max(layout.header_bottom + int(40 * s), layout.input_top - int(4 * s)),
                    layout.session_right + int(8 * s) : max(layout.session_right + int(40 * s), layout.right - int(12 * s)),
                ]
                fp = cv2.resize(chat_crop, (32, 32)).tobytes()
                if prev_fp is not None and fp == prev_fp:
                    reached_top = True
                    break
                prev_fp = fp
                pages_scanned += 1

                boxes = self._ocr.recognize(chat_crop, upscale=2.0)
                page_msgs = parse_chat_viewport(
                    chat_crop,
                    boxes,
                    scale=s,
                    friend=friend,
                    group_members=group_members,
                )
                accumulated = merge_overlapping_messages(page_msgs, accumulated)

                # Check earliest parsed timestamp on this page
                page_dates = [
                    datetime.fromisoformat(m["时间ISO"]).date()
                    for m in page_msgs
                    if m.get("时间ISO")
                ]
                if page_dates and min(page_dates) < target:
                    reached_before_target = True
                    break

                if page_idx < max_pages - 1:
                    cx = (layout.session_right + layout.right) / 2.0
                    cy = (layout.header_bottom + layout.input_top) / 2.0
                    self._scroll_at_rel(hwnd, cx, cy, 480)
                    time.sleep(0.45)

        # Backfill missing timestamps inside the accumulated sequence using the nearest preceding timestamp
        last_t = ""
        last_iso: Optional[str] = None
        for m in accumulated:
            if m.get("消息发送时间"):
                last_t = m["消息发送时间"]
                last_iso = m.get("时间ISO")
            elif last_t:
                m["消息发送时间"] = last_t
                m["时间ISO"] = last_iso

        matched: list[dict[str, Any]] = []
        parsed_dates: list[str] = []
        for m in accumulated:
            iso = m.get("时间ISO")
            if iso:
                d = datetime.fromisoformat(iso).date()
                parsed_dates.append(iso)
                if d == target:
                    matched.append(m)
            elif target == date.today() and not parsed_dates:
                # If no timestamp pill was visible at all on today's chat, include with unknown time note
                matched.append(m)

        records = [
            {
                "index": idx,
                "发送者": rec.get("消息发送人"),
                "时间": rec.get("消息发送时间") or "未知",
                "消息": rec.get("消息内容"),
                "类型": rec.get("消息类型", "文本"),
                "时间ISO": rec.get("时间ISO"),
            }
            for idx, rec in enumerate(matched)
        ]

        coverage_parts = [f"共扫描 {pages_scanned} 屏（视觉 OCR）"]
        if parsed_dates:
            coverage_parts.append(f"已识别时间范围 {min(parsed_dates)} 至 {max(parsed_dates)}")
        if reached_top:
            coverage_parts.append("已到达可见聊天顶部")
        elif not reached_before_target:
            coverage_parts.append("已达最大翻页上限，更早记录可能被截断")

        payload: dict[str, Any] = {
            "status": "success",
            "backend": "vision-ocr",
            "to_user": friend,
            "verified_title": header_title,
            "target_date": target.isoformat(),
            "count": len(records),
            "scanned_messages": len(accumulated),
            "records": records,
            "note": "；".join(coverage_parts) + "。",
        }

        if save_json:
            folder = Path(folder_path).expanduser().resolve() if folder_path else (Path.home() / "wechat-mcp" / "chat_history")
            folder.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", friend).strip(" .") or "chat"
            out_path = folder / f"与{safe_name}的{target.isoformat()}聊天记录.json"
            out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            payload["saved_path"] = str(out_path)

        return payload

    def _pick_unobstructed_point(
        self,
        hwnd: int,
        candidates: Sequence[tuple[float, float]],
    ) -> tuple[float, float]:
        """Pick the first candidate window-relative point not covered by an IME/overlay window."""
        if self._ui is not None:
            return candidates[0]
        for rx, ry in candidates:
            sx, sy = self._window_to_screen(hwnd, rx, ry)
            try:
                wpt = win32gui.WindowFromPoint((sx, sy))
                top = win32gui.GetAncestor(wpt, win32con.GA_ROOT) if wpt else 0
                if wpt == hwnd or top == hwnd:
                    return rx, ry
            except Exception:
                continue
        return candidates[0]

    def _find_send_button_rel(
        self,
        hwnd: int,
        x_left: int,
        x_right: int,
        y_top: int,
        y_bottom: int,
        scale: float,
    ) -> Optional[tuple[float, float]]:
        """Locate the Send/发送 button in the bottom-right corner of the input area."""
        rgb = self._capture_fn(hwnd)
        h, w = rgb.shape[:2]
        by1 = max(y_top, y_bottom - int(72 * scale))
        by2 = min(h, y_bottom)
        bx1 = max(x_left, x_right - int(220 * scale))
        bx2 = min(w, x_right)
        if by2 - by1 < 16 or bx2 - bx1 < 30:
            return None
        patch = rgb[by1:by2, bx1:bx2]
        # 1. Active Send button in WeChat 4.2 turns bright green when text is present
        r = patch[:, :, 0].astype(np.int32)
        g = patch[:, :, 1].astype(np.int32)
        b = patch[:, :, 2].astype(np.int32)
        gmask = (g > r + 25) & (g > b + 20) & (g > 90)
        ys, xs = np.where(gmask)
        if len(ys) >= int(80 * scale * scale):
            return float(bx1 + xs.mean()), float(by1 + ys.mean())
        # 2. Fallback: OCR for "Send" / "发送"
        boxes = self._ocr.recognize(patch, upscale=2.0)
        for box in boxes:
            norm = _normalize_text(box.text).lower()
            if norm in {"send", "send(s)", "发送", "发送(s)", "发送（s）"} or "send" in norm or "发送" in norm:
                return float(bx1 + box.xc), float(by1 + box.yc)
        return None

    def _trigger_real_send(
        self,
        hwnd: int,
        expected_norm: str,
        x_left: int,
        x_right: int,
        y_top: int,
        y_bottom: int,
        scale: float,
    ) -> None:
        """Click the Send/发送 button (works in English/Chinese UI and any Enter/Ctrl+Enter setting)."""
        # Deselect pasted text first so Enter/Ctrl+Enter can never wipe selection
        self._press("right")
        time.sleep(0.08)

        btn = self._find_send_button_rel(hwnd, x_left, x_right, y_top, y_bottom, scale)
        if btn is not None:
            self._click_rel(hwnd, btn[0], btn[1])
            time.sleep(0.3)
            # Check if input cleared
            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.12)
            rem = self._get_clip().replace("\r\n", "\n")
            if rem == _EMPTY_SENTINEL or rem.strip() == "":
                return
            self._press("right")
            time.sleep(0.05)

        # Fallback: try Alt+S, then Enter, then Ctrl+Enter (only if text is still unsent)
        for action in (("hotkey", ("alt", "s")), ("press", ("enter",)), ("hotkey", ("ctrl", "enter"))):
            if action[0] == "hotkey":
                self._hotkey(*action[1])
            else:
                self._press(action[1][0])
            time.sleep(0.25)
            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.12)
            rem = self._get_clip().replace("\r\n", "\n")
            if rem == _EMPTY_SENTINEL or rem.strip() == "":
                return
            self._press("right")
            time.sleep(0.05)

        raise WeChatOperationFailed("已粘贴正文但触发发送后输入框仍未清空，请检查微信发送快捷键设置。")

    def send_messages(
        self,
        friend: str,
        messages: Sequence[str],
        *,
        delay: Optional[float] = None,
        search_pages: Optional[int] = None,
        skip_search_if_open: bool = False,
    ) -> dict[str, Any]:
        texts = [str(m).strip() for m in messages if str(m).strip()]
        if not texts:
            raise ValueError("message 不能为空")
        if len(texts) != 1:
            raise WeChatOperationFailed("出于安全策略，单次仅允许发送一条消息。")
        text = texts[0]

        with self._lock:
            hwnd, _, layout = self._require_main_window()
            header_title: Optional[str] = None
            if skip_search_if_open:
                self._focus_window(hwnd)
                if self._foreground_hwnd() == hwnd:
                    try:
                        header_title = self._verify_chat_header(hwnd, layout, friend)
                    except WeChatOperationFailed:
                        header_title = None
            if header_title is None:
                layout, header_title = self._open_chat_by_search(hwnd, layout, friend)
            if self._foreground_hwnd() != hwnd:
                raise WeChatOperationFailed("微信窗口不在前台，已停止发送。")

            s = layout.scale
            input_w = max(int(120 * s), layout.right - layout.session_right)
            input_y = min(layout.bottom - int(55 * s), layout.input_top + int(48 * s))
            input_x, input_y = self._pick_unobstructed_point(
                hwnd,
                [
                    (layout.session_right + input_w * 0.55, input_y),
                    (layout.session_right + input_w * 0.72, input_y),
                    (layout.session_right + input_w * 0.35, input_y),
                    (layout.session_right + int(80 * s), input_y),
                ],
            )
            self._click_rel(hwnd, input_x, input_y)
            time.sleep(0.18)

            # 1. Check for existing draft without overwriting it
            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.15)
            existing = self._get_clip()
            if existing != _EMPTY_SENTINEL and existing.strip() != "":
                raise WeChatOperationFailed("检测到聊天输入框已有草稿，已停止发送。")

            # 2. Paste message and verify pasted content exactly matches
            self._set_clip(text)
            self._hotkey("ctrl", "v")
            time.sleep(0.2)

            if self._foreground_hwnd() != hwnd:
                raise WeChatOperationFailed("粘贴后微信失去焦点，已停止发送。")

            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.15)
            pasted = self._get_clip().replace("\r\n", "\n")
            expected_norm = text.replace("\r\n", "\n")
            if pasted != expected_norm:
                raise WeChatOperationFailed("输入框粘贴内容与待发送正文不一致，已停止发送。")

            # 3. Single send attempt
            if self._ui is not None:
                self._hotkey("alt", "s")
            else:
                self._trigger_real_send(
                    hwnd,
                    expected_norm,
                    layout.session_right,
                    layout.right,
                    layout.input_top,
                    layout.bottom,
                    s,
                )
            if delay and delay > 0:
                time.sleep(min(float(delay), 2.0))

        return {
            "status": "success",
            "backend": "vision-ocr",
            "to_user": friend,
            "verified_title": header_title,
            "sent_count": 1,
            "messages": [text],
            "note": "已尝试发送。工具返回成功仅代表已尝试发送，不能据此声称对方已收到。",
        }

    def send_message_to_standalone_window(
        self,
        hwnd: int,
        expected_title: str,
        message: str,
        *,
        delay: Optional[float] = None,
    ) -> dict[str, Any]:
        """Send a single message directly to a popped-out standalone WeChat chat window."""
        text = str(message).strip()
        if not text:
            raise ValueError("message 不能为空")

        with self._lock:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                raise WeChatUnavailable(f"独立聊天窗口「{expected_title}」不可见或已最小化。")

            actual_title = win32gui.GetWindowText(hwnd).strip()
            if not _matches_chat_title(actual_title, expected_title):
                raise WeChatOperationFailed(
                    f"独立聊天窗口标题「{actual_title or '未知'}」与目标「{expected_title}」不一致，已停止发送。"
                )

            rgb = self._capture_fn(hwnd)
            try:
                dpi = int(ctypes.windll.user32.GetDpiForWindow(hwnd)) or 96
            except Exception:
                dpi = 96
            left, right, _, input_top, bottom = detect_standalone_layout(rgb, dpi=dpi)
            s = max(1.0, dpi / 96.0)

            self._focus_window(hwnd)
            if self._foreground_hwnd() != hwnd:
                raise WeChatOperationFailed("无法将独立聊天窗口切换到前台，已停止发送。")

            input_w = max(int(120 * s), right - left)
            input_y = min(bottom - int(55 * s), input_top + int(48 * s))
            input_x, input_y = self._pick_unobstructed_point(
                hwnd,
                [
                    (left + input_w * 0.55, input_y),
                    (left + input_w * 0.72, input_y),
                    (left + input_w * 0.35, input_y),
                ],
            )
            self._click_rel(hwnd, input_x, input_y)
            time.sleep(0.18)

            # 1. Check for existing draft without overwriting it
            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.15)
            existing = self._get_clip()
            if existing != _EMPTY_SENTINEL and existing.strip() != "":
                raise WeChatOperationFailed("检测到独立聊天窗口输入框已有草稿，已停止发送。")

            # 2. Paste and verify pasted content
            self._set_clip(text)
            self._hotkey("ctrl", "v")
            time.sleep(0.2)

            if self._foreground_hwnd() != hwnd:
                raise WeChatOperationFailed("粘贴后独立聊天窗口失去焦点，已停止发送。")

            self._set_clip(_EMPTY_SENTINEL)
            self._hotkey("ctrl", "a")
            self._hotkey("ctrl", "c")
            time.sleep(0.15)
            pasted = self._get_clip().replace("\r\n", "\n")
            if pasted != text.replace("\r\n", "\n"):
                raise WeChatOperationFailed("独立聊天窗口粘贴内容与待发送正文不一致，已停止发送。")

            # 3. Single send attempt
            if self._ui is not None:
                self._hotkey("alt", "s")
            else:
                self._trigger_real_send(
                    hwnd,
                    text.replace("\r\n", "\n"),
                    left,
                    right,
                    input_top,
                    bottom,
                    s,
                )
            if delay and delay > 0:
                time.sleep(min(float(delay), 2.0))

        return {
            "status": "success",
            "backend": "vision-ocr-standalone",
            "to_user": actual_title,
            "verified_title": actual_title,
            "sent_count": 1,
            "messages": [text],
            "note": "已尝试在独立聊天窗口发送。工具返回成功仅代表已尝试发送，不能据此声称对方已收到。",
        }


def _ok(payload: dict[str, Any]) -> str:
    payload.setdefault("status", "success")
    return json.dumps(_jsonable(payload), ensure_ascii=False, indent=2)


def _error(exc: BaseException) -> str:
    if isinstance(exc, WeChatVisionError):
        payload = exc.to_dict()
        log.warning("工具执行失败: %s", exc.message)
    else:
        payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc) or type(exc).__name__,
        }
        log.exception("工具执行异常")
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _guard(func: Callable[..., dict[str, Any]]) -> Callable[..., str]:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return _ok(func(*args, **kwargs))
        except Exception as exc:
            return _error(exc)

    wrapper.__annotations__ = {**getattr(func, "__annotations__", {}), "return": str}
    try:
        wrapper.__signature__ = inspect.signature(func).replace(return_annotation=str)
    except (TypeError, ValueError):
        pass
    return wrapper


def build_server(*, client: Optional[WeChatVisionClient] = None) -> Any:
    wechat = client or WeChatVisionClient()
    kwargs: dict[str, Any] = {"name": SERVER_NAME, "instructions": INSTRUCTIONS}
    if _SDK_MAJOR >= 2:
        kwargs["version"] = __version__
    mcp = _ServerClass(**kwargs)

    @mcp.tool(name="wechat_get_recent_sessions")
    @_guard
    def wechat_get_recent_sessions(
        recent: Annotated[str, Field(description="Today | Yesterday | Week | Month | Year，也支持中文如 今天/本周")] = "Today",
        chat_only: Annotated[bool, Field(description="是否只返回有消息预览的会话")] = False,
    ) -> dict[str, Any]:
        """获取当前微信会话列表中的最近会话（名称、最后一条消息与时间）。"""
        return wechat.get_recent_sessions(recent=recent, chat_only=bool(chat_only))

    @mcp.tool(name="wechat_check_new_messages")
    @_guard
    def wechat_check_new_messages() -> dict[str, Any]:
        """检查当前微信会话列表中的未读红点消息，返回有未读的会话及预览。"""
        return wechat.check_new_messages()

    @mcp.tool(name="wechat_get_chat_history")
    @_guard
    def wechat_get_chat_history(
        to_user: Annotated[str, Field(description="好友或群聊的完整备注/群名")],
        target_date: Annotated[str, Field(description="目标日期，如 今天、昨天、2026-12-22、26/12/22")],
        max_messages: Annotated[Optional[int], Field(description="最大回溯消息规模（影响翻页上限）")] = None,
        save_json: Annotated[bool, Field(description="是否保存为 JSON 文件，默认 False")] = False,
        folder_path: Annotated[str, Field(description="保存目录（仅 save_json=True 时使用）")] = "",
        search_pages: Annotated[Optional[int], Field(description="兼容参数（视觉方案固定使用搜索框精确定位）")] = None,
        group_members: Annotated[Optional[list[str]], Field(description="群成员昵称列表，可帮助识别群聊发送人")] = None,
    ) -> dict[str, Any]:
        """获取指定好友或群聊在某一天的聊天记录（通过 PrintWindow + 本地 RapidOCR）。"""
        return wechat.get_chat_history(
            friend=str(to_user).strip(),
            target_date=target_date,
            max_messages=max_messages,
            save_json=bool(save_json),
            folder_path=folder_path or None,
            search_pages=search_pages,
            group_members=group_members,
        )

    @mcp.tool(name="wechat_send_message")
    @_guard
    def wechat_send_message(
        to_user: Annotated[str, Field(description="好友或群聊的完整备注/群名")],
        message: Annotated[str, Field(description="经用户明确确认的最终正文")],
        delay: Annotated[Optional[float], Field(description="发送后等待秒数")] = None,
        search_pages: Annotated[Optional[int], Field(description="兼容参数")] = None,
    ) -> dict[str, Any]:
        """向单个微信好友或群聊发送一条消息（内置重名、标题核对、已有草稿、粘贴一致性拦截）。"""
        return wechat.send_messages(
            str(to_user).strip(),
            [str(message).strip()],
            delay=delay,
            search_pages=search_pages,
        )

    @mcp.resource("wechat://server/info")
    def wechat_server_info() -> str:
        """本服务器的版本与后端信息。"""
        return json.dumps(
            {
                "name": SERVER_NAME,
                "version": __version__,
                "backend": "vision-ocr",
                "sdk_major": _SDK_MAJOR,
                "python": sys.version.split()[0],
            },
            ensure_ascii=False,
            indent=2,
        )

    return mcp


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="wechat-vision-mcp", description="微信 4.2+ 视觉 OCR MCP 服务器")
    parser.add_argument("--transport", choices=["stdio"], default="stdio")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.WARNING),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    server = build_server()
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
