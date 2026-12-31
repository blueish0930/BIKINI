# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""GitHub Releases one-click auto-updater for the BIKINI custom Blender build.

Checks the single rolling ``daily-build`` release on GitHub
(``blueish0930/BIKINI``) in a background thread on startup without blocking
Blender. Detects newly re-uploaded ``Release.zip`` (or ``Release.rar`` /
``Release.7z``) archives via GitHub asset ID, SHA-256 digest, and update
timestamp, gracefully ignores the brief upload window while the author is
replacing the archive, and launches a native Windows WPF updater window to
download, verify, extract, close Blender, replace program files safely, and
relaunch the updated build.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Operator


# ---------------------------------------------------------------------------
# Repository & Matching Configuration
# ---------------------------------------------------------------------------

REPO_OWNER = "blueish0930"
REPO_NAME = "BIKINI"
RELEASE_TAG = "daily-build"

RELEASE_API_URL = (
    f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/tags/{RELEASE_TAG}"
)
RELEASE_PAGE_URL = (
    f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/tag/{RELEASE_TAG}"
)

STATE_FILENAME = ".bikini_updater_state.json"
USER_AGENT = "BIKINI-Blender-Updater/1.0"

# Minimum plausible archive size (10 MB) to ignore empty or broken uploads.
MIN_ARCHIVE_SIZE_BYTES = 10 * 1024 * 1024
# Grace window when no local state exists yet (first run after manual unzip).
FIRST_RUN_GRACE_SECONDS = 12 * 3600

_ALLOWED_EXTS = (".zip", ".rar", ".7z")
_EXCLUDED_KEYWORDS = ("demo", "example", "sample", "dependencies", "deps", "source", "src")

# Optional built-in GitHub download mirror presets (user can also set custom).
_MIRROR_PRESETS = {
    "DIRECT": "",
    "GH_PROXY": "https://gh-proxy.com/",
    "GHPROXY_NET": "https://ghproxy.net/",
}

# Relative paths inside <install_dir> that must never be deleted during update.
_DEFAULT_PRESERVE_PATHS = (
    "portable",
    STATE_FILENAME,
    ".agents",
    "AGENTS.md",
)


# ---------------------------------------------------------------------------
# Bilingual Strings (English & Simplified Chinese)
# ---------------------------------------------------------------------------

_UI_STRINGS = {
    "en": {
        # Menus / Buttons / Titles
        "topbar_update": "Update Available",
        "menu_check_updates": "Check for Updates...",
        "menu_update_settings": "Update Settings...",
        "dialog_update_title": "BIKINI Update Available",
        "dialog_manual_title": "BIKINI Updater",
        "dialog_settings_title": "BIKINI Update Settings",
        "btn_update_now": "Update Now",
        "btn_reinstall": "Download & Reinstall",
        "btn_skip_version": "Skip This Update",
        "btn_open_release": "Open Release Page",
        "btn_close": "Close",
        "btn_save": "Save",
        "btn_check_now": "Check Now",

        # Labels & Status
        "lbl_release": "Release",
        "lbl_package": "Package",
        "lbl_updated_at": "Uploaded",
        "lbl_sha256": "SHA-256",
        "lbl_notes": "Release Notes",
        "lbl_download_source": "Download Source",
        "lbl_custom_mirror": "Custom Mirror Prefix",
        "lbl_reopen_file": "Reopen current .blend file after update",
        "lbl_auto_check": "Automatically check for updates on startup",
        "lbl_current_build": "Current Local Build",
        "lbl_remote_build": "Latest GitHub Release",
        "lbl_unknown": "Unknown",
        "lbl_no_notes": "No release notes provided.",
        "lbl_dirty_warn_1": "The current .blend file has unsaved changes.",
        "lbl_dirty_warn_2": "Save your work before installing; Blender will ask to close when ready.",
        "lbl_checking": "Checking GitHub for updates...",
        "lbl_up_to_date": "You are already on the latest BIKINI build.",
        "lbl_uploading_1": "No release package found right now.",
        "lbl_uploading_2": "The author may be uploading a new archive. Please try again in a few minutes.",
        "lbl_network_error": "Could not reach GitHub to check for updates.",
        "lbl_platform_windows_only": "One-click auto-install is currently supported on Windows only.",
        "lbl_cannot_locate_install": "Could not locate blender.exe installation directory.",
        "lbl_launcher_missing": "Updater helper script is missing from this build.",
        "lbl_started_updater": "Updater window launched. Download and installation will continue in the updater window.",
        "lbl_skipped": "Skipped this update. You can still update anytime from Help > Check for Updates.",
        "lbl_settings_saved": "Update settings saved.",
        "lbl_status_updating": "An update check is already running...",
        "lbl_rar_hint": "Note: This package is a .rar archive; WinRAR, 7-Zip, or Windows 11 tar will be used.",

        # Native Windows WPF Updater Window Strings
        "win_title": "BIKINI Auto-Updater",
        "win_header": "Updating BIKINI",
        "win_step_prepare": "Preparing update...",
        "win_step_download": "Downloading update package...",
        "win_step_verify": "Verifying file integrity (SHA-256)...",
        "win_step_extract": "Extracting update archive...",
        "win_step_validate": "Validating extracted build...",
        "win_step_close_blender": "Closing current Blender instance...",
        "win_step_wait_blender": "Waiting for Blender to close (please save or close if prompted)...",
        "win_step_install": "Installing new version...",
        "win_step_launch": "Update complete! Launching new Blender...",
        "win_btn_cancel": "Cancel",
        "win_btn_cancelling": "Cancelling...",
        "win_btn_installing": "Installing...",
        "win_btn_force_close": "Force Close Blender",
        "win_btn_retry": "Retry",
        "win_btn_close": "Close",
        "win_btn_open_folder": "Open Download Folder",
        "win_detail_connecting": "Connecting to server...",
        "win_detail_verifying": "Computing SHA-256 checksum...",
        "win_detail_extracting": "Extracting files ({0} / {1})...",
        "win_detail_extracting_tool": "Extracting archive with {0}...",
        "win_detail_installing": "Copying files ({0} / {1})...",
        "win_detail_cleanup": "Cleaning up obsolete files...",
        "win_detail_done": "Installation finished. Starting Blender...",
        "win_err_cancelled": "Update was cancelled. Your current Blender installation was not modified.",
        "win_err_404": "The release archive is no longer available (HTTP 404). The author may be uploading a new version — please try checking for updates again in a few minutes.",
        "win_err_download": "Download failed: {0}",
        "win_err_sha256": "SHA-256 verification failed! The downloaded file may be corrupted. Expected {0}, got {1}.",
        "win_err_extract": "Failed to extract archive: {0}",
        "win_err_no_rar_tool": "Cannot extract .rar archive because no RAR extractor (WinRAR, 7-Zip, Bandizip, or Windows 11 tar) was found. Click 'Open Download Folder' to extract manually.",
        "win_err_no_blender_exe": "Invalid update archive: blender.exe was not found inside the extracted files. Your existing installation was not modified.",
        "win_err_install": "Failed to replace files: {0}",
        "win_err_permission": "Permission denied writing to the Blender folder. Please close any apps locking files there or run as administrator.",
    },
    "zh": {
        # Menus / Buttons / Titles
        "topbar_update": "发现新版本",
        "menu_check_updates": "检查更新...",
        "menu_update_settings": "更新设置...",
        "dialog_update_title": "发现 BIKINI 新版本",
        "dialog_manual_title": "BIKINI 自动更新",
        "dialog_settings_title": "BIKINI 更新设置",
        "btn_update_now": "立即更新",
        "btn_reinstall": "重新下载并覆盖",
        "btn_skip_version": "忽略本次更新",
        "btn_open_release": "打开发布页",
        "btn_close": "关闭",
        "btn_save": "保存",
        "btn_check_now": "立即检查",

        # Labels & Status
        "lbl_release": "发布通道",
        "lbl_package": "安装包",
        "lbl_updated_at": "上传时间",
        "lbl_sha256": "SHA-256",
        "lbl_notes": "更新说明",
        "lbl_download_source": "下载线路",
        "lbl_custom_mirror": "自定义加速前缀",
        "lbl_reopen_file": "更新完成后自动重新打开当前 .blend 工程",
        "lbl_auto_check": "每次启动 Blender 时自动检测更新",
        "lbl_current_build": "当前本地版本",
        "lbl_remote_build": "GitHub 最新版本",
        "lbl_unknown": "未知",
        "lbl_no_notes": "暂无更新说明。",
        "lbl_dirty_warn_1": "当前 .blend 工程有未保存的修改！",
        "lbl_dirty_warn_2": "建议先保存工程；下载解压完成后将提示退出当前 Blender 进行替换。",
        "lbl_checking": "正在联网检查 GitHub 更新...",
        "lbl_up_to_date": "当前已是最新版本的 BIKINI。",
        "lbl_uploading_1": "当前暂未检测到程序安装包。",
        "lbl_uploading_2": "作者可能正在删旧传新上传新版本，请几分钟后再试。",
        "lbl_network_error": "无法连接 GitHub 检查更新，请检查网络或代理设置。",
        "lbl_platform_windows_only": "一键自动安装目前仅支持 Windows 系统。",
        "lbl_cannot_locate_install": "无法定位当前 blender.exe 所在的安装目录。",
        "lbl_launcher_missing": "缺少更新程序辅助脚本（_bikini_updater_win.ps1）。",
        "lbl_started_updater": "已打开更新窗口，正在下载并准备自动安装。",
        "lbl_skipped": "已忽略本次更新。你随时可以在 帮助 > 检查更新 中手动更新。",
        "lbl_settings_saved": "更新设置已保存。",
        "lbl_status_updating": "正在检查更新，请稍候...",
        "lbl_rar_hint": "提示：本次更新包为 .rar 格式，将自动调用 WinRAR / 7-Zip / Win11 tar 解压。",

        # Native Windows WPF Updater Window Strings
        "win_title": "BIKINI 自动更新",
        "win_header": "正在更新 BIKINI",
        "win_step_prepare": "正在准备更新...",
        "win_step_download": "正在下载新版安装包...",
        "win_step_verify": "正在校验文件完整性 (SHA-256)...",
        "win_step_extract": "正在解压更新包...",
        "win_step_validate": "正在验证解压后的程序文件...",
        "win_step_close_blender": "正在退出当前 Blender...",
        "win_step_wait_blender": "正在等待 Blender 退出（如有保存提示，请先在 Blender 中保存或关闭）...",
        "win_step_install": "正在安装并覆盖新版文件...",
        "win_step_launch": "更新完成！正在启动新版 Blender...",
        "win_btn_cancel": "取消",
        "win_btn_cancelling": "正在取消...",
        "win_btn_installing": "正在安装...",
        "win_btn_force_close": "强制关闭 Blender",
        "win_btn_retry": "重试",
        "win_btn_close": "关闭",
        "win_btn_open_folder": "打开下载目录",
        "win_detail_connecting": "正在连接服务器...",
        "win_detail_verifying": "正在计算 SHA-256 校验值...",
        "win_detail_extracting": "正在解压文件 ({0} / {1})...",
        "win_detail_extracting_tool": "正在使用 {0} 解压更新包...",
        "win_detail_installing": "正在替换程序文件 ({0} / {1})...",
        "win_detail_cleanup": "正在清理旧版残留文件...",
        "win_detail_done": "安装完成，即将自动打开新版 Blender...",
        "win_err_cancelled": "已取消更新，当前 Blender 程序未被修改。",
        "win_err_404": "安装包暂不可用 (HTTP 404)。作者可能正在重新上传新版本，请几分钟后重新检查更新。",
        "win_err_download": "下载失败：{0}",
        "win_err_sha256": "SHA-256 完整性校验失败，压缩包可能已损坏！预期 {0}，实际 {1}。",
        "win_err_extract": "解压失败：{0}",
        "win_err_no_rar_tool": "无法解压 .rar 文件：未找到 WinRAR、7-Zip、Bandizip 或支持 RAR 的 tar。请点击“打开下载目录”手动解压。",
        "win_err_no_blender_exe": "安装包校验未通过：解压结果中未找到 blender.exe，已中止更新，原程序未受影响。",
        "win_err_install": "替换文件失败：{0}",
        "win_err_permission": "写入 Blender 安装目录被拒绝，请关闭占用该目录的程序或以管理员权限重试。",
    },
}

# Blender native i18n dictionary for operator labels, tooltips, properties, enums.
_ZH_I18N_MAP = {
    "Check for Updates...": "检查更新...",
    "Update Settings...": "更新设置...",
    "Update Available": "发现新版本",
    "Check for Updates": "检查更新",
    "Check GitHub Releases for a newer BIKINI build and open the update dialog": (
        "联网检查 GitHub 发布页是否有更新的 BIKINI 版本，并打开更新窗口"
    ),
    "BIKINI Update Prompt": "BIKINI 更新提示",
    "Review the latest BIKINI release information and start one-click download and installation": (
        "查看最新 BIKINI 版本信息，并一键下载、自动替换安装新版本"
    ),
    "Skip This Update": "忽略本次更新",
    "Ignore the currently detected release asset during automatic startup checks": (
        "在启动自动检测时忽略当前版本，直到作者上传更新的安装包"
    ),
    "BIKINI Update Settings": "BIKINI 更新设置",
    "Configure automatic startup update checks and optional GitHub download mirror settings": (
        "配置启动时自动检查更新开关及可选的 GitHub 下载加速镜像"
    ),
    "Auto-Check on Startup": "启动时自动检查更新",
    "Check GitHub Releases in the background each time Blender starts without blocking startup": (
        "每次打开 Blender 时在后台静默检查 GitHub 更新，不会卡顿启动速度"
    ),
    "Download Source": "下载线路",
    "Select whether to download the release archive directly from GitHub or via an acceleration mirror": (
        "选择直接从 GitHub 下载安装包，还是通过加速镜像前缀下载"
    ),
    "Direct (GitHub)": "直连 (GitHub)",
    "Download directly from github.com using your current network or system proxy": (
        "使用当前网络或系统代理直接从 github.com 下载"
    ),
    "Mirror: gh-proxy.com": "镜像加速：gh-proxy.com",
    "Download through the gh-proxy.com GitHub mirror prefix": (
        "通过 gh-proxy.com 镜像前缀加速下载 GitHub 安装包"
    ),
    "Mirror: ghproxy.net": "镜像加速：ghproxy.net",
    "Download through the ghproxy.net GitHub mirror prefix": (
        "通过 ghproxy.net 镜像前缀加速下载 GitHub 安装包"
    ),
    "Custom Mirror": "自定义镜像",
    "Prepend a custom GitHub mirror URL prefix before the GitHub download URL": (
        "在 GitHub 下载链接前拼接自定义的镜像加速 URL 前缀"
    ),
    "Custom Mirror Prefix": "自定义镜像前缀",
    "URL prefix prepended to the GitHub asset URL (for example, https://gh-proxy.com/)": (
        "拼接在 GitHub 文件下载链接前的镜像地址前缀（例如 https://gh-proxy.com/）"
    ),
    "Reopen Current File": "更新后重新打开当前工程",
    "Automatically reopen the current saved .blend file after the new Blender version launches": (
        "新版 Blender 安装并重启后，自动重新打开当前已保存的 .blend 文件"
    ),
}


def _build_translation_dict():
    entries = {}
    for en, zh in _ZH_I18N_MAP.items():
        entries[("*", en)] = zh
        entries[("Operator", en)] = zh
    return {
        "zh_HANS": entries,
        "zh_CN": entries,
    }


_TRANSLATIONS_DICT = _build_translation_dict()


def _get_lang(context=None) -> str:
    try:
        ctx = context or bpy.context
        prefs = ctx.preferences.view
        if not prefs.use_translate_interface:
            return "en"
        lang = prefs.language
        if lang == 'DEFAULT':
            lang = getattr(bpy.app.translations, "locale", "") or ""
    except Exception:
        lang = getattr(bpy.app.translations, "locale", "") or ""

    if lang.lower().startswith("zh"):
        return "zh"
    return "en"


def _tr(key: str, context=None) -> str:
    lang = _get_lang(context)
    return _UI_STRINGS.get(lang, _UI_STRINGS["en"]).get(key, key)


# ---------------------------------------------------------------------------
# Runtime Shared State (Thread-Safe)
# ---------------------------------------------------------------------------

_STATE_LOCK = threading.Lock()
_CHECK_IN_PROGRESS = False
_LAST_RESULT: dict | None = None
_PENDING_POPUP_MODE: str | None = None  # "AUTO" | "MANUAL" | None
_UPDATE_AVAILABLE = False
_STARTUP_CHECK_SCHEDULED = False


# ---------------------------------------------------------------------------
# Paths, Build Metadata & Persistent State
# ---------------------------------------------------------------------------

def _get_install_dir() -> str | None:
    """Return the root directory containing blender.exe."""
    local = bpy.utils.resource_path("LOCAL")
    if local:
        candidate = os.path.dirname(os.path.abspath(local))
        if os.path.isfile(os.path.join(candidate, "blender.exe")):
            return candidate
    exe = getattr(bpy.app, "binary_path", "") or ""
    if exe and os.path.isfile(exe):
        candidate = os.path.dirname(os.path.abspath(exe))
        if os.path.isfile(os.path.join(candidate, "blender.exe")):
            return candidate
    return None


def _get_blender_exe_path() -> str | None:
    install_dir = _get_install_dir()
    if not install_dir:
        return None
    exe = os.path.join(install_dir, "blender.exe")
    return exe if os.path.isfile(exe) else None


def _get_helper_ps1_path() -> str | None:
    """Locate the bundled Windows WPF updater PowerShell script."""
    local = bpy.utils.resource_path("LOCAL")
    candidates = []
    if local:
        candidates.append(os.path.join(local, "scripts", "modules", "_bikini_updater_win.ps1"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "modules", "_bikini_updater_win.ps1")))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _get_fallback_state_path(install_dir: str) -> str:
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    digest = hashlib.sha256(os.path.normcase(os.path.abspath(install_dir)).encode("utf-8")).hexdigest()[:12]
    folder = os.path.join(base, "BIKINI_Blender_Updater")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"state_{digest}.json")


def _get_state_path() -> str | None:
    install_dir = _get_install_dir()
    if not install_dir:
        return None
    primary = os.path.join(install_dir, STATE_FILENAME)
    if os.path.isfile(primary):
        return primary
    # Test writability of install_dir.
    try:
        test_path = os.path.join(install_dir, f".bikini_write_test_{os.getpid()}")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(test_path)
        return primary
    except OSError:
        return _get_fallback_state_path(install_dir)


def _default_state() -> dict:
    return {
        "auto_check_on_startup": True,
        "mirror_mode": "DIRECT",
        "custom_mirror": "",
        "reopen_file": True,
        "installed_asset_id": None,
        "installed_asset_name": "",
        "installed_digest": "",
        "installed_size": 0,
        "installed_updated_at": "",
        "recorded_exe_mtime": 0.0,
        "recorded_build_hash": "",
        "ignored_asset_id": None,
        "ignored_digest": "",
        "installed_files": [],
    }


def _load_state() -> dict:
    state = _default_state()
    path = _get_state_path()
    if not path or not os.path.isfile(path):
        return state
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            state.update(data)
    except Exception:
        pass
    return state


def _save_state(state: dict) -> bool:
    path = _get_state_path()
    if not path:
        return False
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def _get_local_build_info() -> dict:
    """Gather local blender.exe mtime and embedded Blender build timestamp/hash."""
    exe = _get_blender_exe_path()
    exe_mtime = 0.0
    if exe:
        try:
            exe_mtime = float(os.path.getmtime(exe))
        except OSError:
            exe_mtime = 0.0

    build_date_raw = getattr(bpy.app, "build_date", b"")
    build_time_raw = getattr(bpy.app, "build_time", b"")
    build_hash_raw = getattr(bpy.app, "build_hash", b"")

    build_date = (
        build_date_raw.decode("utf-8", errors="ignore")
        if isinstance(build_date_raw, (bytes, bytearray))
        else str(build_date_raw)
    ).strip()
    build_time = (
        build_time_raw.decode("utf-8", errors="ignore")
        if isinstance(build_time_raw, (bytes, bytearray))
        else str(build_time_raw)
    ).strip()
    build_hash = (
        build_hash_raw.decode("utf-8", errors="ignore")
        if isinstance(build_hash_raw, (bytes, bytearray))
        else str(build_hash_raw)
    ).strip()

    parsed_ts = 0.0
    if build_date:
        try:
            dt_str = f"{build_date} {build_time or '00:00:00'}"
            # Blender build_date/build_time are typically local or UTC; treat conservatively.
            dt_naive = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
            parsed_ts = dt_naive.replace(tzinfo=timezone.utc).timestamp()
        except Exception:
            parsed_ts = 0.0

    effective_ts = max(exe_mtime, parsed_ts)
    return {
        "exe_path": exe or "",
        "exe_mtime": exe_mtime,
        "build_date": build_date,
        "build_time": build_time,
        "build_hash": build_hash,
        "effective_ts": effective_ts,
    }


def _parse_iso_utc(iso_str: str) -> float:
    if not iso_str:
        return 0.0
    try:
        cleaned = iso_str.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        return datetime.fromisoformat(cleaned).timestamp()
    except Exception:
        return 0.0


def _format_local_time(iso_str: str) -> str:
    ts = _parse_iso_utc(iso_str)
    if ts <= 0:
        return iso_str or ""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return iso_str


def _format_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    val = float(num_bytes)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def _resolve_mirror_prefix(state: dict) -> str:
    mode = state.get("mirror_mode", "DIRECT")
    if mode == "CUSTOM":
        prefix = (state.get("custom_mirror") or "").strip()
    else:
        prefix = _MIRROR_PRESETS.get(mode, "")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return prefix


def _apply_mirror(url: str, mirror_prefix: str) -> str:
    if not mirror_prefix:
        return url
    return mirror_prefix + url


def _is_dir_writable(path: str) -> bool:
    try:
        probe = os.path.join(path, f".bikini_perm_{os.getpid()}")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("1")
        os.remove(probe)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# GitHub Release Query & Asset Matching
# ---------------------------------------------------------------------------

def _select_release_asset(assets: list[dict]) -> dict | None:
    """Pick the main Blender Release archive from a GitHub Release assets list.

    Handles both ``Release.zip`` (preferred) and occasional ``Release.rar`` or
    ``Release.7z`` while excluding demo/example/dependency archives such as
    ``BIKINI.Demo.Files.rar``.
    """
    tier1_exact: list[dict] = []
    tier2_prefix: list[dict] = []

    for asset in assets or []:
        if not isinstance(asset, dict):
            continue
        name = (asset.get("name") or "").strip()
        if not name:
            continue
        low = name.lower()
        stem, ext = os.path.splitext(low)
        if ext not in _ALLOWED_EXTS:
            continue
        if any(kw in low for kw in _EXCLUDED_KEYWORDS):
            continue
        size = int(asset.get("size") or 0)
        if size < MIN_ARCHIVE_SIZE_BYTES:
            continue
        if not asset.get("browser_download_url"):
            continue

        if stem == "release":
            tier1_exact.append(asset)
        elif re.match(r"^release([._\-\s].*)?$", stem):
            tier2_prefix.append(asset)

    candidates = tier1_exact if tier1_exact else tier2_prefix
    if not candidates:
        return None

    def _sort_key(a: dict):
        ts = _parse_iso_utc(a.get("updated_at") or "")
        ext = os.path.splitext((a.get("name") or "").lower())[1]
        zip_pref = 1 if ext == ".zip" else 0
        aid = int(a.get("id") or 0)
        return (ts, zip_pref, aid)

    candidates.sort(key=_sort_key, reverse=True)
    return candidates[0]


def _normalize_digest(digest_raw: str) -> str:
    if not digest_raw:
        return ""
    text = digest_raw.strip().lower()
    if text.startswith("sha256:"):
        text = text[7:]
    if re.fullmatch(r"[0-9a-f]{64}", text):
        return text
    return ""


def _fetch_release_info(timeout: float = 8.0) -> dict:
    """Fetch GitHub daily-build release metadata and compare with local build."""
    req = urllib.request.Request(
        RELEASE_API_URL,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            release = json.loads(raw)
    except urllib.error.HTTPError as exc:
        return {
            "status": "ERROR",
            "error": f"HTTP {exc.code}: {exc.reason}",
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "error": str(exc),
        }

    assets = release.get("assets") or []
    asset = _select_release_asset(assets)
    if asset is None:
        # Author deleted the old archive and is uploading a new one.
        return {
            "status": "UPLOADING",
            "release_name": release.get("name") or RELEASE_TAG,
            "release_tag": release.get("tag_name") or RELEASE_TAG,
            "release_url": release.get("html_url") or RELEASE_PAGE_URL,
        }

    remote_id = int(asset.get("id") or 0)
    remote_name = asset.get("name") or "Release.zip"
    remote_size = int(asset.get("size") or 0)
    remote_updated_at = asset.get("updated_at") or release.get("published_at") or ""
    remote_updated_ts = _parse_iso_utc(remote_updated_at)
    remote_digest = _normalize_digest(asset.get("digest") or "")
    download_url = asset.get("browser_download_url") or ""
    release_notes = (release.get("body") or "").strip()

    state = _load_state()
    local_info = _get_local_build_info()

    # Detect if the local blender.exe was replaced/recompiled outside the updater.
    local_rebuilt = False
    rec_mtime = float(state.get("recorded_exe_mtime") or 0.0)
    rec_hash = state.get("recorded_build_hash") or ""
    if rec_mtime > 0.0 and local_info["exe_mtime"] > 0.0:
        if abs(local_info["exe_mtime"] - rec_mtime) > 5.0:
            local_rebuilt = True
    if rec_hash and local_info["build_hash"] and rec_hash != local_info["build_hash"]:
        local_rebuilt = True

    has_recorded_asset = bool(
        (state.get("installed_asset_id") or state.get("installed_digest"))
        and not local_rebuilt
    )

    has_update = False
    if has_recorded_asset:
        installed_digest = _normalize_digest(state.get("installed_digest") or "")
        installed_id = state.get("installed_asset_id")
        installed_updated_ts = _parse_iso_utc(state.get("installed_updated_at") or "")

        if remote_digest and installed_digest:
            asset_changed = remote_digest != installed_digest
        else:
            asset_changed = (remote_id != installed_id)

        if asset_changed:
            # Guard against downgrading if local build is strictly newer than remote
            # (e.g., developer's local build ahead of GitHub).
            if local_info["effective_ts"] > 0 and remote_updated_ts > 0:
                if remote_updated_ts >= installed_updated_ts and (
                    remote_updated_ts > local_info["effective_ts"] - 3600
                    or installed_updated_ts > 0
                ):
                    has_update = True
            else:
                has_update = True
    else:
        # First launch after manual download OR fresh local build by developer.
        local_ts = local_info["effective_ts"]
        if local_ts > 0 and remote_updated_ts > 0:
            if remote_updated_ts > local_ts + FIRST_RUN_GRACE_SECONDS:
                has_update = True
            else:
                # Local build is same-day or newer than GitHub; record baseline cleanly.
                state["installed_asset_id"] = remote_id
                state["installed_asset_name"] = remote_name
                state["installed_digest"] = remote_digest
                state["installed_size"] = remote_size
                state["installed_updated_at"] = remote_updated_at
                state["recorded_exe_mtime"] = local_info["exe_mtime"]
                state["recorded_build_hash"] = local_info["build_hash"]
                _save_state(state)
                has_update = False
        else:
            has_update = False

    # Check if user previously skipped this exact asset.
    is_ignored = False
    ignored_id = state.get("ignored_asset_id")
    ignored_digest = _normalize_digest(state.get("ignored_digest") or "")
    if remote_digest and ignored_digest and remote_digest == ignored_digest:
        is_ignored = True
    elif ignored_id and remote_id == ignored_id:
        is_ignored = True

    return {
        "status": "OK",
        "has_update": has_update,
        "is_ignored": is_ignored,
        "release_name": release.get("name") or RELEASE_TAG,
        "release_tag": release.get("tag_name") or RELEASE_TAG,
        "release_url": release.get("html_url") or RELEASE_PAGE_URL,
        "release_notes": release_notes,
        "asset_id": remote_id,
        "asset_name": remote_name,
        "asset_size": remote_size,
        "asset_updated_at": remote_updated_at,
        "asset_digest": remote_digest,
        "download_url": download_url,
        "local_build_date": local_info["build_date"],
        "local_build_hash": local_info["build_hash"],
    }


# ---------------------------------------------------------------------------
# Background Check Orchestration
# ---------------------------------------------------------------------------

def _start_background_check(manual: bool = False):
    global _CHECK_IN_PROGRESS

    with _STATE_LOCK:
        if _CHECK_IN_PROGRESS:
            return False
        _CHECK_IN_PROGRESS = True

    def _worker():
        global _CHECK_IN_PROGRESS, _LAST_RESULT, _PENDING_POPUP_MODE, _UPDATE_AVAILABLE
        result = _fetch_release_info(timeout=10.0 if manual else 7.0)
        with _STATE_LOCK:
            _LAST_RESULT = result
            _CHECK_IN_PROGRESS = False
            if result.get("status") == "OK" and result.get("has_update"):
                _UPDATE_AVAILABLE = True
                if manual or not result.get("is_ignored"):
                    _PENDING_POPUP_MODE = "MANUAL" if manual else "AUTO"
            else:
                if result.get("status") == "OK":
                    _UPDATE_AVAILABLE = False
                if manual:
                    _PENDING_POPUP_MODE = "MANUAL"

    thread = threading.Thread(target=_worker, name="BIKINIUpdateCheck", daemon=True)
    thread.start()

    if not bpy.app.timers.is_registered(_poll_check_result):
        bpy.app.timers.register(_poll_check_result, first_interval=0.35)
    return True


def _tag_topbar_redraw():
    try:
        wm = bpy.context.window_manager
        if not wm:
            return
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == 'TOPBAR':
                    area.tag_redraw()
    except Exception:
        pass


def _poll_check_result():
    global _PENDING_POPUP_MODE

    with _STATE_LOCK:
        still_running = _CHECK_IN_PROGRESS
        popup_mode = _PENDING_POPUP_MODE
        if popup_mode is not None:
            _PENDING_POPUP_MODE = None

    if popup_mode is not None:
        _tag_topbar_redraw()
        try:
            wm = bpy.context.window_manager
            if wm and wm.windows:
                win = wm.windows[0]
                with bpy.context.temp_override(window=win):
                    bpy.ops.wm.branch_update_prompt('INVOKE_DEFAULT', is_manual=(popup_mode == "MANUAL"))
        except Exception:
            pass

    if still_running:
        return 0.35
    return None


def _startup_timer():
    global _STARTUP_CHECK_SCHEDULED
    _STARTUP_CHECK_SCHEDULED = False

    if bpy.app.background:
        return None
    if sys.platform != "win32":
        return None

    state = _load_state()
    if not state.get("auto_check_on_startup", True):
        return None

    _start_background_check(manual=False)
    return None


# ---------------------------------------------------------------------------
# Launching the Standalone Native Windows WPF Updater
# ---------------------------------------------------------------------------

def _launch_windows_updater(
    context,
    info: dict,
    mirror_mode: str,
    custom_mirror: str,
    reopen_file: bool,
) -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, _tr("lbl_platform_windows_only", context)

    install_dir = _get_install_dir()
    if not install_dir:
        return False, _tr("lbl_cannot_locate_install", context)

    helper_src = _get_helper_ps1_path()
    if not helper_src:
        return False, _tr("lbl_launcher_missing", context)

    # Save mirror & reopen preferences immediately.
    state = _load_state()
    state["mirror_mode"] = mirror_mode
    state["custom_mirror"] = custom_mirror.strip()
    state["reopen_file"] = bool(reopen_file)
    _save_state(state)

    mirror_prefix = _resolve_mirror_prefix(state)
    download_url = _apply_mirror(info["download_url"], mirror_prefix)

    # Stage updater script and job.json into %TEMP% so the updater runs completely
    # outside <install_dir> and never locks any file being replaced.
    work_dir = os.path.join(
        tempfile.gettempdir(),
        f"BIKINI_Updater_{os.getpid()}_{int(time.time())}",
    )
    os.makedirs(work_dir, exist_ok=True)

    helper_dst = os.path.join(work_dir, "bikini_updater.ps1")
    shutil.copy2(helper_src, helper_dst)

    lang = _get_lang(context)
    strings = _UI_STRINGS.get(lang, _UI_STRINGS["en"])
    win_strings = {k: v for k, v in strings.items() if k.startswith("win_")}

    reopen_blend = ""
    if reopen_file and getattr(bpy.data, "filepath", ""):
        if os.path.isfile(bpy.data.filepath):
            reopen_blend = bpy.data.filepath

    # Preserve version-specific config directory if present (e.g., 5.4/config).
    ver_dir = f"{bpy.app.version[0]}.{bpy.app.version[1]}"
    preserve_paths = list(_DEFAULT_PRESERVE_PATHS)
    preserve_paths.append(os.path.join(ver_dir, "config").replace("\\", "/"))

    job = {
        "pid": os.getpid(),
        "install_dir": install_dir,
        "state_path": _get_state_path() or os.path.join(install_dir, STATE_FILENAME),
        "work_dir": work_dir,
        "download_url": download_url,
        "fallback_url": info["download_url"],
        "asset_id": info["asset_id"],
        "asset_name": info["asset_name"],
        "asset_size": info["asset_size"],
        "asset_updated_at": info["asset_updated_at"],
        "asset_digest": info["asset_digest"],
        "release_name": info.get("release_name") or RELEASE_TAG,
        "reopen_blend": reopen_blend,
        "preserve_paths": preserve_paths,
        "previous_installed_files": state.get("installed_files") or [],
        "strings": win_strings,
    }

    job_path = os.path.join(work_dir, "job.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2, ensure_ascii=False)

    ps_exe = shutil.which("powershell.exe") or os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"),
        "System32",
        "WindowsPowerShell",
        "v1.0",
        "powershell.exe",
    )

    needs_elevation = not _is_dir_writable(install_dir)
    ps_args = [
        "-NoProfile",
        "-STA",
        "-ExecutionPolicy", "Bypass",
        "-WindowStyle", "Hidden",
        "-File", helper_dst,
        "-JobPath", job_path,
    ]

    try:
        if needs_elevation:
            import ctypes
            arg_str = subprocess.list2cmdline(ps_args)
            rc = ctypes.windll.shell32.ShellExecuteW(
                None, "runas", ps_exe, arg_str, work_dir, 0
            )
            if rc <= 32:
                return False, _tr("win_err_permission", context)
        else:
            creation_flags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            )
            subprocess.Popen(
                [ps_exe] + ps_args,
                cwd=work_dir,
                close_fds=True,
                creationflags=creation_flags,
            )
    except Exception as exc:
        return False, str(exc)

    return True, _tr("lbl_started_updater", context)


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------

def _draw_wrapped_text(layout, text: str, width: int = 58, max_lines: int = 8):
    lines_out: list[str] = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        wrapped = textwrap.wrap(para, width=width) or [para]
        for line in wrapped:
            lines_out.append(line)
            if len(lines_out) >= max_lines:
                break
        if len(lines_out) >= max_lines:
            break

    col = layout.column(align=True)
    for line in lines_out:
        col.label(text=line)


def draw_topbar_button(context, layout):
    """Draw a subtle 'Update Available' button in the topbar when an update is ready."""
    if not _UPDATE_AVAILABLE:
        return
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.alert = False
    op = row.operator(
        "wm.branch_update_prompt",
        text=_tr("topbar_update", context),
        icon='IMPORT',
    )
    op.is_manual = True


def draw_help_menu_items(context, layout):
    """Draw update entries in the Help menu."""
    layout.separator()
    layout.operator(
        "wm.branch_check_update",
        text=_tr("menu_check_updates", context),
        icon='FILE_REFRESH',
    )
    layout.operator(
        "wm.branch_update_settings",
        text=_tr("menu_update_settings", context),
        icon='PREFERENCES',
    )


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

_MIRROR_ENUM_ITEMS = (
    (
        "DIRECT",
        "Direct (GitHub)",
        "Download directly from github.com using your current network or system proxy",
    ),
    (
        "GH_PROXY",
        "Mirror: gh-proxy.com",
        "Download through the gh-proxy.com GitHub mirror prefix",
    ),
    (
        "GHPROXY_NET",
        "Mirror: ghproxy.net",
        "Download through the ghproxy.net GitHub mirror prefix",
    ),
    (
        "CUSTOM",
        "Custom Mirror",
        "Prepend a custom GitHub mirror URL prefix before the GitHub download URL",
    ),
)


class WM_OT_branch_check_update(Operator):
    """Check GitHub Releases for a newer BIKINI build and open the update dialog"""
    bl_idname = "wm.branch_check_update"
    bl_label = "Check for Updates"
    bl_description = "Check GitHub Releases for a newer BIKINI build and open the update dialog"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        started = _start_background_check(manual=True)
        if started:
            self.report({'INFO'}, _tr("lbl_checking", context))
        else:
            self.report({'INFO'}, _tr("lbl_status_updating", context))
        return {'FINISHED'}


class WM_OT_branch_update_skip(Operator):
    """Ignore the currently detected release asset during automatic startup checks"""
    bl_idname = "wm.branch_update_skip"
    bl_label = "Skip This Update"
    bl_description = "Ignore the currently detected release asset during automatic startup checks"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        global _UPDATE_AVAILABLE
        with _STATE_LOCK:
            info = dict(_LAST_RESULT) if _LAST_RESULT else None

        if info and info.get("status") == "OK":
            state = _load_state()
            state["ignored_asset_id"] = info.get("asset_id")
            state["ignored_digest"] = info.get("asset_digest") or ""
            _save_state(state)
            _UPDATE_AVAILABLE = False
            _tag_topbar_redraw()
            self.report({'INFO'}, _tr("lbl_skipped", context))
        return {'FINISHED'}


class WM_OT_branch_update_prompt(Operator):
    """Review the latest BIKINI release information and start one-click download and installation"""
    bl_idname = "wm.branch_update_prompt"
    bl_label = "BIKINI Update Prompt"
    bl_description = "Review the latest BIKINI release information and start one-click download and installation"
    bl_options = {'INTERNAL'}

    is_manual: BoolProperty(
        name="Manual Check",
        description="Whether this dialog was triggered by a manual check rather than automatic startup detection",
        default=False,
        options={'SKIP_SAVE', 'HIDDEN'},
    )

    mirror_mode: EnumProperty(
        name="Download Source",
        description="Select whether to download the release archive directly from GitHub or via an acceleration mirror",
        items=_MIRROR_ENUM_ITEMS,
        default="DIRECT",
    )

    custom_mirror: StringProperty(
        name="Custom Mirror Prefix",
        description="URL prefix prepended to the GitHub asset URL (for example, https://gh-proxy.com/)",
        default="",
    )

    reopen_file: BoolProperty(
        name="Reopen Current File",
        description="Automatically reopen the current saved .blend file after the new Blender version launches",
        default=True,
    )

    def _get_result(self) -> dict:
        with _STATE_LOCK:
            return dict(_LAST_RESULT) if _LAST_RESULT else {"status": "NONE"}

    def invoke(self, context, _event):
        state = _load_state()
        self.mirror_mode = state.get("mirror_mode", "DIRECT")
        self.custom_mirror = state.get("custom_mirror", "")
        self.reopen_file = bool(state.get("reopen_file", True))

        info = self._get_result()
        status = info.get("status")
        if status == "OK" and info.get("has_update"):
            title = _tr("dialog_update_title", context)
            confirm = _tr("btn_update_now", context)
        elif status == "OK":
            title = _tr("dialog_manual_title", context)
            confirm = _tr("btn_reinstall", context)
        else:
            title = _tr("dialog_manual_title", context)
            confirm = _tr("btn_close", context)

        return context.window_manager.invoke_props_dialog(
            self,
            width=450,
            title=title,
            confirm_text=confirm,
        )

    def draw(self, context):
        layout = self.layout
        info = self._get_result()
        status = info.get("status")

        if status == "UPLOADING":
            box = layout.box()
            col = box.column(align=True)
            col.label(text=_tr("lbl_uploading_1", context), icon='INFO')
            sub = col.row()
            sub.active = False
            sub.label(text=_tr("lbl_uploading_2", context))
            layout.separator(factor=0.4)
            op = layout.operator(
                "wm.url_open",
                text=_tr("btn_open_release", context),
                icon='URL',
            )
            op.url = info.get("release_url") or RELEASE_PAGE_URL
            return

        if status != "OK":
            box = layout.box()
            col = box.column(align=True)
            col.label(text=_tr("lbl_network_error", context), icon='ERROR')
            err = info.get("error") or ""
            if err:
                sub = col.row()
                sub.active = False
                sub.label(text=err[:90])
            layout.separator(factor=0.4)
            op = layout.operator(
                "wm.url_open",
                text=_tr("btn_open_release", context),
                icon='URL',
            )
            op.url = RELEASE_PAGE_URL
            return

        has_update = bool(info.get("has_update"))
        if not has_update:
            top_box = layout.box()
            top_box.label(text=_tr("lbl_up_to_date", context), icon='CHECKMARK')
            layout.separator(factor=0.3)

        # Release & Asset summary card
        card = layout.box()
        grid = card.column(align=True)

        row1 = grid.split(factor=0.28)
        row1.active = False
        row1.label(text=_tr("lbl_release", context))
        row1.label(text=f"{info.get('release_name')} ({info.get('release_tag')})")

        row2 = grid.split(factor=0.28)
        row2.active = False
        row2.label(text=_tr("lbl_package", context))
        row2.label(text=f"{info.get('asset_name')}  ({_format_size(info.get('asset_size', 0))})")

        row3 = grid.split(factor=0.28)
        row3.active = False
        row3.label(text=_tr("lbl_updated_at", context))
        row3.label(text=_format_local_time(info.get("asset_updated_at", "")) or _tr("lbl_unknown", context))

        digest = info.get("asset_digest") or ""
        if digest:
            row4 = grid.split(factor=0.28)
            row4.active = False
            row4.label(text=_tr("lbl_sha256", context))
            row4.label(text=f"{digest[:16]}...{digest[-8:]}")

        # .rar compatibility hint if applicable
        if (info.get("asset_name") or "").lower().endswith(".rar"):
            layout.separator(factor=0.25)
            hint_row = layout.row()
            hint_row.active = False
            hint_row.label(text=_tr("lbl_rar_hint", context), icon='INFO')

        # Release notes (if present)
        notes = info.get("release_notes") or ""
        if notes:
            layout.separator(factor=0.35)
            notes_box = layout.box()
            hdr = notes_box.row()
            hdr.active = False
            hdr.label(text=_tr("lbl_notes", context), icon='TEXT')
            _draw_wrapped_text(notes_box, notes, width=54, max_lines=6)

        # Unsaved changes warning
        if getattr(bpy.data, "is_dirty", False):
            layout.separator(factor=0.35)
            warn = layout.box()
            warn.alert = True
            wcol = warn.column(align=True)
            wcol.label(text=_tr("lbl_dirty_warn_1", context), icon='ERROR')
            wcol.label(text=_tr("lbl_dirty_warn_2", context))

        # Download source & reopen option
        layout.separator(factor=0.4)
        opt_col = layout.column(align=True)
        opt_col.prop(self, "mirror_mode", text=_tr("lbl_download_source", context))
        if self.mirror_mode == "CUSTOM":
            opt_col.prop(self, "custom_mirror", text=_tr("lbl_custom_mirror", context))
        if getattr(bpy.data, "filepath", ""):
            opt_col.prop(self, "reopen_file", text=_tr("lbl_reopen_file", context))

        # Secondary utility buttons
        layout.separator(factor=0.4)
        footer = layout.row(align=True)
        op_url = footer.operator(
            "wm.url_open",
            text=_tr("btn_open_release", context),
            icon='URL',
        )
        op_url.url = info.get("release_url") or RELEASE_PAGE_URL
        if has_update:
            footer.operator(
                "wm.branch_update_skip",
                text=_tr("btn_skip_version", context),
                icon='X',
            )

    def execute(self, context):
        info = self._get_result()
        if info.get("status") != "OK":
            return {'FINISHED'}

        ok, msg = _launch_windows_updater(
            context=context,
            info=info,
            mirror_mode=self.mirror_mode,
            custom_mirror=self.custom_mirror,
            reopen_file=self.reopen_file,
        )
        self.report({'INFO'} if ok else {'ERROR'}, msg)
        return {'FINISHED'} if ok else {'CANCELLED'}


class WM_OT_branch_update_settings(Operator):
    """Configure automatic startup update checks and optional GitHub download mirror settings"""
    bl_idname = "wm.branch_update_settings"
    bl_label = "BIKINI Update Settings"
    bl_description = "Configure automatic startup update checks and optional GitHub download mirror settings"
    bl_options = {'INTERNAL'}

    auto_check_on_startup: BoolProperty(
        name="Auto-Check on Startup",
        description="Check GitHub Releases in the background each time Blender starts without blocking startup",
        default=True,
    )

    mirror_mode: EnumProperty(
        name="Download Source",
        description="Select whether to download the release archive directly from GitHub or via an acceleration mirror",
        items=_MIRROR_ENUM_ITEMS,
        default="DIRECT",
    )

    custom_mirror: StringProperty(
        name="Custom Mirror Prefix",
        description="URL prefix prepended to the GitHub asset URL (for example, https://gh-proxy.com/)",
        default="",
    )

    reopen_file: BoolProperty(
        name="Reopen Current File",
        description="Automatically reopen the current saved .blend file after the new Blender version launches",
        default=True,
    )

    def invoke(self, context, _event):
        state = _load_state()
        self.auto_check_on_startup = bool(state.get("auto_check_on_startup", True))
        self.mirror_mode = state.get("mirror_mode", "DIRECT")
        self.custom_mirror = state.get("custom_mirror", "")
        self.reopen_file = bool(state.get("reopen_file", True))

        return context.window_manager.invoke_props_dialog(
            self,
            width=420,
            title=_tr("dialog_settings_title", context),
            confirm_text=_tr("btn_save", context),
        )

    def draw(self, context):
        layout = self.layout
        local_info = _get_local_build_info()
        state = _load_state()

        info_box = layout.box()
        col = info_box.column(align=True)
        row1 = col.split(factor=0.35)
        row1.active = False
        row1.label(text=_tr("lbl_current_build", context))
        build_label = f"{local_info['build_date']} ({local_info['build_hash'][:8]})" if local_info["build_date"] else _tr("lbl_unknown", context)
        row1.label(text=build_label)

        if state.get("installed_updated_at"):
            row2 = col.split(factor=0.35)
            row2.active = False
            row2.label(text=_tr("lbl_remote_build", context))
            row2.label(
                text=f"{state.get('installed_asset_name') or 'Release.zip'} · {_format_local_time(state['installed_updated_at'])}"
            )

        layout.separator(factor=0.35)
        col = layout.column(align=True)
        col.prop(self, "auto_check_on_startup", text=_tr("lbl_auto_check", context))
        col.prop(self, "reopen_file", text=_tr("lbl_reopen_file", context))

        layout.separator(factor=0.35)
        col2 = layout.column(align=True)
        col2.prop(self, "mirror_mode", text=_tr("lbl_download_source", context))
        if self.mirror_mode == "CUSTOM":
            col2.prop(self, "custom_mirror", text=_tr("lbl_custom_mirror", context))

        layout.separator(factor=0.4)
        row_btn = layout.row(align=True)
        row_btn.operator("wm.branch_check_update", text=_tr("btn_check_now", context), icon='FILE_REFRESH')
        op_url = row_btn.operator("wm.url_open", text=_tr("btn_open_release", context), icon='URL')
        op_url.url = RELEASE_PAGE_URL

    def execute(self, context):
        state = _load_state()
        state["auto_check_on_startup"] = bool(self.auto_check_on_startup)
        state["mirror_mode"] = self.mirror_mode
        state["custom_mirror"] = self.custom_mirror.strip()
        state["reopen_file"] = bool(self.reopen_file)
        _save_state(state)
        self.report({'INFO'}, _tr("lbl_settings_saved", context))
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (
    WM_OT_branch_check_update,
    WM_OT_branch_update_skip,
    WM_OT_branch_update_prompt,
    WM_OT_branch_update_settings,
)


def register():
    global _STARTUP_CHECK_SCHEDULED

    for cls in classes:
        bpy.utils.register_class(cls)

    try:
        bpy.app.translations.register(__name__, _TRANSLATIONS_DICT)
    except ValueError:
        bpy.app.translations.unregister(__name__)
        bpy.app.translations.register(__name__, _TRANSLATIONS_DICT)

    if not bpy.app.background and sys.platform == "win32" and not _STARTUP_CHECK_SCHEDULED:
        _STARTUP_CHECK_SCHEDULED = True
        bpy.app.timers.register(_startup_timer, first_interval=2.5)


def unregister():
    global _STARTUP_CHECK_SCHEDULED

    if bpy.app.timers.is_registered(_startup_timer):
        bpy.app.timers.unregister(_startup_timer)
    if bpy.app.timers.is_registered(_poll_check_result):
        bpy.app.timers.unregister(_poll_check_result)
    _STARTUP_CHECK_SCHEDULED = False

    try:
        bpy.app.translations.unregister(__name__)
    except Exception:
        pass

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
