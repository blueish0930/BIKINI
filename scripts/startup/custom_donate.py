# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Donate button popup and QR code viewer for this custom Blender build."""

import os
import random

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator
import bpy.utils.previews


_STRINGS = {
    "zh": {
        "topbar_button": "赞助",
        "dialog_title": "赞助支持",
        "msg_1": "如果觉得这个分支帮助了你，请考虑赞助一下我。",
        "msg_2": "我目前没有收入，快负担不起 AI 订阅费了。",
        "section_channels": "选择赞助方式",
        "wechat_name": "微信支付",
        "wechat_hint": "扫码赞赏",
        "alipay_name": "支付宝",
        "alipay_hint": "扫码赞赏",
        "paypal_name": "PayPal",
        "paypal_hint": "paypal.me/Blueish0930",
        "qr_footer": "扫码即可赞助，非常感谢你的支持！",
        "open_browser": "在浏览器中打开",
        "qr_missing": "二维码暂未添加",
    },
    "ja": {
        "topbar_button": "支援",
        "dialog_title": "開発を支援する",
        "msg_1": "このブランチが役に立ったと感じたら、ぜひご支援ください。",
        "msg_2": "現在収入がなく、AIサブスクリプションの維持が厳しくなっています。",
        "section_channels": "支援方法を選択",
        "wechat_name": "WeChat Pay",
        "wechat_hint": "QRコードで支援",
        "alipay_name": "Alipay",
        "alipay_hint": "QRコードで支援",
        "paypal_name": "PayPal",
        "paypal_hint": "paypal.me/Blueish0930",
        "qr_footer": "QRコードをスキャンしてご支援ください。ありがとうございます！",
        "open_browser": "ブラウザで開く",
        "qr_missing": "QRコードはまだ追加されていません",
    },
    "en": {
        "topbar_button": "Donate",
        "dialog_title": "Support This Branch",
        "msg_1": "If you find this branch helpful, please consider supporting me.",
        "msg_2": "I have no income and almost can't afford my AI subscription.",
        "section_channels": "Choose a payment method",
        "wechat_name": "WeChat Pay",
        "wechat_hint": "Scan QR code",
        "alipay_name": "Alipay",
        "alipay_hint": "Scan QR code",
        "paypal_name": "PayPal",
        "paypal_hint": "paypal.me/Blueish0930",
        "qr_footer": "Scan to donate — thank you for your support!",
        "open_browser": "Open in Browser",
        "qr_missing": "QR code not added yet",
    },
}

_METHODS = (
    {
        "id": "WECHAT",
        "name_key": "wechat_name",
        "hint_key": "wechat_hint",
        "icon_basename": "icon_wechat",
        "qr_basename": "wechat_qr",
        "url": None,
    },
    {
        "id": "ALIPAY",
        "name_key": "alipay_name",
        "hint_key": "alipay_hint",
        "icon_basename": "icon_alipay",
        "qr_basename": "alipay_qr",
        "url": None,
    },
    {
        "id": "PAYPAL",
        "name_key": "paypal_name",
        "hint_key": "paypal_hint",
        "icon_basename": "icon_paypal",
        "qr_basename": "paypal_qr",
        "url": "https://paypal.me/Blueish0930",
    },
)

_METHOD_MAP = {m["id"]: m for m in _METHODS}
_IMAGE_EXTS = (".png", ".jpg", ".jpeg")

_preview_collection = None
_loaded_mtimes = {}
_active_meme_basename = None


def _list_meme_basenames():
    donate_dir = _donate_dir()
    if not donate_dir or not os.path.isdir(donate_dir):
        return []
    found = []
    for fname in sorted(os.listdir(donate_dir)):
        low = fname.lower()
        if low.startswith("donate_meme") and low.endswith(_IMAGE_EXTS):
            base = os.path.splitext(fname)[0]
            if base not in found:
                found.append(base)
    return found


def _pick_next_meme():
    global _active_meme_basename
    memes = _list_meme_basenames()
    if not memes:
        _active_meme_basename = None
        return None
    if len(memes) == 1:
        _active_meme_basename = memes[0]
        return _active_meme_basename
    candidates = [m for m in memes if m != _active_meme_basename]
    _active_meme_basename = random.choice(candidates)
    return _active_meme_basename


def _get_lang(context=None):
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

    lang_low = lang.lower()
    if lang_low.startswith("zh"):
        return "zh"
    if lang_low.startswith("ja"):
        return "ja"
    return "en"


def _tr(key, context=None):
    lang = _get_lang(context)
    return _STRINGS[lang][key]


def _donate_dir():
    local = bpy.utils.resource_path("LOCAL")
    if not local:
        return None
    return os.path.join(local, "datafiles", "donate")


def _find_image_path(basename):
    donate_dir = _donate_dir()
    if not donate_dir or not os.path.isdir(donate_dir):
        return None
    for ext in _IMAGE_EXTS:
        path = os.path.join(donate_dir, basename + ext)
        if os.path.isfile(path):
            return path
    return None


def _get_image_icon_id(basename):
    global _preview_collection

    path = _find_image_path(basename)
    if not path:
        return 0

    if _preview_collection is None:
        _preview_collection = bpy.utils.previews.new()

    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None

    if basename in _preview_collection and _loaded_mtimes.get(basename) == mtime:
        return _preview_collection[basename].icon_id

    if basename in _preview_collection:
        del _preview_collection[basename]

    preview = _preview_collection.load(basename, path, 'IMAGE')
    _loaded_mtimes[basename] = mtime
    return preview.icon_id


def draw_topbar_button(context, layout):
    """Draw a refined Liquid Glass-inspired Donate button in the topbar."""
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    label = _tr("topbar_button", context)
    icon_id = _get_image_icon_id("icon_donate")
    if icon_id:
        row.operator("wm.branch_donate", text=label, icon_value=icon_id)
    else:
        row.operator("wm.branch_donate", text=label, icon='FUND')


class WM_OT_branch_donate_qr(Operator):
    """Display the selected donation QR code"""
    bl_idname = "wm.branch_donate_qr"
    bl_label = "Donate QR Code"
    bl_options = {'INTERNAL'}

    method: EnumProperty(
        name="Method",
        items=(
            ("WECHAT", "WeChat Pay", "Donate via WeChat Pay"),
            ("ALIPAY", "Alipay", "Donate via Alipay"),
            ("PAYPAL", "PayPal", "Donate via PayPal"),
        ),
        default="WECHAT",
    )

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=290)

    def draw(self, context):
        layout = self.layout
        info = _METHOD_MAP.get(self.method, _METHODS[0])

        header = layout.row(align=True)
        header.alignment = 'CENTER'
        brand_icon = _get_image_icon_id(info["icon_basename"])
        title = _tr(info["name_key"], context)
        if brand_icon:
            header.label(text=title, icon_value=brand_icon)
        else:
            header.label(text=title, icon='FUND')

        layout.separator(factor=0.5)

        qr_icon = _get_image_icon_id(info["qr_basename"])
        if qr_icon:
            card = layout.box()
            qr_row = card.row()
            qr_row.alignment = 'CENTER'
            qr_row.template_icon(icon_value=qr_icon, scale=12.0)

            url = info.get("url")
            if url:
                layout.separator(factor=0.35)
                btn_card = layout.box()
                btn_row = btn_card.row()
                btn_row.scale_y = 1.25
                op = btn_row.operator(
                    "wm.url_open",
                    text=_tr("open_browser", context),
                    icon='URL',
                    emboss=False,
                )
                op.url = url

            layout.separator(factor=0.35)
            footer = layout.row()
            footer.alignment = 'CENTER'
            footer.active = False
            footer.label(text=_tr("qr_footer", context))
        else:
            box = layout.box()
            box.label(text=_tr("qr_missing", context), icon='INFO')

    def execute(self, _context):
        return {'FINISHED'}


class WM_OT_branch_donate(Operator):
    """Support the development of this custom Blender branch"""
    bl_idname = "wm.branch_donate"
    bl_label = "Donate"
    bl_options = {'INTERNAL'}

    def invoke(self, context, _event):
        _pick_next_meme()
        return context.window_manager.invoke_popup(self, width=370)

    def draw(self, context):
        layout = self.layout

        # Header with Liquid Glass heart badge
        header = layout.row(align=True)
        donate_icon = _get_image_icon_id("icon_donate")
        title = _tr("dialog_title", context)
        if donate_icon:
            header.label(text=f" {title}", icon_value=donate_icon)
        else:
            header.label(text=title, icon='FUND')

        # Kawaii anime meme illustration (rotates on each open)
        meme_base = _active_meme_basename or _pick_next_meme()
        meme_icon = _get_image_icon_id(meme_base) if meme_base else 0
        if meme_icon:
            layout.separator(factor=0.4)
            meme_row = layout.row()
            meme_row.alignment = 'CENTER'
            meme_row.template_icon(icon_value=meme_icon, scale=11.0)

        layout.separator(factor=0.5)

        # Clean Apple-style message hierarchy (primary + muted secondary)
        msg_col = layout.column(align=True)
        msg_col.label(text=_tr("msg_1", context))
        sub_msg = msg_col.row()
        sub_msg.active = False
        sub_msg.label(text=_tr("msg_2", context))

        layout.separator(factor=0.8)

        # Subtle section label
        sec = layout.row()
        sec.active = False
        sec.label(text=_tr("section_channels", context))

        # Vertical glass-card list of donation methods
        list_col = layout.column(align=False)
        for info in _METHODS:
            card = list_col.box()
            row = card.row(align=True)
            row.operator_context = 'INVOKE_DEFAULT'
            row.scale_y = 1.55

            brand_icon = _get_image_icon_id(info["icon_basename"])
            name = _tr(info["name_key"], context)
            hint = _tr(info["hint_key"], context)

            left = row.row(align=True)
            left.alignment = 'LEFT'
            if brand_icon:
                op = left.operator(
                    "wm.branch_donate_qr",
                    text=f"  {name}",
                    icon_value=brand_icon,
                    emboss=False,
                )
            else:
                op = left.operator(
                    "wm.branch_donate_qr",
                    text=name,
                    icon='FUND',
                    emboss=False,
                )
            op.method = info["id"]

            right = row.row(align=True)
            right.alignment = 'RIGHT'
            right.active = False
            op_hint = right.operator("wm.branch_donate_qr", text=hint, emboss=False)
            op_hint.method = info["id"]
            op_arrow = right.operator(
                "wm.branch_donate_qr",
                text="",
                icon='RIGHTARROW_THIN',
                emboss=False,
            )
            op_arrow.method = info["id"]

    def execute(self, _context):
        return {'FINISHED'}


classes = (
    WM_OT_branch_donate_qr,
    WM_OT_branch_donate,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    global _preview_collection

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

    if _preview_collection is not None:
        bpy.utils.previews.remove(_preview_collection)
        _preview_collection = None
    _loaded_mtimes.clear()
