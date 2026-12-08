# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Built-in Python execution engine, debugger, zones & worker pool for Task Node Editor (NTREE_TASK)."""

from __future__ import annotations

if "bpy" in locals():
    from importlib import reload

    reload(cache)
    reload(executors)
    reload(runner_inputs)
    reload(worker_pool)
    reload(scheduler)
    reload(operators)
    reload(settings)
    reload(translations)
    reload(cli)
    reload(workspace)
else:
    from . import cache, executors, operators, runner_inputs, scheduler, settings, translations, worker_pool, cli, workspace

import bpy
from . import event_tick, bundle_sync

# Public API (Contracts Phase 1-4)
from .cache import get_cache_dir
from .executors import TaskExecutionError
from .scheduler import (
    TaskSession,
    clear_state,
    get_logs,
    get_selected_work_item,
    get_session,
    get_snapshot,
    get_state,
    get_zone_work_items,
    run_sync,
    set_selected_work_item,
)

__all__ = (
    "TaskExecutionError",
    "TaskSession",
    "clear_state",
    "get_cache_dir",
    "get_logs",
    "get_selected_work_item",
    "get_session",
    "get_snapshot",
    "get_state",
    "get_zone_work_items",
    "run_sync",
    "set_selected_work_item",
    "register",
    "unregister",
)

_addon_keymaps: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []

_TASK_KEYMAP_BINDINGS = (
    ("node.task_run", "F5", False, False, False),
    ("node.task_run_to_selected", "F10", True, False, False),
    ("node.task_step", "F10", False, False, False),
    ("node.task_continue", "F6", False, False, False),
    ("node.task_stop", "F5", False, True, False),
    ("node.task_toggle_breakpoint", "F9", False, False, False),
)


def _register_keymaps() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    kc = wm.keyconfigs.addon
    if kc is None:
        return
    km = kc.keymaps.new(name="Node Editor", space_type='NODE_EDITOR')
    for idname, key_type, ctrl, shift, alt in _TASK_KEYMAP_BINDINGS:
        kmi = km.keymap_items.new(
            idname,
            type=key_type,
            value='PRESS',
            ctrl=ctrl,
            shift=shift,
            alt=alt,
        )
        _addon_keymaps.append((km, kmi))


def _unregister_keymaps() -> None:
    for km, kmi in _addon_keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _addon_keymaps.clear()


def register() -> None:
    from bpy.utils import register_class

    for cls in (*operators.classes, *settings.classes):
        register_class(cls)

    settings.register_properties()
    runner_inputs.register()
    event_tick.register()
    bundle_sync.register()
    workspace.register()
    bpy.types.Scene.task_runner_tree = bpy.props.PointerProperty(
        name="Task Tree", description="Task Node Tree to run from the 3D Viewport",
        type=bpy.types.NodeTree,
        poll=lambda _self, tree: tree.bl_idname == 'TaskNodeTree',
        update=lambda self, _ctx: runner_inputs.ensure_scene_overrides(self, self.task_runner_tree),
    )
    cli.register()
    if settings.migrate_settings_on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(settings.migrate_settings_on_load)
    translations.register()

    _register_keymaps()

    if scheduler.on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(scheduler.on_load_pre)
    if scheduler.on_undo_redo_pre not in bpy.app.handlers.undo_pre:
        bpy.app.handlers.undo_pre.append(scheduler.on_undo_redo_pre)
    if scheduler.on_undo_redo_pre not in bpy.app.handlers.redo_pre:
        bpy.app.handlers.redo_pre.append(scheduler.on_undo_redo_pre)


def unregister() -> None:
    from bpy.utils import unregister_class

    cli.unregister()
    event_tick.unregister()
    bundle_sync.unregister()
    workspace.unregister()
    runner_inputs.unregister()
    if hasattr(bpy.types.Scene, "task_runner_tree"):
        del bpy.types.Scene.task_runner_tree
    if bpy.app.timers.is_registered(scheduler._trace_pulse):
        bpy.app.timers.unregister(scheduler._trace_pulse)
    if settings.migrate_settings_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(settings.migrate_settings_on_load)
    settings.unregister_properties()
    translations.unregister()

    if scheduler.on_undo_redo_pre in bpy.app.handlers.redo_pre:
        bpy.app.handlers.redo_pre.remove(scheduler.on_undo_redo_pre)
    if scheduler.on_undo_redo_pre in bpy.app.handlers.undo_pre:
        bpy.app.handlers.undo_pre.remove(scheduler.on_undo_redo_pre)
    if scheduler.on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(scheduler.on_load_pre)

    _unregister_keymaps()

    for cls in reversed((*operators.classes, *settings.classes)):
        if cls.is_registered:
            unregister_class(cls)
