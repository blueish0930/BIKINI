# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Explicitly armed, once-per-frame Task events with recursion and breakpoint guards."""

from contextlib import nullcontext
from pathlib import Path

import bpy
from . import scheduler

_RUNNING = False
_LAST_FRAME = {}
_DELTA = {}
_LOAD_ARMED = set()


def tick_nodes(tree):
    return [n for n in tree.nodes if n.bl_idname == "TaskNodeEventTick" and not n.mute]


def enable(tree, enabled=True):
    tree.task_tick_enabled = enabled
    _LAST_FRAME.pop(tree.name, None)
    _DELTA.pop(tree.name, None)
    scheduler.tag_node_editors_redraw()


def outputs(tree, scene):
    fps = scene.render.fps / scene.render.fps_base
    return {
        "Frame": scene.frame_current,
        "Time": scene.frame_current_final / fps,
        "Delta Seconds": _DELTA.get(tree.name, 1.0 / fps),
    }


@bpy.app.handlers.persistent
def frame_changed(scene, _depsgraph=None):
    global _RUNNING
    if _RUNNING:
        return
    _RUNNING = True
    try:
        for tree in list(bpy.data.node_groups):
            if tree.bl_idname != "TaskNodeTree" or not tree.task_tick_enabled:
                continue
            nodes = tick_nodes(tree)
            if not nodes:
                enable(tree, False)
                continue
            previous = scheduler.get_session(tree)
            if previous and previous.status in {"RUNNING", "PAUSED"}:
                continue
            frame = scene.frame_current
            key = (scene.as_pointer(), frame)
            old = _LAST_FRAME.get(tree.name)
            if old == key:
                continue
            fps = scene.render.fps / scene.render.fps_base
            _DELTA[tree.name] = (frame - old[1]) / fps if old and old[0] == key[0] else 1.0 / fps
            _LAST_FRAME[tree.name] = key
            variables = previous.final_variables if previous and previous.status == "DONE" else None
            for node in nodes:
                session = scheduler.start_session(
                    tree,
                    start_node=node.name,
                    push_undo=False,
                    variable_overrides=variables,
                    respect_breakpoints=True,
                )
                session.run_to_pause_or_done()
                if session.status == "FAILED":
                    enable(tree, False)
                    break
                if session.status == "PAUSED":
                    break
                variables = session.final_variables
    finally:
        _RUNNING = False


def hook_nodes(tree):
    return [node for node in tree.nodes if node.bl_idname == "TaskNodeEventHook" and not node.mute]


def enable_hooks(tree, enabled=True):
    tree.task_hooks_enabled = enabled
    scheduler.tag_node_editors_redraw()


def arm_for_run(tree):
    has_tick = bool(tick_nodes(tree))
    has_hooks = bool(hook_nodes(tree))
    if has_tick:
        enable(tree)
    if has_hooks:
        enable_hooks(tree)
    return has_tick or has_hooks


def _dispatch(event, filename="", scene=None):
    global _RUNNING
    if _RUNNING:
        return
    _RUNNING = True
    try:
        for tree in list(bpy.data.node_groups):
            if tree.bl_idname != "TaskNodeTree" or not tree.task_hooks_enabled:
                continue
            previous = scheduler.get_session(tree)
            if previous and previous.status in {"RUNNING", "PAUSED"}:
                continue
            variables = previous.final_variables if previous and previous.status == "DONE" else None
            for node in hook_nodes(tree):
                menu = node.inputs["Event"]
                enabled = node.inputs["Enabled"]
                if (not menu.is_linked and menu.default_value != event) or (
                    not enabled.is_linked and not enabled.default_value
                ):
                    continue
                session = scheduler.start_session(
                    tree,
                    start_node=node.name,
                    push_undo=False,
                    variable_overrides=variables,
                    respect_breakpoints=True,
                )
                context = bpy.context
                override = nullcontext()
                if scene is not None:
                    session.active_scene = scene
                    if context.scene != scene:
                        session.active_view_layer = scene.view_layers[0]
                        override = context.temp_override(
                            scene=scene, view_layer=session.active_view_layer
                        )
                session.event_data = (event, filename or bpy.data.filepath)
                with override:
                    session.run_to_pause_or_done()
                if session.status == "PAUSED":
                    break
                if session.status == "FAILED":
                    enable_hooks(tree, False)
                    break
                variables = session.final_variables
    finally:
        _RUNNING = False


@bpy.app.handlers.persistent
def save_pre(filename):
    _dispatch("ON_SAVE_PRE", filename)


@bpy.app.handlers.persistent
def save_post(filename):
    _dispatch("ON_SAVE_POST", filename)


@bpy.app.handlers.persistent
def render_complete(scene):
    _dispatch("ON_RENDER_COMPLETE", scene=scene)


@bpy.app.handlers.persistent
def render_write(scene):
    _dispatch("ON_RENDER_WRITE", scene.render.frame_path(frame=scene.frame_current), scene)


@bpy.app.handlers.persistent
def load_pre(filename):
    _LOAD_ARMED.clear()
    # Keep an explicit arm only when reloading the same project.
    if (
        filename
        and bpy.data.filepath
        and Path(filename).resolve() == Path(bpy.data.filepath).resolve()
    ):
        _LOAD_ARMED.update(
            tree.name
            for tree in bpy.data.node_groups
            if tree.bl_idname == "TaskNodeTree" and tree.task_hooks_enabled
        )
    reset()


@bpy.app.handlers.persistent
def load_post(filename):
    armed = set(_LOAD_ARMED)
    _LOAD_ARMED.clear()
    for tree in bpy.data.node_groups:
        if tree.bl_idname == "TaskNodeTree":
            enable_hooks(tree, tree.name in armed and bool(hook_nodes(tree)))
    _dispatch("ON_LOAD_POST", filename)


def _handlers():
    return (
        (bpy.app.handlers.frame_change_post, frame_changed),
        (bpy.app.handlers.save_pre, save_pre),
        (bpy.app.handlers.save_post, save_post),
        (bpy.app.handlers.render_complete, render_complete),
        (bpy.app.handlers.render_write, render_write),
        (bpy.app.handlers.load_pre, load_pre),
        (bpy.app.handlers.load_post, load_post),
    )


@bpy.app.handlers.persistent
def reset(_dummy=None):
    _LAST_FRAME.clear()
    _DELTA.clear()
    for tree in getattr(bpy.data, "node_groups", ()):
        if hasattr(tree, "task_tick_enabled"):
            tree.task_tick_enabled = False
        if hasattr(tree, "task_hooks_enabled"):
            tree.task_hooks_enabled = False


class NODE_OT_task_toggle_tick(bpy.types.Operator):
    """Enable or stop Event Tick for the visible Task tree"""

    bl_idname = "node.task_toggle_tick"
    bl_label = "Event Tick"

    @classmethod
    def poll(cls, context):
        from .operators import _get_active_task_tree

        tree = _get_active_task_tree(context)
        return tree is not None and bool(tick_nodes(tree))

    def execute(self, context):
        from .operators import _get_active_task_tree

        tree = _get_active_task_tree(context)
        enable(tree, not tree.task_tick_enabled)
        return {"FINISHED"}


def register():
    bpy.types.NodeTree.task_tick_enabled = bpy.props.BoolProperty(
        name="Event Tick",
        description="Run Event Tick once for each scene frame change",
        options={"SKIP_SAVE"},
    )
    bpy.types.NodeTree.task_hooks_enabled = bpy.props.BoolProperty(
        name="Event Hook",
        description="Listen for Blender lifecycle events in this task tree",
        options={"SKIP_SAVE"},
    )
    bpy.utils.register_class(NODE_OT_task_toggle_tick)
    for handlers, callback in _handlers():
        if callback not in handlers:
            handlers.append(callback)


def unregister():
    reset()
    _LOAD_ARMED.clear()
    for handlers, callback in _handlers():
        if callback in handlers:
            handlers.remove(callback)
    bpy.utils.unregister_class(NODE_OT_task_toggle_tick)
    del bpy.types.NodeTree.task_tick_enabled
    del bpy.types.NodeTree.task_hooks_enabled
