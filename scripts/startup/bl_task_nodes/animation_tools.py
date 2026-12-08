# SPDX-License-Identifier: GPL-2.0-or-later
"""Timeline, layered actions, keyframes and shape-key actions."""

import math
import bpy
from .production_common import targets, frame_range, fps, fcurves, TaskExecutionError


def set_timeline(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    if inputs.get("Set Frame Range", False):
        start, end = frame_range(inputs, scene)
        step = int(inputs.get("Frame Step", 1))
        if step < 1:
            raise TaskExecutionError("Frame Step must be positive")
        scene.frame_start = start
        scene.frame_end = end
        scene.frame_step = step
    if inputs.get("Set FPS", False):
        fps(scene, inputs.get("FPS", 24))
    if inputs.get("Set Frame", True):
        subframe = float(inputs.get("Subframe", 0))
        if not math.isfinite(subframe) or not 0 <= subframe < 1:
            raise TaskExecutionError("Subframe must be in [0, 1)")
        scene.frame_set(int(inputs.get("Frame", 1)), subframe=subframe)
    return {"Current Frame": scene.frame_current}


def _keyframe_frame(inputs):
    frame = float(inputs.get("Frame", 1))
    if not math.isfinite(frame):
        raise TaskExecutionError("Frame must be finite")
    return frame


def keyframe(node, inputs, ctx):
    objects = targets(inputs, ctx)
    operation = inputs.get("Operation", "INSERT")
    if operation == "CLEAR_ALL":
        for obj in objects:
            obj.animation_data_clear()
        return {}
    target = inputs.get("Target", "LOCATION")
    frame = _keyframe_frame(inputs)
    for obj in objects:
        rotation = (
            "rotation_quaternion"
            if obj.rotation_mode == "QUATERNION"
            else "rotation_axis_angle" if obj.rotation_mode == "AXIS_ANGLE" else "rotation_euler"
        )
        paths = {
            "LOCATION": ["location"],
            "ROTATION": [rotation],
            "SCALE": ["scale"],
            "LOC_ROT_SCALE": ["location", rotation, "scale"],
            "DATA_PATH": [str(inputs.get("Data Path") or "")],
        }[target]
        for data_path in paths:
            if not data_path:
                raise TaskExecutionError("Data Path is required")
            obj.path_resolve(data_path)
            kwargs = {
                "data_path": data_path,
                "frame": frame,
                "index": int(inputs.get("Index", -1)) if target == "DATA_PATH" else -1,
            }
            if operation == "INSERT":
                if not obj.keyframe_insert(**kwargs):
                    raise TaskExecutionError(f"Cannot keyframe {obj.name}.{data_path}")
            else:
                obj.keyframe_delete(**kwargs)
        interpolation = inputs.get("Interpolation", "KEEP")
        if operation == "INSERT" and interpolation != "KEEP":
            for curve in fcurves(obj):
                if curve.data_path in paths:
                    for point in curve.keyframe_points:
                        if abs(point.co.x - frame) < 1e-4:
                            point.interpolation = interpolation
    return {}


def action_nla(node, inputs, ctx):
    objects = targets(inputs, ctx)
    operation = inputs.get("Operation", "ASSIGN_ACTION")
    name = str(inputs.get("Action Name") or "")
    if operation == "ASSIGN_ACTION" and name not in bpy.data.actions:
        raise TaskExecutionError(f"Action not found: {name}")
    for obj in objects:
        data = obj.animation_data_create()
        if operation == "ASSIGN_ACTION":
            data.action = bpy.data.actions[name]
            suitable = list(data.action_suitable_slots)
            if suitable:
                data.action_slot = suitable[0]
        elif operation == "CLEAR_ACTION":
            data.action = None
        elif operation == "DUPLICATE_ACTION":
            if not data.action:
                raise TaskExecutionError(f"{obj.name} has no active Action")
            previous_slot = data.action_slot
            copied = data.action.copy()
            copied.name = name or data.action.name + "_Copy"
            data.action = copied
            if previous_slot:
                matching = next(
                    (s for s in copied.slots if s.identifier == previous_slot.identifier), None
                )
                if matching:
                    data.action_slot = matching
        elif operation == "PUSH_DOWN_TO_NLA":
            action = data.action
            slot = data.action_slot
            if not action:
                raise TaskExecutionError(f"{obj.name} has no active Action")
            track = data.nla_tracks.new()
            track.name = str(inputs.get("Track Name") or action.name)
            strip = track.strips.new(action.name, int(action.frame_range[0]), action)
            if slot:
                strip.action_slot = slot
            data.action = None
        elif operation == "CLEAR_NLA_TRACKS":
            for track in list(data.nla_tracks):
                data.nla_tracks.remove(track)
        elif operation == "SET_TRACK_MUTE":
            name = str(inputs.get("Track Name") or "")
            found = [t for t in data.nla_tracks if not name or t.name == name]
            if not found:
                raise TaskExecutionError(f"NLA track not found: {name}")
            for track in found:
                track.mute = bool(inputs.get("Mute", True))
    return {}


def shape_keys(node, inputs, ctx):
    objects = targets(inputs, ctx, "MESH")
    operation = inputs.get("Operation", "SET_VALUE")
    name = str(inputs.get("Key Name") or "Key")
    frame = _keyframe_frame(inputs) if operation == "SET_VALUE" and inputs.get("Keyframe") else None
    for obj in objects:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        keys = obj.data.shape_keys
        if operation in {"ADD", "NEW_FROM_MIX"}:
            if not keys:
                obj.shape_key_add(name="Basis", from_mix=False)
            obj.shape_key_add(name=name, from_mix=operation == "NEW_FROM_MIX")
        elif operation == "CLEAR_ALL":
            obj.shape_key_clear()
        elif operation == "APPLY_ALL":
            if not keys:
                continue
            mixed = obj.shape_key_add(name="_Task_Mixed", from_mix=True)
            coordinates = [tuple(v.co) for v in mixed.data]
            obj.shape_key_clear()
            for vertex, co in zip(obj.data.vertices, coordinates):
                vertex.co = co
            obj.data.update()
        else:
            block = keys.key_blocks.get(name) if keys else None
            if not block:
                raise TaskExecutionError(f"Shape Key not found on {obj.name}: {name}")
            if operation == "REMOVE":
                obj.shape_key_remove(block)
            else:
                block.value = float(inputs.get("Value", 1))
                if frame is not None:
                    block.keyframe_insert("value", frame=frame)
    return {}


HANDLERS = {
    "TaskNodeSetTimeline": set_timeline,
    "TaskNodeKeyframe": keyframe,
    "TaskNodeActionNLA": action_nla,
    "TaskNodeShapeKeys": shape_keys,
}
