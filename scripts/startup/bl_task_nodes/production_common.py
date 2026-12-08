# SPDX-License-Identifier: GPL-2.0-or-later
"""Shared validation for production actions. No graph evaluation or implicit targets."""

from pathlib import Path
import math
import bpy
from .executors import TaskExecutionError
from .artist_tools import _targets, _object_context, _op


def targets(inputs, ctx, kind=None):
    result = _targets(inputs, ctx, mesh=kind == "MESH")
    if kind and any(obj.type != kind for obj in result):
        raise TaskExecutionError(f"Targets must all be {kind} objects")
    return result


def frame_range(inputs, scene):
    start = int(inputs.get("Frame Start", scene.frame_start))
    end = int(inputs.get("Frame End", scene.frame_end))
    if end < start:
        raise TaskExecutionError("Frame End must be greater than or equal to Frame Start")
    return start, end


def path(value, *, directory=False):
    text = str(value or "").strip()
    if not text:
        raise TaskExecutionError("A file or directory path is required")
    result = Path(bpy.path.abspath(text)).resolve()
    (result if directory else result.parent).mkdir(parents=True, exist_ok=True)
    return result


def fps(scene, value):
    value = float(value)
    if not math.isfinite(value) or value <= 0 or value > 100000:
        raise TaskExecutionError("FPS must be finite and positive")
    scene.render.fps = max(1, min(32767, round(value)))
    scene.render.fps_base = scene.render.fps / value


def fcurves(obj):
    animation = obj.animation_data
    action = animation.action if animation else None
    if not action:
        return
    slot = getattr(animation, "action_slot", None)
    for layer in action.layers:
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", ()):
                if slot is None or bag.slot_handle == slot.handle:
                    yield from bag.fcurves


def run(operator, **kwargs):
    return _op(operator, **kwargs)
