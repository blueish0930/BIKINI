# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
"""Per-Scene Group Input override storage and helpers for Task Runner and CLI."""

from __future__ import annotations

import json
import math
from typing import Any

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup


_SOCKET_TYPE_TO_PROP = {
    "NodeSocketFloat": "float_val",
    "NodeSocketInt": "int_val",
    "NodeSocketBool": "bool_val",
    "NodeSocketString": "string_val",
    "NodeSocketVector": "vector_val",
    "NodeSocketColor": "color_val",
    "NodeSocketObject": "object_val",
    "NodeSocketCollection": "collection_val",
    "NodeSocketMaterial": "material_val",
    "NodeSocketImage": "image_val",
    "NodeSocketBundle": "string_val",
}


def get_tree_input_sockets(tree) -> list[Any]:
    """Return all non-Exec INPUT interface sockets of a TaskNodeTree in order."""
    if tree is None or not hasattr(tree, "interface"):
        return []
    result = []
    for item in tree.interface.items_tree:
        if getattr(item, "item_type", "") != 'SOCKET':
            continue
        if getattr(item, "in_out", "") != 'INPUT':
            continue
        stype = getattr(item, "socket_type", "")
        if stype in ("NodeSocketTaskExec", "NodeSocketVirtual"):
            continue
        result.append(item)
    return result


def _prop_name_for_socket(sock_item) -> str | None:
    stype = getattr(sock_item, "socket_type", "")
    if stype == "NodeSocketString" and getattr(sock_item, "subtype", 'NONE') in ('FILE_PATH', 'DIR_PATH'):
        return "filepath_val"
    return _SOCKET_TYPE_TO_PROP.get(stype)


def _read_interface_default(sock_item) -> Any:
    stype = getattr(sock_item, "socket_type", "")
    if not hasattr(sock_item, "default_value"):
        return {} if stype == "NodeSocketBundle" else None
    val = sock_item.default_value
    if stype in ("NodeSocketVector", "NodeSocketColor"):
        return tuple(float(v) for v in val)
    if stype == "NodeSocketBundle":
        return {}
    return val


def _apply_value_to_override(entry, sock_item, value: Any) -> None:
    pname = _prop_name_for_socket(sock_item)
    if not pname:
        return
    stype = getattr(sock_item, "socket_type", "")
    if pname == "float_val":
        entry.float_val = float(value) if value is not None else 0.0
    elif pname == "int_val":
        entry.int_val = int(value) if value is not None else 0
    elif pname == "bool_val":
        entry.bool_val = bool(value)
    elif pname in ("string_val", "filepath_val"):
        if stype == "NodeSocketBundle" and isinstance(value, dict):
            setattr(entry, pname, json.dumps(value, ensure_ascii=False))
        else:
            setattr(entry, pname, "" if value is None else str(value))
    elif pname == "vector_val":
        vec = tuple(float(v) for v in value) if value is not None else (0.0, 0.0, 0.0)
        entry.vector_val = vec[:3]
    elif pname == "color_val":
        col = tuple(float(v) for v in value) if value is not None else (1.0, 1.0, 1.0, 1.0)
        entry.color_val = col[:4]
    elif pname in ("object_val", "collection_val", "material_val", "image_val"):
        setattr(entry, pname, value)


def _read_override_value(entry, sock_item) -> Any:
    pname = _prop_name_for_socket(sock_item)
    if not pname:
        return _read_interface_default(sock_item)
    stype = getattr(sock_item, "socket_type", "")
    val = getattr(entry, pname)
    if stype in ("NodeSocketVector", "NodeSocketColor"):
        return tuple(float(v) for v in val)
    if stype == "NodeSocketBundle":
        try:
            parsed = json.loads(val or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return val


def find_override_entry(scene, tree_name: str, identifier: str):
    if scene is None or not hasattr(scene, "task_runner_overrides"):
        return None
    for entry in scene.task_runner_overrides:
        if entry.tree_name == tree_name and entry.identifier == identifier:
            return entry
    return None


def ensure_scene_overrides(scene, tree) -> None:
    """Ensure every non-Exec Group Input of `tree` has a Scene override entry seeded from defaults."""
    if scene is None or tree is None or not hasattr(scene, "task_runner_overrides"):
        return
    for sock_item in get_tree_input_sockets(tree):
        entry = find_override_entry(scene, tree.name, sock_item.identifier)
        if entry is None:
            entry = scene.task_runner_overrides.add()
            entry.tree_name = tree.name
            entry.identifier = sock_item.identifier
            _apply_value_to_override(entry, sock_item, _read_interface_default(sock_item))


def coerce_cli_input(sock_item, raw: str) -> Any:
    stype = getattr(sock_item, "socket_type", "")
    if stype == "NodeSocketString":
        return raw
    if stype == "NodeSocketBool":
        if raw.lower() not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError(f"{sock_item.name}: expected a boolean")
        return raw.lower() in {"true", "1", "yes"}
    if stype == "NodeSocketInt":
        return int(raw)
    if stype == "NodeSocketFloat":
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"{sock_item.name}: expected a finite float")
        return val
    if stype in ("NodeSocketVector", "NodeSocketColor"):
        vals = json.loads(raw) if raw.lstrip().startswith("[") else raw.split(",")
        size = 3 if stype == "NodeSocketVector" else 4
        if not isinstance(vals, list) or len(vals) != size:
            raise ValueError(f"{sock_item.name}: expected {size} components")
        return tuple(float(v) for v in vals)
    if stype == "NodeSocketBundle":
        val = json.loads(raw)
        if not isinstance(val, dict):
            raise ValueError(f"{sock_item.name}: expected a JSON object")
        return val
    coll = {
        "NodeSocketObject": "objects",
        "NodeSocketCollection": "collections",
        "NodeSocketMaterial": "materials",
        "NodeSocketImage": "images",
    }.get(stype)
    if coll:
        if raw.lower() == "null":
            return None
        obj = getattr(bpy.data, coll).get(raw)
        if obj is None:
            raise ValueError(f"{sock_item.name}: {stype} datablock '{raw}' not found")
        return obj
    return raw


def collect_root_group_inputs(
    tree,
    scene=None,
    input_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve root Group Input values: CLI/explicit override > Scene Runner override > default."""
    resolved: dict[str, Any] = {}
    if tree is None:
        return resolved
    explicit = input_overrides or {}
    for sock_item in get_tree_input_sockets(tree):
        ident = sock_item.identifier
        name = sock_item.name
        if ident in explicit:
            resolved[ident] = explicit[ident]
            continue
        if name in explicit:
            resolved[ident] = explicit[name]
            continue
        entry = find_override_entry(scene, tree.name, ident) if scene is not None else None
        if entry is not None:
            resolved[ident] = _read_override_value(entry, sock_item)
        else:
            resolved[ident] = _read_interface_default(sock_item)
    return resolved


class TaskRunnerInputOverride(PropertyGroup):
    tree_name: StringProperty(name="Tree Name", description="Task Node Tree owning this parameter")
    identifier: StringProperty(name="Socket Identifier", description="Group Input socket identifier")
    float_val: FloatProperty(name="Value", description="Scene override float value")
    int_val: IntProperty(name="Value", description="Scene override integer value")
    bool_val: BoolProperty(name="Value", description="Scene override boolean value")
    string_val: StringProperty(name="Value", description="Scene override string value")
    filepath_val: StringProperty(name="Value", description="Scene override file path value", subtype='FILE_PATH')
    vector_val: FloatVectorProperty(name="Value", description="Scene override 3D vector value", size=3)
    color_val: FloatVectorProperty(name="Value", description="Scene override RGBA color value", size=4, subtype='COLOR', min=0.0, max=1.0)
    object_val: PointerProperty(name="Value", description="Scene override Object value", type=bpy.types.Object)
    collection_val: PointerProperty(name="Value", description="Scene override Collection value", type=bpy.types.Collection)
    material_val: PointerProperty(name="Value", description="Scene override Material value", type=bpy.types.Material)
    image_val: PointerProperty(name="Value", description="Scene override Image value", type=bpy.types.Image)


class NODE_OT_task_runner_sync_inputs(Operator):
    """Initialize Scene-level Task Runner overrides from the tree's Group Input defaults"""
    bl_idname = "node.task_runner_sync_inputs"
    bl_label = "Initialize Runner Inputs"
    bl_description = "Create Scene override entries for this Task tree's Group Inputs"
    bl_options = {'INTERNAL'}

    tree_name: StringProperty(
        name="Tree Name",
        description="Name of the Task Node Tree to initialize overrides for",
        default="",
    )

    def execute(self, context):
        scene = context.scene
        tree = bpy.data.node_groups.get(self.tree_name) if self.tree_name else getattr(scene, "task_runner_tree", None)
        if scene is None or tree is None:
            return {'CANCELLED'}
        ensure_scene_overrides(scene, tree)
        return {'FINISHED'}


class NODE_OT_task_runner_reset_inputs(Operator):
    """Reset Scene-level Task Runner parameter overrides back to Group Input defaults"""
    bl_idname = "node.task_runner_reset_inputs"
    bl_label = "Reset to Defaults"
    bl_description = "Reset Scene-level Task Runner overrides back to Group Input defaults"
    bl_options = {'REGISTER', 'UNDO'}

    tree_name: StringProperty(
        name="Tree Name",
        description="Name of the Task Node Tree whose Scene overrides will be reset",
        default="",
    )
    identifier: StringProperty(
        name="Socket Identifier",
        description="Specific Group Input identifier to reset, or empty to reset all inputs",
        default="",
    )

    def execute(self, context):
        scene = context.scene
        tree = bpy.data.node_groups.get(self.tree_name) if self.tree_name else getattr(scene, "task_runner_tree", None)
        if scene is None or tree is None or not hasattr(scene, "task_runner_overrides"):
            return {'CANCELLED'}
        for sock_item in get_tree_input_sockets(tree):
            if self.identifier and sock_item.identifier != self.identifier:
                continue
            entry = find_override_entry(scene, tree.name, sock_item.identifier)
            if entry is None:
                entry = scene.task_runner_overrides.add()
                entry.tree_name = tree.name
                entry.identifier = sock_item.identifier
            _apply_value_to_override(entry, sock_item, _read_interface_default(sock_item))
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


_CLASSES = (
    TaskRunnerInputOverride,
    NODE_OT_task_runner_sync_inputs,
    NODE_OT_task_runner_reset_inputs,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.task_runner_overrides = CollectionProperty(
        type=TaskRunnerInputOverride,
        name="Task Runner Overrides",
        description="Per-Scene parameter overrides for Task Runner Group Inputs",
    )


def unregister():
    if hasattr(bpy.types.Scene, "task_runner_overrides"):
        del bpy.types.Scene.task_runner_overrides
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
