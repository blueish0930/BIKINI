# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Execution handlers for Phase 1-4 Task Node Editor (NTREE_TASK) nodes."""

from __future__ import annotations

import ast
import csv
import fnmatch
import glob
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Any

import bpy
from mathutils import Euler, Vector


class TaskExecutionError(RuntimeError):
    """Raised when a Task node fails during input validation or execution."""


PURE_NODE_IDNAMES: frozenset[str] = frozenset({
    "TaskNodeCreatePrimitive",
    "TaskNodeGetObjectData",
    "TaskNodeInspectObject",
    # Phase 1+2
    "TaskNodeGetProperty",
    "TaskNodeQueryObjects",
    # Phase 3+4 Sources & Queries
    "TaskNodeFindFiles",
    "TaskNodeReadData",
    "TaskNodeRange",
    "TaskNodeSceneInfo",
    # Phase 3+4 & Phase 5 Pure Utilities
    "TaskNodeSplitPath",
    "TaskNodeListOp",
    "TaskNodeMakeBundle",
    "TaskNodeModifierSettings",
    "TaskNodeSettings",
    "TaskNodeMakeList",
    "TaskNodeInputObject",
    "TaskNodeInputCollection",
    "TaskNodeInputMaterial",
    "TaskNodeInputImage",
    "TaskNodeInputText",
    "TaskNodeInputFilePath",
    "TaskNodeInputFolderPath",
    "TaskNodeExportSettings",
    "TaskNodeBreakBundle",
    "TaskNodeGetVariable",
    "FunctionNodeSplitString",
})

# Fallback table for List<T> sockets in case display_shape has not yet been
# refreshed by a node-tree update pass.
LIST_INPUT_SOCKETS: frozenset[tuple[str, str]] = frozenset({
    ("TaskNodeSetObjectData", "Objects"),
    ("TaskNodeMeshOps", "Objects"),
    ("TaskNodeUVOps", "Objects"),
    ("TaskNodeSetOrigin", "Objects"),
    ("TaskNodeSceneCleanup", "Objects"),
    ("TaskNodeDeleteObject", "Objects"),
    ("TaskNodeDuplicateObject", "Objects"),
    ("TaskNodeTransformObject", "Objects"),
    ("TaskNodeAssignMaterial", "Objects"),
    ("TaskNodeManageCollection", "Objects"),
    ("TaskNodeSetParent", "Children"),
    ("TaskNodeModifyModifiers", "Objects"),
    ("TaskNodeRunGeometryNodes", "Objects"),
    ("TaskNodeRunOperator", "Objects"),
    ("TaskNodeSetProperty", "Objects"),
    ("TaskNodeForEach", "List"),
    ("TaskNodeExportAsset", "Objects"),
    ("TaskNodeWriteData", "Rows"),
    ("TaskNodeBakeTexture", "High Poly Objects"),
    ("TaskNodeListOp", "List"),
    ("TaskNodeListOp", "List B"),
})

LIST_OUTPUT_SOCKETS: frozenset[tuple[str, str]] = frozenset({
    ("TaskNodeRunImageNodes", "Images"),
    ("TaskNodeMeshOps", "Objects"),
    ("TaskNodeDuplicateObject", "Objects"),
    ("TaskNodeModifyModifiers", "Objects"),
    ("TaskNodeQueryObjects", "Objects"),
    ("TaskNodeFindFiles", "Paths"),
    ("TaskNodeReadData", "Bundles"),
    ("TaskNodeRange", "Ints"),
    ("TaskNodeRange", "Floats"),
    ("TaskNodeImportAsset", "Objects"),
    ("TaskNodeListOp", "List"),
    ("TaskNodeMakeList", "List"),
    ("FunctionNodeSplitString", "List"),
})

_STATIC_RUN_GEO_INPUTS: frozenset[str] = frozenset({
    "Exec",
    "Objects",
    "Mode",
    "Modifier Name",
})

_STATIC_RUN_IMAGE_INPUTS: frozenset[str] = frozenset({
    "Exec",
    "Image Name",
    "Save Path",
})

_SCRIPT_TYPE_DEFAULTS: dict[str, Any] = {
    "FLOAT": 0.0,
    "VALUE": 0.0,
    "INT": 0,
    "BOOLEAN": False,
    "VECTOR": (0.0, 0.0, 0.0),
    "RGBA": (0.0, 0.0, 0.0, 1.0),
    "STRING": "",
    "OBJECT": None,
    "COLLECTION": None,
    "MATERIAL": None,
    "IMAGE": None,
    "BUNDLE": {},
}

_EXT_TO_FORMAT: dict[str, str] = {
    ".obj": "OBJ",
    ".fbx": "FBX",
    ".gltf": "GLTF",
    ".glb": "GLTF",
    ".usd": "USD",
    ".usda": "USD",
    ".usdc": "USD",
    ".usdz": "USD",
    ".abc": "ALEMBIC",
    ".stl": "STL",
    ".ply": "PLY",
    ".blend": "BLEND_OBJECTS",
}


class ExecutionContext:
    """Per-node execution context passed to every Task node handler."""

    __slots__ = ("bpy_context", "session", "tree", "node")

    def __init__(self, bpy_context, session, tree, node) -> None:
        self.bpy_context = bpy_context
        self.session = session
        self.tree = tree
        self.node = node

    def log(self, message: str, level: str = "INFO") -> None:
        self.session.add_log(
            level=level,
            tree_name=self.tree.name,
            node_name=self.node.name,
            message=str(message),
        )


# ---------------------------------------------------------------------------
# Parsing, Path & RNA Helpers
# ---------------------------------------------------------------------------

def _parse_python_literal(text: str) -> Any:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        return ast.literal_eval(raw)
    except Exception:
        pass
    try:
        return json.loads(raw)
    except Exception as exc:
        raise TaskExecutionError(f"Failed to parse literal value {raw!r}: {exc}") from exc


def _parse_dict_literal(text: str, field_name: str = "Settings") -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    val = _parse_python_literal(raw)
    if not isinstance(val, dict):
        raise TaskExecutionError(f"{field_name} must evaluate to a dict, got {type(val).__name__}")
    return val


def _get_source_blend_filepath() -> str:
    env_path = os.environ.get("BIKINI_TASK_SOURCE_BLEND_FILE", "").strip()
    if env_path:
        return env_path
    return getattr(bpy.data, "filepath", "") or ""


def _resolve_abs_path(path_str: str) -> str:
    raw = (path_str or "").strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        src_blend = _get_source_blend_filepath()
        if src_blend:
            return bpy.path.abspath(raw, start=os.path.dirname(src_blend))
        return bpy.path.abspath(raw)
    return raw


_PATH_TOKEN_RE = re.compile(
    r"""
    (?:\.?([A-Za-z_][A-Za-z0-9_]*))
    |(?:\[(?:"([^"]*)"|'([^']*)'|(-?\d+))\])
    """,
    re.VERBOSE,
)


def _tokenize_rna_path(data_path: str) -> list[tuple[str, Any]]:
    path = (data_path or "").strip()
    if not path:
        raise TaskExecutionError("Data Path must not be empty")
    tokens: list[tuple[str, Any]] = []
    pos = 0
    while pos < len(path):
        match = _PATH_TOKEN_RE.match(path, pos)
        if not match:
            raise TaskExecutionError(f"Invalid Data Path syntax near {path[pos:]!r} in {data_path!r}")
        attr, dq_key, sq_key, idx = match.groups()
        if attr is not None:
            tokens.append(("attr", attr))
        elif dq_key is not None:
            tokens.append(("key", dq_key))
        elif sq_key is not None:
            tokens.append(("key", sq_key))
        else:
            tokens.append(("index", int(idx)))
        pos = match.end()
    return tokens


def _resolve_rna_path(target: Any, data_path: str) -> Any:
    path = (data_path or "").strip()
    if not path:
        raise TaskExecutionError("Data Path must not be empty")
    if hasattr(target, "path_resolve"):
        try:
            return target.path_resolve(path)
        except Exception:
            pass
    cur = target
    for kind, token in _tokenize_rna_path(path):
        if kind == "attr":
            cur = getattr(cur, token)
        else:
            cur = cur[token]
    return cur


def _set_rna_path(target: Any, data_path: str, value: Any) -> None:
    tokens = _tokenize_rna_path(data_path)
    if not tokens:
        raise TaskExecutionError(f"Invalid empty Data Path: {data_path!r}")
    parent = target
    for kind, token in tokens[:-1]:
        if kind == "attr":
            parent = getattr(parent, token)
        else:
            parent = parent[token]

    last_kind, last_token = tokens[-1]
    if last_kind == "attr":
        setattr(parent, last_token, value)
    else:
        parent[last_token] = value


def _apply_rna_settings(target: Any, settings: dict[str, Any]) -> None:
    for key, val in settings.items():
        if key == 'custom_profile' and hasattr(target, 'custom_profile'):
            if val is not None and getattr(target, 'profile_type', '') == 'CUSTOM':
                # Curve sockets store CurveMapping; Bevel stores a CurveProfile path.
                # Sample the actual mapping, including its handles, into that path.
                if isinstance(val,dict) and '__task_curve__' in val:
                    samples=val['__task_curve__'][0]
                else:
                    val.initialize();val.update()
                    samples=[float(val.evaluate(val.curves[0],i/64.0)) for i in range(65)]
                profile = target.custom_profile
                while len(profile.points) > 2:
                    profile.points.remove(profile.points[-2])
                points = [(1.0-i/(len(samples)-1),y) for i,y in enumerate(samples)]
                profile.points[0].location = points[0]
                profile.points[-1].location = points[-1]
                for x,y in points[1:-1]:
                    point=profile.points.add(x,y)
                    point.handle_type_1='VECTOR';point.handle_type_2='VECTOR'
                profile.initialize(max(1,int(getattr(target,'segments',12))))
                profile.update()
            continue
        if "." in key or "[" in key:
            _set_rna_path(target, key, val)
        else:
            prop = target.bl_rna.properties.get(key) if hasattr(target, 'bl_rna') else None
            if prop and prop.type == 'ENUM' and prop.is_enum_flag and isinstance(val, str):
                val = set(_parse_python_literal(val))
            setattr(target, key, val)


def _remove_orphan_data(datablock: Any) -> None:
    if datablock is None or getattr(datablock, "users", 1) > 0:
        return
    collections = (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.armatures,
        bpy.data.metaballs,
        bpy.data.lattices,
        bpy.data.speakers,
        bpy.data.lightprobes,
        bpy.data.fonts,
    )
    for attr in ("volumes", "grease_pencils", "pointclouds", "curves_ids"):
        col = getattr(bpy.data, attr, None)
        if col is not None:
            collections = collections + (col,)
    for col in collections:
        try:
            if datablock.name in col and col[datablock.name] == datablock:
                col.remove(datablock)
                return
        except Exception:
            continue


def _coerce_get_property_outputs(val: Any) -> dict[str, Any]:
    if val is None:
        s_val = ""
    elif isinstance(val, bpy.types.ID):
        s_val = val.name
    elif isinstance(val, (Vector, bpy.types.bpy_prop_array)):
        s_val = str(tuple(val))
    else:
        s_val = str(val)

    if isinstance(val, (Vector, bpy.types.bpy_prop_array)):
        b_val = any(bool(x) for x in val)
    elif isinstance(val, str):
        b_val = val.strip().lower() not in ("", "0", "false", "no", "none")
    else:
        b_val = bool(val)

    f_val = 0.0
    i_val = 0
    if isinstance(val, bool):
        f_val = 1.0 if val else 0.0
        i_val = 1 if val else 0
    elif isinstance(val, (int, float)):
        f_val = float(val)
        i_val = int(val)
    elif isinstance(val, str):
        try:
            f_val = float(val)
            i_val = int(f_val)
        except ValueError:
            pass
    elif isinstance(val, (Vector, tuple, list, bpy.types.bpy_prop_array)) and len(val) > 0:
        try:
            f_val = float(val[0])
            i_val = int(f_val)
        except (TypeError, ValueError):
            pass

    v_val = (0.0, 0.0, 0.0)
    if isinstance(val, (Vector, tuple, list, bpy.types.bpy_prop_array)):
        try:
            nums = [float(x) for x in val]
            if len(nums) >= 3:
                v_val = (nums[0], nums[1], nums[2])
            elif len(nums) == 2:
                v_val = (nums[0], nums[1], 0.0)
            elif len(nums) == 1:
                v_val = (nums[0], nums[0], nums[0])
        except (TypeError, ValueError):
            pass
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        v_val = (fv, fv, fv)
    elif isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, (tuple, list)) and len(parsed) >= 2:
                nums = [float(x) for x in parsed]
                v_val = (nums[0], nums[1], nums[2] if len(nums) >= 3 else 0.0)
        except Exception:
            pass

    o_val = val if isinstance(val, bpy.types.Object) else None

    return {
        "String": s_val,
        "Float": f_val,
        "Int": i_val,
        "Bool": b_val,
        "Vector": v_val,
        "Object": o_val,
    }


def _menu_str(val: Any, default: str) -> str:
    if isinstance(val, str) and val:
        return val.upper()
    return default


def _ensure_object_in_view_layer(context, obj) -> bool:
    try:
        return obj.name in context.view_layer.objects
    except Exception:
        return False


def _find_modifier(obj, mod_name: str, mod_type: str):
    if mod_name:
        mod = obj.modifiers.get(mod_name)
        if mod is not None:
            return mod
    if mod_type:
        for mod in obj.modifiers:
            if mod.type == mod_type:
                return mod
    return None


def _apply_modifier_on_object(context, obj, mod_name: str) -> None:
    if obj.modifiers.get(mod_name) is None:
        raise TaskExecutionError(f"Modifier '{mod_name}' not found on object '{obj.name}'")

    override_kwargs = {
        "object": obj,
        "active_object": obj,
        "selected_objects": [obj],
        "selected_editable_objects": [obj],
    }
    try:
        with context.temp_override(**override_kwargs):
            res = bpy.ops.object.modifier_apply('EXEC_DEFAULT', False, modifier=mod_name)
    except Exception as exc:
        raise TaskExecutionError(
            f"Failed to apply modifier '{mod_name}' on '{obj.name}': {exc}"
        ) from exc

    if "FINISHED" not in res:
        raise TaskExecutionError(
            f"Applying modifier '{mod_name}' on '{obj.name}' returned {res}"
        )


def _sync_image_tree_inputs(img_tree, dynamic_inputs: dict[str, Any]) -> None:
    if not dynamic_inputs:
        return

    iface = getattr(img_tree, "interface", None)
    if iface is not None:
        for item in iface.items_tree:
            ident = getattr(item, "identifier", "")
            if ident in dynamic_inputs and hasattr(item, "default_value"):
                try:
                    item.default_value = dynamic_inputs[ident]
                except Exception:
                    pass

    for sub_node in img_tree.nodes:
        if sub_node.bl_idname == "NodeGroupInput":
            for out_sock in sub_node.outputs:
                if out_sock.identifier in dynamic_inputs and hasattr(out_sock, "default_value"):
                    try:
                        out_sock.default_value = dynamic_inputs[out_sock.identifier]
                    except Exception:
                        pass


def _copy_image_to_named(src_img: bpy.types.Image, target_name: str) -> bpy.types.Image:
    width, height = int(src_img.size[0]), int(src_img.size[1])
    if width <= 0 or height <= 0:
        return src_img

    dst_img = bpy.data.images.get(target_name)
    if dst_img is not None and (
        dst_img.type == 'COMPOSITING'
        or int(dst_img.size[0]) != width
        or int(dst_img.size[1]) != height
        or dst_img.is_float != src_img.is_float
    ):
        bpy.data.images.remove(dst_img)
        dst_img = None

    if dst_img is None:
        dst_img = bpy.data.images.new(
            name=target_name,
            width=width,
            height=height,
            alpha=True,
            float_buffer=src_img.is_float,
        )

    dst_img.pixels.foreach_set(src_img.pixels[:])
    dst_img.update()
    return dst_img


def build_shell_command_spec(inputs: dict[str, Any]) -> tuple[Any, bool, str | None, float, bool]:
    """Parse TaskNodeShellCommand inputs into (cmd, use_shell, cwd, timeout, fail_on_nonzero)."""
    command = str(inputs.get("Command") or "").strip()
    if not command:
        raise TaskExecutionError("Shell Command requires a non-empty Command")

    args_str = str(inputs.get("Arguments") or "").strip()
    cwd_raw = str(inputs.get("Working Directory") or "").strip()
    use_shell = bool(inputs.get("Use Shell", False))
    timeout = float(inputs.get("Timeout", 300.0))
    fail_on_nonzero = bool(inputs.get("Fail On Non-Zero", True))

    cwd: str | None = None
    if cwd_raw:
        cwd = _resolve_abs_path(cwd_raw)
        if not os.path.isdir(cwd):
            raise TaskExecutionError(f"Shell Command Working Directory does not exist: {cwd!r}")

    extra_args: list[str] = []
    if args_str:
        parsed_list = None
        if args_str.startswith("["):
            try:
                val = json.loads(args_str)
                if isinstance(val, list):
                    parsed_list = [str(x) for x in val]
            except Exception:
                try:
                    val = ast.literal_eval(args_str)
                    if isinstance(val, list):
                        parsed_list = [str(x) for x in val]
                except Exception:
                    pass
        if parsed_list is not None:
            extra_args = parsed_list
        else:
            extra_args = shlex.split(args_str, posix=(os.name != "nt"))

    if use_shell:
        if extra_args:
            cmd: Any = command + " " + " ".join(extra_args)
        else:
            cmd = command
    else:
        if extra_args:
            cmd = [command] + extra_args
        else:
            cmd = shlex.split(command, posix=(os.name != "nt"))

    return cmd, use_shell, cwd, timeout, fail_on_nonzero


# ---------------------------------------------------------------------------
# Phase 1+2 Node Handlers
# ---------------------------------------------------------------------------

def _exec_create_object(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    obj_type = _menu_str(inputs.get("Type"), "MESH")
    name = str(inputs.get("Name") or "Object")
    collection = inputs.get("Collection")
    location = inputs.get("Location") or (0.0, 0.0, 0.0)
    make_active = bool(inputs.get("Make Active", True))

    if obj_type == "MESH":
        data = bpy.data.meshes.new(name)
    elif obj_type == "CURVE":
        data = bpy.data.curves.new(name, type='CURVE')
    elif obj_type == "POINTCLOUD":
        data = bpy.data.pointclouds.new(name)
    elif obj_type == "EMPTY":
        data = None
    elif obj_type == "CAMERA":
        data = bpy.data.cameras.new(name)
    elif obj_type == "LIGHT":
        data = bpy.data.lights.new(name, type='POINT')
    elif obj_type == "ARMATURE":
        data = bpy.data.armatures.new(name)
    else:
        raise TaskExecutionError(f"Unsupported Create Object type: {obj_type!r}")

    obj = bpy.data.objects.new(name, data)
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))

    target_col = collection if isinstance(collection, bpy.types.Collection) else ctx.bpy_context.scene.collection
    target_col.objects.link(obj)

    if make_active and _ensure_object_in_view_layer(ctx.bpy_context, obj):
        ctx.bpy_context.view_layer.objects.active = obj
        try:
            obj.select_set(True)
        except Exception:
            pass

    ctx.bpy_context.view_layer.update()
    return {"Object": obj}


def _exec_delete_object(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    objects = inputs.get("Objects") or []
    delete_data = bool(inputs.get("Delete Data", False))

    seen: set[int] = set()
    for obj in objects:
        if not isinstance(obj, bpy.types.Object):
            continue
        ptr = obj.as_pointer()
        if ptr in seen:
            continue
        seen.add(ptr)

        data = obj.data if delete_data else None
        bpy.data.objects.remove(obj, do_unlink=True)
        if delete_data and data is not None:
            _remove_orphan_data(data)

    ctx.bpy_context.view_layer.update()
    return {}


def _exec_set_parent(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    children = [o for o in (inputs.get("Children") or []) if isinstance(o, bpy.types.Object)]
    parent = inputs.get("Parent")
    mode = _menu_str(inputs.get("Mode"), "SET")
    keep_transform = bool(inputs.get("Keep Transform", True))

    ctx.bpy_context.view_layer.update()

    if mode == "SET":
        if not isinstance(parent, bpy.types.Object):
            raise TaskExecutionError("Set Parent (SET mode) requires a valid Parent object")
        for child in children:
            if child == parent:
                continue
            world_mat = child.matrix_world.copy() if keep_transform else None
            child.parent = parent
            if keep_transform:
                child.matrix_parent_inverse = parent.matrix_world.inverted_safe()
                child.matrix_world = world_mat
            else:
                child.matrix_parent_inverse.identity()
    elif mode == "CLEAR":
        for child in children:
            world_mat = child.matrix_world.copy() if keep_transform else None
            child.parent = None
            child.matrix_parent_inverse.identity()
            if keep_transform:
                child.matrix_world = world_mat
    else:
        raise TaskExecutionError(f"Unsupported Set Parent mode: {mode!r}")

    ctx.bpy_context.view_layer.update()
    return {"Children": children}


def _exec_modify_modifiers(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    operation = _menu_str(inputs.get("Operation"), "ADD")
    mod_type = _menu_str(inputs.get("Modifier Type"), "")
    mod_name = str(inputs.get("Modifier Name") or "")
    show_viewport = bool(inputs.get("Show Viewport", True))
    show_render = bool(inputs.get("Show Render", True))

    if operation in {"ADD", "CONFIGURE"}:
        settings = inputs.get("Settings Bundle") or {}
        if not isinstance(settings, dict):
            raise TaskExecutionError("Settings must contain named modifier properties")
    else:
        settings = {}
    _require_settings_target(settings, {"MODIFIER"})
    last_mod_name = mod_name
    native_settings = None
    if '__task_modifier_settings_node__' in settings:
        tree_name, node_name = settings['__task_modifier_settings_node__']
        source_tree = bpy.data.node_groups.get(tree_name)
        native_settings = source_tree.nodes.get(node_name) if source_tree else None
        if native_settings is None or native_settings.bl_idname not in {'TaskNodeModifierSettings', 'TaskNodeSettings'}:
            raise TaskExecutionError('The Modifier Settings source node is unavailable')
        mod_type = native_settings.modifier_type
    if operation == "ADD" and not mod_type:
        raise TaskExecutionError("Modify Modifiers (ADD): connect a Settings (Modifier) node to specify the modifier type")

    def apply_settings(obj, mod):
        if native_settings:
            name = mod.name
            native_settings.copy_to(obj, name)
            mod = obj.modifiers[name]
            _apply_rna_settings(mod, settings.get('__task_modifier_overrides__', {}))
        else:
            _apply_rna_settings(mod, settings)
        mod.show_viewport = show_viewport
        mod.show_render = show_render
        return mod

    for obj in objects:
        if operation == "ADD":
            new_name = mod_name or mod_type.title()
            mod = obj.modifiers.new(name=new_name, type=mod_type)
            if mod is None:
                raise TaskExecutionError(
                    f"Could not add modifier of type '{mod_type}' to object '{obj.name}'"
                )
            mod.show_viewport = show_viewport
            mod.show_render = show_render
            mod = apply_settings(obj, mod)
            last_mod_name = mod.name
        elif operation == "CONFIGURE":
            mod = _find_modifier(obj, mod_name, mod_type)
            if mod is None:
                raise TaskExecutionError(
                    f"Modifier '{mod_name or mod_type}' not found on object '{obj.name}'"
                )
            mod = apply_settings(obj, mod)
            last_mod_name = mod.name
        elif operation == "APPLY":
            mod = _find_modifier(obj, mod_name, mod_type)
            if mod is None:
                raise TaskExecutionError(
                    f"Modifier '{mod_name or mod_type}' not found on object '{obj.name}'"
                )
            target_name = mod.name
            _apply_modifier_on_object(ctx.bpy_context, obj, target_name)
            last_mod_name = target_name
        elif operation == "REMOVE":
            mod = _find_modifier(obj, mod_name, mod_type)
            if mod is None:
                raise TaskExecutionError(
                    f"Modifier '{mod_name or mod_type}' not found on object '{obj.name}'"
                )
            last_mod_name = mod.name
            obj.modifiers.remove(mod)
        else:
            raise TaskExecutionError(f"Unsupported Modify Modifiers operation: {operation!r}")

    ctx.bpy_context.view_layer.update()
    return {"Objects": objects, "Modifier Name": last_mod_name}


def _exec_run_geometry_nodes(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    geo_tree = getattr(node, "node_tree", None)
    if geo_tree is None or getattr(geo_tree, "bl_idname", "") != "GeometryNodeTree":
        raise TaskExecutionError("Run Geometry Nodes requires a GeometryNodeTree assigned to node_tree")

    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    mode = _menu_str(inputs.get("Mode"), "APPLY")
    modifier_name = str(inputs.get("Modifier Name") or "TaskGeometryNodes")

    dynamic_inputs = {
        k: v for k, v in inputs.items()
        if k not in _STATIC_RUN_GEO_INPUTS
    }

    for obj in objects:
        mod = None
        if mode == "KEEP":
            existing = obj.modifiers.get(modifier_name)
            if existing is not None and existing.type == 'NODES':
                mod = existing
        if mod is None:
            mod = obj.modifiers.new(name=modifier_name, type='NODES')
        if mod is None:
            raise TaskExecutionError(f"Cannot add Geometry Nodes modifier to object '{obj.name}'")
        mod.node_group = geo_tree

        mod_props = getattr(mod, "properties", None)
        mod_inputs = getattr(mod_props, "inputs", None) if mod_props is not None else None

        for ident, val in dynamic_inputs.items():
            if val is None:
                continue
            coerced = tuple(float(x) for x in val) if isinstance(val, Vector) else val
            try:
                if mod_inputs is not None:
                    sock_prop = getattr(mod_inputs, ident, None)
                    if sock_prop is None:
                        raise KeyError(f"Modifier input '{ident}' not found on '{geo_tree.name}'")
                    if hasattr(sock_prop, "type"):
                        try:
                            sock_prop.type = 'VALUE'
                        except Exception:
                            pass
                    sock_prop.value = coerced
                else:
                    mod[ident] = coerced
            except Exception as exc:
                raise TaskExecutionError(
                    f"Failed setting Geometry Nodes input '{ident}' on '{obj.name}': {exc}"
                ) from exc

        obj.update_tag()
        ctx.bpy_context.view_layer.update()

        if mode == "APPLY":
            _apply_modifier_on_object(ctx.bpy_context, obj, mod.name)
        elif mode != "KEEP":
            raise TaskExecutionError(f"Unsupported Run Geometry Nodes mode: {mode!r}")

    ctx.bpy_context.view_layer.update()
    return {"Objects": objects}


def _exec_run_image_nodes(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    img_tree = getattr(node, "node_tree", None)
    if img_tree is None or getattr(img_tree, "bl_idname", "") != "ImageNodeTree":
        raise TaskExecutionError("Run Image Nodes requires an ImageNodeTree assigned to node_tree")

    dynamic_inputs = {
        k: v for k, v in inputs.items()
        if k not in _STATIC_RUN_IMAGE_INPUTS
    }
    _sync_image_tree_inputs(img_tree, dynamic_inputs)

    if not hasattr(img_tree, "evaluate"):
        raise TaskExecutionError("ImageNodeTree does not expose evaluate()")

    eval_ret = img_tree.evaluate()
    if isinstance(eval_ret, tuple):
        out_names = [
            p.identifier
            for p in img_tree.bl_rna.functions["evaluate"].parameters
            if p.is_output
        ]
        ret_map = dict(zip(out_names, eval_ret))
        ok = bool(ret_map.get("result", eval_ret[-1]))
    else:
        ok = bool(eval_ret)

    if not ok:
        raise TaskExecutionError(f"ImageNodeTree '{img_tree.name}' evaluation failed")

    # The native cook records actual datablocks, including computed names and outputs
    # inside groups. Reading input defaults would miss those and could return stale images.
    names = json.loads(img_tree.output_image_names_json or '[]')
    images = [bpy.data.images[name] for name in names if name in bpy.data.images]
    return {"Images": images}


def _exec_run_operator(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    typed = _settings_dict(inputs, "Arguments")
    _require_settings_target(typed, {"OPERATOR", "BAKE"})
    op_str = str(typed.pop("__task_operator__", None) or inputs.get("Operator") or "").strip()
    if not op_str:
        raise TaskExecutionError("Run Operator: connect a Settings (Operator) node to select an operator")
    typed = _clean_settings(typed)
    if op_str.startswith("bpy.ops."):
        op_str = op_str[len("bpy.ops."):]
    if "." not in op_str:
        raise TaskExecutionError(
            f"Invalid operator identifier {op_str!r}; expected 'category.operator_name'"
        )

    mod_name, op_name = op_str.split(".", 1)
    op_mod = getattr(bpy.ops, mod_name, None)
    op_func = getattr(op_mod, op_name, None) if op_mod is not None else None
    if op_func is None:
        raise TaskExecutionError(f"Operator '{op_str}' not found in bpy.ops")
    try:
        op_func.get_rna_type()
    except Exception as exc:
        raise TaskExecutionError(f"Operator '{op_str}' is not registered: {exc}") from exc

    kwargs = typed
    context_mode = _menu_str(inputs.get("Context Mode"), "DEFAULT")
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    fail_on_cancel = bool(inputs.get("Fail On Cancel", True))

    if context_mode == "OVERRIDE_OBJECTS":
        active_obj = objects[0] if objects else None
        override_kwargs = {
            "object": active_obj,
            "active_object": active_obj,
            "selected_objects": list(objects),
            "selected_editable_objects": list(objects),
        }
        with ctx.bpy_context.temp_override(**override_kwargs):
            result_set = op_func('EXEC_DEFAULT', False, **kwargs)
    elif context_mode == "EDIT_MESH":
        mesh_objs = [o for o in objects if o.type == 'MESH']
        if not mesh_objs:
            active = ctx.bpy_context.view_layer.objects.active
            if active is not None and active.type == 'MESH':
                mesh_objs = [active]
        if not mesh_objs:
            raise TaskExecutionError(
                f"Run Operator (Edit Mesh): no Mesh objects provided for '{op_str}'"
            )
        view_layer = ctx.bpy_context.view_layer
        prev_active = view_layer.objects.active
        prev_selected = [o for o in view_layer.objects if o.select_get()]
        prev_mode = getattr(prev_active, "mode", 'OBJECT') if prev_active else 'OBJECT'
        try:
            if prev_active is not None and prev_active.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for o in view_layer.objects:
                o.select_set(False)
            for o in mesh_objs:
                o.select_set(True)
            view_layer.objects.active = mesh_objs[0]
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            result_set = op_func('EXEC_DEFAULT', False, **kwargs)
        finally:
            try:
                if view_layer.objects.active and view_layer.objects.active.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
            except Exception:
                pass
            for o in view_layer.objects:
                o.select_set(False)
            for o in prev_selected:
                try:
                    o.select_set(True)
                except Exception:
                    pass
            if prev_active is not None:
                try:
                    view_layer.objects.active = prev_active
                    if prev_mode != 'OBJECT':
                        bpy.ops.object.mode_set(mode=prev_mode)
                except Exception:
                    pass
    elif context_mode == "DEFAULT":
        result_set = op_func('EXEC_DEFAULT', False, **kwargs)
    else:
        raise TaskExecutionError(f"Unsupported Run Operator Context Mode: {context_mode!r}")

    result_str = ",".join(sorted(str(x) for x in result_set))
    if fail_on_cancel and "FINISHED" not in result_set:
        raise TaskExecutionError(f"Operator '{op_str}' returned {result_set}")

    ctx.bpy_context.view_layer.update()
    return {
        "Result": result_str,
        "Objects": objects,
    }


def _exec_get_property(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    target_type = _menu_str(inputs.get("Target Type"), "OBJECT")
    data_path = str(inputs.get("Data Path") or "").strip()
    fallback = str(inputs.get("Fallback") or "")

    target: Any = None
    if target_type == "OBJECT":
        target = inputs.get("Object")
    elif target_type == "SCENE":
        target = ctx.bpy_context.scene
    elif target_type == "MATERIAL":
        target = inputs.get("Material")
    elif target_type == "COLLECTION":
        target = inputs.get("Collection")
    elif target_type == "IMAGE":
        target = inputs.get("Image")
    else:
        raise TaskExecutionError(f"Unsupported Get Property Target Type: {target_type!r}")

    if target is None:
        if fallback != "":
            return _coerce_get_property_outputs(fallback)
        raise TaskExecutionError(f"Get Property: target for '{target_type}' is None")

    try:
        resolved = _resolve_rna_path(target, data_path)
    except Exception as exc:
        if fallback != "":
            return _coerce_get_property_outputs(fallback)
        raise TaskExecutionError(
            f"Get Property failed to resolve '{data_path}' on {target!r}: {exc}"
        ) from exc

    return _coerce_get_property_outputs(resolved)


def _exec_set_property(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    target_type = _menu_str(inputs.get("Target Type"), "OBJECT")
    data_path = str(inputs.get("Data Path") or "").strip()
    value_type = _menu_str(inputs.get("Value Type"), "VECTOR")
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]

    if target_type == "OBJECT":
        targets = objects
    elif target_type == "SCENE":
        targets = [ctx.bpy_context.scene]
    elif target_type == "MATERIAL":
        mat = inputs.get("Material")
        targets = [mat] if mat is not None else []
    elif target_type == "COLLECTION":
        col = inputs.get("Collection")
        targets = [col] if col is not None else []
    elif target_type == "IMAGE":
        img = inputs.get("Image")
        targets = [img] if img is not None else []
    else:
        raise TaskExecutionError(f"Unsupported Set Property Target Type: {target_type!r}")

    if not targets:
        raise TaskExecutionError(f"Set Property: no target provided for Target Type '{target_type}'")

    if value_type == "FLOAT":
        val: Any = float(inputs.get("Float", 0.0))
    elif value_type == "INT":
        val = int(inputs.get("Int", 0))
    elif value_type == "BOOL":
        val = bool(inputs.get("Bool", False))
    elif value_type == "STRING":
        val = str(inputs.get("String", ""))
    elif value_type == "VECTOR":
        vec = inputs.get("Vector") or (0.0, 0.0, 0.0)
        val = (float(vec[0]), float(vec[1]), float(vec[2]))
    elif value_type == "OBJECT":
        val = inputs.get("Value Object")
    elif value_type == "PYTHON_LITERAL":
        val = _parse_python_literal(str(inputs.get("String", "")))
    else:
        raise TaskExecutionError(f"Unsupported Set Property Value Type: {value_type!r}")

    for target in targets:
        try:
            _set_rna_path(target, data_path, val)
        except Exception as exc:
            raise TaskExecutionError(
                f"Set Property failed setting '{data_path}' on {target!r}: {exc}"
            ) from exc

    ctx.bpy_context.view_layer.update()
    return {"Objects": objects}


def _exec_python_script(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    script_text = inputs.get("Script")
    if not isinstance(script_text, bpy.types.Text):
        raise TaskExecutionError(
            "Python Script: no Text datablock assigned to 'Script' "
            "(click New Script to create one)"
        )
    code = script_text.as_string()
    filename = f"<TaskPythonScript:{script_text.name}>"

    user_inputs: dict[str, Any] = {}
    input_items = getattr(node, "input_items", None)
    if input_items is not None:
        for item in input_items:
            sock_id = f"in_{item.identifier}"
            user_inputs[item.name] = inputs.get(sock_id)
    else:
        for sock in node.inputs:
            if sock.identifier.startswith("in_"):
                user_inputs[sock.name] = inputs.get(sock.identifier)

    user_outputs: dict[str, Any] = {}
    output_items = getattr(node, "output_items", None)
    if output_items is not None:
        for item in output_items:
            stype = str(getattr(item, "socket_type", "FLOAT")).upper()
            default_val = _SCRIPT_TYPE_DEFAULTS.get(stype, None)
            user_outputs[item.name] = {} if isinstance(default_val, dict) else default_val
    else:
        for sock in node.outputs:
            if sock.identifier.startswith("out_"):
                default_val = _SCRIPT_TYPE_DEFAULTS.get(sock.type, None)
                user_outputs[sock.name] = {} if isinstance(default_val, dict) else default_val

    exec_globals: dict[str, Any] = {
        "__builtins__": __builtins__,
        "__name__": "__task_script__",
        "bpy": bpy,
        "context": ctx.bpy_context,
        "inputs": user_inputs,
        "outputs": user_outputs,
        "log": lambda msg, level="INFO": ctx.log(str(msg), level=level),
    }

    if code.strip():
        compiled = compile(code, filename, "exec")
        exec(compiled, exec_globals, exec_globals)

    out_dict: dict[str, Any] = {}
    if output_items is not None:
        for item in output_items:
            sock_id = f"out_{item.identifier}"
            out_dict[sock_id] = user_outputs.get(item.name)
    else:
        for sock in node.outputs:
            if sock.identifier.startswith("out_"):
                out_dict[sock.identifier] = user_outputs.get(sock.name)

    return out_dict


def _exec_query_objects(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    collection = inputs.get("Collection")
    name_pattern = str(inputs.get("Name Pattern") or "*")
    obj_type = _menu_str(inputs.get("Object Type"), "ANY")
    selected_only = bool(inputs.get("Selected Only", False))
    recursive = bool(inputs.get("Recursive", True))

    if isinstance(collection, bpy.types.Collection):
        raw_objs = list(collection.all_objects if recursive else collection.objects)
    else:
        raw_objs = list(
            ctx.bpy_context.scene.objects
            if recursive
            else ctx.bpy_context.scene.collection.objects
        )

    result: list[bpy.types.Object] = []
    seen: set[int] = set()
    for obj in raw_objs:
        ptr = obj.as_pointer()
        if ptr in seen:
            continue
        seen.add(ptr)

        if name_pattern and name_pattern != "*":
            if not fnmatch.fnmatchcase(obj.name, name_pattern):
                continue
        if obj_type != "ANY" and obj.type != obj_type and not (obj_type == 'CURVE' and obj.type == 'CURVES'):
            continue
        if selected_only:
            try:
                if not obj.select_get():
                    continue
            except Exception:
                continue
        result.append(obj)

    return {
        "Objects": result,
    }


def _exec_split_path(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    raw_path = str(inputs.get("Path") or "").strip()
    abs_path = os.path.normpath(_resolve_abs_path(raw_path)) if raw_path else ""
    directory = os.path.dirname(abs_path) if abs_path else ""
    filename = os.path.basename(abs_path) if abs_path else ""
    stem, ext = os.path.splitext(filename) if filename else ("", "")
    return {
        "Absolute Path": abs_path,
        "Directory": directory,
        "Filename": filename,
        "Stem": stem,
        "Extension": ext,
    }


def _exec_fn_split_string(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    text = str(inputs.get("String") or "")
    sep = str(inputs.get("Separator") or "")
    return {"List": text.split(sep) if sep else [text]}


def _exec_log(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    level = _menu_str(inputs.get("Level"), "INFO")
    if level not in ("INFO", "WARNING", "ERROR"):
        level = "INFO"
    message = str(inputs.get("Message") or "")
    ctx.log(message, level=level)
    return {}


def _exec_assert(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    condition = bool(inputs.get("Condition", True))
    message = str(inputs.get("Message") or "Assertion failed")
    if not condition:
        raise TaskExecutionError(message)
    return {}


# ---------------------------------------------------------------------------
# Phase 3+4 Sources & Queries (Pure)
# ---------------------------------------------------------------------------

def _exec_find_files(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    directory = _resolve_abs_path(str(inputs.get("Directory") or "//"))
    pattern = str(inputs.get("Pattern") or "*")
    recursive = bool(inputs.get("Recursive", True))
    do_sort = bool(inputs.get("Sort", True))

    if not directory or not os.path.isdir(directory):
        return {"Paths": []}

    if recursive and "**" not in pattern:
        search_pat = os.path.join(directory, "**", pattern)
    else:
        search_pat = os.path.join(directory, pattern)

    matches = [
        os.path.normpath(p)
        for p in glob.glob(search_pat, recursive=recursive)
        if os.path.isfile(p)
    ]
    # Deduplicate preserving order.
    deduped = list(dict.fromkeys(matches))
    if do_sort:
        deduped.sort()

    return {
        "Paths": deduped,
    }


def _exec_read_data(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    fmt = _menu_str(inputs.get("Format"), "AUTO")
    raw_file_path = str(inputs.get("File Path") or "")
    inline_text = str(inputs.get("Inline Text") or "")

    if "Source" in inputs:
        source = _menu_str(inputs.get("Source"), "FILE")
        if source == "FILE":
            file_path = _resolve_abs_path(raw_file_path)
            if not file_path:
                raise TaskExecutionError("Read JSON / CSV: File Path is empty")
            if not os.path.isfile(file_path):
                raise TaskExecutionError(f"Read JSON / CSV: file not found: {file_path!r}")
            with open(file_path, "r", encoding="utf-8-sig") as fh:
                text = fh.read()
            if fmt == "AUTO":
                ext = os.path.splitext(file_path)[1].lower()
                if ext == ".csv":
                    fmt = "CSV"
                elif ext == ".json":
                    fmt = "JSON"
        elif source == "INLINE":
            text = inline_text
        else:
            raise TaskExecutionError(f"Read JSON / CSV: unsupported source {source!r}")
    else:
        file_path = _resolve_abs_path(raw_file_path)
        if file_path:
            if not os.path.isfile(file_path):
                raise TaskExecutionError(f"Read JSON / CSV: file not found: {file_path!r}")
            with open(file_path, "r", encoding="utf-8-sig") as fh:
                text = fh.read()
            if fmt == "AUTO":
                ext = os.path.splitext(file_path)[1].lower()
                if ext == ".csv":
                    fmt = "CSV"
                elif ext == ".json":
                    fmt = "JSON"
        else:
            text = inline_text

    stripped = text.strip()
    if not stripped:
        return {"Bundles": [], "Root Bundle": {}}

    if fmt == "AUTO":
        fmt = "JSON" if stripped[0] in ("{", "[") else "CSV"

    if fmt == "JSON":
        try:
            parsed = json.loads(stripped)
        except Exception as exc:
            raise TaskExecutionError(f"Read JSON / CSV: invalid JSON: {exc}") from exc

        if isinstance(parsed, list):
            bundles = [
                item if isinstance(item, dict) else {"value": item}
                for item in parsed
            ]
            root_bundle: dict[str, Any] = {"items": bundles}
        elif isinstance(parsed, dict):
            root_bundle = parsed
            bundles = [parsed]
        else:
            root_bundle = {"value": parsed}
            bundles = [root_bundle]
        return {
            "Bundles": bundles,
            "Root Bundle": root_bundle,
        }

    if fmt == "CSV":
        reader = csv.DictReader(io.StringIO(text))
        bundles = [dict(row) for row in reader]
        return {
            "Bundles": bundles,
            "Root Bundle": {"rows": bundles},
        }

    raise TaskExecutionError(f"Read JSON / CSV: unsupported format {fmt!r}")


def _exec_range(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    data_type = _menu_str(inputs.get("Data Type"), "INT")
    inclusive = bool(inputs.get("Inclusive", False))

    floats: list[float] = []
    ints: list[int] = []
    max_items = 100000

    if data_type == "INT":
        raw_start = inputs.get("Start Int", inputs.get("Start", 0))
        raw_stop = inputs.get("Stop Int", inputs.get("Stop", 10))
        raw_step = inputs.get("Step Int", inputs.get("Step", 1))
        i_start = int(round(float(raw_start)))
        i_stop = int(round(float(raw_stop)))
        i_step = int(round(float(raw_step)))
        if i_step == 0:
            raise TaskExecutionError("Range integer Step must not be 0")
        end_bound = (i_stop + (1 if i_step > 0 else -1)) if inclusive else i_stop
        rng = range(i_start, end_bound, i_step)
        if len(rng) > max_items:
            raise TaskExecutionError(f"Range size ({len(rng)}) exceeds safety limit ({max_items})")
        ints = list(rng)
        floats = [float(x) for x in ints]
    else:
        start = float(inputs.get("Start Float", inputs.get("Start", 0.0)))
        stop = float(inputs.get("Stop Float", inputs.get("Stop", 10.0)))
        step = float(inputs.get("Step Float", inputs.get("Step", 1.0)))
        if step == 0.0:
            raise TaskExecutionError("Range Step must not be 0")
        eps = abs(step) * 1e-6
        cur = start
        idx = 0
        while idx < max_items:
            if step > 0:
                if (cur > stop + eps) if inclusive else (cur >= stop - eps):
                    break
            else:
                if (cur < stop - eps) if inclusive else (cur <= stop + eps):
                    break
            floats.append(float(cur))
            ints.append(int(round(cur)))
            idx += 1
            cur = start + step * idx

    return {
        "Ints": ints,
        "Floats": floats,
        "Count": len(floats),
    }


def _exec_scene_info(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    scene = ctx.bpy_context.scene
    blend_path = _get_source_blend_filepath()
    blend_dir = os.path.dirname(blend_path)
    blend_name = os.path.splitext(os.path.basename(blend_path))[0]
    active_obj = getattr(ctx.bpy_context.view_layer.objects, "active", None)
    return {
        "Blend Path": blend_path,
        "Blend Directory": blend_dir,
        "Blend Name": blend_name,
        "Scene Name": scene.name if scene else "",
        "Frame Current": int(scene.frame_current) if scene else 1,
        "Frame Start": int(scene.frame_start) if scene else 1,
        "Frame End": int(scene.frame_end) if scene else 250,
        "Active Camera": scene.camera if scene else None,
        "Active Object": active_obj,
    }


# ---------------------------------------------------------------------------
# Phase 3+4 Essential I/O (Action)
# ---------------------------------------------------------------------------

def _detect_io_format(fmt: str, path_str: str) -> str:
    if fmt != "AUTO":
        return fmt
    ext = os.path.splitext(path_str)[1].lower()
    detected = _EXT_TO_FORMAT.get(ext)
    if not detected:
        raise TaskExecutionError(
            f"Cannot infer asset format from extension {ext!r} of {path_str!r}; set Format explicitly"
        )
    return detected


def _call_op_if_registered(
    cat: str,
    name: str,
    kwargs: dict[str, Any],
    *,
    filter_kwargs: bool = False,
) -> bool:
    op_mod = getattr(bpy.ops, cat, None)
    op_fn = getattr(op_mod, name, None) if op_mod is not None else None
    if op_fn is None:
        return False
    try:
        rna_type = op_fn.get_rna_type()
    except Exception:
        return False
    call_kwargs = kwargs
    if filter_kwargs and rna_type is not None:
        valid_props = {p.identifier for p in rna_type.properties if p.identifier != "rna_type"}
        call_kwargs = {k: v for k, v in kwargs.items() if k in valid_props}
    res = op_fn('EXEC_DEFAULT', False, **call_kwargs)
    if "FINISHED" not in res:
        raise TaskExecutionError(f"Operator '{cat}.{name}' returned {res}")
    return True


def _exec_import_asset(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    file_path = _resolve_abs_path(str(inputs.get("File Path") or ""))
    if not file_path or not os.path.isfile(file_path):
        raise TaskExecutionError(f"Import Asset: file does not exist: {file_path!r}")

    fmt = _detect_io_format(_menu_str(inputs.get("Format"), "AUTO"), file_path)
    collection = inputs.get("Collection")
    settings = _settings_dict(inputs)
    _require_settings_target(settings, {"IMPORT"})
    fmt = settings.pop("__task_import_format__", None) or fmt
    settings = _clean_settings(settings)

    before_ptrs = {o.as_pointer() for o in bpy.data.objects}

    if fmt == "BLEND_OBJECTS":
        with bpy.data.libraries.load(file_path, link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        target_col = (
            collection if isinstance(collection, bpy.types.Collection)
            else ctx.bpy_context.scene.collection
        )
        imported = []
        for obj in data_to.objects:
            if obj is not None:
                if obj.name not in target_col.objects:
                    target_col.objects.link(obj)
                imported.append(obj)
        ctx.bpy_context.view_layer.update()
        return {"Objects": imported, "Count": len(imported)}

    kwargs = dict(settings)
    kwargs.setdefault("filepath", file_path)

    invoked = False
    if fmt == "OBJ":
        invoked = _call_op_if_registered("wm", "obj_import", kwargs)
    elif fmt == "FBX":
        invoked = (
            _call_op_if_registered("wm", "fbx_import", kwargs)
            or _call_op_if_registered("import_scene", "fbx", kwargs)
        )
    elif fmt == "GLTF":
        invoked = _call_op_if_registered("import_scene", "gltf", kwargs)
    elif fmt == "USD":
        invoked = _call_op_if_registered("wm", "usd_import", kwargs)
    elif fmt == "ALEMBIC":
        invoked = _call_op_if_registered("wm", "alembic_import", kwargs)
    elif fmt == "STL":
        invoked = _call_op_if_registered("wm", "stl_import", kwargs)
    elif fmt == "PLY":
        invoked = _call_op_if_registered("wm", "ply_import", kwargs)
    else:
        raise TaskExecutionError(f"Import Asset: unsupported format {fmt!r}")

    if not invoked:
        raise TaskExecutionError(f"Import Asset: no importer registered for format {fmt!r}")

    imported = [o for o in bpy.data.objects if o.as_pointer() not in before_ptrs]
    if isinstance(collection, bpy.types.Collection):
        for obj in imported:
            for existing_col in list(obj.users_collection):
                existing_col.objects.unlink(obj)
            if obj.name not in collection.objects:
                collection.objects.link(obj)

    ctx.bpy_context.view_layer.update()
    return {"Objects": imported, "Count": len(imported)}


_FBX_AXIS_MAP = {
    "NEGATIVE_X": "-X",
    "NEGATIVE_Y": "-Y",
    "NEGATIVE_Z": "-Z",
    "X": "X",
    "Y": "Y",
    "Z": "Z",
}


def _exec_export_settings(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    fmt = _menu_str(inputs.get("Format"), "GLTF")
    gltf_fmt = _menu_str(inputs.get("GLTF Format"), "GLB")
    selected_only = bool(inputs.get("Selected Only", True))
    apply_mods = bool(inputs.get("Apply Modifiers", True))
    export_mats = bool(inputs.get("Export Materials", True))
    export_uvs = bool(inputs.get("Export UVs", True))
    export_normals = bool(inputs.get("Export Normals", True))
    export_anims = bool(inputs.get("Export Animations", True))
    triangulate = bool(inputs.get("Triangulate", False))
    ascii_fmt = bool(inputs.get("ASCII Format", False))
    global_scale = float(inputs.get("Global Scale", 1.0))
    forward_axis = _menu_str(inputs.get("Forward Axis"), "NEGATIVE_Z")
    up_axis = _menu_str(inputs.get("Up Axis"), "Y")
    frame_start = int(inputs.get("Frame Start", 1))
    frame_end = int(inputs.get("Frame End", 250))

    bundle: dict[str, Any] = {"__task_export_format__": fmt}

    if fmt == "GLTF":
        bundle.update({
            "export_format": gltf_fmt,
            "use_selection": selected_only,
            "export_apply": apply_mods,
            "export_materials": "EXPORT" if export_mats else "NONE",
            "export_texcoords": export_uvs,
            "export_normals": export_normals,
            "export_animations": export_anims,
        })
    elif fmt == "FBX":
        bundle.update({
            "use_selection": selected_only,
            "use_mesh_modifiers": apply_mods,
            "bake_anim": export_anims,
            "global_scale": global_scale,
            "axis_forward": _FBX_AXIS_MAP.get(forward_axis, "-Z"),
            "axis_up": _FBX_AXIS_MAP.get(up_axis, "Y"),
        })
    elif fmt == "OBJ":
        bundle.update({
            "export_selected_objects": selected_only,
            "apply_modifiers": apply_mods,
            "export_materials": export_mats,
            "export_uv": export_uvs,
            "export_normals": export_normals,
            "export_triangulated_mesh": triangulate,
            "global_scale": global_scale,
            "forward_axis": forward_axis,
            "up_axis": up_axis,
        })
    elif fmt == "USD":
        bundle.update({
            "selected_objects_only": selected_only,
            "export_materials": export_mats,
            "export_uvmaps": export_uvs,
            "export_normals": export_normals,
            "export_animation": export_anims,
        })
    elif fmt == "ALEMBIC":
        bundle.update({
            "selected": selected_only,
            "uvs": export_uvs,
            "normals": export_normals,
            "global_scale": global_scale,
            "start": frame_start,
            "end": frame_end,
        })
    elif fmt == "STL":
        bundle.update({
            "export_selected_objects": selected_only,
            "apply_modifiers": apply_mods,
            "ascii_format": ascii_fmt,
            "global_scale": global_scale,
            "forward_axis": forward_axis,
            "up_axis": up_axis,
        })
    elif fmt == "PLY":
        bundle.update({
            "export_selected_objects": selected_only,
            "apply_modifiers": apply_mods,
            "export_uv": export_uvs,
            "export_normals": export_normals,
            "ascii_format": ascii_fmt,
            "global_scale": global_scale,
            "forward_axis": forward_axis,
            "up_axis": up_axis,
        })

    return {"Settings": bundle}


def _exec_export_asset(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    file_path = _resolve_abs_path(str(inputs.get("File Path") or ""))
    if not file_path:
        raise TaskExecutionError("Export Asset: File Path must not be empty")

    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]

    raw_bundle = inputs.get("Settings Bundle")
    settings: dict[str, Any] = dict(raw_bundle) if isinstance(raw_bundle, dict) else {}

    _require_settings_target(settings, {"EXPORT"})
    bundle_fmt = settings.pop("__task_export_format__", None)
    clean_settings = {k: v for k, v in settings.items() if not str(k).startswith("__")}

    if bundle_fmt:
        fmt = str(bundle_fmt).upper()
    else:
        fmt = _detect_io_format(_menu_str(inputs.get("Format"), "AUTO"), file_path)

    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    kwargs = dict(clean_settings)
    kwargs.setdefault("filepath", file_path)

    # Save & restore selection when exporting a specific subset of objects.
    prev_selected: list[bpy.types.Object] = []
    prev_active = None
    modified_selection = False
    if objects:
        vl_objs = ctx.bpy_context.view_layer.objects
        prev_active = vl_objs.active
        for o in vl_objs:
            if o.select_get():
                prev_selected.append(o)
                o.select_set(False)
        for o in objects:
            if o.name in vl_objs:
                o.select_set(True)
        if objects[0].name in vl_objs:
            vl_objs.active = objects[0]
        modified_selection = True

        if fmt in ("OBJ", "STL", "PLY"):
            kwargs["export_selected_objects"] = True
        elif fmt in ("FBX", "GLTF"):
            kwargs["use_selection"] = True
        elif fmt == "USD":
            kwargs["selected_objects_only"] = True
        elif fmt == "ALEMBIC":
            kwargs["selected"] = True

    try:
        invoked = False
        if fmt == "OBJ":
            invoked = _call_op_if_registered("wm", "obj_export", kwargs, filter_kwargs=True)
        elif fmt == "FBX":
            invoked = _call_op_if_registered("export_scene", "fbx", kwargs, filter_kwargs=True)
        elif fmt == "GLTF":
            invoked = _call_op_if_registered("export_scene", "gltf", kwargs, filter_kwargs=True)
        elif fmt == "USD":
            invoked = _call_op_if_registered("wm", "usd_export", kwargs, filter_kwargs=True)
        elif fmt == "ALEMBIC":
            invoked = _call_op_if_registered("wm", "alembic_export", kwargs, filter_kwargs=True)
        elif fmt == "STL":
            invoked = _call_op_if_registered("wm", "stl_export", kwargs, filter_kwargs=True)
        elif fmt == "PLY":
            invoked = _call_op_if_registered("wm", "ply_export", kwargs, filter_kwargs=True)
        else:
            raise TaskExecutionError(f"Export Asset: unsupported format {fmt!r}")

        if not invoked:
            raise TaskExecutionError(f"Export Asset: no exporter registered for format {fmt!r}")
    finally:
        if modified_selection:
            vl_objs = ctx.bpy_context.view_layer.objects
            for o in vl_objs:
                o.select_set(False)
            for o in prev_selected:
                try:
                    if o.name in vl_objs:
                        o.select_set(True)
                except Exception:
                    pass
            try:
                vl_objs.active = prev_active
            except Exception:
                pass

    return {"File Path": file_path}


def _render_image(output_path):
    if os.path.isfile(output_path):
        try:
            image = bpy.data.images.load(output_path, check_existing=True)
            image.reload()
            return image
        except Exception:
            pass
    return bpy.data.images.get("Render Result")


def _render_with_scene_settings(scene, *, animation):
    render = scene.render
    frame = scene.frame_current
    if animation:
        frame = scene.frame_end - (scene.frame_end - scene.frame_start) % scene.frame_step
    view = ""
    if render.use_multiview and render.image_settings.views_format == "INDIVIDUAL":
        view = next((view.name for view in render.views if view.use), "")
    output_path = render.frame_path(frame=frame, view=view, use_frame_number=animation)
    result = bpy.ops.render.render(
        'EXEC_DEFAULT', False, scene=scene.name, animation=animation, write_still=not animation,
    )
    if "FINISHED" not in result:
        raise TaskExecutionError(f"Render using scene settings returned {result}")
    outputs = {"Output Path": output_path}
    if not animation:
        outputs["Image"] = _render_image(output_path)
    return outputs


def _exec_render(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    scene = ctx.bpy_context.scene
    if scene is None:
        raise TaskExecutionError("Render: no active Scene")

    mode = _menu_str(inputs.get("Mode"), "STILL")
    if mode in {"SCENE_STILL", "SCENE_ANIMATION"}:
        return _render_with_scene_settings(scene, animation=mode == "SCENE_ANIMATION")

    output_path = _resolve_abs_path(str(inputs.get("Output Path") or "//render/render.png"))
    engine = _menu_str(inputs.get("Engine"), "KEEP")
    camera = inputs.get("Camera")
    res_x = int(inputs.get("Resolution X", 0))
    res_y = int(inputs.get("Resolution Y", 0))
    frame = int(inputs.get("Frame", -1))

    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    render = scene.render
    prev_filepath = render.filepath
    prev_engine = render.engine
    prev_camera = scene.camera
    prev_res_x = render.resolution_x
    prev_res_y = render.resolution_y
    prev_frame = scene.frame_current
    typed = _settings_dict(inputs)
    _require_settings_target(typed, {"RENDER"})
    typed_engine = typed.pop("__task_render_engine__", None)
    typed = _clean_settings(typed)
    restore_properties = []
    assignments = []
    # Snapshot every value before changing any: file formats and engines may adjust
    # other RNA properties as a side effect of the first assignment.
    for path, value in typed.items():
        owner = scene.cycles if path.startswith("cycles.") else render.image_settings if path.startswith("image_settings.") else render
        name = path.split(".", 1)[-1]
        previous = getattr(owner, name)
        if isinstance(previous, bpy.types.bpy_prop_array):
            previous = tuple(previous)
        elif isinstance(previous, set):
            previous = set(previous)
        restore_properties.append((owner, name, previous))
        assignments.append((owner, name, value))

    try:
        if typed_engine and typed_engine != "KEEP":
            render.engine = typed_engine
        for owner, name, value in assignments:
            setattr(owner, name, value)
        render.filepath = output_path
        if engine != "KEEP" and not typed_engine:
            render.engine = engine
        if isinstance(camera, bpy.types.Object):
            scene.camera = camera
        if res_x > 0 and "resolution_x" not in typed:
            render.resolution_x = res_x
        if res_y > 0 and "resolution_y" not in typed:
            render.resolution_y = res_y
        if frame >= 0:
            scene.frame_set(frame)

        if mode == "STILL":
            res = bpy.ops.render.render('EXEC_DEFAULT', False, write_still=True)
        elif mode == "ANIMATION":
            res = bpy.ops.render.render('EXEC_DEFAULT', False, animation=True)
        elif mode == "OPENGL":
            res = bpy.ops.render.opengl('EXEC_DEFAULT', False, write_still=True)
        else:
            raise TaskExecutionError(f"Render: unsupported Mode {mode!r}")

        if "FINISHED" not in res:
            raise TaskExecutionError(f"Render ({mode}) returned {res}")
    finally:
        for owner, name, previous in restore_properties:
            setattr(owner, name, previous)
        render.filepath = prev_filepath
        render.engine = prev_engine
        scene.camera = prev_camera
        render.resolution_x = prev_res_x
        render.resolution_y = prev_res_y
        if frame >= 0:
            scene.frame_set(prev_frame)

    return {"Output Path": output_path, "Image": _render_image(output_path)}


def _exec_save_blend(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    raw_path = str(inputs.get("File Path") or "").strip()
    save_copy = bool(inputs.get("Save Copy", True))
    compress = bool(inputs.get("Compress", False))

    file_path = _resolve_abs_path(raw_path) if raw_path else _get_source_blend_filepath()
    if not file_path:
        raise TaskExecutionError("Save Blend: File Path is empty and current .blend is unsaved")

    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    res = bpy.ops.wm.save_as_mainfile(
        'EXEC_DEFAULT',
        False,
        filepath=file_path,
        copy=save_copy,
        compress=compress,
    )
    if "FINISHED" not in res:
        raise TaskExecutionError(f"Save Blend returned {res}")

    return {"File Path": file_path}


def _exec_file_op(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    operation = _menu_str(inputs.get("Operation"), "COPY")
    src_path = _resolve_abs_path(str(inputs.get("Source Path") or ""))
    dst_path = _resolve_abs_path(str(inputs.get("Destination Path") or ""))
    overwrite = bool(inputs.get("Overwrite", True))

    if operation == "MKDIR":
        target = dst_path or src_path
        if not target:
            raise TaskExecutionError("File Operations (MKDIR) requires Destination Path")
        os.makedirs(target, exist_ok=True)
        return {"Result Path": target, "Exists": os.path.exists(target)}

    if operation == "DELETE":
        if not src_path:
            raise TaskExecutionError("File Operations (DELETE) requires Source Path")
        if os.path.isdir(src_path) and not os.path.islink(src_path):
            shutil.rmtree(src_path)
        elif os.path.lexists(src_path):
            os.remove(src_path)
        return {"Result Path": src_path, "Exists": os.path.exists(src_path)}

    if not src_path or not os.path.exists(src_path):
        raise TaskExecutionError(f"File Operations ({operation}): Source Path does not exist: {src_path!r}")
    if not dst_path:
        raise TaskExecutionError(f"File Operations ({operation}) requires Destination Path")

    if os.path.exists(dst_path) and not overwrite:
        raise TaskExecutionError(
            f"File Operations ({operation}): Destination Path exists and Overwrite is False: {dst_path!r}"
        )

    dst_parent = os.path.dirname(dst_path)
    if dst_parent:
        os.makedirs(dst_parent, exist_ok=True)

    if operation == "COPY":
        if os.path.isdir(src_path):
            if os.path.exists(dst_path):
                shutil.rmtree(dst_path)
            shutil.copytree(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
        return {"Result Path": dst_path, "Exists": os.path.exists(dst_path)}

    if operation in ("MOVE", "RENAME"):
        if os.path.exists(dst_path):
            if os.path.isdir(dst_path) and not os.path.islink(dst_path):
                shutil.rmtree(dst_path)
            else:
                os.remove(dst_path)
        shutil.move(src_path, dst_path)
        return {"Result Path": dst_path, "Exists": os.path.exists(dst_path)}

    raise TaskExecutionError(f"File Operations: unsupported operation {operation!r}")


# ---------------------------------------------------------------------------
# Phase 3+4 & Phase 5 Pure Utilities & Debug
# ---------------------------------------------------------------------------


def _exec_list_op(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    op = _menu_str(inputs.get("Operation"), "LENGTH")
    lst = list(inputs.get("List") or [])
    lst_b = list(inputs.get("List B") or [])
    idx = int(inputs.get("Index", 0))
    start = int(inputs.get("Start", 0))
    end = int(inputs.get("End", -1))
    pattern = str(inputs.get("Pattern") or "*")

    item_type = str(getattr(node, "item_type", "STRING")).upper()
    default_elem = _SCRIPT_TYPE_DEFAULTS.get(item_type, None)
    if isinstance(default_elem, dict):
        default_elem = {}

    out_list = lst
    out_elem = default_elem

    if op == "LENGTH":
        out_list = lst
        out_elem = lst[0] if lst else default_elem
    elif op == "GET_ELEMENT":
        if not lst:
            raise TaskExecutionError("List Operations (GET_ELEMENT): list is empty")
        try:
            out_elem = lst[idx]
        except IndexError as exc:
            raise TaskExecutionError(
                f"List Operations (GET_ELEMENT): index {idx} out of range for length {len(lst)}"
            ) from exc
        out_list = [out_elem]
    elif op == "SLICE":
        stop_idx = None if end < 0 else end
        out_list = lst[start:stop_idx]
        out_elem = out_list[0] if out_list else default_elem
    elif op == "CONCAT":
        out_list = lst + lst_b
        out_elem = out_list[0] if out_list else default_elem
    elif op == "UNIQUE":
        seen_keys: set[Any] = set()
        unique_list = []
        for item in lst:
            if isinstance(item, bpy.types.ID):
                key: Any = ("id", item.as_pointer())
            else:
                try:
                    hash(item)
                    key = ("val", item)
                except TypeError:
                    key = ("repr", json.dumps(item, sort_keys=True, default=str))
            if key not in seen_keys:
                seen_keys.add(key)
                unique_list.append(item)
        out_list = unique_list
        out_elem = out_list[0] if out_list else default_elem
    elif op == "FILTER_PATTERN":
        filtered = []
        if item_type == "INT":
            min_i = int(inputs.get("Min Int", 0))
            max_i = int(inputs.get("Max Int", 100))
            for item in lst:
                try:
                    val = int(item)
                except (TypeError, ValueError):
                    continue
                if min_i <= val <= max_i:
                    filtered.append(item)
        elif item_type == "FLOAT":
            min_f = float(inputs.get("Min Float", 0.0))
            max_f = float(inputs.get("Max Float", 1.0))
            for item in lst:
                try:
                    val = float(item)
                except (TypeError, ValueError):
                    continue
                if min_f <= val <= max_f:
                    filtered.append(item)
        elif item_type == "BOOLEAN":
            match_val = bool(inputs.get("Match Value", True))
            for item in lst:
                if bool(item) == match_val:
                    filtered.append(item)
        elif item_type in ("VECTOR", "RGBA"):
            min_len = float(inputs.get("Min Length", 0.0))
            max_len = float(inputs.get("Max Length", 1000.0))
            for item in lst:
                try:
                    norm = math.sqrt(sum(float(c) ** 2 for c in item))
                except TypeError:
                    continue
                if min_len <= norm <= max_len:
                    filtered.append(item)
        elif item_type == "BUNDLE":
            key_name = str(inputs.get("Key Name") or "")
            for item in lst:
                if not isinstance(item, dict):
                    continue
                if (key_name in item) if key_name else bool(item):
                    filtered.append(item)
        else:
            for item in lst:
                text = item.name if isinstance(item, bpy.types.ID) else str(item)
                if fnmatch.fnmatchcase(text, pattern):
                    filtered.append(item)
        out_list = filtered
        out_elem = out_list[0] if out_list else default_elem
    elif op == "REVERSE":
        out_list = list(reversed(lst))
        out_elem = out_list[0] if out_list else default_elem
    else:
        raise TaskExecutionError(f"List Operations: unsupported operation {op!r}")

    return {
        "List": out_list,
        "Element": out_elem,
        "Length": len(out_list),
    }


def _exec_make_bundle(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    result: dict[str, Any] = {}

    bundle_items = getattr(node, "bundle_items", None)
    if bundle_items is not None:
        for item in bundle_items:
            sock_id = f"in_{item.identifier}"
            result[item.name] = inputs.get(sock_id)
    else:
        for sock in node.inputs:
            if sock.identifier.startswith("in_"):
                result[sock.name] = inputs.get(sock.identifier)

    return {"Bundle": result}


def _require_settings_target(values, targets):
    target = values.get('__task_settings_target__')
    if target and target not in targets:
        raise TaskExecutionError('Settings target ' + str(target) + ' cannot configure this action; expected ' + '/'.join(sorted(targets)))


def _clean_settings(values):
    return {k: v for k, v in values.items() if not str(k).startswith('__')}


def _settings_dict(inputs, text_key="Settings"):
    bundle = inputs.get("Settings Bundle")
    if isinstance(bundle, dict):
        return dict(bundle)
    return {}


def _exec_settings(node, inputs, ctx):
    if node.target == 'MODIFIER':
        inputs = {key:value for key,value in inputs.items()
                  if node.inputs.get(key) is None or not node.inputs[key].is_unavailable}
        if node.modifier_type == 'BEVEL':
            inputs.pop('width' if inputs.get('offset_type') == 'PERCENT' else 'width_pct', None)
        result = _exec_modifier_settings(node, inputs, ctx)
        values = {}
        arrays = {}
        for key, value in inputs.items():
            if key.endswith(']') and '[' in key:
                name,index=key.rsplit('[',1)
                arrays.setdefault(name,{})[int(index[:-1])]=value
            else: values[key]=value
        for name,items in arrays.items(): values[name]=tuple(items[i] for i in sorted(items))
        result['Settings']['__task_modifier_overrides__'] = values
        return result
    result = {}
    arrays = {}
    for key, value in inputs.items():
        if key.endswith(']') and '[' in key:
            name, index = key.rsplit('[', 1)
            arrays.setdefault(name, {})[int(index[:-1])] = value
        else:
            result[key] = value
    for name, values in arrays.items():
        result[name] = tuple(values[i] for i in sorted(values))
    result['__task_settings_target__'] = node.target
    if node.target == 'OPERATOR':
        result['__task_operator__'] = node.operator_id
    elif node.target in {'IMPORT', 'EXPORT'}:
        result['__task_' + node.target.lower() + '_format__'] = node.file_format
    elif node.target == 'RENDER':
        result['__task_render_engine__'] = node.render_engine
    elif node.target == 'CONSTRAINT':
        result['__task_constraint_type__'] = node.constraint_type
    return {'Settings': result}


def _exec_make_list(node, inputs, ctx):
    return {'List': [inputs.get('in_' + str(item.identifier)) for item in node.list_items]}


def _exec_constant(node, inputs, ctx):
    if node.bl_idname == 'TaskNodeInputObject' and node.use_active_object:
        return {'Object': ctx.bpy_context.view_layer.objects.active}
    return {sock.identifier: inputs.get(sock.identifier) for sock in node.outputs}


def _exec_modifier_settings(node, inputs, ctx):
    from .settings import modifier_signature
    return {'Settings': {
        '__task_settings_target__': 'MODIFIER',
        '__task_modifier_settings_node__': [node.id_data.name, node.name],
        '__task_modifier_signature__': modifier_signature(node),
    }}


def _exec_break_bundle(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    raw = inputs.get("Bundle")
    bundle: dict[str, Any] = raw if isinstance(raw, dict) else {}

    out_dict: dict[str, Any] = {}
    bundle_items = getattr(node, "bundle_items", None)
    if bundle_items is not None:
        for item in bundle_items:
            sock_id = f"out_{item.identifier}"
            stype = str(getattr(item, "socket_type", "STRING")).upper()
            default_val = _SCRIPT_TYPE_DEFAULTS.get(stype, None)
            if isinstance(default_val, dict):
                default_val = {}
            out_dict[sock_id] = bundle.get(item.name, default_val)
    else:
        for sock in node.outputs:
            if sock.identifier.startswith("out_"):
                out_dict[sock.identifier] = bundle.get(sock.name)

    return out_dict


def _as_vec3(val: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if val is None:
        return default
    if isinstance(val, (Vector, Euler, bpy.types.bpy_prop_array, tuple, list)) and len(val) >= 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, f, f)
    return default


def _json_safe_default(obj: Any) -> Any:
    if isinstance(obj, bpy.types.ID):
        return obj.name
    if isinstance(obj, (Vector, Euler, bpy.types.bpy_prop_array)):
        return [float(x) for x in obj]
    if isinstance(obj, set):
        return sorted(obj, key=str)
    return str(obj)


# ---------------------------------------------------------------------------
# Phase 10: High-Frequency Production / Bake / WriteData / Notify / HTTP
# ---------------------------------------------------------------------------

def _exec_duplicate_object(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    linked = bool(inputs.get("Linked", False))
    target_col = inputs.get("Collection")
    suffix = str(inputs.get("Name Suffix") or "")

    duplicates: list[bpy.types.Object] = []
    for obj in objects:
        dup = obj.copy()
        if not linked and obj.data is not None:
            try:
                dup.data = obj.data.copy()
            except Exception:
                pass
        if suffix:
            dup.name = f"{obj.name}{suffix}"
        if isinstance(target_col, bpy.types.Collection):
            if dup.name not in target_col.objects:
                target_col.objects.link(dup)
        else:
            src_cols = list(obj.users_collection)
            if src_cols:
                for col in src_cols:
                    if dup.name not in col.objects:
                        col.objects.link(dup)
            else:
                scene_col = ctx.bpy_context.scene.collection
                if dup.name not in scene_col.objects:
                    scene_col.objects.link(dup)
        duplicates.append(dup)

    ctx.bpy_context.view_layer.update()
    return {"Objects": duplicates}


def _exec_transform_object(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    mode = _menu_str(inputs.get("Mode"), "SET")

    if mode == "SET":
        loc = _as_vec3(inputs.get("Location"), (0.0, 0.0, 0.0))
        rot = _as_vec3(inputs.get("Rotation"), (0.0, 0.0, 0.0))
        scl = _as_vec3(inputs.get("Scale"), (1.0, 1.0, 1.0))
        for obj in objects:
            obj.location = Vector(loc)
            order = obj.rotation_mode if len(str(obj.rotation_mode)) == 3 else "XYZ"
            obj.rotation_euler = Euler(rot, order)
            obj.scale = Vector(scl)
    elif mode == "DELTA":
        loc = _as_vec3(inputs.get("Location"), (0.0, 0.0, 0.0))
        rot = _as_vec3(inputs.get("Rotation"), (0.0, 0.0, 0.0))
        scl = _as_vec3(inputs.get("Scale"), (1.0, 1.0, 1.0))
        for obj in objects:
            obj.location = Vector(obj.location) + Vector(loc)
            order = obj.rotation_mode if len(str(obj.rotation_mode)) == 3 else "XYZ"
            cur_rot = obj.rotation_euler
            obj.rotation_euler = Euler((cur_rot.x + rot[0], cur_rot.y + rot[1], cur_rot.z + rot[2]), order)
            cur_scl = obj.scale
            obj.scale = Vector((cur_scl.x * scl[0], cur_scl.y * scl[1], cur_scl.z * scl[2]))
    elif mode == "APPLY":
        apply_loc = bool(inputs.get("Apply Location", False))
        apply_rot = bool(inputs.get("Apply Rotation", True))
        apply_scl = bool(inputs.get("Apply Scale", True))
        if objects:
            vl_objs = ctx.bpy_context.view_layer.objects
            prev_active = vl_objs.active
            prev_selected = [o for o in vl_objs if o.select_get()]
            try:
                for o in vl_objs:
                    o.select_set(False)
                valid_objs = [o for o in objects if o.name in vl_objs]
                for o in valid_objs:
                    o.select_set(True)
                if valid_objs:
                    vl_objs.active = valid_objs[0]
                    override_kwargs = {
                        "object": valid_objs[0],
                        "active_object": valid_objs[0],
                        "selected_objects": list(valid_objs),
                        "selected_editable_objects": list(valid_objs),
                    }
                    with ctx.bpy_context.temp_override(**override_kwargs):
                        bpy.ops.object.transform_apply(
                            'EXEC_DEFAULT',
                            False,
                            location=apply_loc,
                            rotation=apply_rot,
                            scale=apply_scl,
                        )
            finally:
                for o in vl_objs:
                    o.select_set(False)
                for o in prev_selected:
                    try:
                        if o.name in vl_objs:
                            o.select_set(True)
                    except Exception:
                        pass
                try:
                    vl_objs.active = prev_active
                except Exception:
                    pass
    else:
        raise TaskExecutionError(f"Transform Object: unsupported Mode {mode!r}")

    ctx.bpy_context.view_layer.update()
    return {"Objects": objects}


def _exec_assign_material(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]
    op = _menu_str(inputs.get("Operation"), "ASSIGN")
    mat = inputs.get("Material")
    target_mat = inputs.get("Target Material")
    slot_idx = int(inputs.get("Slot Index", -1))

    if mat is not None and not isinstance(mat, bpy.types.Material):
        raise TaskExecutionError(f"Assign Material: expected Material datablock, got {type(mat).__name__}")
    if target_mat is not None and not isinstance(target_mat, bpy.types.Material):
        raise TaskExecutionError(f"Assign Material: expected Target Material datablock, got {type(target_mat).__name__}")

    for obj in objects:
        data = getattr(obj, "data", None)
        mats = getattr(data, "materials", None)
        if mats is None:
            continue
        if op == "ASSIGN":
            if slot_idx < 0:
                if len(mats) == 0:
                    mats.append(mat)
                else:
                    mats[0] = mat
                if obj.type == "MESH" and hasattr(data, "polygons"):
                    for poly in data.polygons:
                        poly.material_index = 0
            else:
                while len(mats) <= slot_idx:
                    mats.append(None)
                mats[slot_idx] = mat
        elif op == "REPLACE":
            for i in range(len(mats)):
                if mats[i] == target_mat:
                    mats[i] = mat
        elif op == "CLEAR":
            mats.clear()
        else:
            raise TaskExecutionError(f"Assign Material: unsupported Operation {op!r}")

    ctx.bpy_context.view_layer.update()
    return {"Objects": objects}


def _exec_manage_collection(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    op = _menu_str(inputs.get("Operation"), "CREATE")
    col = inputs.get("Collection")
    objects = [o for o in (inputs.get("Objects") or []) if isinstance(o, bpy.types.Object)]

    if op == "CREATE":
        col_name = str(inputs.get("Collection Name") or "New Collection").strip() or "New Collection"
        parent_col = inputs.get("Parent Collection")
        if not isinstance(parent_col, bpy.types.Collection):
            parent_col = ctx.bpy_context.scene.collection
        existing = bpy.data.collections.get(col_name)
        if existing is not None:
            col = existing
        else:
            col = bpy.data.collections.new(col_name)
        if col.name not in parent_col.children and col != parent_col:
            parent_col.children.link(col)
    elif op == "MOVE_OBJECTS":
        if not isinstance(col, bpy.types.Collection):
            raise TaskExecutionError("Manage Collection (MOVE_OBJECTS): Collection is None")
        for obj in objects:
            for existing_col in list(obj.users_collection):
                existing_col.objects.unlink(obj)
            if obj.name not in col.objects:
                col.objects.link(obj)
    elif op == "LINK_OBJECTS":
        if not isinstance(col, bpy.types.Collection):
            raise TaskExecutionError("Manage Collection (LINK_OBJECTS): Collection is None")
        for obj in objects:
            if obj.name not in col.objects:
                col.objects.link(obj)
    elif op == "UNLINK_OBJECTS":
        if not isinstance(col, bpy.types.Collection):
            raise TaskExecutionError("Manage Collection (UNLINK_OBJECTS): Collection is None")
        for obj in objects:
            if obj.name in col.objects:
                col.objects.unlink(obj)
    elif op == "SET_VISIBILITY":
        if not isinstance(col, bpy.types.Collection):
            raise TaskExecutionError("Manage Collection (SET_VISIBILITY): Collection is None")
        col.hide_viewport = bool(inputs.get("Hide Viewport", False))
        col.hide_render = bool(inputs.get("Hide Render", False))
    else:
        raise TaskExecutionError(f"Manage Collection: unsupported Operation {op!r}")

    ctx.bpy_context.view_layer.update()
    return {"Collection": col}


def _exec_write_data(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    file_path = _resolve_abs_path(str(inputs.get("File Path") or ""))
    if not file_path:
        raise TaskExecutionError("Write Data: File Path must not be empty")
    fmt = _menu_str(inputs.get("Format"), "JSON")

    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    if fmt == "JSON":
        bundle = inputs.get("Bundle")
        rows = inputs.get("Rows")
        indent_val = max(0, min(8, int(inputs.get("Indent", 2))))
        has_bundle = isinstance(bundle, dict) and len(bundle) > 0
        has_rows = isinstance(rows, list) and len(rows) > 0
        if has_bundle:
            payload: Any = bundle
        elif has_rows:
            payload = rows
        else:
            payload = bundle if isinstance(bundle, dict) else {}
        text = json.dumps(payload, indent=indent_val if indent_val > 0 else None, ensure_ascii=False, default=_json_safe_default)
        with open(file_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    elif fmt == "CSV":
        rows_raw = inputs.get("Rows") or []
        rows = [r for r in rows_raw if isinstance(r, dict)]
        delim_raw = str(inputs.get("Delimiter") or ",")
        delimiter = delim_raw[0] if delim_raw else ","
        fieldnames: list[str] = []
        seen_fields: set[str] = set()
        for row in rows:
            for k in row.keys():
                ks = str(k)
                if ks not in seen_fields:
                    seen_fields.add(ks)
                    fieldnames.append(ks)
        with open(file_path, "w", encoding="utf-8", newline="") as fh:
            if fieldnames:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=delimiter)
                writer.writeheader()
                for row in rows:
                    writer.writerow({
                        str(k): _json_safe_default(v) if not isinstance(v, (str, int, float, bool, type(None))) else v
                        for k, v in row.items()
                    })
    elif fmt == "TEXT":
        text = str(inputs.get("Text") or "")
        with open(file_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        raise TaskExecutionError(f"Write Data: unsupported Format {fmt!r}")

    return {"File Path": file_path}


def _exec_bake_texture(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    target_obj = inputs.get("Target Object")
    if not isinstance(target_obj, bpy.types.Object) or target_obj.type != "MESH" or target_obj.data is None:
        raise TaskExecutionError("Bake Texture: Target Object must be a valid Mesh object")
    if len(target_obj.data.uv_layers) == 0:
        raise TaskExecutionError(f"Bake Texture: Target Object '{target_obj.name}' has no UV map")

    bake_type = _menu_str(inputs.get("Bake Type"), "NORMAL")
    sel_to_active = bool(inputs.get("Selected To Active", False))
    high_polys = [
        o for o in (inputs.get("High Poly Objects") or [])
        if isinstance(o, bpy.types.Object) and o != target_obj
    ]
    extrusion = max(0.0, float(inputs.get("Extrusion", 0.05)))
    res_x = max(4, int(inputs.get("Resolution X", 1024)))
    res_y = max(4, int(inputs.get("Resolution Y", 1024)))
    margin = max(0, int(inputs.get("Margin", 16)))
    output_path = _resolve_abs_path(str(inputs.get("Output Path") or ""))

    settings: dict[str, Any] = {}
    bundle = inputs.get("Settings Bundle")
    if isinstance(bundle, dict):
        _require_settings_target(bundle, {"BAKE"})
        settings = _clean_settings(bundle)

    # Settings can hide the duplicate sockets. Resolve the effective values before
    # allocating the image and selecting high-poly sources, not only at operator call.
    bake_type = _menu_str(settings.get("type"), bake_type)
    sel_to_active = bool(settings.get("use_selected_to_active", sel_to_active))
    extrusion = max(0.0, float(settings.get("cage_extrusion", extrusion)))
    margin = max(0, int(settings.get("margin", margin)))

    is_data = bake_type in ("NORMAL", "ROUGHNESS", "AO")
    img_name = f"{target_obj.name}_{bake_type}"
    img = bpy.data.images.new(name=img_name, width=res_x, height=res_y, alpha=True, is_data=is_data)
    try:
        img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    except Exception:
        pass

    scene = ctx.bpy_context.scene
    vl_objs = ctx.bpy_context.view_layer.objects

    prev_engine = scene.render.engine
    prev_cycles_device = getattr(scene.cycles, "device", "CPU") if hasattr(scene, "cycles") else "CPU"
    prev_cycles_samples = getattr(scene.cycles, "samples", 16) if hasattr(scene, "cycles") else 16
    prev_sel_to_active = scene.render.bake.use_selected_to_active
    prev_extrusion = scene.render.bake.cage_extrusion
    prev_margin = scene.render.bake.margin
    prev_active = vl_objs.active
    prev_selected = [o for o in vl_objs if o.select_get()]

    created_temp_mat = None
    created_tex_nodes: list[tuple[Any, Any, Any]] = []  # (node_tree, created_node, prev_active_node)

    try:
        mats = target_obj.data.materials
        if len(mats) == 0:
            created_temp_mat = bpy.data.materials.new(name=f"_TaskBakeTempMat_{target_obj.name}")
            created_temp_mat.use_nodes = True
            mats.append(created_temp_mat)

        for i in range(len(mats)):
            mat = mats[i]
            if mat is None:
                if created_temp_mat is None:
                    created_temp_mat = bpy.data.materials.new(name=f"_TaskBakeTempMat_{target_obj.name}")
                    created_temp_mat.use_nodes = True
                mats[i] = created_temp_mat
                mat = created_temp_mat
            if not mat.use_nodes:
                mat.use_nodes = True
            nt = mat.node_tree
            if nt is None:
                continue
            prev_active_node = nt.nodes.active
            for n in nt.nodes:
                n.select = False
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            tex_node.select = True
            nt.nodes.active = tex_node
            created_tex_nodes.append((nt, tex_node, prev_active_node))

        scene.render.engine = "CYCLES"
        if hasattr(scene, "cycles"):
            scene.cycles.device = str(settings.pop("device", "CPU"))
            scene.cycles.samples = max(1, int(settings.pop("samples", 16)))

        scene.render.bake.use_selected_to_active = sel_to_active
        scene.render.bake.cage_extrusion = extrusion
        scene.render.bake.margin = margin
        for k in list(settings.keys()):
            if hasattr(scene.render.bake, k):
                try:
                    setattr(scene.render.bake, k, settings[k])
                except Exception:
                    pass

        for o in vl_objs:
            o.select_set(False)
        selected_for_bake: list[bpy.types.Object] = []
        if sel_to_active:
            for hp in high_polys:
                if hp.name in vl_objs:
                    hp.select_set(True)
                    selected_for_bake.append(hp)
        if target_obj.name in vl_objs:
            target_obj.select_set(True)
            vl_objs.active = target_obj
            if target_obj not in selected_for_bake:
                selected_for_bake.append(target_obj)

        bake_kwargs: dict[str, Any] = {
            "type": bake_type,
            "margin": margin,
            "use_selected_to_active": sel_to_active,
            "cage_extrusion": extrusion,
        }
        bake_kwargs.update(settings)

        op_fn = bpy.ops.object.bake
        rna_type = op_fn.get_rna_type()
        valid_props = {p.identifier for p in rna_type.properties if p.identifier != "rna_type"}
        filtered_kwargs = {k: v for k, v in bake_kwargs.items() if k in valid_props}

        override_kwargs = {
            "object": target_obj,
            "active_object": target_obj,
            "selected_objects": list(selected_for_bake),
            "selected_editable_objects": list(selected_for_bake),
        }
        with ctx.bpy_context.temp_override(**override_kwargs):
            res = op_fn('EXEC_DEFAULT', False, **filtered_kwargs)
        if "FINISHED" not in res:
            raise TaskExecutionError(f"Bake Texture: bpy.ops.object.bake returned {res}")

        if output_path:
            parent_dir = os.path.dirname(output_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            ext = os.path.splitext(output_path)[1].lower()
            fmt_map = {
                ".png": "PNG",
                ".jpg": "JPEG",
                ".jpeg": "JPEG",
                ".exr": "OPEN_EXR",
                ".tif": "TIFF",
                ".tiff": "TIFF",
                ".tga": "TARGA",
            }
            img.filepath_raw = output_path
            img.file_format = fmt_map.get(ext, "PNG")
            img.save()
    finally:
        for nt, tex_node, prev_active_node in created_tex_nodes:
            try:
                nt.nodes.remove(tex_node)
                if prev_active_node is not None:
                    nt.nodes.active = prev_active_node
            except Exception:
                pass
        if created_temp_mat is not None:
            try:
                for i in range(len(target_obj.data.materials) - 1, -1, -1):
                    if target_obj.data.materials[i] == created_temp_mat:
                        target_obj.data.materials.pop(index=i)
                if created_temp_mat.users == 0:
                    bpy.data.materials.remove(created_temp_mat)
            except Exception:
                pass
        scene.render.engine = prev_engine
        if hasattr(scene, "cycles"):
            try:
                scene.cycles.device = prev_cycles_device
                scene.cycles.samples = prev_cycles_samples
            except Exception:
                pass
        scene.render.bake.use_selected_to_active = prev_sel_to_active
        scene.render.bake.cage_extrusion = prev_extrusion
        scene.render.bake.margin = prev_margin
        for o in vl_objs:
            o.select_set(False)
        for o in prev_selected:
            try:
                if o.name in vl_objs:
                    o.select_set(True)
            except Exception:
                pass
        try:
            vl_objs.active = prev_active
        except Exception:
            pass
        ctx.bpy_context.view_layer.update()

    return {"Image": img, "File Path": output_path}


def _exec_notify(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    title = str(inputs.get("Title") or "Task Finished")
    message = str(inputs.get("Message") or "")
    level = _menu_str(inputs.get("Level"), "INFO")
    if level not in ("INFO", "WARNING", "ERROR"):
        level = "INFO"
    sound = bool(inputs.get("Sound", False))

    log_msg = f"[{title}] {message}" if message else f"[{title}]"
    ctx.log(log_msg, level=level)

    if not bpy.app.background and os.name == "nt":
        if sound:
            try:
                import winsound
                icon_map = {
                    "INFO": winsound.MB_ICONASTERISK,
                    "WARNING": winsound.MB_ICONEXCLAMATION,
                    "ERROR": winsound.MB_ICONHAND,
                }
                winsound.MessageBeep(icon_map.get(level, winsound.MB_ICONASTERISK))
            except Exception:
                pass
        try:
            safe_title = title.replace("'", "''")[:80]
            safe_msg = (message or title).replace("'", "''")[:200]
            ps_cmd = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$n = New-Object System.Windows.Forms.NotifyIcon; "
                "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                "$n.Visible = $true; "
                f"$n.ShowBalloonTip(3000, '{safe_title}', '{safe_msg}', [System.Windows.Forms.ToolTipIcon]::None); "
                "Start-Sleep -Milliseconds 3500; $n.Dispose()"
            )
            subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=0x08000000,
            )
        except Exception:
            pass

    return {}


def _exec_http_request(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    method = _menu_str(inputs.get("Method"), "GET")
    url = str(inputs.get("URL") or "").strip()
    if not url:
        raise TaskExecutionError("HTTP Request: URL must not be empty")
    raw_headers = inputs.get("Headers")
    headers: dict[str, str] = {}
    if isinstance(raw_headers, dict):
        for k, v in raw_headers.items():
            headers[str(k)] = str(v)

    body_bytes: bytes | None = None
    if method in ("POST", "PUT"):
        body_mode = _menu_str(inputs.get("Body Mode"), "BUNDLE")
        if body_mode == "TEXT":
            body_bytes = str(inputs.get("Body Text") or "").encode("utf-8")
        elif body_mode == "BUNDLE":
            body_bundle = inputs.get("Body Bundle")
            payload = body_bundle if isinstance(body_bundle, dict) else {}
            body_bytes = json.dumps(payload, ensure_ascii=False, default=_json_safe_default).encode("utf-8")
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json; charset=utf-8"

    timeout = max(0.1, float(inputs.get("Timeout", 30.0)))
    fail_on_err = bool(inputs.get("Fail On Error Status", True))

    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    status_code = 0
    resp_text = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", resp.getcode()))
            resp_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        status_code = int(err.code)
        try:
            resp_text = err.read().decode("utf-8", errors="replace")
        except Exception:
            resp_text = str(err.reason)
    except Exception as exc:
        raise TaskExecutionError(f"HTTP Request ({method} {url}) failed: {exc}") from exc

    resp_bundle: dict[str, Any] = {}
    if resp_text.strip():
        try:
            parsed = json.loads(resp_text)
            if isinstance(parsed, dict):
                resp_bundle = parsed
            elif isinstance(parsed, list):
                resp_bundle = {"items": parsed}
            else:
                resp_bundle = {"value": parsed}
        except Exception:
            resp_bundle = {}

    if fail_on_err and status_code >= 400:
        raise TaskExecutionError(
            f"HTTP Request ({method} {url}) returned status {status_code}: {resp_text[:200]}"
        )

    return {
        "Status Code": status_code,
        "Response Text": resp_text,
        "Response Bundle": resp_bundle,
    }


# ---------------------------------------------------------------------------
# Phase 11: Tree Variables & Partition / Group By
# ---------------------------------------------------------------------------

def _exec_get_variable(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    var_name = str(getattr(node, "variable_name", "") or "").strip()
    if not var_name:
        raise TaskExecutionError(f"Get Variable '{node.name}': variable_name is empty")
    return {"Value": ctx.session.get_variable(ctx.tree, var_name)}


def _exec_set_variable(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    var_name = str(getattr(node, "variable_name", "") or "").strip()
    if not var_name:
        raise TaskExecutionError(f"Set Variable '{node.name}': variable_name is empty")
    val = inputs.get("Value")
    ctx.session.set_variable(ctx.tree, var_name, val)
    return {"Value": val}


def _exec_partition(node, inputs: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
    mode = _menu_str(inputs.get("Mode"), "REGEX")
    items = list(inputs.get("Items") or [])
    pattern = str(inputs.get("Pattern") or "")
    key_name = str(inputs.get("Key Name") or "group")

    compiled = None
    if mode == "REGEX" and pattern:
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise TaskExecutionError(f"Partition: invalid regex pattern {pattern!r}: {exc}") from exc

    groups: dict[str, dict[str, Any]] = {}
    for item in items:
        role: str | None = None
        if mode == "BUNDLE_KEY":
            key = str(item.get(key_name, "")) if isinstance(item, dict) else ""
        else:
            if isinstance(item, bpy.types.ID):
                label = item.name
                is_path = False
            elif isinstance(item, dict):
                label = str(item.get("name", item.get("group", item)))
                is_path = False
            else:
                raw_str = str(item)
                is_path = ("/" in raw_str or "\\" in raw_str or "." in raw_str)
                label = os.path.basename(raw_str) if ("/" in raw_str or "\\" in raw_str) else raw_str

            if mode == "REGEX":
                if compiled is not None:
                    m = compiled.search(label)
                    if m is not None:
                        gd = m.groupdict()
                        if "group" in gd and gd["group"] is not None:
                            key = str(gd["group"])
                        elif m.lastindex:
                            key = str(m.group(1))
                        else:
                            key = str(m.group(0))
                        if "role" in gd and gd["role"] is not None:
                            role = str(gd["role"])
                    else:
                        key = label
                else:
                    key = label
            elif mode == "PREFIX_SUFFIX":
                stem = os.path.splitext(label)[0] if is_path else label
                sep = pattern if pattern else "_"
                if sep in stem:
                    key, role = stem.rsplit(sep, 1)
                else:
                    key = stem
            else:
                raise TaskExecutionError(f"Partition: unsupported Mode {mode!r}")

        entry = groups.get(key)
        if entry is None:
            entry = {"group": key, "items": [], "count": 0}
            groups[key] = entry
        entry["items"].append(item)
        entry["count"] = len(entry["items"])
        if role:
            entry[role] = item

    return {"Groups": list(groups.values())}


_HANDLERS = {
    # Phase 1+2
    "TaskNodeCreateObject": _exec_create_object,
    "TaskNodeDeleteObject": _exec_delete_object,
    "TaskNodeDuplicateObject": _exec_duplicate_object,
    "TaskNodeTransformObject": _exec_transform_object,
    "TaskNodeAssignMaterial": _exec_assign_material,
    "TaskNodeManageCollection": _exec_manage_collection,
    "TaskNodeSetParent": _exec_set_parent,
    "TaskNodeModifyModifiers": _exec_modify_modifiers,
    "TaskNodeRunGeometryNodes": _exec_run_geometry_nodes,
    "TaskNodeRunImageNodes": _exec_run_image_nodes,
    "TaskNodeRunOperator": _exec_run_operator,
    "TaskNodeGetProperty": _exec_get_property,
    "TaskNodeSetProperty": _exec_set_property,
    "TaskNodePythonScript": _exec_python_script,
    "TaskNodeHttpRequest": _exec_http_request,
    "TaskNodeQueryObjects": _exec_query_objects,
    "TaskNodeLog": _exec_log,
    "TaskNodeAssert": _exec_assert,
    "TaskNodeNotify": _exec_notify,
    # Phase 3+4, Phase 5, Phase 8, Phase 9, Phase 10+11
    "TaskNodeFindFiles": _exec_find_files,
    "TaskNodeReadData": _exec_read_data,
    "TaskNodeWriteData": _exec_write_data,
    "TaskNodeBakeTexture": _exec_bake_texture,
    "TaskNodeRange": _exec_range,
    "TaskNodeSceneInfo": _exec_scene_info,
    "TaskNodeImportAsset": _exec_import_asset,
    "TaskNodeExportAsset": _exec_export_asset,
    "TaskNodeExportSettings": _exec_export_settings,
    "TaskNodeRender": _exec_render,
    "TaskNodeSaveBlend": _exec_save_blend,
    "TaskNodeFileOp": _exec_file_op,
    "TaskNodeSplitPath": _exec_split_path,
    "TaskNodeListOp": _exec_list_op,
    "TaskNodeMakeBundle": _exec_make_bundle,
    "TaskNodeModifierSettings": _exec_modifier_settings,
    "TaskNodeSettings": _exec_settings,
    "TaskNodeMakeList": _exec_make_list,
    "TaskNodeInputObject": _exec_constant,
    "TaskNodeInputCollection": _exec_constant,
    "TaskNodeInputMaterial": _exec_constant,
    "TaskNodeInputImage": _exec_constant,
    "TaskNodeInputText": _exec_constant,
    "TaskNodeInputFilePath": _exec_constant,
    "TaskNodeInputFolderPath": _exec_constant,
    "TaskNodeBreakBundle": _exec_break_bundle,
    "TaskNodeGetVariable": _exec_get_variable,
    "TaskNodeSetVariable": _exec_set_variable,
    "FunctionNodeSplitString": _exec_fn_split_string,
}


from .artist_tools import HANDLERS as _ARTIST_HANDLERS
_HANDLERS.update(_ARTIST_HANDLERS)
from .geometry_data import HANDLERS as _GEOMETRY_HANDLERS
_HANDLERS.update(_GEOMETRY_HANDLERS)
from .bake_sim import HANDLERS as _BAKE_HANDLERS
from .animation_tools import HANDLERS as _ANIMATION_HANDLERS
from .rigging_tools import HANDLERS as _RIGGING_HANDLERS
from .pipeline_tools import HANDLERS as _PIPELINE_HANDLERS
from .shading_lighting import HANDLERS as _SHADING_LIGHTING_HANDLERS
from .library_physics import HANDLERS as _LIBRARY_PHYSICS_HANDLERS
from .data_drivers import HANDLERS as _DATA_DRIVERS_HANDLERS
from .media_gp import HANDLERS as _MEDIA_GP_HANDLERS
from .workflow_ext import HANDLERS as _WORKFLOW_EXT_HANDLERS
for _domain_handlers in (
    _BAKE_HANDLERS, _ANIMATION_HANDLERS, _RIGGING_HANDLERS, _PIPELINE_HANDLERS,
    _SHADING_LIGHTING_HANDLERS, _LIBRARY_PHYSICS_HANDLERS, _DATA_DRIVERS_HANDLERS, _MEDIA_GP_HANDLERS,
    _WORKFLOW_EXT_HANDLERS,
):
    _HANDLERS.update(_domain_handlers)
LIST_INPUT_SOCKETS = LIST_INPUT_SOCKETS | frozenset(
    (name,'Objects') for name in _HANDLERS if name in {
        'TaskNodeBakeGeometryNodes','TaskNodeBakePhysics','TaskNodeBakeAnimation','TaskNodeKeyframe',
        'TaskNodeActionNLA','TaskNodeShapeKeys','TaskNodeModifyConstraints','TaskNodeArmaturePose',
        'TaskNodeBindWeight','TaskNodeManageAsset','TaskNodeSetupLight','TaskNodeManageLibrary',
        'TaskNodeSetupRigidBody','TaskNodeSetupForceField','TaskNodeManageDrivers',
        'TaskNodeCustomProperties','TaskNodeMeshDataLayers','TaskNodeColorRenderSetup',
        'TaskNodeEditFCurves','TaskNodeEditArmature','TaskNodeSetupText','TaskNodeViewportDisplay'}) | {
    ("TaskNodeBuildPBRMaterial", "Assign Objects"),
    ("TaskNodeSetupLight", "Target Objects"),
    ("TaskNodeSetupCamera", "Target Objects"),
}


def has_handler(bl_idname: str) -> bool:
    return bl_idname in _HANDLERS


def execute_node(node, inputs: dict[str, Any], exec_ctx: ExecutionContext) -> dict[str, Any]:
    handler = _HANDLERS.get(node.bl_idname)
    if handler is None:
        raise TaskExecutionError(f"Unsupported Task node type: {node.bl_idname!r}")
    context = exec_ctx.bpy_context
    scene = exec_ctx.session.active_scene
    if context.window is None and scene is not None:
        with context.temp_override(scene=scene, view_layer=exec_ctx.session.active_view_layer):
            return handler(node, inputs, exec_ctx)
    return handler(node, inputs, exec_ctx)
