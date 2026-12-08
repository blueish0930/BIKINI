# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Resumable state-machine scheduler, debugger, zones, snapshots & logs for TaskNodeTree."""

from __future__ import annotations

import ast
import itertools
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from . import cache
from .executors import (
    ExecutionContext,
    LIST_INPUT_SOCKETS,
    LIST_OUTPUT_SOCKETS,
    PURE_NODE_IDNAMES,
    TaskExecutionError,
    build_shell_command_spec,
    execute_node,
    has_handler,
)
from .worker_pool import ParallelLoopPool

EXEC_SOCKET_IDNAME = "NodeSocketTaskExec"
MAX_GROUP_RECURSION = 32
_MAX_SNAPSHOT_REPR_LEN = 300

_BATCH_LOOP_IDNAMES = frozenset({"TaskNodeForEach", "TaskNodeWedge"})
_ITER_LOOP_IDNAMES = frozenset({"TaskNodeRepeat", "TaskNodeWhile"})
_ALL_LOOP_IDNAMES = _BATCH_LOOP_IDNAMES | _ITER_LOOP_IDNAMES
# Legacy internal aliases kept empty/mapped for safety
_ZONE_INPUT_IDNAMES = _BATCH_LOOP_IDNAMES
_ZONE_OUTPUT_IDNAMES = frozenset()
_LOOP_ZONE_INPUT_IDNAMES = _ITER_LOOP_IDNAMES
_LOOP_ZONE_OUTPUT_IDNAMES = frozenset()


def _read_task_variable_default(var) -> Any:
    """Read the strongly-typed default value from a NodeTaskVariable RNA item."""
    if getattr(var, "structure_type", "SINGLE") == 'LIST':
        from .cli import coerce_override
        return coerce_override(var, var.default_list or "[]")
    vtype = str(getattr(var, "variable_type", "FLOAT")).upper()
    if vtype == "FLOAT":
        return float(getattr(var, "default_float", 0.0))
    if vtype == "INT":
        return int(getattr(var, "default_int", 0))
    if vtype == "BOOLEAN":
        return bool(getattr(var, "default_bool", False))
    if vtype == "STRING":
        return str(getattr(var, "default_string", "") or "")
    if vtype == "FILEPATH":
        return str(getattr(var, "default_filepath", "") or "")
    if vtype == "VECTOR":
        vec = getattr(var, "default_vector", (0.0, 0.0, 0.0))
        return tuple(float(x) for x in vec[:3])
    if vtype == "RGBA":
        col = getattr(var, "default_color", (0.0, 0.0, 0.0, 1.0))
        return tuple(float(x) for x in col[:4])
    if vtype == "OBJECT":
        return getattr(var, "default_object", None)
    if vtype == "COLLECTION":
        return getattr(var, "default_collection", None)
    if vtype == "MATERIAL":
        return getattr(var, "default_material", None)
    if vtype == "IMAGE":
        return getattr(var, "default_image", None)
    if vtype == "BUNDLE":
        raw = str(getattr(var, "default_string", "") or "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            try:
                parsed = ast.literal_eval(raw)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception:
                return {}
    return None

_STATUS_TO_CHAR: dict[str, str] = {
    "IDLE": "0",
    "QUEUED": "1",
    "RUNNING": "2",
    "DONE": "3",
    "CACHED": "4",
    "FAILED": "5",
    "PAUSED": "6",
}


# ---------------------------------------------------------------------------
# Module-Level State (String/Primitive Only in Snapshots, Work Items & Logs)
# ---------------------------------------------------------------------------

_SESSIONS: dict[str, TaskSession] = {}
_SNAPSHOTS: dict[str, dict[str, dict[str, Any]]] = {}
_ITEM_SNAPSHOTS: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
_ZONE_WORK_ITEMS: dict[str, dict[str, list[dict[str, Any]]]] = {}
_ACTIVE_ZONE_NAME: dict[str, str] = {}
_SELECTED_WORK_ITEM: dict[str, int] = {}
_LOGS: dict[str, list[dict[str, Any]]] = {}
_ACTIVE_TREE_NAME: str | None = None
_NEXT_LOG_INDEX: int = 0


def _tree_name_from_arg(ntree) -> str | None:
    if ntree is None:
        return None
    if isinstance(ntree, str):
        return ntree
    return getattr(ntree, "name", None)


def _safe_repr(value: Any, max_len: int = _MAX_SNAPSHOT_REPR_LEN) -> str:
    """Convert any runtime value to a safe, bounded string with zero ID references."""
    try:
        if value is None:
            s = "None"
        elif isinstance(value, bpy.types.ID):
            s = f"<{type(value).__name__} '{value.name}'>"
        elif isinstance(value, dict):
            if "__quat__" in value and isinstance(value["__quat__"], (list, tuple)) and len(value["__quat__"]) == 4:
                q = value["__quat__"]
                s = f"Quat({float(q[0]):.4g}, {float(q[1]):.4g}, {float(q[2]):.4g}, {float(q[3]):.4g})"
            else:
                parts = [
                    f"{k!r}: {_safe_repr(v, max_len=60)}"
                    for k, v in list(value.items())[:10]
                ]
                suffix = f", ... (+{len(value) - 10})" if len(value) > 10 else ""
                s = "{" + ", ".join(parts) + suffix + "}"
        elif isinstance(value, list):
            parts = [_safe_repr(item, max_len=80) for item in value[:12]]
            suffix = f", ... (+{len(value) - 12} more)" if len(value) > 12 else ""
            s = f"[{len(value)}]: [" + ", ".join(parts) + suffix + "]"
        elif isinstance(value, (Vector, bpy.types.bpy_prop_array)):
            s = "(" + ", ".join(f"{float(x):.4g}" for x in value) + ")"
        elif isinstance(value, tuple):
            s = "(" + ", ".join(_safe_repr(x, max_len=60) for x in value[:8]) + ")"
        elif isinstance(value, float):
            s = f"{value:.6g}"
        else:
            s = repr(value)
    except Exception as exc:
        s = f"<unprintable: {exc}>"

    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _set_node_runtime(
    node,
    *,
    status: str | None = None,
    elapsed_ms: float | None = None,
    message: str | None = None,
    work_items: str | None = None,
    selected_work_item: int | None = None,
) -> None:
    if node is None:
        return
    if status is not None and hasattr(node, "task_status"):
        try:
            node.task_status = status
        except Exception:
            pass
    if elapsed_ms is not None and hasattr(node, "task_elapsed_ms"):
        try:
            node.task_elapsed_ms = float(elapsed_ms)
        except Exception:
            pass
    if message is not None and hasattr(node, "task_message"):
        try:
            node.task_message = str(message)[:256]
        except Exception:
            pass
    if work_items is not None and hasattr(node, "task_work_items"):
        try:
            node.task_work_items = str(work_items)
        except Exception:
            pass
    if selected_work_item is not None and hasattr(node, "task_selected_work_item"):
        try:
            node.task_selected_work_item = int(selected_work_item)
        except Exception:
            pass


def tag_node_editors_redraw() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type in {'NODE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


def _is_exec_socket(sock) -> bool:
    return getattr(sock, "bl_idname", "") == EXEC_SOCKET_IDNAME


def _is_list_socket(node, sock, *, is_output: bool = False) -> bool:
    if getattr(sock, "display_shape", "") == 'LIST':
        return True
    bid = getattr(node, "bl_idname", "")
    sid = getattr(sock, "identifier", "")
    table = LIST_OUTPUT_SOCKETS if is_output else LIST_INPUT_SOCKETS
    return (bid, sid) in table


def _is_pure_node(node) -> bool:
    if node.bl_idname in PURE_NODE_IDNAMES:
        return True
    if node.bl_idname in ("NodeGroupInput", "NodeGroupOutput", "NodeFrame", "NodeReroute"):
        return False
    if node.bl_idname in _ALL_LOOP_IDNAMES:
        return False
    if node.bl_idname == "TaskNodeGroup":
        has_exec = any(_is_exec_socket(s) for s in node.inputs) or any(
            _is_exec_socket(s) for s in node.outputs
        )
        return not has_exec
    return not (
        any(_is_exec_socket(s) for s in node.inputs)
        or any(_is_exec_socket(s) for s in node.outputs)
    )


def _iter_valid_links(links):
    for link in links:
        if not link.is_muted and link.is_valid:
            yield link


def _resolve_exec_targets(ntree, from_socket) -> list[tuple[Any, str]]:
    """Follow an Exec output socket through any NodeReroute nodes to target (node, input_socket_id)."""
    results: list[tuple[Any, str]] = []
    visited_reroutes: set[str] = set()

    def _walk(sock) -> None:
        for link in _iter_valid_links(sock.links):
            to_node = link.to_node
            to_sock = link.to_socket
            if to_node is None or to_sock is None:
                continue
            if to_node.bl_idname == "NodeReroute":
                if to_node.name in visited_reroutes:
                    continue
                visited_reroutes.add(to_node.name)
                if len(to_node.outputs) > 0:
                    _walk(to_node.outputs[0])
            else:
                results.append((to_node, to_sock.identifier))

    _walk(from_socket)
    return results


def _resolve_exec_paths(from_socket):
    """Resolve real edges, including reroutes, without tracing queued branches."""
    result = []
    def walk(sock, path, visited):
        for link in _iter_valid_links(sock.links):
            target = link.to_node
            key = "\t".join((link.from_node.name, link.from_socket.identifier,
                              target.name, link.to_socket.identifier))
            edges = (*path, key)
            if target.bl_idname == "NodeReroute":
                if target.name not in visited and target.outputs:
                    walk(target.outputs[0], edges, visited | {target.name})
            else:
                result.append((target, link.to_socket.identifier, edges))
    walk(from_socket, (), set())
    return result


def _trace_pulse():
    if not any(s.status in {"RUNNING", "PAUSED"} for s in _SESSIONS.values()):
        return None
    tag_node_editors_redraw()
    return 0.08


def _resolve_data_source(sock) -> tuple[Any, Any] | None:
    """Follow a Data input socket backwards through any NodeReroute nodes."""
    visited_reroutes: set[str] = set()
    cur_sock = sock
    while True:
        found_link = None
        for link in _iter_valid_links(cur_sock.links):
            found_link = link
            break
        if found_link is None:
            return None
        from_node = found_link.from_node
        from_sock = found_link.from_socket
        if from_node is None or from_sock is None:
            return None
        if from_node.bl_idname == "NodeReroute":
            if from_node.name in visited_reroutes:
                return None
            visited_reroutes.add(from_node.name)
            if len(from_node.inputs) == 0:
                return None
            cur_sock = from_node.inputs[0]
            continue
        return (from_node, from_sock)


_IDENTITY_MATRIX_16: tuple[float, ...] = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _quat_dict(w: float, x: float, y: float, z: float) -> dict[str, list[float]]:
    return {"__quat__": [float(w), float(x), float(y), float(z)]}


def _mat4_from_col_major(vals) -> Matrix:
    f = [float(x) for x in vals]
    return Matrix((
        (f[0], f[4], f[8], f[12]),
        (f[1], f[5], f[9], f[13]),
        (f[2], f[6], f[10], f[14]),
        (f[3], f[7], f[11], f[15]),
    ))


def _mat4_to_col_major(mat: Matrix) -> tuple[float, ...]:
    out: list[float] = []
    for col in range(4):
        for row in range(4):
            out.append(float(mat[row][col]))
    return tuple(out)


def _read_socket_default(node, sock) -> Any:
    is_list = _is_list_socket(node, sock, is_output=False)
    if is_list and (node.bl_idname in (_LOOP_ZONE_INPUT_IDNAMES | _LOOP_ZONE_OUTPUT_IDNAMES | _ZONE_OUTPUT_IDNAMES) or
                    node.bl_idname == "TaskNodePythonScript"):
        return []
    if sock.type == 'BUNDLE':
        return [] if is_list else {}
    if sock.type == 'MATRIX':
        return [] if is_list else _IDENTITY_MATRIX_16
    if sock.type == 'CURVE':
        return sock.default_value
    if sock.type == 'COLOR_RAMP':
        return None
    if not hasattr(sock, "default_value"):
        if sock.type == 'ROTATION':
            return [] if is_list else _quat_dict(1.0, 0.0, 0.0, 0.0)
        return [] if is_list else None
    raw = sock.default_value_multi if sock.type == 'MENU' and sock.is_multi_selection else sock.default_value
    if sock.type == 'VECTOR':
        val = tuple(float(x) for x in raw)
    elif sock.type == 'INT_VECTOR':
        val = tuple(int(x) for x in raw)
    elif sock.type == 'ROTATION':
        q = Euler((float(raw[0]), float(raw[1]), float(raw[2])), 'XYZ').to_quaternion()
        val = _quat_dict(q.w, q.x, q.y, q.z)
    elif sock.type == 'RGBA':
        val = tuple(float(x) for x in raw)
    elif sock.type == 'VALUE':
        val = float(raw)
    elif sock.type == 'INT':
        val = int(raw)
    elif sock.type == 'BOOLEAN':
        val = bool(raw)
    elif sock.type == 'MENU' and isinstance(raw, set):
        val = set(raw)
    elif sock.type in ('STRING', 'MENU'):
        val = str(raw)
    else:
        val = raw

    if is_list:
        if val is None:
            return []
        return [val]
    return val


def _socket_dim(sock, default_dim: int = 3) -> int:
    if hasattr(sock, "default_value"):
        try:
            return len(sock.default_value)
        except TypeError:
            pass
    return default_dim


def _coerce_scalar(value: Any, sock) -> Any:
    stype = getattr(sock, "type", "")
    if stype == 'GEOMETRY':
        from .geometry_data import GeometryValue
        if value is not None and not isinstance(value, GeometryValue):
            raise TaskExecutionError('Geometry sockets require a Geometry value')
        return value
    if stype == 'VALUE':
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            return float(sum(float(x) for x in value) / max(len(value), 1))
        return float(value) if value is not None else 0.0
    if stype == 'INT':
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            return int(sum(float(x) for x in value) / max(len(value), 1))
        return int(float(value)) if value is not None else 0
    if stype == 'BOOLEAN':
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            return any(bool(x) for x in value)
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "no", "none")
        return bool(value)
    if stype == 'VECTOR':
        dim = _socket_dim(sock, 3)
        if isinstance(value, dict) and "__quat__" in value:
            q = value["__quat__"]
            e = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))).to_euler('XYZ')
            nums = [float(e.x), float(e.y), float(e.z)]
            while len(nums) < dim:
                nums.append(0.0)
            return tuple(nums[:dim])
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            f = float(value)
            return tuple(f for _ in range(dim))
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            nums = [float(x) for x in value]
            while len(nums) < dim:
                nums.append(0.0)
            return tuple(nums[:dim])
        return tuple(0.0 for _ in range(dim))
    if stype == 'INT_VECTOR':
        dim = _socket_dim(sock, 3)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            iv = int(round(float(value)))
            return tuple(iv for _ in range(dim))
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            nums = [int(round(float(x))) for x in value]
            while len(nums) < dim:
                nums.append(0)
            return tuple(nums[:dim])
        return tuple(0 for _ in range(dim))
    if stype == 'ROTATION':
        if isinstance(value, dict) and "__quat__" in value:
            q = value["__quat__"]
            return _quat_dict(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            f = float(value)
            q = Euler((f, f, f), 'XYZ').to_quaternion()
            return _quat_dict(q.w, q.x, q.y, q.z)
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            if len(value) == 16:
                q = _mat4_from_col_major(value).to_quaternion()
                return _quat_dict(q.w, q.x, q.y, q.z)
            if len(value) == 4:
                return _quat_dict(float(value[0]), float(value[1]), float(value[2]), float(value[3]))
            if len(value) >= 3:
                q = Euler((float(value[0]), float(value[1]), float(value[2])), 'XYZ').to_quaternion()
                return _quat_dict(q.w, q.x, q.y, q.z)
        return _quat_dict(1.0, 0.0, 0.0, 0.0)
    if stype == 'MATRIX':
        if isinstance(value, (tuple, list)) and len(value) == 16:
            return tuple(float(x) for x in value)
        if isinstance(value, dict) and "__quat__" in value:
            q = value["__quat__"]
            mat = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))).to_matrix().to_4x4()
            return _mat4_to_col_major(mat)
        return _IDENTITY_MATRIX_16
    if stype == 'CURVE':
        return value
    if stype == 'COLOR_RAMP':
        return None
    if stype == 'RGBA':
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            f = float(value)
            return (f, f, f, 1.0)
        if isinstance(value, (Vector, tuple, list, bpy.types.bpy_prop_array)):
            nums = [float(x) for x in value]
            while len(nums) < 3:
                nums.append(0.0)
            if len(nums) == 3:
                nums.append(1.0)
            return (nums[0], nums[1], nums[2], nums[3])
        return (0.0, 0.0, 0.0, 1.0)
    if stype == 'MENU' and isinstance(value, (set, frozenset)):
        return set(value)
    if stype in ('STRING', 'MENU'):
        if value is None:
            return ""
        return str(value)
    if stype == 'BUNDLE':
        if isinstance(value, dict):
            return value
        return {}
    return value


def _coerce_input_value(node, sock, value: Any) -> Any:
    is_list = _is_list_socket(node, sock, is_output=False)
    if is_list:
        if value is None:
            return []
        if isinstance(value, list):
            return [_coerce_scalar(item, sock) for item in value if item is not None]
        return [_coerce_scalar(value, sock)]

    if isinstance(value, list):
        raise TaskExecutionError(
            f"Type error on '{node.name}.{sock.name}': cannot pass List into scalar input"
        )
    return _coerce_scalar(value, sock)


def _reset_tree_runtime(ntree, visited: set[str] | None = None) -> None:
    if ntree is None:
        return
    if visited is None:
        visited = set()
    if ntree.name in visited:
        return
    visited.add(ntree.name)
    ntree.task_traversed_links = ""
    ntree.task_active_link = ""
    ntree.task_total_elapsed_ms = 0.0

    for node in ntree.nodes:
        node.task_preview_image = ""
        _set_node_runtime(
            node, status='IDLE', elapsed_ms=-1.0, message="", work_items="", selected_work_item=-1
        )
        if node.bl_idname == "TaskNodeGroup":
            sub = getattr(node, "node_tree", None)
            if sub is not None and getattr(sub, "bl_idname", "") == "TaskNodeTree":
                _reset_tree_runtime(sub, visited)


def _clear_unfinished_statuses(ntree, visited: set[str] | None = None) -> None:
    if ntree is None:
        return
    if visited is None:
        visited = set()
    if ntree.name in visited:
        return
    visited.add(ntree.name)

    for node in ntree.nodes:
        st = getattr(node, "task_status", "IDLE")
        if st in ("QUEUED", "RUNNING", "PAUSED"):
            _set_node_runtime(node, status='IDLE')
        if node.bl_idname == "TaskNodeGroup":
            sub = getattr(node, "node_tree", None)
            if sub is not None and getattr(sub, "bl_idname", "") == "TaskNodeTree":
                _clear_unfinished_statuses(sub, visited)


# ---------------------------------------------------------------------------
# Wedge Expansion & Zone Graph Analysis Helpers
# ---------------------------------------------------------------------------

def _coerce_wedge_val(raw: Any, socket_type: str) -> Any:
    stype = str(socket_type or "INT").upper()
    if stype == "INT":
        if isinstance(raw, bool):
            return int(raw)
        if isinstance(raw, (int, float)):
            return int(round(raw))
        return int(round(float(str(raw).strip())))
    if stype == "FLOAT":
        return float(raw)
    if stype == "BOOLEAN":
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() not in ("", "0", "false", "no", "none")
    return str(raw)


def _expand_wedge_dimension(witem) -> list[Any]:
    mode = str(getattr(witem, "mode", "VALUES_LIST")).upper()
    stype = str(getattr(witem, "socket_type", "INT")).upper()

    if mode == "RANGE":
        start = float(getattr(witem, "range_start", 0.0))
        stop = float(getattr(witem, "range_stop", 1.0))
        steps = max(1, int(getattr(witem, "range_steps", 3)))
        if steps == 1:
            raw_vals = [start]
        else:
            raw_vals = [start + (stop - start) * (k / (steps - 1)) for k in range(steps)]
        return [_coerce_wedge_val(v, stype) for v in raw_vals]

    spec = str(getattr(witem, "values_spec", "") or "").strip()
    if not spec:
        return []
    parsed_list = None
    if spec.startswith("["):
        try:
            v = json.loads(spec)
            if isinstance(v, list):
                parsed_list = v
        except Exception:
            try:
                v = ast.literal_eval(spec)
                if isinstance(v, list):
                    parsed_list = v
            except Exception:
                pass
    if parsed_list is None:
        parsed_list = [tok.strip() for tok in spec.split(",") if tok.strip() != ""]

    return [_coerce_wedge_val(v, stype) for v in parsed_list]


def _menu_val(val: Any, default: str) -> str:
    if isinstance(val, str) and val.strip():
        return val.strip().upper()
    if isinstance(val, (set, frozenset)) and val:
        return str(next(iter(val))).strip().upper()
    return default


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _expand_cache_output_path_template(raw_template: str, loop_outputs: dict[str, Any]) -> str:
    """Expand `{index}`, `{item}`, `{element}`, `{stem}`, `{name}` and Wedge dim placeholders."""
    tmpl = str(raw_template or "").strip()
    if not tmpl or "{" not in tmpl:
        return tmpl

    ctx: dict[str, Any] = {
        "index": int(loop_outputs.get("Index", 0)),
        "total": int(loop_outputs.get("Total", 0)),
    }
    if "Element" in loop_outputs:
        elem = loop_outputs["Element"]
        if isinstance(elem, bpy.types.ID):
            elem_str = elem.name
            name_str = elem.name
            stem_str = elem.name
        else:
            elem_str = str(elem)
            if isinstance(elem, str) and elem_str:
                abs_elem = cache.resolve_blend_path(elem_str)
                name_str = os.path.basename(abs_elem) or elem_str
                stem_str = os.path.splitext(name_str)[0] or name_str
            else:
                name_str = elem_str
                stem_str = elem_str
        # Keep numeric elements typed so format specs such as {item:03d} work.
        # IDs use their names because datablocks do not define string formatting.
        ctx["item"] = elem_str if isinstance(elem, bpy.types.ID) else elem
        ctx["element"] = ctx["item"]
        ctx["name"] = name_str
        ctx["stem"] = stem_str

    wedge_bundle = loop_outputs.get("__wedge_values__")
    if isinstance(wedge_bundle, dict):
        for k, v in wedge_bundle.items():
            ctx[str(k)] = v

    try:
        return tmpl.format_map(_SafeFormatDict(ctx)).strip()
    except Exception:
        return tmpl


def _diff_variables(
    ntree,
    start_vars_ser: dict[str, Any],
    end_vars: dict[str, Any],
    touched_vars: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute JSON-serializable variable deltas (APPEND_LIST for list suffixes, else SET)."""
    decls = {}
    if ntree is not None:
        for var in getattr(ntree, "task_variables", ()) or ():
            decls[str(getattr(var, "name", ""))] = var

    candidates = set(touched_vars or ()) | set(end_vars.keys())
    deltas: dict[str, dict[str, Any]] = {}
    for vname in sorted(candidates):
        if vname not in end_vars:
            continue
        end_val = end_vars[vname]
        end_ser = cache.serialize_value(end_val)
        start_ser = start_vars_ser.get(vname, None)
        if vname in start_vars_ser and end_ser == start_ser:
            continue

        decl = decls.get(vname)
        is_list_var = (
            (decl is not None and getattr(decl, "structure_type", "SINGLE") == "LIST")
            or (isinstance(start_ser, list) and isinstance(end_ser, list))
        )
        if (
            is_list_var
            and isinstance(start_ser, list)
            and isinstance(end_ser, list)
            and len(end_ser) >= len(start_ser)
            and end_ser[:len(start_ser)] == start_ser
        ):
            deltas[vname] = {"mode": "APPEND_LIST", "items": list(end_ser[len(start_ser):])}
        else:
            deltas[vname] = {"mode": "SET", "value": end_ser}
    return deltas


def _apply_variable_deltas(variables: dict[str, Any], deltas: dict[str, dict[str, Any]]) -> None:
    """Apply serialized variable deltas onto `variables` deterministically."""
    if not deltas:
        return
    for vname, delta in deltas.items():
        if not isinstance(delta, dict):
            continue
        mode = delta.get("mode", "SET")
        if mode == "APPEND_LIST":
            cur = variables.get(vname)
            base_list = list(cur) if isinstance(cur, list) else []
            extra = [
                cache.deserialize_value(x, allow_id_lookup=True)
                for x in (delta.get("items") or [])
            ]
            variables[vname] = base_list + extra
        else:
            variables[vname] = cache.deserialize_value(delta.get("value"), allow_id_lookup=True)


def _build_loop_work_items(loop_node, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    if loop_node.bl_idname == "TaskNodeForEach":
        items = list(inputs.get("List") or [])
        total = len(items)
        work_items: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            work_items.append({
                "index": idx,
                "label": f"#{idx}: {_safe_repr(item, max_len=48)}",
                "loop_outputs": {
                    "Element": item,
                    "Index": idx,
                    "Total": total,
                    "Succeeded": 0,
                    "Failed": 0,
                },
            })
        return work_items

    if loop_node.bl_idname == "TaskNodeWedge":
        wedge_items = list(getattr(loop_node, "wedge_items", []) or [])
        if not wedge_items:
            return []
        dim_values = [_expand_wedge_dimension(w) for w in wedge_items]
        if any(len(vals) == 0 for vals in dim_values):
            return []
        combos = list(itertools.product(*dim_values))
        total = len(combos)
        work_items = []
        for idx, combo in enumerate(combos):
            bundle: dict[str, Any] = {}
            loop_out_map: dict[str, Any] = {
                "Index": idx,
                "Total": total,
                "Succeeded": 0,
                "Failed": 0,
            }
            label_parts: list[str] = []
            for witem, val in zip(wedge_items, combo):
                bundle[witem.name] = val
                loop_out_map[f"out_{witem.identifier}"] = val
                label_parts.append(f"{witem.name}={val}")
            loop_out_map["__wedge_values__"] = bundle
            work_items.append({
                "index": idx,
                "label": ", ".join(label_parts),
                "loop_outputs": loop_out_map,
            })
        return work_items

    return []


def _collect_loop_body_and_border(
    ntree,
    loop_node,
    *,
    validate_parallel: bool = False,
) -> tuple[set[str], set[str], list[tuple[Any, Any]]]:
    """Return (loop_subgraph_names, body_exec_names, border_sources[(src_node, src_sock)])."""
    body_exec_names: set[str] = set()
    queue: list[Any] = []
    body_sock = loop_node.outputs.get("Loop Body")
    if body_sock is not None:
        for target_node, _ in _resolve_exec_targets(ntree, body_sock):
            if target_node.name == loop_node.name:
                if validate_parallel:
                    raise TaskExecutionError(
                        f"Parallel loop '{loop_node.name}': Loop Body cannot form an Exec cycle back into itself"
                    )
                continue
            if target_node.name not in body_exec_names:
                body_exec_names.add(target_node.name)
                queue.append(target_node)

    while queue:
        cur = queue.pop(0)
        for out_sock in cur.outputs:
            if _is_exec_socket(out_sock):
                for target_node, _ in _resolve_exec_targets(ntree, out_sock):
                    if target_node.name == loop_node.name:
                        if validate_parallel:
                            raise TaskExecutionError(
                                f"Parallel loop '{loop_node.name}': Loop Body cannot form an Exec cycle back into itself"
                            )
                        continue
                    if target_node.name not in body_exec_names:
                        body_exec_names.add(target_node.name)
                        queue.append(target_node)

    if validate_parallel:
        completed_exec_names: set[str] = set()
        c_queue: list[Any] = []
        comp_sock = loop_node.outputs.get("Completed")
        if comp_sock is not None:
            for target_node, _ in _resolve_exec_targets(ntree, comp_sock):
                if target_node.name not in completed_exec_names:
                    completed_exec_names.add(target_node.name)
                    c_queue.append(target_node)
        while c_queue:
            cur = c_queue.pop(0)
            for out_sock in cur.outputs:
                if _is_exec_socket(out_sock):
                    for target_node, _ in _resolve_exec_targets(ntree, out_sock):
                        if target_node.name not in completed_exec_names:
                            completed_exec_names.add(target_node.name)
                            c_queue.append(target_node)
        overlap = sorted(body_exec_names & completed_exec_names)
        if overlap:
            raise TaskExecutionError(
                f"Parallel loop '{loop_node.name}': Loop Body Exec chain illegally merges into "
                f"Completed chain at {', '.join(overlap)}"
            )

    body_action_names: set[str] = {loop_node.name} | body_exec_names
    memo_depends_inside: dict[str, bool] = {}

    def _depends_on_loop(node, visiting: set[str]) -> bool:
        if node.name in body_action_names:
            return True
        if node.name in memo_depends_inside:
            return memo_depends_inside[node.name]
        if node.name in visiting:
            return False
        visiting.add(node.name)
        dep = False
        if _is_pure_node(node):
            for sock in node.inputs:
                if _is_exec_socket(sock):
                    continue
                src = _resolve_data_source(sock)
                if src is not None and _depends_on_loop(src[0], visiting):
                    dep = True
                    break
        visiting.discard(node.name)
        memo_depends_inside[node.name] = dep
        return dep

    loop_node_names: set[str] = set(body_action_names)
    border_sources: list[tuple[Any, Any]] = []
    seen_borders: set[tuple[str, str]] = set()
    checked_nodes: set[str] = set()

    def _scan_inputs(node) -> None:
        if node.name in checked_nodes:
            return
        checked_nodes.add(node.name)
        for sock in node.inputs:
            if _is_exec_socket(sock) or sock.bl_idname == "NodeSocketVirtual":
                continue
            if node.name == loop_node.name:
                continue
            src = _resolve_data_source(sock)
            if src is None:
                continue
            src_node, src_sock = src
            if _depends_on_loop(src_node, set()):
                loop_node_names.add(src_node.name)
                if _is_pure_node(src_node):
                    _scan_inputs(src_node)
            else:
                bkey = (src_node.name, src_sock.identifier)
                if bkey not in seen_borders:
                    seen_borders.add(bkey)
                    border_sources.append((src_node, src_sock))

    for nname in list(body_exec_names):
        n = ntree.nodes.get(nname)
        if n is not None:
            _scan_inputs(n)

    return loop_node_names, body_exec_names, border_sources


def _collect_loop_body_nodes(ntree, loop_node) -> tuple[set[str], list[tuple[Any, Any]]]:
    """2-tuple helper returning (loop_subgraph_names, border_sources) for cache/operators."""
    loop_node_names, _body_exec, border_sources = _collect_loop_body_and_border(ntree, loop_node)
    return loop_node_names, border_sources


# ---------------------------------------------------------------------------
# Continuation Stack & Execution Frame Types
# ---------------------------------------------------------------------------

@dataclass
class GroupFrame:
    tree_name: str
    depth: int = 0
    group_inputs: dict[str, Any] = field(default_factory=dict)
    group_outputs: dict[str, Any] = field(default_factory=dict)
    action_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    pure_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    caller_frame: GroupFrame | None = None
    caller_node_name: str | None = None
    caller_start_time: float = 0.0
    exit_exec_id: str | None = None

    def get_tree(self):
        return bpy.data.node_groups.get(self.tree_name)

    def clear_refs(self) -> None:
        self.group_inputs.clear()
        self.group_outputs.clear()
        self.action_outputs.clear()
        self.pure_cache.clear()


@dataclass
class ExecNodeItem:
    frame: GroupFrame
    node_name: str
    entered_from_socket_id: str | None = None
    resumed_from_pause: bool = False
    trace_path: tuple[str, ...] = ()


@dataclass
class TryCatchItem:
    frame: GroupFrame
    node_name: str
    start_time: float


@dataclass
class GroupExitItem:
    child_frame: GroupFrame


@dataclass
class WaitDelayItem:
    frame: GroupFrame
    node_name: str
    deadline: float
    redraw_viewport: bool
    start_time: float
    inputs: dict[str, Any]


@dataclass
class ShellCommandItem:
    frame: GroupFrame
    node_name: str
    proc: subprocess.Popen
    stdout_chunks: list[str]
    stderr_chunks: list[str]
    t_out: threading.Thread
    t_err: threading.Thread
    deadline: float | None
    fail_on_nonzero: bool
    start_time: float
    inputs: dict[str, Any]


@dataclass
class BatchLoopSequentialItem:
    frame: GroupFrame
    loop_node_name: str
    work_items: list[dict[str, Any]]
    outer_border_values: dict[str, dict[str, Any]]
    loop_graph_sig: list[dict[str, Any]]
    body_exec_names: set[str]
    cache_dir: str
    cache_mode: str
    error_policy: str
    cache_path_template: str
    start_time: float
    loop_inputs: dict[str, Any]
    next_index: int = 0
    succeeded: int = 0
    failed: int = 0
    item_results: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass
class BatchLoopItemBoundary:
    loop_seq: BatchLoopSequentialItem
    item_index: int
    item_hash: str
    cache_output_path: str
    start_time: float
    start_vars_ser: dict[str, Any] = field(default_factory=dict)
    touched_vars: set[str] = field(default_factory=set)


@dataclass
class BatchLoopParallelItem:
    frame: GroupFrame
    loop_node_name: str
    pool: ParallelLoopPool
    start_time: float
    loop_inputs: dict[str, Any]


@dataclass
class IterLoopItem:
    frame: GroupFrame
    loop_kind: str  # "REPEAT" or "WHILE"
    loop_node_name: str
    max_iterations: int
    start_time: float
    loop_inputs: dict[str, Any]
    current_iteration: int = 0
    iterations_run: int = 0


@dataclass
class IterLoopBoundary:
    loop_item: IterLoopItem
    iteration: int


# ---------------------------------------------------------------------------
# TaskSession — Resumable State-Machine Scheduler & Debugger
# ---------------------------------------------------------------------------

class TaskSession:
    """Resumable step-by-step execution session for a TaskNodeTree."""

    def __init__(
        self,
        ntree,
        *,
        start_node: str = "",
        stop_before: str = "",
        respect_breakpoints: bool = True,
        step_once: bool = False,
        max_steps: int = 10000,
        push_undo: bool = True,
        worker_mode: bool = False,
        variable_overrides: dict[str, Any] | None = None,
        input_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.resume_state = {}
        self.traversed_links = {}
        self.active_links = {}
        self._last_executed = None
        self._debug_highlight = None
        self.tree_name: str = ntree.name
        self.status: str = "IDLE"
        self.current_node: str = ""
        self.completed: int = 0
        self.total: int = 0
        self.elapsed_ms: float = 0.0
        self.error: str = ""

        self.start_node: str = start_node
        self.stop_before: str = stop_before
        self.respect_breakpoints: bool = respect_breakpoints
        self.max_steps: int = max_steps
        self.push_undo: bool = push_undo
        self.is_modal_active: bool = False
        self.is_waiting_async: bool = False

        self._step_count: int = 0
        self._pause_before_next: bool = bool(step_once)
        self._run_start_time: float = time.perf_counter()
        self._undo_pushed: bool = False
        self._mutated: bool = False
        self._current_work_item: int = -1
        self.active_scene = None
        self.event_data = None
        self.active_view_layer = None

        # Persistent Tree Variables runtime store (cleared in _clear_runtime_refs).
        self.variables: dict[str, Any] = {}
        self._variable_overrides: dict[str, Any] = dict(variable_overrides or {})
        self._init_tree_variables(ntree)

        # Subprocess worker mode fields.
        self._worker_mode: bool = worker_mode
        self._worker_loop_node_name: str = ""
        self._worker_cache_output_path: str = ""
        self._worker_output_preview: str = ""
        self._worker_touched_vars: set[str] = set()
        self._worker_snapshots: dict[str, dict[str, Any]] = {}
        self._worker_logs: list[dict[str, Any]] = []

        from . import runner_inputs
        scene = getattr(bpy.context, "scene", None)
        self.root_frame = GroupFrame(
            tree_name=ntree.name,
            depth=0,
            group_inputs=runner_inputs.collect_root_group_inputs(
                ntree, scene=scene, input_overrides=input_overrides,
            ),
        )
        self.stack: list[Any] = []

        if not worker_mode:
            self._init_run(ntree)

    @property
    def logs(self) -> list[dict[str, Any]]:
        if self._worker_mode:
            return list(self._worker_logs)
        return list(_LOGS.get(self.tree_name, ()))

    @property
    def snapshots(self) -> dict[str, dict[str, Any]]:
        if self._worker_mode:
            return dict(self._worker_snapshots)
        return dict(_SNAPSHOTS.get(self.tree_name, {}))

    def get_tree(self):
        return bpy.data.node_groups.get(self.tree_name)

    def capture_resume_state(self):
        # Serialized ID names avoid retaining freed StructRNA after undo/load.
        if self.status in {"DONE", "FAILED", "STOPPED"} and self.resume_state:
            return self.resume_state
        from .geometry_data import GeometryValue
        def contains_geometry(value):
            if isinstance(value, GeometryValue):
                return True
            if isinstance(value, dict):
                return any(contains_geometry(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return any(contains_geometry(v) for v in value)
            return False
        return cache.serialize_value({
            "variables": self.variables,
            "actions": {k: v for k, v in self.root_frame.action_outputs.items() if not contains_geometry(v)},
            "pure": {k: v for k, v in self.root_frame.pure_cache.items() if not contains_geometry(v)},
        })

    @property
    def final_variables(self):
        return cache.deserialize_value(self.capture_resume_state()).get("variables", {})

    def _sync_trace(self):
        if self._worker_mode:
            return
        for name in set(self.traversed_links) | {self.tree_name}:
            tree = bpy.data.node_groups.get(name)
            if tree is not None:
                tree.task_traversed_links = "\n".join(self.traversed_links.get(name, {}))
                tree.task_active_link = (self.active_links.get(name, "")
                    if self.status == "PAUSED" else "")
                tree.task_total_elapsed_ms = self.elapsed_ms

    def _init_tree_variables(self, ntree) -> None:
        if ntree is None:
            return
        for var in getattr(ntree, "task_variables", ()) or ():
            vname = str(getattr(var, "name", "") or "").strip()
            if not vname:
                continue
            if vname in self._variable_overrides:
                self.variables[vname] = self._variable_overrides[vname]
            else:
                self.variables[vname] = _read_task_variable_default(var)
        for k, v in self._variable_overrides.items():
            if k not in self.variables:
                self.variables[k] = v

    def _find_declared_variable(self, tree, var_name: str):
        for candidate in (tree, self.get_tree()):
            if candidate is None:
                continue
            for var in getattr(candidate, "task_variables", ()) or ():
                if getattr(var, "name", "") == var_name:
                    return var
        return None

    def get_variable(self, tree, var_name: str) -> Any:
        if var_name in self.variables:
            return self.variables[var_name]
        decl = self._find_declared_variable(tree, var_name)
        if decl is not None:
            val = _read_task_variable_default(decl)
            self.variables[var_name] = val
            return val
        raise TaskExecutionError(f"Variable '{var_name}' is not declared on this Task Node Tree")

    def set_variable(self, tree, var_name: str, value: Any) -> None:
        if var_name not in self.variables:
            decl = self._find_declared_variable(tree, var_name)
            if decl is None:
                raise TaskExecutionError(
                    f"Variable '{var_name}' is not declared on this Task Node Tree"
                )
        self.variables[var_name] = value
        # Track modified variable names for active loop boundaries & parallel workers.
        if self._worker_mode:
            self._worker_touched_vars.add(var_name)
        for item in self.stack:
            if isinstance(item, BatchLoopItemBoundary):
                item.touched_vars.add(var_name)

    def _abort_async_items(self) -> None:
        for item in self.stack:
            if isinstance(item, BatchLoopParallelItem):
                try:
                    item.pool.abort()
                except Exception:
                    pass
            elif isinstance(item, ShellCommandItem):
                try:
                    if item.proc.poll() is None:
                        item.proc.kill()
                        item.proc.wait(timeout=1.5)
                except Exception:
                    pass
        self.is_waiting_async = False

    def _clear_runtime_refs(self) -> None:
        self._abort_async_items()
        for item in self.stack:
            frame = getattr(item, "frame", None)
            if isinstance(frame, GroupFrame):
                frame.clear_refs()
            child = getattr(item, "child_frame", None)
            if isinstance(child, GroupFrame):
                child.clear_refs()
            if isinstance(item, BatchLoopSequentialItem):
                item.work_items.clear()
                item.outer_border_values.clear()
                item.item_results.clear()
                item.loop_inputs.clear()
            elif isinstance(item, BatchLoopItemBoundary):
                item.start_vars_ser.clear()
                item.touched_vars.clear()
            elif isinstance(item, BatchLoopParallelItem):
                item.loop_inputs.clear()
                item.pool.work_items.clear()
                item.pool.outer_border_values.clear()
                item.pool.initial_variables.clear()
                item.pool.results.clear()
            elif isinstance(item, IterLoopItem):
                item.loop_inputs.clear()
        self.stack.clear()
        self.root_frame.clear_refs()
        self.variables.clear()
        self._variable_overrides.clear()
        self._current_work_item = -1

        pool = getattr(self, '_geometry_data_pool', None)
        if pool is not None:
            pool.clear()

    def add_log(
        self,
        *,
        level: str,
        tree_name: str,
        node_name: str,
        message: str,
        work_item: int | None = None,
    ) -> None:
        global _NEXT_LOG_INDEX
        wi = self._current_work_item if work_item is None else int(work_item)
        if self._worker_mode:
            self._worker_logs.append({
                "level": level.upper(),
                "tree_name": tree_name,
                "node_name": node_name,
                "message": str(message),
                "work_item": wi,
                "timestamp": time.time(),
            })
            return

        _NEXT_LOG_INDEX += 1
        entry = {
            "index": _NEXT_LOG_INDEX,
            "level": level.upper(),
            "tree_name": tree_name,
            "node_name": node_name,
            "message": str(message),
            "work_item": wi,
            "timestamp": time.time(),
        }
        _LOGS.setdefault(self.tree_name, []).append(entry)

    def _clear_debug_highlight(self):
        if self._debug_highlight:
            tree_name, node_name = self._debug_highlight
            tree = bpy.data.node_groups.get(tree_name)
            node = tree.nodes.get(node_name) if tree else None
            if node and node.task_status == 'PAUSED':
                _set_node_runtime(node, status='DONE')
        self._debug_highlight = None

    def _record_snapshot(
        self,
        tree,
        node,
        *,
        status: str,
        elapsed_ms: float,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        error: str = "",
        work_item: int | None = None,
    ) -> None:
        if status in {'DONE', 'CACHED'} and any(_is_exec_socket(s) for s in (*node.inputs, *node.outputs)):
            self._last_executed = (tree.name, node.name)
        if node.bl_idname in {"TaskNodeRender", "TaskNodeBakeTexture", "TaskNodeRunImageNodes"}:
            images = [image for value in outputs.values()
                      for image in (value if isinstance(value,(list,tuple)) else [value])
                      if isinstance(image,bpy.types.Image)]
            node.task_preview_image = images[0].name if images else ""
        in_entries: list[tuple[str, str, str]] = []
        for sock in node.inputs:
            if _is_exec_socket(sock) or sock.bl_idname == "NodeSocketVirtual":
                continue
            if sock.identifier in inputs:
                in_entries.append((sock.identifier, sock.name, _safe_repr(inputs[sock.identifier])))

        out_entries: list[tuple[str, str, str]] = []
        for sock in node.outputs:
            if _is_exec_socket(sock) or sock.bl_idname == "NodeSocketVirtual":
                continue
            if sock.identifier in outputs:
                out_entries.append((sock.identifier, sock.name, _safe_repr(outputs[sock.identifier])))

        snap = {
            "node_name": node.name,
            "status": status,
            "elapsed_ms": float(elapsed_ms),
            "inputs": in_entries,
            "outputs": out_entries,
            "error": str(error),
        }

        if self._worker_mode:
            self._worker_snapshots[node.name] = snap
            return

        wi = self._current_work_item if work_item is None else int(work_item)
        _SNAPSHOTS.setdefault(tree.name, {})[node.name] = snap
        if wi >= 0:
            _ITEM_SNAPSHOTS.setdefault(tree.name, {}).setdefault(wi, {})[node.name] = snap
        if tree.name != self.tree_name:
            _SNAPSHOTS.setdefault(self.tree_name, {})[f"{tree.name}:{node.name}"] = snap

    def store_external_snapshot(
        self,
        tree_name: str,
        node_name: str,
        snap: dict[str, Any],
        *,
        work_item: int = -1,
    ) -> None:
        _SNAPSHOTS.setdefault(tree_name, {})[node_name] = snap
        if work_item >= 0:
            _ITEM_SNAPSHOTS.setdefault(tree_name, {}).setdefault(work_item, {})[node_name] = snap

    def update_loop_work_item(
        self,
        tree_name: str,
        loop_node_name: str,
        index: int,
        *,
        status: str,
        elapsed_ms: float | None = None,
        output_preview: str | None = None,
        error: str | None = None,
    ) -> None:
        tree_zones = _ZONE_WORK_ITEMS.get(tree_name)
        if not tree_zones:
            return
        items = tree_zones.get(loop_node_name)
        if not items or not (0 <= index < len(items)):
            return

        entry = items[index]
        entry["status"] = status
        if elapsed_ms is not None:
            entry["elapsed_ms"] = float(elapsed_ms)
        if output_preview is not None:
            entry["output_preview"] = str(output_preview)[:200]
        if error is not None:
            entry["error"] = str(error)[:256]

        dot_strip = "".join(_STATUS_TO_CHAR.get(it["status"], "0") for it in items)
        tree = bpy.data.node_groups.get(tree_name)
        if tree is not None:
            _set_node_runtime(tree.nodes.get(loop_node_name), work_items=dot_strip)
        tag_node_editors_redraw()

    def record_loop_item_cached_snapshot(
        self,
        tree_name: str,
        loop_node_name: str,
        item_index: int,
        loop_outputs: dict[str, Any],
    ) -> None:
        tree = bpy.data.node_groups.get(tree_name)
        if tree is None:
            return
        lnode = tree.nodes.get(loop_node_name)
        if lnode is not None:
            self._record_snapshot(
                tree, lnode, status="CACHED", elapsed_ms=0.0,
                inputs={}, outputs=loop_outputs, work_item=item_index,
            )

    def _init_run(self, ntree) -> None:
        _reset_tree_runtime(ntree)
        _SNAPSHOTS[self.tree_name] = {}
        _ITEM_SNAPSHOTS[self.tree_name] = {}
        _ZONE_WORK_ITEMS[self.tree_name] = {}
        _ACTIVE_ZONE_NAME.pop(self.tree_name, None)
        _SELECTED_WORK_ITEM[self.tree_name] = -1
        _LOGS[self.tree_name] = []

        # Validate the whole task (including called task groups) before any scene mutation.
        seen_trees = set()
        def validate(tree):
            if tree.name in seen_trees:
                return None
            seen_trees.add(tree.name)
            for link in tree.links:
                if (link.is_muted or link.from_socket.is_unavailable or
                        link.to_socket.is_unavailable):
                    continue
                if not link.is_valid:
                    return (tree, link.to_node,
                        f"Invalid task link: {link.from_node.name}.{link.from_socket.name} -> "
                        f"{link.to_node.name}.{link.to_socket.name}. "
                        "Check socket types and cycles; zone values and execution must leave "
                        "through the paired Zone Output capture sockets / Then output.")
            for node in tree.nodes:
                child = getattr(node, 'node_tree', None)
                if not node.mute and child and child.bl_idname == 'TaskNodeTree':
                    error = validate(child)
                    if error:
                        return error
            return None

        invalid = validate(ntree)
        if invalid:
            tree, node, self.error = invalid
            self.status = 'FAILED'
            _set_node_runtime(node, status='FAILED', message=self.error)
            self.add_log(level='ERROR', tree_name=tree.name, node_name=node.name, message=self.error)
            return

        entry_nodes: list[Any] = []
        if self.start_node:
            node = ntree.nodes.get(self.start_node)
            if node is None:
                self.status = "FAILED"
                self.error = f"Start node '{self.start_node}' not found in '{ntree.name}'"
                self.add_log(
                    level="ERROR",
                    tree_name=ntree.name,
                    node_name=self.start_node,
                    message=self.error,
                )
                return
            entry_nodes = [node]
        else:
            # Primary entry: Group Input with a linked Exec output (Blender-native unified model).
            group_entries = [
                n for n in ntree.nodes
                if n.bl_idname == "NodeGroupInput" and not n.mute
                and any(_is_exec_socket(o) and o.is_linked for o in n.outputs)
            ]
            group_entries.sort(key=lambda n: (-n.location.y, n.location.x, n.name))
            if group_entries:
                entry_nodes = group_entries
            else:
                # Legacy fallback for older saved trees still using TaskNodeStart.
                starts = [
                    n for n in ntree.nodes
                    if n.bl_idname == "TaskNodeStart" and not n.mute
                ]
                starts.sort(key=lambda n: (-n.location.y, n.location.x, n.name))
                entry_nodes = starts

        if not entry_nodes:
            self.add_log(
                level="WARNING",
                tree_name=ntree.name,
                node_name="",
                message="No linked Group Input (Exec) entry node found in tree",
            )
            self.status = "DONE"
            return

        reachable = self._collect_reachable_action_nodes(ntree, entry_nodes)
        self.total = max(len(reachable), len(entry_nodes))
        for rnode in reachable:
            _set_node_runtime(rnode, status='QUEUED')

        for enode in reversed(entry_nodes):
            self.stack.append(ExecNodeItem(frame=self.root_frame, node_name=enode.name))

        self.status = "RUNNING"

    def _collect_reachable_action_nodes(self, ntree, start_nodes: list[Any]) -> list[Any]:
        visited: set[str] = set()
        order: list[Any] = []
        queue = list(start_nodes)
        while queue:
            node = queue.pop(0)
            if node.name in visited:
                continue
            visited.add(node.name)
            order.append(node)
            for out_sock in node.outputs:
                if _is_exec_socket(out_sock):
                    for target_node, _ in _resolve_exec_targets(ntree, out_sock):
                        if target_node.name not in visited:
                            queue.append(target_node)
        return order

    # -----------------------------------------------------------------------
    # Pure Node Lazy Evaluation (Memoized Per Step)
    # -----------------------------------------------------------------------

    def _resolve_node_inputs(self, frame: GroupFrame, node, evaluating: set[tuple[str, str]]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        mode_socket=next((s for s in node.inputs if s.identifier=='Settings Mode'),None)
        settings_mode=None
        if mode_socket and not mode_socket.is_unavailable:
            settings_mode=self._resolve_single_input(frame,node,mode_socket,evaluating)
            resolved[mode_socket.identifier]=settings_mode
        for sock in node.inputs:
            if _is_exec_socket(sock) or sock.bl_idname == "NodeSocketVirtual":
                continue
            if sock.is_unavailable:
                continue
            if sock==mode_socket:
                continue
            if settings_mode is not None and (
                (settings_mode=='BUNDLE' and sock.identifier in {'Settings','Arguments'}) or
                (settings_mode!='BUNDLE' and sock.identifier=='Settings Bundle')):
                continue
            resolved[sock.identifier] = self._resolve_single_input(frame, node, sock, evaluating)
        return resolved

    def _resolve_single_input(
        self,
        frame: GroupFrame,
        node,
        sock,
        evaluating: set[tuple[str, str]],
    ) -> Any:
        src = _resolve_data_source(sock)
        if src is None:
            return _read_socket_default(node, sock)

        src_node, src_sock = src
        if src_node.bl_idname == "NodeGroupInput":
            if src_sock.identifier in frame.group_inputs:
                raw_val = frame.group_inputs[src_sock.identifier]
            else:
                raw_val = _read_socket_default(src_node, src_sock)
        elif _is_pure_node(src_node):
            # If outer border values were injected for this pure node (worker mode), reuse them.
            node_out = frame.action_outputs.get(src_node.name)
            if node_out is not None and src_sock.identifier in node_out:
                raw_val = node_out[src_sock.identifier]
            else:
                pure_outputs = self._evaluate_pure_node(frame, src_node, evaluating)
                raw_val = pure_outputs.get(src_sock.identifier)
        else:
            node_out = frame.action_outputs.get(src_node.name)
            if node_out is not None and src_sock.identifier in node_out:
                raw_val = node_out[src_sock.identifier]
            else:
                raw_val = _read_socket_default(node, sock)

        return _coerce_input_value(node, sock, raw_val)

    def _serialize_mf_input(self, value: Any, sock) -> Any:
        stype = getattr(sock, "type", "")
        if value is None:
            return None
        if stype == 'ROTATION':
            if isinstance(value, dict) and "__quat__" in value:
                return {"__quat__": [float(x) for x in value["__quat__"][:4]]}
            if isinstance(value, (tuple, list, Vector, bpy.types.bpy_prop_array)):
                return [float(x) for x in value]
            return value
        if stype == 'INT_VECTOR':
            return [int(x) for x in value]
        if stype in ('VECTOR', 'RGBA', 'MATRIX'):
            return [float(x) for x in value]
        if stype == 'VALUE':
            return float(value)
        if stype == 'INT':
            return int(value)
        if stype == 'BOOLEAN':
            return bool(value)
        if stype == 'STRING':
            return str(value)
        if stype == 'MENU':
            if isinstance(value, int) and not isinstance(value, bool):
                return int(value)
            return None
        return value

    def _deserialize_mf_outputs(self, raw_dict: dict[str, Any], node) -> dict[str, Any]:
        sock_by_id = {s.identifier: s for s in node.outputs}
        outputs: dict[str, Any] = {}
        for ident, val in raw_dict.items():
            sock = sock_by_id.get(ident)
            stype = getattr(sock, "type", "") if sock is not None else ""
            if stype == 'ROTATION' and isinstance(val, dict) and "__quat__" in val:
                q = val["__quat__"]
                outputs[ident] = _quat_dict(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            elif stype == 'INT_VECTOR' and isinstance(val, list):
                outputs[ident] = tuple(int(x) for x in val)
            elif stype in ('VECTOR', 'RGBA', 'MATRIX') and isinstance(val, list):
                outputs[ident] = tuple(float(x) for x in val)
            else:
                outputs[ident] = val
        return outputs

    def _evaluate_multi_function_node(
        self,
        frame: GroupFrame,
        tree,
        node,
        evaluating: set[tuple[str, str]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Evaluate any native FunctionNode* / ShaderNode* via C++ TaskNodeTree.evaluate_multi_function_node."""
        if not hasattr(tree, "evaluate_multi_function_node"):
            raise TaskExecutionError(
                f"TaskNodeTree does not expose evaluate_multi_function_node for '{node.bl_idname}'"
            )

        snapshot_inputs: dict[str, Any] = {}
        mf_inputs: dict[str, Any] = {}

        for sock in node.inputs:
            if _is_exec_socket(sock) or sock.bl_idname == "NodeSocketVirtual":
                continue
            if not getattr(sock, "enabled", True):
                continue
            if sock.type in ('COLOR_RAMP', 'CURVE'):
                continue

            src = _resolve_data_source(sock)
            if src is not None:
                val = self._resolve_single_input(frame, node, sock, evaluating)
                snapshot_inputs[sock.identifier] = val
                ser = self._serialize_mf_input(val, sock)
                if ser is not None:
                    mf_inputs[sock.identifier] = ser
            else:
                # Record unlinked value for Inspector snapshot; let C++ read default directly.
                snapshot_inputs[sock.identifier] = _read_socket_default(node, sock)

        ok = bool(tree.evaluate_multi_function_node(node.name, inputs_json=json.dumps(mf_inputs)))
        result_json = str(getattr(tree, "task_mf_result_json", "") or "")
        if not ok:
            raise TaskExecutionError(
                result_json or f"MultiFunction evaluation failed on '{node.name}' ({node.bl_idname})"
            )

        raw_outputs = json.loads(result_json) if result_json else {}
        if not isinstance(raw_outputs, dict):
            raise TaskExecutionError(f"Invalid MultiFunction JSON output on '{node.name}'")
        outputs = self._deserialize_mf_outputs(raw_outputs, node)
        return snapshot_inputs, outputs

    def _evaluate_pure_node(
        self,
        frame: GroupFrame,
        node,
        evaluating: set[tuple[str, str]],
    ) -> dict[str, Any]:
        if node.name in frame.pure_cache:
            return frame.pure_cache[node.name]

        key = (frame.tree_name, node.name)
        if key in evaluating:
            raise TaskExecutionError(f"Cycle detected while evaluating pure node '{node.name}'")

        evaluating.add(key)
        tree = frame.get_tree()
        t0 = time.perf_counter()
        _set_node_runtime(node, status='RUNNING', message="")
        inputs: dict[str, Any] = {}
        try:
            if node.bl_idname == 'FunctionNodeInputCurve':
                inputs = self._resolve_node_inputs(frame, node, evaluating)
                outputs = {s.identifier: inputs.get(s.identifier) for s in node.outputs}
            elif node.bl_idname == "TaskNodeGroup":
                inputs = self._resolve_node_inputs(frame, node, evaluating)
                outputs = self._evaluate_pure_group(frame, node, inputs, evaluating)
            elif has_handler(node.bl_idname):
                inputs = self._resolve_node_inputs(frame, node, evaluating)
                exec_ctx = ExecutionContext(bpy.context, self, tree, node)
                outputs = execute_node(node, inputs, exec_ctx)
            else:
                inputs, outputs = self._evaluate_multi_function_node(frame, tree, node, evaluating)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            frame.pure_cache[node.name] = outputs
            from . import bundle_sync
            bundle_sync.observe(node, outputs)
            _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
            self._record_snapshot(
                tree,
                node,
                status="DONE",
                elapsed_ms=elapsed_ms,
                inputs=inputs,
                outputs=outputs,
            )
            return outputs
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc)
            _set_node_runtime(node, status='FAILED', elapsed_ms=elapsed_ms, message=err_msg)
            self._record_snapshot(
                tree,
                node,
                status="FAILED",
                elapsed_ms=elapsed_ms,
                inputs=inputs,
                outputs={},
                error=err_msg,
            )
            raise
        finally:
            evaluating.discard(key)

    def _evaluate_pure_group(
        self,
        parent_frame: GroupFrame,
        node,
        inputs: dict[str, Any],
        evaluating: set[tuple[str, str]],
    ) -> dict[str, Any]:
        sub_tree = getattr(node, "node_tree", None)
        if sub_tree is None or getattr(sub_tree, "bl_idname", "") != "TaskNodeTree":
            raise TaskExecutionError(f"TaskNodeGroup '{node.name}' has no TaskNodeTree assigned")
        if parent_frame.depth >= MAX_GROUP_RECURSION:
            raise TaskExecutionError(f"TaskNodeGroup recursion limit ({MAX_GROUP_RECURSION}) exceeded")

        child_frame = GroupFrame(
            tree_name=sub_tree.name,
            depth=parent_frame.depth + 1,
            group_inputs=dict(inputs),
            caller_frame=parent_frame,
            caller_node_name=node.name,
        )
        out_node = None
        for sub_node in sub_tree.nodes:
            if sub_node.bl_idname == "NodeGroupOutput":
                out_node = sub_node
                if getattr(sub_node, "is_active_output", False):
                    break
        if out_node is None:
            return {}
        return self._resolve_node_inputs(child_frame, out_node, evaluating)

    # -----------------------------------------------------------------------
    # Single-Node Loop Helpers (For Each, Wedge, Repeat, While & Loop Control)
    # -----------------------------------------------------------------------

    def _finalize_batch_loop(
        self,
        frame: GroupFrame,
        loop_node_name: str,
        item_count: int,
        item_results: dict[int, dict[str, Any]],
        start_time: float,
        loop_inputs: dict[str, Any],
        *,
        merge_variables: bool = False,
    ) -> None:
        tree = frame.get_tree()
        if tree is None:
            return
        loop_node = tree.nodes.get(loop_node_name)
        if loop_node is None:
            return

        succeeded = 0
        failed = 0
        for idx in range(item_count):
            res = item_results.get(idx)
            if res is None:
                continue
            st = res.get("status", "FAILED")
            if st in ("DONE", "CACHED"):
                succeeded += 1
                if merge_variables:
                    _apply_variable_deltas(self.variables, res.get("modified_variables") or {})
            else:
                failed += 1

        prev_out = dict(frame.action_outputs.get(loop_node.name) or {})
        prev_out["Total"] = item_count
        prev_out["Succeeded"] = succeeded
        prev_out["Failed"] = failed
        if "Index" not in prev_out:
            prev_out["Index"] = max(0, item_count - 1) if item_count > 0 else 0

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        frame.action_outputs[loop_node.name] = prev_out

        self._current_work_item = -1
        _set_node_runtime(loop_node, status='DONE', elapsed_ms=elapsed_ms, message="")
        self._record_snapshot(
            tree, loop_node, status="DONE", elapsed_ms=elapsed_ms,
            inputs=loop_inputs, outputs=prev_out, work_item=-1,
        )
        self._push_exec_output(frame, loop_node, "Completed")

    def _begin_batch_loop(self, frame: GroupFrame, loop_node, inputs: dict[str, Any], t0: float) -> None:
        tree = frame.get_tree()
        work_items = _build_loop_work_items(loop_node, inputs)
        item_count = len(work_items)

        # Register work-item table for Inspector & clickable micro-dot strip.
        _ACTIVE_ZONE_NAME[tree.name] = loop_node.name
        _SELECTED_WORK_ITEM[tree.name] = -1
        wi_entries = [
            {
                "index": it["index"],
                "status": "QUEUED",
                "label": it["label"],
                "elapsed_ms": -1.0,
                "output_preview": "",
                "error": "",
            }
            for it in work_items
        ]
        tree_zones = _ZONE_WORK_ITEMS.setdefault(tree.name, {})
        tree_zones[loop_node.name] = wi_entries

        if item_count == 0:
            _set_node_runtime(loop_node, work_items="")
            self._finalize_batch_loop(frame, loop_node.name, 0, {}, t0, inputs)
            return

        init_dots = "1" * item_count
        _set_node_runtime(loop_node, status='RUNNING', work_items=init_dots)

        execution_mode = _menu_val(inputs.get("Execution Mode"), "SEQUENTIAL")
        error_policy = _menu_val(inputs.get("Error Policy"), "CONTINUE")
        cache_mode = _menu_val(inputs.get("Cache Mode"), "OFF")
        max_workers = max(1, int(inputs.get("Max Workers", 4)))
        cache_path_template = str(inputs.get("Cache Output Path") or "").strip()

        loop_node_names, body_exec_names, border_sources = _collect_loop_body_and_border(
            tree,
            loop_node,
            validate_parallel=(execution_mode == "PARALLEL_SUBPROCESS"),
        )
        outer_border_values: dict[str, dict[str, Any]] = {}
        for src_node, src_sock in border_sources:
            if _is_pure_node(src_node):
                pure_out = self._evaluate_pure_node(frame, src_node, set())
                val = pure_out.get(src_sock.identifier)
            else:
                val = frame.action_outputs.get(src_node.name, {}).get(src_sock.identifier)
            outer_border_values.setdefault(src_node.name, {})[src_sock.identifier] = val

        loop_nodes = [tree.nodes[n] for n in loop_node_names if n in tree.nodes]
        # If any node in the loop body reads a Tree Variable, include current variable values in border hash.
        if cache_mode == "HASH_OUTPUT" and any(n.bl_idname == "TaskNodeGetVariable" for n in loop_nodes):
            outer_border_values["__task_variables__"] = dict(self.variables)

        loop_graph_sig = (
            cache.compute_zone_graph_signature(tree, loop_nodes)
            if cache_mode == "HASH_OUTPUT"
            else []
        )
        cache_dir = cache.get_cache_dir(tree)

        if execution_mode == "PARALLEL_SUBPROCESS":
            def _preresolve_fn(loop_outs: dict[str, Any]) -> str:
                return _expand_cache_output_path_template(cache_path_template, loop_outs)

            pool = ParallelLoopPool(
                session=self,
                frame=frame,
                loop_node_name=loop_node.name,
                work_items=work_items,
                outer_border_values=outer_border_values,
                initial_variables=dict(self.variables),
                loop_graph_sig=loop_graph_sig,
                cache_dir=cache_dir,
                cache_mode=cache_mode,
                error_policy=error_policy,
                max_workers=max_workers,
                pre_resolve_cache_path_fn=_preresolve_fn,
            )
            pool.prepare()
            self.stack.append(
                BatchLoopParallelItem(
                    frame=frame,
                    loop_node_name=loop_node.name,
                    pool=pool,
                    start_time=t0,
                    loop_inputs=dict(inputs),
                )
            )
        else:
            self.stack.append(
                BatchLoopSequentialItem(
                    frame=frame,
                    loop_node_name=loop_node.name,
                    work_items=work_items,
                    outer_border_values=outer_border_values,
                    loop_graph_sig=loop_graph_sig,
                    body_exec_names=body_exec_names,
                    cache_dir=cache_dir,
                    cache_mode=cache_mode,
                    error_policy=error_policy,
                    cache_path_template=cache_path_template,
                    start_time=t0,
                    loop_inputs=dict(inputs),
                )
            )

    def _advance_batch_loop_sequential(self, loop_seq: BatchLoopSequentialItem) -> None:
        tree = loop_seq.frame.get_tree()
        if tree is None:
            return
        loop_node = tree.nodes.get(loop_seq.loop_node_name)
        if loop_node is None:
            return

        while loop_seq.next_index < len(loop_seq.work_items):
            idx = loop_seq.next_index
            loop_seq.next_index += 1
            item = loop_seq.work_items[idx]
            loop_outputs = dict(item["loop_outputs"])
            loop_outputs["Succeeded"] = loop_seq.succeeded
            loop_outputs["Failed"] = loop_seq.failed

            expected_path = _expand_cache_output_path_template(
                loop_seq.cache_path_template, loop_outputs
            )
            item_hash = ""
            if loop_seq.cache_mode == "HASH_OUTPUT":
                item_hash = cache.compute_work_item_hash(
                    loop_seq.loop_graph_sig,
                    item["loop_outputs"],
                    loop_seq.outer_border_values,
                )
                hit = cache.check_cache_hit(
                    loop_seq.cache_dir,
                    loop_node.name,
                    item_hash,
                    expected_output_path=expected_path,
                )
                if hit is not None:
                    mod_vars = hit.get("modified_variables") or {}
                    _apply_variable_deltas(self.variables, mod_vars)
                    loop_seq.succeeded += 1
                    loop_seq.item_results[idx] = {
                        "status": "CACHED",
                        "elapsed_ms": 0.0,
                        "error": "",
                        "cache_output_path": hit["cache_output_path"],
                        "modified_variables": mod_vars,
                        "output_preview": hit["output_preview"],
                    }
                    self.update_loop_work_item(
                        tree.name, loop_node.name, idx,
                        status="CACHED",
                        elapsed_ms=0.0,
                        output_preview=hit["output_preview"],
                        error="",
                    )
                    self.record_loop_item_cached_snapshot(
                        tree.name, loop_node.name, idx, loop_outputs,
                    )
                    continue

            # Cache miss or cache OFF: schedule item `idx` on continuation stack!
            self._current_work_item = idx
            loop_seq.frame.action_outputs[loop_node.name] = dict(loop_outputs)
            self._record_snapshot(
                tree, loop_node, status="RUNNING", elapsed_ms=0.0,
                inputs=loop_seq.loop_inputs, outputs=loop_outputs, work_item=idx,
            )
            self.update_loop_work_item(
                tree.name, loop_node.name, idx, status="RUNNING"
            )
            start_vars_ser = {
                k: cache.serialize_value(v) for k, v in self.variables.items()
            }
            self.stack.append(loop_seq)
            self.stack.append(
                BatchLoopItemBoundary(
                    loop_seq=loop_seq,
                    item_index=idx,
                    item_hash=item_hash,
                    cache_output_path=expected_path,
                    start_time=time.perf_counter(),
                    start_vars_ser=start_vars_ser,
                )
            )
            self._push_exec_output(loop_seq.frame, loop_node, "Loop Body")
            return

        # All items done!
        self._finalize_batch_loop(
            loop_seq.frame,
            loop_seq.loop_node_name,
            len(loop_seq.work_items),
            loop_seq.item_results,
            loop_seq.start_time,
            loop_seq.loop_inputs,
            merge_variables=False,
        )

    # -----------------------------------------------------------------------
    # Iterative Loops (Repeat & While) & Loop Control
    # -----------------------------------------------------------------------

    def _finalize_iter_loop(self, loop_item: IterLoopItem) -> None:
        tree = loop_item.frame.get_tree()
        if tree is None:
            return
        loop_node = tree.nodes.get(loop_item.loop_node_name)
        if loop_node is None:
            return

        out_key = "Iteration" if loop_item.loop_kind == "WHILE" else "Index"
        out_values: dict[str, Any] = {out_key: int(loop_item.iterations_run)}
        elapsed_ms = (time.perf_counter() - loop_item.start_time) * 1000.0
        loop_item.frame.action_outputs[loop_node.name] = out_values

        _set_node_runtime(loop_node, status='DONE', elapsed_ms=elapsed_ms, message="")
        self._record_snapshot(
            tree, loop_node, status="DONE", elapsed_ms=elapsed_ms,
            inputs=loop_item.loop_inputs, outputs=out_values,
        )
        self._push_exec_output(loop_item.frame, loop_node, "Completed")

    def _begin_iter_loop(self, frame: GroupFrame, loop_node, inputs: dict[str, Any], t0: float) -> None:
        loop_kind = "WHILE" if loop_node.bl_idname == "TaskNodeWhile" else "REPEAT"

        if loop_kind == "REPEAT":
            max_iters = max(0, int(inputs.get("Iterations", 3)))
            should_enter = max_iters > 0
        else:
            max_iters = max(0, int(inputs.get("Max Iterations", 100)))
            should_enter = max_iters > 0

        loop_item = IterLoopItem(
            frame=frame,
            loop_kind=loop_kind,
            loop_node_name=loop_node.name,
            max_iterations=max_iters,
            start_time=t0,
            loop_inputs=dict(inputs),
            current_iteration=0,
            iterations_run=0,
        )

        if not should_enter:
            self._finalize_iter_loop(loop_item)
            return

        self.stack.append(loop_item)

    def _advance_iter_loop(self, loop_item: IterLoopItem) -> None:
        tree = loop_item.frame.get_tree()
        if tree is None:
            return
        loop_node = tree.nodes.get(loop_item.loop_node_name)
        if loop_node is None:
            return

        if loop_item.current_iteration >= loop_item.max_iterations:
            self._finalize_iter_loop(loop_item)
            return

        loop_item.frame.pure_cache.clear()
        out_key = "Iteration" if loop_item.loop_kind == "WHILE" else "Index"
        loop_outputs: dict[str, Any] = {out_key: int(loop_item.current_iteration)}
        loop_item.frame.action_outputs[loop_node.name] = loop_outputs

        self._record_snapshot(
            tree, loop_node, status="RUNNING", elapsed_ms=0.0,
            inputs=loop_item.loop_inputs, outputs=loop_outputs,
        )
        self.stack.append(loop_item)
        self.stack.append(
            IterLoopBoundary(
                loop_item=loop_item,
                iteration=loop_item.current_iteration,
            )
        )
        self._push_exec_output(loop_item.frame, loop_node, "Loop Body")

    def _handle_loop_control(
        self,
        frame: GroupFrame,
        node,
        action: str,
        t0: float,
        inputs: dict[str, Any],
    ) -> None:
        tree = frame.get_tree()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
        self._record_snapshot(
            tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs=inputs, outputs={},
        )

        if self._worker_mode:
            if action == "CONTINUE":
                self.stack.clear()
                return
            raise TaskExecutionError(
                "Loop Control (BREAK) is not supported inside PARALLEL_SUBPROCESS workers"
            )

        boundary_idx = -1
        for i in range(len(self.stack) - 1, -1, -1):
            if isinstance(self.stack[i], (IterLoopBoundary, BatchLoopItemBoundary)):
                boundary_idx = i
                break

        if boundary_idx < 0:
            raise TaskExecutionError(
                f"Loop Control ({action}) executed outside of any active loop"
            )

        # Unwind anything inside the current iteration above the loop boundary.
        while len(self.stack) - 1 > boundary_idx:
            popped = self.stack.pop()
            if isinstance(popped, GroupExitItem):
                popped.child_frame.clear_refs()
            elif isinstance(popped, BatchLoopParallelItem):
                popped.pool.abort()

        boundary = self.stack[boundary_idx]
        if action == "CONTINUE":
            if isinstance(boundary, IterLoopBoundary):
                # Keep boundary on stack so _drain_control_items advances and re-evaluates While Condition.
                return
            # BatchLoopItemBoundary (ForEach / Wedge): pop boundary and mark item DONE/skipped.
            self.stack.pop()
            lseq = boundary.loop_seq
            idx = boundary.item_index
            item_elapsed = (time.perf_counter() - boundary.start_time) * 1000.0
            lseq.succeeded += 1
            lseq.item_results[idx] = {
                "status": "DONE",
                "elapsed_ms": item_elapsed,
                "error": "",
                "cache_output_path": "",
                "modified_variables": {},
                "output_preview": "(skipped via CONTINUE)",
            }
            self.update_loop_work_item(
                lseq.frame.tree_name,
                lseq.loop_node_name,
                idx,
                status="DONE",
                elapsed_ms=item_elapsed,
                output_preview="(skipped via CONTINUE)",
                error="",
            )
            return

        if action == "BREAK":
            self.stack.pop()  # Pop boundary
            if isinstance(boundary, IterLoopBoundary):
                loop_item = boundary.loop_item
                if self.stack and self.stack[-1] is loop_item:
                    self.stack.pop()
                loop_item.iterations_run += 1
                self._finalize_iter_loop(loop_item)
                return
            # BatchLoopItemBoundary (ForEach / Wedge): pop enclosing BatchLoopSequentialItem & finalize.
            lseq = boundary.loop_seq
            if self.stack and self.stack[-1] is lseq:
                self.stack.pop()
            self._finalize_batch_loop(
                lseq.frame,
                lseq.loop_node_name,
                len(lseq.work_items),
                lseq.item_results,
                lseq.start_time,
                lseq.loop_inputs,
                merge_variables=False,
            )
            return

        raise TaskExecutionError(f"Loop Control: unsupported Action {action!r}")

    # -----------------------------------------------------------------------
    # Exec Flow Pushing & Error Unwinding
    # -----------------------------------------------------------------------

    def _push_exec_output(self, frame: GroupFrame, node, socket_identifier: str) -> bool:
        tree = frame.get_tree()
        out_sock = None
        for sock in node.outputs:
            if sock.identifier == socket_identifier and _is_exec_socket(sock):
                out_sock = sock
                break
        if out_sock is None:
            return False

        targets = _resolve_exec_paths(out_sock)
        for target_node, target_sock_id, trace_path in reversed(targets):
            self.stack.append(
                ExecNodeItem(
                    frame=frame,
                    node_name=target_node.name,
                    entered_from_socket_id=target_sock_id,
                    trace_path=trace_path,
                )
            )
        return bool(targets)

    def _handle_failure(self, frame: GroupFrame, node, err_msg: str) -> bool:
        """Unwind to nearest enclosing TryCatchItem or BatchLoopItemBoundary. Returns True if caught."""
        catch_idx = -1
        for i in range(len(self.stack) - 1, -1, -1):
            if isinstance(self.stack[i], (TryCatchItem, BatchLoopItemBoundary)):
                catch_idx = i
                break

        if catch_idx < 0:
            self.status = "FAILED"
            self.error = err_msg
            self._finish_session()
            return False

        # Unwind intermediate items up to the catch target.
        while len(self.stack) - 1 > catch_idx:
            popped = self.stack.pop()
            if isinstance(popped, GroupExitItem):
                parent_tree = popped.child_frame.caller_frame.get_tree()
                caller = (
                    parent_tree.nodes.get(popped.child_frame.caller_node_name)
                    if parent_tree else None
                )
                if caller is not None:
                    elapsed = (time.perf_counter() - popped.child_frame.caller_start_time) * 1000.0
                    _set_node_runtime(caller, status='FAILED', elapsed_ms=elapsed, message=err_msg)
                popped.child_frame.clear_refs()
            elif isinstance(popped, BatchLoopParallelItem):
                popped.pool.abort()

        catcher = self.stack.pop()
        if isinstance(catcher, TryCatchItem):
            try_tree = catcher.frame.get_tree()
            try_node = try_tree.nodes.get(catcher.node_name) if try_tree else None
            if try_node is not None:
                elapsed = (time.perf_counter() - catcher.start_time) * 1000.0
                outputs = {"Error": err_msg}
                catcher.frame.action_outputs[try_node.name] = outputs
                _set_node_runtime(try_node, status='DONE', elapsed_ms=elapsed, message="")
                self._record_snapshot(
                    try_tree,
                    try_node,
                    status="DONE",
                    elapsed_ms=elapsed,
                    inputs={},
                    outputs=outputs,
                )
                self._push_exec_output(catcher.frame, try_node, "On Error")
            return True

        # Catcher is BatchLoopItemBoundary!
        boundary: BatchLoopItemBoundary = catcher
        lseq = boundary.loop_seq
        idx = boundary.item_index
        item_elapsed = (time.perf_counter() - boundary.start_time) * 1000.0
        lseq.failed += 1
        lseq.item_results[idx] = {
            "status": "FAILED",
            "elapsed_ms": item_elapsed,
            "error": err_msg,
            "cache_output_path": "",
            "modified_variables": {},
            "output_preview": "",
        }
        self.update_loop_work_item(
            lseq.frame.tree_name,
            lseq.loop_node_name,
            idx,
            status="FAILED",
            elapsed_ms=item_elapsed,
            error=err_msg,
        )

        if lseq.error_policy == "CONTINUE":
            # BatchLoopSequentialItem is directly underneath on stack; continuing runs next item!
            return True

        # ABORT policy: pop BatchLoopSequentialItem, fail loop node, and propagate failure outward.
        if self.stack and self.stack[-1] is lseq:
            self.stack.pop()
        self._current_work_item = -1
        ltree = lseq.frame.get_tree()
        lnode = ltree.nodes.get(lseq.loop_node_name) if ltree else None
        if lnode is not None:
            elapsed = (time.perf_counter() - lseq.start_time) * 1000.0
            _set_node_runtime(lnode, status='FAILED', elapsed_ms=elapsed, message=err_msg)
            self._record_snapshot(
                ltree, lnode, status="FAILED", elapsed_ms=elapsed,
                inputs=lseq.loop_inputs, outputs={}, error=err_msg, work_item=-1,
            )
        return self._handle_failure(lseq.frame, lnode or node, err_msg)

    def _finish_session(self) -> None:
        self.elapsed_ms = (time.perf_counter() - self._run_start_time) * 1000.0
        self.current_node = ""
        self.resume_state = self.capture_resume_state()
        self._clear_debug_highlight()
        self._sync_trace()
        self._clear_runtime_refs()
        if not self._worker_mode:
            tree = self.get_tree()
            _clear_unfinished_statuses(tree)
            self._maybe_push_undo()
            tag_node_editors_redraw()

    def _maybe_push_undo(self) -> None:
        if not self.push_undo or self._undo_pushed or not self._mutated:
            return
        self._undo_pushed = True
        try:
            bpy.ops.ed.undo_push(message="Run Task Graph")
        except Exception:
            pass

    def _drain_control_items(self) -> bool:
        """Process control markers at stack top. Returns True if waiting on an async item."""
        self.is_waiting_async = False
        while self.stack:
            top = self.stack[-1]

            if isinstance(top, TryCatchItem):
                self.stack.pop()
                tree = top.frame.get_tree()
                try_node = tree.nodes.get(top.node_name) if tree else None
                if try_node is not None:
                    elapsed = (time.perf_counter() - top.start_time) * 1000.0
                    outputs = {"Error": ""}
                    top.frame.action_outputs[try_node.name] = outputs
                    _set_node_runtime(try_node, status='DONE', elapsed_ms=elapsed, message="")
                    self._record_snapshot(
                        tree, try_node, status="DONE", elapsed_ms=elapsed,
                        inputs={}, outputs=outputs,
                    )
                    self._push_exec_output(top.frame, try_node, "Then")
                continue

            if isinstance(top, GroupExitItem):
                self.stack.pop()
                child = top.child_frame
                parent = child.caller_frame
                if parent is not None and child.caller_node_name:
                    parent_tree = parent.get_tree()
                    caller = parent_tree.nodes.get(child.caller_node_name) if parent_tree else None
                    if caller is not None:
                        elapsed = (time.perf_counter() - child.caller_start_time) * 1000.0
                        parent.action_outputs[caller.name] = dict(child.group_outputs)
                        _set_node_runtime(caller, status='DONE', elapsed_ms=elapsed, message="")
                        self._record_snapshot(
                            parent_tree, caller, status="DONE", elapsed_ms=elapsed,
                            inputs=child.group_inputs, outputs=child.group_outputs,
                        )
                        if child.exit_exec_id:
                            self._push_exec_output(parent, caller, child.exit_exec_id)
                        else:
                            for out_sock in caller.outputs:
                                if _is_exec_socket(out_sock):
                                    self._push_exec_output(parent, caller, out_sock.identifier)
                                    break
                child.clear_refs()
                continue

            if isinstance(top, BatchLoopItemBoundary):
                self.stack.pop()
                lseq = top.loop_seq
                idx = top.item_index
                item_elapsed = (time.perf_counter() - top.start_time) * 1000.0
                ltree = lseq.frame.get_tree()
                mod_vars = _diff_variables(ltree, top.start_vars_ser, self.variables, top.touched_vars)
                preview_str = top.cache_output_path or ""
                if not preview_str and mod_vars:
                    preview_str = ", ".join(f"{k}" for k in list(mod_vars.keys())[:4])
                lseq.succeeded += 1
                lseq.item_results[idx] = {
                    "status": "DONE",
                    "elapsed_ms": item_elapsed,
                    "error": "",
                    "cache_output_path": top.cache_output_path,
                    "modified_variables": mod_vars,
                    "output_preview": preview_str,
                }
                self.update_loop_work_item(
                    lseq.frame.tree_name,
                    lseq.loop_node_name,
                    idx,
                    status="DONE",
                    elapsed_ms=item_elapsed,
                    output_preview=preview_str,
                    error="",
                )
                if lseq.cache_mode == "HASH_OUTPUT" and top.item_hash:
                    cache.write_cache_manifest(
                        lseq.cache_dir,
                        lseq.loop_node_name,
                        top.item_hash,
                        cache_output_path=top.cache_output_path,
                        modified_variables=mod_vars,
                        output_preview=preview_str,
                    )
                continue

            if isinstance(top, IterLoopBoundary):
                self.stack.pop()
                loop_item = top.loop_item
                loop_item.iterations_run += 1
                loop_item.current_iteration += 1
                if loop_item.loop_kind == "WHILE":
                    loop_item.frame.pure_cache.clear()
                    ltree = loop_item.frame.get_tree()
                    lnode = ltree.nodes.get(loop_item.loop_node_name) if ltree else None
                    if loop_item.current_iteration >= loop_item.max_iterations:
                        self.add_log(
                            level="WARNING",
                            tree_name=loop_item.frame.tree_name,
                            node_name=loop_item.loop_node_name,
                            message=(
                                f"While loop reached Max Iterations limit "
                                f"({loop_item.max_iterations}); exiting loop."
                            ),
                        )
                continue

            if isinstance(top, IterLoopItem):
                self.stack.pop()
                self._advance_iter_loop(top)
                continue

            if isinstance(top, BatchLoopSequentialItem):
                self.stack.pop()
                self._advance_batch_loop_sequential(top)
                continue

            if isinstance(top, BatchLoopParallelItem):
                if not top.pool.poll_once():
                    self.is_waiting_async = True
                    return True
                self.stack.pop()
                if top.pool.aborted_error:
                    tree = top.frame.get_tree()
                    lnode = tree.nodes.get(top.loop_node_name) if tree else None
                    if lnode is not None:
                        elapsed = (time.perf_counter() - top.start_time) * 1000.0
                        _set_node_runtime(lnode, status='FAILED', elapsed_ms=elapsed, message=top.pool.aborted_error)
                        self._record_snapshot(
                            tree, lnode, status="FAILED", elapsed_ms=elapsed,
                            inputs=top.loop_inputs, outputs={}, error=top.pool.aborted_error, work_item=-1,
                        )
                    self._handle_failure(top.frame, lnode, top.pool.aborted_error)
                    if self.status == "FAILED":
                        return False
                    continue

                self._finalize_batch_loop(
                    top.frame,
                    top.loop_node_name,
                    top.pool.item_count,
                    top.pool.results,
                    top.start_time,
                    top.loop_inputs,
                    merge_variables=True,
                )
                continue

            if isinstance(top, WaitDelayItem):
                if time.perf_counter() < top.deadline:
                    if top.redraw_viewport:
                        tag_node_editors_redraw()
                    self.is_waiting_async = True
                    return True
                self.stack.pop()
                tree = top.frame.get_tree()
                node = tree.nodes.get(top.node_name) if tree else None
                if node is not None:
                    elapsed_ms = (time.perf_counter() - top.start_time) * 1000.0
                    _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                    self._record_snapshot(
                        tree, node, status="DONE", elapsed_ms=elapsed_ms,
                        inputs=top.inputs, outputs={},
                    )
                    self._push_exec_output(top.frame, node, "Then")
                self.completed += 1
                continue

            if isinstance(top, ShellCommandItem):
                rc = top.proc.poll()
                timed_out = top.deadline is not None and time.perf_counter() > top.deadline
                if rc is None and not timed_out:
                    self.is_waiting_async = True
                    return True
                self.stack.pop()
                tree = top.frame.get_tree()
                node = tree.nodes.get(top.node_name) if tree else None
                if timed_out and rc is None:
                    try:
                        top.proc.kill()
                        top.proc.wait(timeout=2.0)
                    except Exception:
                        pass
                top.t_out.join(timeout=1.0)
                top.t_err.join(timeout=1.0)
                stdout_str = "".join(top.stdout_chunks)
                stderr_str = "".join(top.stderr_chunks)
                exit_code = int(top.proc.returncode if top.proc.returncode is not None else -1)
                elapsed_ms = (time.perf_counter() - top.start_time) * 1000.0

                if timed_out:
                    err_msg = f"Shell Command timed out after {top.inputs.get('Timeout')}s"
                    if node is not None:
                        _set_node_runtime(node, status='FAILED', elapsed_ms=elapsed_ms, message=err_msg)
                        self._record_snapshot(
                            tree, node, status="FAILED", elapsed_ms=elapsed_ms,
                            inputs=top.inputs,
                            outputs={"Exit Code": exit_code, "Stdout": stdout_str, "Stderr": stderr_str},
                            error=err_msg,
                        )
                        self.add_log(level="ERROR", tree_name=tree.name, node_name=node.name, message=err_msg)
                    self._handle_failure(top.frame, node, err_msg)
                    if self.status == "FAILED":
                        return False
                    continue

                if stdout_str.strip():
                    self.add_log(
                        level="INFO",
                        tree_name=tree.name if tree else self.tree_name,
                        node_name=top.node_name,
                        message=stdout_str.strip()[:400],
                    )
                if stderr_str.strip():
                    self.add_log(
                        level="WARNING" if exit_code == 0 else "ERROR",
                        tree_name=tree.name if tree else self.tree_name,
                        node_name=top.node_name,
                        message=stderr_str.strip()[:400],
                    )

                outputs = {
                    "Exit Code": exit_code,
                    "Stdout": stdout_str,
                    "Stderr": stderr_str,
                }
                if top.fail_on_nonzero and exit_code != 0:
                    err_msg = f"Shell Command exited with code {exit_code}"
                    if stderr_str.strip():
                        err_msg = f"{err_msg}: {stderr_str.strip().splitlines()[-1][:180]}"
                    if node is not None:
                        _set_node_runtime(node, status='FAILED', elapsed_ms=elapsed_ms, message=err_msg)
                        self._record_snapshot(
                            tree, node, status="FAILED", elapsed_ms=elapsed_ms,
                            inputs=top.inputs, outputs=outputs, error=err_msg,
                        )
                    self._handle_failure(top.frame, node, err_msg)
                    if self.status == "FAILED":
                        return False
                    continue

                if node is not None:
                    top.frame.action_outputs[node.name] = outputs
                    _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                    self._record_snapshot(
                        tree, node, status="DONE", elapsed_ms=elapsed_ms,
                        inputs=top.inputs, outputs=outputs,
                    )
                    self._push_exec_output(top.frame, node, "Then")
                self.completed += 1
                continue

            break

        return False

    # -----------------------------------------------------------------------
    # Public Stepping / Running Drivers
    # -----------------------------------------------------------------------

    def tick(self) -> str:
        try:
            return self._tick_impl()
        finally:
            self._sync_trace()

    def _tick_impl(self) -> str:
        """Advance the state machine by one action node (or one non-blocking async poll)."""
        if self.status in ("DONE", "FAILED", "STOPPED"):
            return self.status

        waiting = self._drain_control_items()
        if self.status in ("DONE", "FAILED", "STOPPED"):
            return self.status
        if waiting:
            self.elapsed_ms = (time.perf_counter() - self._run_start_time) * 1000.0
            return self.status

        if not self.stack:
            self.status = "DONE"
            self._finish_session()
            return self.status

        self._step_count += 1
        if self._step_count > self.max_steps:
            self.status = "FAILED"
            self.error = f"Exceeded maximum step limit ({self.max_steps}); possible Exec cycle"
            self.add_log(
                level="ERROR",
                tree_name=self.tree_name,
                node_name=self.current_node,
                message=self.error,
            )
            self._finish_session()
            return self.status

        item: ExecNodeItem = self.stack.pop()
        frame = item.frame
        tree = frame.get_tree()
        if tree is None:
            self.status = "FAILED"
            self.error = f"Node tree '{frame.tree_name}' is no longer available"
            self._finish_session()
            return self.status

        node = tree.nodes.get(item.node_name)
        if node is None:
            return self.status

        self.active_links.clear()
        if item.trace_path:
            history = self.traversed_links.setdefault(tree.name, {})
            history.update(dict.fromkeys(item.trace_path))
            self.active_links[tree.name] = "\n".join(item.trace_path)

        # Pause checks before executing node (unless resumed from pause).
        if not item.resumed_from_pause and node.bl_idname not in ("NodeGroupOutput",):
            hit_stop_before = bool(self.stop_before and node.name == self.stop_before)
            hit_breakpoint = bool(
                self.respect_breakpoints and getattr(node, "task_breakpoint", False)
            )
            hit_step_pause = self._pause_before_next

            if hit_stop_before or hit_breakpoint or hit_step_pause:
                self._pause_before_next = False
                if hit_stop_before:
                    self.stop_before = ""
                item.resumed_from_pause = True
                self.stack.append(item)
                self.status = "PAUSED"
                self.current_node = node.name
                self.elapsed_ms = (time.perf_counter() - self._run_start_time) * 1000.0
                # Pause before the next node, but highlight the last evaluated action.
                self._clear_debug_highlight()
                emitter = ((tree.name, item.trace_path[0].split('\t',1)[0])
                           if item.trace_path else self._last_executed)
                if emitter:
                    last_tree_name, last_node_name = emitter
                    last_tree = bpy.data.node_groups.get(last_tree_name)
                    last_node = last_tree.nodes.get(last_node_name) if last_tree else None
                    if last_node:
                        _set_node_runtime(last_node, status='PAUSED')
                        self._debug_highlight = emitter
                tag_node_editors_redraw()
                return self.status

        self._clear_debug_highlight()
        # Execute node!
        frame.pure_cache.clear()
        self.status = "RUNNING"
        self.current_node = node.name
        _set_node_runtime(node, status='RUNNING', message="")

        t0 = time.perf_counter()
        inputs: dict[str, Any] = {}
        try:
            if node.mute:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='IDLE', elapsed_ms=elapsed_ms, message="")
                for out_sock in node.outputs:
                    if _is_exec_socket(out_sock):
                        self._push_exec_output(frame, node, out_sock.identifier)
                        break
                self.completed += 1
                self.elapsed_ms = (time.perf_counter() - self._run_start_time) * 1000.0
                tag_node_editors_redraw()
                return self.status

            frame.pure_cache.clear()
            bid = node.bl_idname
            if bid == "NodeGroupInput":
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(
                    tree, node, status="DONE", elapsed_ms=elapsed_ms,
                    inputs={}, outputs=dict(frame.group_inputs),
                )
                for out_sock in reversed(list(node.outputs)):
                    if _is_exec_socket(out_sock) and out_sock.is_linked:
                        self._push_exec_output(frame, node, out_sock.identifier)

            elif bid == "NodeGroupOutput":
                inputs = self._resolve_node_inputs(frame, node, set())
                frame.group_outputs = dict(inputs)
                frame.exit_exec_id = item.entered_from_socket_id
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs=inputs, outputs={})

            elif bid == "TaskNodeEventHook":
                inputs = self._resolve_node_inputs(frame, node, set())
                outputs = {}
                if self.event_data is not None:
                    event, filename = self.event_data
                    if inputs.get("Enabled", True) and inputs.get("Event") == event:
                        outputs = {"File Path": filename}
                        frame.action_outputs[node.name] = outputs
                        self._push_exec_output(frame, node, "Exec")
                _set_node_runtime(node, status="DONE", elapsed_ms=0.0, message="")
                self._record_snapshot(
                    tree, node, status="DONE", elapsed_ms=0.0, inputs=inputs, outputs=outputs
                )

            elif bid == "TaskNodeEventTick":
                from .event_tick import outputs as tick_outputs
                outputs = tick_outputs(tree, bpy.context.scene)
                frame.action_outputs[node.name] = outputs
                _set_node_runtime(node, status='DONE', elapsed_ms=0.0, message='')
                self._record_snapshot(tree, node, status='DONE', elapsed_ms=0.0, inputs={}, outputs=outputs)
                self._push_exec_output(frame, node, 'Exec')

            elif bid == "TaskNodeStart":
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs={}, outputs={})
                self._push_exec_output(frame, node, "Then")

            elif bid == "TaskNodeSequence":
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs={}, outputs={})
                seq_items = getattr(node, "sequence_items", None)
                if seq_items is not None:
                    for item in reversed(list(seq_items)):
                        self._push_exec_output(frame, node, f"Then {item.identifier}")
                else:
                    for idx in (3, 2, 1, 0):
                        self._push_exec_output(frame, node, f"Then {idx}")

            elif bid == "TaskNodeBranch":
                inputs = self._resolve_node_inputs(frame, node, set())
                cond = bool(inputs.get("Condition", True))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs=inputs, outputs={})
                self._push_exec_output(frame, node, "True" if cond else "False")

            elif bid == "TaskNodeSwitch":
                inputs = self._resolve_node_inputs(frame, node, set())
                chosen_out = "Default"
                if hasattr(node, "case_items"):
                    cases = [f"Case {item.identifier}" for item in node.case_items]
                else:
                    cases = [f"Case {i}" for i in range(4)]
                idx_val = int(inputs.get("Index", 0))
                if 0 <= idx_val < len(cases):
                    chosen_out = cases[idx_val]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs=inputs, outputs={})
                self._push_exec_output(frame, node, chosen_out)

            elif bid == "TaskNodeWait":
                inputs = self._resolve_node_inputs(frame, node, set())
                seconds = max(0.0, float(inputs.get("Seconds", 0.0)))
                redraw_vp = bool(inputs.get("Redraw Viewport", True))
                if seconds <= 0.0:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                    self._record_snapshot(tree, node, status="DONE", elapsed_ms=elapsed_ms, inputs=inputs, outputs={})
                    self._push_exec_output(frame, node, "Then")
                else:
                    self.stack.append(
                        WaitDelayItem(
                            frame=frame,
                            node_name=node.name,
                            deadline=t0 + seconds,
                            redraw_viewport=redraw_vp,
                            start_time=t0,
                            inputs=inputs,
                        )
                    )
                    self.is_waiting_async = True
                    return self.status

            elif bid == "TaskNodeShellCommand":
                inputs = self._resolve_node_inputs(frame, node, set())
                cmd, use_shell, cwd, timeout, fail_on_nonzero = build_shell_command_spec(inputs)
                proc = subprocess.Popen(
                    cmd,
                    shell=use_shell,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout_chunks: list[str] = []
                stderr_chunks: list[str] = []

                def _drain(stream, bucket: list[str]) -> None:
                    try:
                        if stream is not None:
                            for line in stream:
                                bucket.append(line)
                    except Exception:
                        pass
                    finally:
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception:
                                pass

                t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
                t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
                t_out.start()
                t_err.start()
                deadline = (t0 + timeout) if timeout > 0.0 else None
                self.stack.append(
                    ShellCommandItem(
                        frame=frame,
                        node_name=node.name,
                        proc=proc,
                        stdout_chunks=stdout_chunks,
                        stderr_chunks=stderr_chunks,
                        t_out=t_out,
                        t_err=t_err,
                        deadline=deadline,
                        fail_on_nonzero=fail_on_nonzero,
                        start_time=t0,
                        inputs=inputs,
                    )
                )
                self._mutated = True
                self.is_waiting_async = True
                return self.status

            elif bid == "TaskNodeTry":
                self.stack.append(TryCatchItem(frame=frame, node_name=node.name, start_time=t0))
                self._push_exec_output(frame, node, "Body")

            elif bid in _ITER_LOOP_IDNAMES:
                if bid == 'TaskNodeWhile' and item.entered_from_socket_id == 'Break':
                    boundary_index = next((i for i in range(len(self.stack)-1,-1,-1)
                        if isinstance(self.stack[i], IterLoopBoundary)
                        and self.stack[i].loop_item.loop_node_name == node.name
                        and self.stack[i].loop_item.frame is frame), -1)
                    if boundary_index < 0:
                        raise TaskExecutionError('While Break must execute inside this active While loop')
                    while len(self.stack) - 1 > boundary_index:
                        popped = self.stack.pop()
                        if isinstance(popped, GroupExitItem): popped.child_frame.clear_refs()
                        elif isinstance(popped, BatchLoopParallelItem): popped.pool.abort()
                    boundary = self.stack.pop()
                    loop = boundary.loop_item
                    if self.stack and self.stack[-1] is loop: self.stack.pop()
                    loop.iterations_run += 1
                    self._finalize_iter_loop(loop)
                else:
                    inputs = self._resolve_node_inputs(frame, node, set())
                    self._begin_iter_loop(frame, node, inputs, t0)

            elif bid == "TaskNodeLoopControl":
                inputs = self._resolve_node_inputs(frame, node, set())
                action = str(inputs.get("Action") or "BREAK").upper()
                cond = bool(inputs.get("Condition", True))
                if cond:
                    self._handle_loop_control(frame, node, action, t0, inputs)
                else:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                    self._record_snapshot(
                        tree, node, status="DONE", elapsed_ms=elapsed_ms,
                        inputs=inputs, outputs={},
                    )
                    self._push_exec_output(frame, node, "Then")

            elif bid in _BATCH_LOOP_IDNAMES:
                inputs = self._resolve_node_inputs(frame, node, set())
                self._begin_batch_loop(frame, node, inputs, t0)

            elif bid == "TaskNodeGroup":
                inputs = self._resolve_node_inputs(frame, node, set())
                sub_tree = getattr(node, "node_tree", None)
                if sub_tree is None or getattr(sub_tree, "bl_idname", "") != "TaskNodeTree":
                    raise TaskExecutionError(
                        f"TaskNodeGroup '{node.name}' has no TaskNodeTree assigned"
                    )
                if frame.depth >= MAX_GROUP_RECURSION:
                    raise TaskExecutionError(
                        f"TaskNodeGroup recursion depth limit ({MAX_GROUP_RECURSION}) exceeded"
                    )
                child_frame = GroupFrame(
                    tree_name=sub_tree.name,
                    depth=frame.depth + 1,
                    group_inputs=dict(inputs),
                    caller_frame=frame,
                    caller_node_name=node.name,
                    caller_start_time=t0,
                )
                self.stack.append(GroupExitItem(child_frame=child_frame))

                pushed = False
                if item.entered_from_socket_id:
                    for sub_node in sub_tree.nodes:
                        if sub_node.bl_idname == "NodeGroupInput":
                            if self._push_exec_output(child_frame, sub_node, item.entered_from_socket_id):
                                pushed = True
                if not pushed:
                    for sub_node in sub_tree.nodes:
                        if sub_node.bl_idname == "NodeGroupInput":
                            for out_sock in sub_node.outputs:
                                if _is_exec_socket(out_sock):
                                    if self._push_exec_output(child_frame, sub_node, out_sock.identifier):
                                        pushed = True
                                        break
                        if pushed:
                            break
                if not pushed:
                    starts = [
                        n for n in sub_tree.nodes
                        if n.bl_idname == "TaskNodeStart" and not n.mute
                    ]
                    starts.sort(key=lambda n: (-n.location.y, n.location.x, n.name))
                    for snode in reversed(starts):
                        self.stack.append(ExecNodeItem(frame=child_frame, node_name=snode.name))

            else:
                inputs = self._resolve_node_inputs(frame, node, set())
                exec_ctx = ExecutionContext(bpy.context, self, tree, node)
                outputs = execute_node(node, inputs, exec_ctx)
                from . import bundle_sync
                bundle_sync.observe(node, outputs)
                self._mutated = True
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                frame.action_outputs[node.name] = outputs
                _set_node_runtime(node, status='DONE', elapsed_ms=elapsed_ms, message="")
                self._record_snapshot(
                    tree,
                    node,
                    status="DONE",
                    elapsed_ms=elapsed_ms,
                    inputs=inputs,
                    outputs=outputs,
                )
                self._push_exec_output(frame, node, "Then")

            self.completed += 1
            self.elapsed_ms = (time.perf_counter() - self._run_start_time) * 1000.0

            waiting = self._drain_control_items()
            if self.status in ("DONE", "FAILED", "STOPPED"):
                return self.status
            if not waiting and not self.stack:
                self.status = "DONE"
                self._finish_session()
            else:
                tag_node_editors_redraw()

            return self.status

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc) or type(exc).__name__
            _set_node_runtime(node, status='FAILED', elapsed_ms=elapsed_ms, message=err_msg)
            self._record_snapshot(
                tree,
                node,
                status="FAILED",
                elapsed_ms=elapsed_ms,
                inputs=inputs,
                outputs={},
                error=err_msg,
            )
            self.add_log(
                level="ERROR",
                tree_name=tree.name,
                node_name=node.name,
                message=err_msg,
            )
            caught = self._handle_failure(frame, node, err_msg)
            if caught:
                waiting = self._drain_control_items()
                if self.status not in ("DONE", "FAILED", "STOPPED"):
                    if not waiting and not self.stack:
                        self.status = "DONE"
                        self._finish_session()
                    else:
                        tag_node_editors_redraw()
            return self.status

    def run_to_pause_or_done(self) -> str:
        """Synchronously advance until PAUSED, DONE, FAILED, or STOPPED."""
        while self.status in ("IDLE", "RUNNING"):
            self.tick()
            if self.status in ("PAUSED", "DONE", "FAILED", "STOPPED"):
                break
            if self.is_waiting_async:
                time.sleep(0.01)
        return self.status

    def step(self) -> str:
        """Execute one node (if PAUSED) and pause before the next action node."""
        if self.status in ("DONE", "FAILED", "STOPPED"):
            return self.status

        if self.status == "PAUSED":
            self.status = "RUNNING"
            self.tick()
            while self.is_waiting_async and self.status == "RUNNING":
                time.sleep(0.01)
                self.tick()
            if self.status in ("DONE", "FAILED", "STOPPED", "PAUSED"):
                return self.status
            self._pause_before_next = True
            self.tick()
            return self.status

        self._pause_before_next = True
        self.tick()
        return self.status

    def resume(self) -> str:
        """Resume synchronously from PAUSED until next breakpoint or completion."""
        if self.status == "PAUSED":
            self.status = "RUNNING"
        self._pause_before_next = False
        return self.run_to_pause_or_done()

    def stop(self) -> None:
        if self.status in ("DONE", "FAILED", "STOPPED"):
            return
        self.status = "STOPPED"
        self.is_modal_active = False
        self._finish_session()


# ---------------------------------------------------------------------------
# Subprocess Worker Entry Helper
# ---------------------------------------------------------------------------

def run_loop_body_item_sync(
    ntree,
    *,
    loop_node_name: str,
    item_index: int,
    item_label: str = "",
    loop_node_outputs: dict[str, Any],
    outer_border_values: dict[str, dict[str, Any]],
    initial_variables: dict[str, Any] | None = None,
    cache_output_path: str = "",
) -> dict[str, Any]:
    """Execute a single Loop Body work item inside a headless `blender -b` worker."""
    t0 = time.perf_counter()
    loop_node = ntree.nodes.get(loop_node_name)
    if loop_node is None:
        return {
            "status": "FAILED",
            "elapsed_ms": 0.0,
            "error": f"Loop node '{loop_node_name}' not found",
            "cache_output_path": "",
            "modified_variables": {},
            "output_preview": "",
            "node_snapshots": {},
            "logs": [],
        }

    session = TaskSession(
        ntree,
        respect_breakpoints=False,
        push_undo=False,
        worker_mode=True,
        variable_overrides=initial_variables,
    )
    session._worker_loop_node_name = loop_node_name
    session._worker_cache_output_path = cache_output_path
    session._current_work_item = item_index

    start_vars_ser = {k: cache.serialize_value(v) for k, v in session.variables.items()}

    for src_node_name, sock_map in outer_border_values.items():
        if src_node_name == "__task_variables__":
            continue
        session.root_frame.action_outputs[src_node_name] = dict(sock_map)
    session.root_frame.action_outputs[loop_node_name] = dict(loop_node_outputs)
    session._record_snapshot(
        ntree, loop_node, status="DONE", elapsed_ms=0.0,
        inputs={}, outputs=loop_node_outputs, work_item=item_index,
    )

    session._push_exec_output(session.root_frame, loop_node, "Loop Body")
    session.status = "RUNNING"
    session.run_to_pause_or_done()

    end_vars = session.final_variables
    modified_vars = _diff_variables(ntree, start_vars_ser, end_vars, session._worker_touched_vars)
    preview_str = cache_output_path or ""
    if not preview_str and modified_vars:
        preview_str = ", ".join(list(modified_vars.keys())[:4])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "DONE" if session.status == "DONE" else "FAILED",
        "elapsed_ms": elapsed_ms,
        "error": session.error,
        "cache_output_path": cache_output_path,
        "modified_variables": modified_vars,
        "output_preview": preview_str,
        "node_snapshots": session._worker_snapshots,
        "logs": session._worker_logs,
    }


# ---------------------------------------------------------------------------
# Public API (Contract Phase 1-4)
# ---------------------------------------------------------------------------

def get_session(ntree=None) -> TaskSession | None:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    if not name:
        return None
    return _SESSIONS.get(name)


def start_session(
    ntree,
    *,
    start_node: str = "",
    stop_before: str = "",
    respect_breakpoints: bool = True,
    step_once: bool = False,
    max_steps: int = 10000,
    push_undo: bool = True,
    variable_overrides: dict[str, Any] | None = None,
    input_overrides: dict[str, Any] | None = None,
    reuse_session_state: bool = False,
) -> TaskSession:
    global _ACTIVE_TREE_NAME
    if ntree is None or getattr(ntree, "bl_idname", "") != "TaskNodeTree":
        raise TaskExecutionError("Expected a TaskNodeTree")

    prev = _SESSIONS.get(ntree.name)
    saved = prev.capture_resume_state() if reuse_session_state and prev else None
    snapshots = dict(_SNAPSHOTS.get(ntree.name, {})) if saved else {}
    if prev is not None and prev.status in ("RUNNING", "PAUSED"):
        prev.stop()

    session = TaskSession(
        ntree,
        start_node=start_node,
        stop_before=stop_before,
        respect_breakpoints=respect_breakpoints,
        step_once=step_once,
        max_steps=max_steps,
        push_undo=push_undo,
        variable_overrides=variable_overrides,
        input_overrides=input_overrides,
    )
    if saved and session.status != "FAILED":
        restored = cache.deserialize_value(saved)
        session.variables.update(restored.get("variables", {}))
        session.variables.update(variable_overrides or {})
        session.root_frame.action_outputs.update(restored.get("actions", {}))
        session.root_frame.pure_cache.update(restored.get("pure", {}))
        _SNAPSHOTS[ntree.name].update(snapshots)
    _SESSIONS[ntree.name] = session
    _ACTIVE_TREE_NAME = ntree.name
    if not bpy.app.background and not bpy.app.timers.is_registered(_trace_pulse):
        bpy.app.timers.register(_trace_pulse, first_interval=0.08)
    return session


def run_sync(
    ntree,
    *,
    start_node: str = "",
    stop_before: str = "",
    respect_breakpoints: bool = True,
    step_once: bool = False,
    max_steps: int = 10000,
    variable_overrides: dict[str, Any] | None = None,
    input_overrides: dict[str, Any] | None = None,
    reuse_session_state: bool = False,
) -> TaskSession:
    """Headless-ready synchronous driver returning the TaskSession."""
    session = start_session(
        ntree,
        start_node=start_node,
        stop_before=stop_before,
        respect_breakpoints=respect_breakpoints,
        step_once=step_once,
        max_steps=max_steps,
        push_undo=True,
        reuse_session_state=reuse_session_state,
        variable_overrides=variable_overrides,
        input_overrides=input_overrides,
    )
    session.run_to_pause_or_done()
    return session


def get_state(ntree=None) -> dict[str, Any]:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    session = _SESSIONS.get(name) if name else None
    if session is None:
        return {
            "status": "IDLE",
            "tree_name": name or "",
            "current_node": "",
            "completed": 0,
            "total": 0,
            "elapsed_ms": 0.0,
        }
    return {
        "status": session.status,
        "tree_name": session.tree_name,
        "current_node": session.current_node,
        "completed": session.completed,
        "total": session.total,
        "elapsed_ms": session.elapsed_ms,
        "error": session.error,
    }


def get_snapshot(ntree, node_name: str, work_item: int = -1) -> dict[str, Any] | None:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    if not name:
        return None
    target_wi = work_item if work_item >= 0 else _SELECTED_WORK_ITEM.get(name, -1)
    if target_wi >= 0:
        item_snaps = _ITEM_SNAPSHOTS.get(name, {}).get(target_wi)
        if item_snaps and node_name in item_snaps:
            return item_snaps[node_name]
    tree_snaps = _SNAPSHOTS.get(name)
    if not tree_snaps:
        return None
    return tree_snaps.get(node_name)


def get_zone_work_items(ntree, zone_node_name: str = "") -> list[dict[str, Any]]:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    if not name:
        return []
    tree_zones = _ZONE_WORK_ITEMS.get(name)
    if not tree_zones:
        return []
    zname = zone_node_name or _ACTIVE_ZONE_NAME.get(name, "")
    if zname and zname in tree_zones:
        return [dict(it) for it in tree_zones[zname]]
    # Fallback to first zone recorded.
    for entries in tree_zones.values():
        return [dict(it) for it in entries]
    return []


def get_selected_work_item(ntree) -> int:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    if not name:
        return -1
    return _SELECTED_WORK_ITEM.get(name, -1)


def set_selected_work_item(ntree, index: int, zone_node: str = "") -> None:
    name = _tree_name_from_arg(ntree) or _ACTIVE_TREE_NAME
    if not name:
        return
    if zone_node:
        _ACTIVE_ZONE_NAME[name] = zone_node
    sel_idx = int(index)
    _SELECTED_WORK_ITEM[name] = sel_idx

    tree = ntree if (ntree is not None and not isinstance(ntree, str)) else bpy.data.node_groups.get(name)
    if tree is not None:
        active_zone = _ACTIVE_ZONE_NAME.get(name, "")
        matched_names: set[str] = {active_zone} if active_zone else set()
        for node in tree.nodes:
            if not getattr(node, "task_work_items", ""):
                _set_node_runtime(node, selected_work_item=-1)
            elif not matched_names or node.name in matched_names:
                _set_node_runtime(node, selected_work_item=sel_idx)
            else:
                _set_node_runtime(node, selected_work_item=-1)

    tag_node_editors_redraw()


def get_logs(ntree=None) -> list[dict[str, Any]]:
    name = _tree_name_from_arg(ntree)
    if name:
        return list(_LOGS.get(name, ()))
    if _ACTIVE_TREE_NAME and _ACTIVE_TREE_NAME in _LOGS:
        return list(_LOGS[_ACTIVE_TREE_NAME])
    all_logs: list[dict[str, Any]] = []
    for entries in _LOGS.values():
        all_logs.extend(entries)
    all_logs.sort(key=lambda e: e["index"])
    return all_logs


def clear_state(ntree=None) -> None:
    global _ACTIVE_TREE_NAME
    name = _tree_name_from_arg(ntree)
    if name is not None:
        session = _SESSIONS.pop(name, None)
        if session is not None and session.status in ("RUNNING", "PAUSED"):
            session.stop()
        _SNAPSHOTS.pop(name, None)
        _ITEM_SNAPSHOTS.pop(name, None)
        _ZONE_WORK_ITEMS.pop(name, None)
        _ACTIVE_ZONE_NAME.pop(name, None)
        _SELECTED_WORK_ITEM.pop(name, None)
        _LOGS.pop(name, None)
        tree = ntree if not isinstance(ntree, str) else bpy.data.node_groups.get(name)
        _reset_tree_runtime(tree)
        cache.clear_cache_dir(name)
        if _ACTIVE_TREE_NAME == name:
            _ACTIVE_TREE_NAME = None
    else:
        for session in list(_SESSIONS.values()):
            if session.status in ("RUNNING", "PAUSED"):
                session.stop()
        _SESSIONS.clear()
        _SNAPSHOTS.clear()
        _ITEM_SNAPSHOTS.clear()
        _ZONE_WORK_ITEMS.clear()
        _ACTIVE_ZONE_NAME.clear()
        _SELECTED_WORK_ITEM.clear()
        _LOGS.clear()
        _ACTIVE_TREE_NAME = None
        for tree in bpy.data.node_groups:
            if getattr(tree, "bl_idname", "") == "TaskNodeTree":
                _reset_tree_runtime(tree)
        cache.clear_cache_dir(None)
    tag_node_editors_redraw()


@bpy.app.handlers.persistent
def on_load_pre(_dummy=None) -> None:
    """Clear all runtime session references and abort async jobs before loading a .blend."""
    global _ACTIVE_TREE_NAME
    if bpy.app.timers.is_registered(_trace_pulse):
        bpy.app.timers.unregister(_trace_pulse)
    for session in list(_SESSIONS.values()):
        session.resume_state = {}
        session._clear_runtime_refs()
        session.is_modal_active = False
        session.current_node = ""
        session.status = "STOPPED"
    _SESSIONS.clear()
    _SNAPSHOTS.clear()
    _ITEM_SNAPSHOTS.clear()
    _ZONE_WORK_ITEMS.clear()
    _ACTIVE_ZONE_NAME.clear()
    _SELECTED_WORK_ITEM.clear()
    _LOGS.clear()
    _ACTIVE_TREE_NAME = None


@bpy.app.handlers.persistent
def on_undo_redo_pre(_dummy=None) -> None:
    """Drop all StructRNA/ID references and abort active async jobs before undo/redo."""
    for session in list(_SESSIONS.values()):
        session.resume_state = {}
        session._clear_runtime_refs()
        if session.status in ("RUNNING", "PAUSED"):
            session.is_modal_active = False
            session.current_node = ""
            session.status = "STOPPED"
