# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Disk hash caching and JSON serialization helpers for Task Node Editor Zones."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from typing import Any

import bpy
from mathutils import Vector

_ID_TYPE_TO_COLLECTION: list[tuple[type, str]] = [
    (bpy.types.Object, "objects"),
    (bpy.types.Collection, "collections"),
    (bpy.types.Material, "materials"),
    (bpy.types.Image, "images"),
    (bpy.types.Text, "texts"),
    (bpy.types.NodeTree, "node_groups"),
    (bpy.types.Mesh, "meshes"),
    (bpy.types.Curves, "hair_curves"),
    (bpy.types.PointCloud, "pointclouds"),
]


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "default").strip())
    return cleaned.strip("._") or "default"


def get_source_blend_filepath() -> str:
    """Return the user's .blend path, preserving it inside PARALLEL_SUBPROCESS workers."""
    env_path = os.environ.get("BIKINI_TASK_SOURCE_BLEND_FILE", "").strip()
    if env_path:
        return env_path
    return getattr(bpy.data, "filepath", "") or ""


def resolve_blend_path(path_str: str) -> str:
    """Resolve Blender '//' paths against the original source .blend (not temp snapshots)."""
    raw = (path_str or "").strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        src_blend = get_source_blend_filepath()
        if src_blend:
            return bpy.path.abspath(raw, start=os.path.dirname(src_blend))
        return bpy.path.abspath(raw)
    return raw


def get_cache_dir(ntree=None) -> str:
    """Return the disk cache directory for the given TaskNodeTree (or default)."""
    if ntree is None:
        tree_name = "default"
    elif isinstance(ntree, str):
        tree_name = ntree
    else:
        tree_name = getattr(ntree, "name", "default")

    safe_tree = _safe_name(tree_name)
    blend_path = get_source_blend_filepath()
    if blend_path:
        return os.path.join(os.path.dirname(blend_path), "_task_cache", safe_tree)
    return os.path.join(
        tempfile.gettempdir(),
        "bikini_task_cache",
        f"{os.getpid()}_{safe_tree}",
    )


def clear_cache_dir(ntree=None) -> None:
    """Delete the on-disk hash cache directory for a tree (or all current-session trees)."""
    if ntree is not None:
        path = get_cache_dir(ntree)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        return

    blend_path = get_source_blend_filepath()
    if blend_path:
        root = os.path.join(os.path.dirname(blend_path), "_task_cache")
        if os.path.isdir(root):
            shutil.rmtree(root, ignore_errors=True)
    else:
        tmp_root = os.path.join(tempfile.gettempdir(), "bikini_task_cache")
        prefix = f"{os.getpid()}_"
        if os.path.isdir(tmp_root):
            for entry in os.listdir(tmp_root):
                if entry.startswith(prefix):
                    shutil.rmtree(os.path.join(tmp_root, entry), ignore_errors=True)


# ---------------------------------------------------------------------------
# Serialization / Deserialization (Used by Cache & Parallel Subprocess Workers)
# ---------------------------------------------------------------------------

def serialize_value(val: Any) -> Any:
    """Serialize a Python/Blender runtime value into JSON-compatible data."""
    from .geometry_data import GeometryValue
    if isinstance(val, GeometryValue):
        return {'__task_geometry__': {kind: serialize_value(data) for kind, data in val.components.items()}}
    if isinstance(val, bpy.types.CurveMapping):
        val.initialize();val.update()
        return {'__task_curve__': [[float(val.evaluate(curve,i/64.0)) for i in range(65)] for curve in val.curves]}
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (Vector, bpy.types.bpy_prop_array)):
        return {"__type__": "tuple", "items": [float(x) for x in val]}
    if isinstance(val, (set, frozenset)):
        return {"__type__": "set", "items": sorted(serialize_value(x) for x in val)}
    if isinstance(val, tuple):
        return {"__type__": "tuple", "items": [serialize_value(x) for x in val]}
    if isinstance(val, list):
        return [serialize_value(x) for x in val]
    if isinstance(val, dict):
        if "__quat__" in val:
            return {"__quat__": [float(x) for x in val["__quat__"][:4]]}
        return {
            "__type__": "bundle",
            "items": {str(k): serialize_value(v) for k, v in val.items()},
        }
    for cls, col_name in _ID_TYPE_TO_COLLECTION:
        if isinstance(val, cls):
            try:
                return {"__id_collection__": col_name, "name": val.name}
            except ReferenceError:
                # A later Delete node may have removed an earlier action's output.
                # Retain no dangling RNA in the resumable session snapshot.
                return None
    return str(val)


def deserialize_value(data: Any, *, allow_id_lookup: bool = True) -> Any:
    """Restore a serialized runtime value back to native Python/Blender types."""
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, list):
        return [deserialize_value(x, allow_id_lookup=allow_id_lookup) for x in data]
    if isinstance(data, dict):
        if '__task_curve__' in data:
            return data
        if '__task_geometry__' in data:
            from .geometry_data import GeometryValue
            return GeometryValue({kind: deserialize_value(value, allow_id_lookup=allow_id_lookup)
                                  for kind, value in data['__task_geometry__'].items()})
        if "__quat__" in data:
            return {"__quat__": [float(x) for x in data["__quat__"][:4]]}
        if "__id_collection__" in data:
            if not allow_id_lookup:
                return None
            col = getattr(bpy.data, data["__id_collection__"], None)
            if col is None:
                return None
            return col.get(data.get("name", ""))
        tag = data.get("__type__")
        if tag == "set":
            return set(deserialize_value(x, allow_id_lookup=allow_id_lookup) for x in data.get("items", []))
        if tag == "tuple":
            return tuple(
                deserialize_value(x, allow_id_lookup=allow_id_lookup)
                for x in data.get("items", [])
            )
        if tag == "bundle":
            return {
                str(k): deserialize_value(v, allow_id_lookup=allow_id_lookup)
                for k, v in data.get("items", {}).items()
            }
        return {
            str(k): deserialize_value(v, allow_id_lookup=allow_id_lookup)
            for k, v in data.items()
        }
    return data


def is_cache_restorable(val: Any) -> bool:
    """Return True iff val can be restored cleanly from disk JSON without live IDs."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return True
    if isinstance(val, (Vector, bpy.types.bpy_prop_array)):
        return True
    if isinstance(val, (list, tuple, set, frozenset)):
        return all(is_cache_restorable(x) for x in val)
    if isinstance(val, dict):
        if "__id_collection__" in val or '__task_geometry__' in val:
            return False
        if val.get("__type__") == "tuple":
            return all(is_cache_restorable(x) for x in val.get("items", []))
        if val.get("__type__") == "bundle":
            return all(is_cache_restorable(v) for v in val.get("items", {}).values())
        return all(is_cache_restorable(v) for v in val.values())
    if isinstance(val, bpy.types.ID):
        return False
    return False


# ---------------------------------------------------------------------------
# Canonical Hashing
# ---------------------------------------------------------------------------

def _file_fingerprint_if_exists(path_str: str) -> dict[str, Any] | None:
    if not path_str or len(path_str) > 1024 or "\n" in path_str or "\r" in path_str:
        return None
    try:
        abs_p = resolve_blend_path(path_str)
        if os.path.isfile(abs_p):
            st = os.stat(abs_p)
            return {
                "__file__": os.path.normpath(os.path.abspath(abs_p)),
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
            }
    except Exception:
        pass
    return None


def canonicalize_for_hash(val: Any) -> Any:
    """Convert any runtime value into a deterministic JSON-serializable hash payload."""
    from .geometry_data import GeometryValue
    if isinstance(val, GeometryValue):
        return val.fingerprint()
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        fp = _file_fingerprint_if_exists(val)
        return fp if fp is not None else val
    if isinstance(val, (Vector, bpy.types.bpy_prop_array)):
        return [round(float(x), 7) for x in val]
    if isinstance(val, (set, frozenset)):
        return {"__set__": sorted(canonicalize_for_hash(x) for x in val)}
    if isinstance(val, (list, tuple)):
        return [canonicalize_for_hash(x) for x in val]
    if isinstance(val, dict):
        return {str(k): canonicalize_for_hash(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, bpy.types.ID):
        info: dict[str, Any] = {"__id__": type(val).__name__, "name": val.name}
        if isinstance(val, bpy.types.Image) and val.filepath:
            fp = _file_fingerprint_if_exists(val.filepath)
            if fp is not None:
                info["file"] = fp
        elif isinstance(val, bpy.types.Text):
            info["text_sha"] = hashlib.sha256(val.as_string().encode("utf-8")).hexdigest()
        return info
    return repr(val)


_SKIP_SIGNATURE_PROPS: frozenset[str] = frozenset({
    "rna_type",
    "type",
    "location",
    "location_absolute",
    "width",
    "height",
    "dimensions",
    "name",
    "label",
    "inputs",
    "outputs",
    "internal_links",
    "parent",
    "select",
    "show_options",
    "show_preview",
    "show_texture",
    "hide",
    "mute",
    "use_custom_color",
    "color",
    "warning_propagation",
    "task_status",
    "task_elapsed_ms",
    "task_message",
    "task_work_items",
    "task_selected_work_item",
    "task_breakpoint",
    "task_preview_image",
    "task_show_preview",
})


def _node_rna_props_signature(node) -> dict[str, Any]:
    """Capture semantic RNA properties (operation, data_type, mode, etc.) for cache hashing."""
    props_sig: dict[str, Any] = {}
    if node.bl_idname == 'TaskNodeModifierSettings' or (node.bl_idname == 'TaskNodeSettings' and node.target == 'MODIFIER'):
        from .settings import modifier_signature
        props_sig['modifier_settings'] = canonicalize_for_hash(modifier_signature(node))
    # Dynamic socket order and keyed names affect list values, branch routing and bundles.
    for collection in ('list_items', 'case_items', 'sequence_items', 'bundle_items',
                       'input_items', 'output_items', 'wedge_items'):
        items = getattr(node, collection, None)
        if items is not None:
            props_sig[collection] = [
                {field: canonicalize_for_hash(getattr(item, field))
                 for field in ('identifier', 'name', 'socket_type', 'structure_type', 'mode', 'values_spec',
                               'range_start', 'range_stop', 'range_steps') if hasattr(item, field)}
                for item in items
            ]
    bl_rna = getattr(node, "bl_rna", None)
    if bl_rna is None:
        return props_sig
    for prop in bl_rna.properties:
        ident = prop.identifier
        if ident in _SKIP_SIGNATURE_PROPS or ident.startswith(("bl_", "panel_")):
            continue
        if prop.type in ('ENUM', 'INT', 'FLOAT', 'BOOLEAN', 'STRING'):
            try:
                val = getattr(node, ident)
                props_sig[ident] = canonicalize_for_hash(val)
            except Exception:
                pass
    return props_sig


def compute_zone_graph_signature(ntree, zone_nodes: list[Any]) -> list[dict[str, Any]]:
    """Build a deterministic structural & parameter signature for all nodes inside a Zone."""
    entries: list[dict[str, Any]] = []
    for node in sorted(zone_nodes, key=lambda n: (n.bl_idname, n.name)):
        unlinked_defaults: dict[str, Any] = {}
        for sock in node.inputs:
            if getattr(sock, "bl_idname", "") in ("NodeSocketTaskExec", "NodeSocketVirtual"):
                continue
            if not getattr(sock, "enabled", True):
                continue
            if not sock.is_linked and hasattr(sock, "default_value"):
                try:
                    unlinked_defaults[sock.identifier] = canonicalize_for_hash(sock.default_value_multi if sock.type == 'MENU' and sock.is_multi_selection else sock.default_value)
                except Exception:
                    pass

        extra: dict[str, Any] = {}
        ref_tree = getattr(node, "node_tree", None)
        if ref_tree is not None:
            extra["node_tree"] = ref_tree.name
        if node.mute:
            extra["mute"] = True
        rna_props = _node_rna_props_signature(node)
        if rna_props:
            extra["rna_props"] = rna_props

        # Links within the zone originating from this node.
        out_links: list[tuple[str, str, str]] = []
        for out_sock in node.outputs:
            for link in out_sock.links:
                if not link.is_muted and link.is_valid and link.to_node and link.to_socket:
                    out_links.append((out_sock.identifier, link.to_node.name, link.to_socket.identifier))
        out_links.sort()

        entries.append({
            "idname": node.bl_idname,
            "name": node.name,
            "defaults": unlinked_defaults,
            "links": out_links,
            "extra": extra,
        })
    return entries


def compute_work_item_hash(
    zone_graph_sig: list[dict[str, Any]],
    work_item_payload: dict[str, Any],
    border_inputs: dict[str, Any],
) -> str:
    payload = {
        "zone_graph": zone_graph_sig,
        "work_item": canonicalize_for_hash(work_item_payload),
        "border_inputs": canonicalize_for_hash(border_inputs),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _manifest_path(cache_dir: str, zone_name: str, hash_hex: str) -> str:
    return os.path.join(cache_dir, f"{_safe_name(zone_name)}_{hash_hex}.json")


def check_cache_hit(
    cache_dir: str,
    zone_name: str,
    hash_hex: str,
    expected_output_path: str = "",
) -> dict[str, Any] | None:
    """Return deserialized manifest dict on a valid cache hit, else None."""
    mpath = _manifest_path(cache_dir, zone_name, hash_hex)
    if not os.path.isfile(mpath):
        return None
    try:
        with open(mpath, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception:
        return None

    if not manifest.get("restorable", False):
        return None

    check_path = (expected_output_path or manifest.get("cache_output_path") or "").strip()
    if check_path:
        abs_check = resolve_blend_path(check_path)
        if not os.path.exists(abs_check):
            return None

    raw_captured = manifest.get("captured_outputs") or {}
    if not is_cache_restorable(raw_captured):
        return None
    raw_mod_vars = manifest.get("modified_variables") or {}
    if not is_cache_restorable(raw_mod_vars):
        return None

    captured = {
        str(k): deserialize_value(v, allow_id_lookup=False)
        for k, v in raw_captured.items()
    }
    return {
        "cache_output_path": check_path,
        "captured_outputs": captured,
        "modified_variables": raw_mod_vars,
        "output_preview": str(manifest.get("output_preview") or ""),
    }


def write_cache_manifest(
    cache_dir: str,
    zone_name: str,
    hash_hex: str,
    *,
    cache_output_path: str,
    captured_outputs: dict[str, Any] | None = None,
    modified_variables: dict[str, Any] | None = None,
    output_preview: str = "",
) -> bool:
    """Atomically write a work-item cache manifest if outputs/deltas are JSON-restorable."""
    cap = captured_outputs or {}
    mod_vars = modified_variables or {}
    if not is_cache_restorable(cap) or not is_cache_restorable(mod_vars):
        return False

    os.makedirs(cache_dir, exist_ok=True)
    mpath = _manifest_path(cache_dir, zone_name, hash_hex)
    tmp_path = f"{mpath}.{os.getpid()}.tmp"
    payload = {
        "version": 2,
        "zone_name": zone_name,
        "hash": hash_hex,
        "restorable": True,
        "cache_output_path": str(cache_output_path or ""),
        "captured_outputs": {str(k): serialize_value(v) for k, v in cap.items()},
        "modified_variables": mod_vars,
        "output_preview": str(output_preview or ""),
    }
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True, indent=2)
        os.replace(tmp_path, mpath)
        return True
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False


def invalidate_node_cache(ntree, node) -> int:
    """Invalidate only manifests of loops affected by this node, preserving outputs."""
    from pathlib import Path
    from . import scheduler
    affected = set()
    invalidated = {node.name}
    for loop_node in ntree.nodes:
        if loop_node.bl_idname not in scheduler._BATCH_LOOP_IDNAMES:
            continue
        body, _border = scheduler._collect_loop_body_nodes(ntree, loop_node)
        # Include all upstream dependencies of the loop, even external pure inputs.
        dependencies = set(body)
        queue = [ntree.nodes.get(n) for n in body]
        while queue:
            current = queue.pop()
            if current is None:
                continue
            for sock in current.inputs:
                if scheduler._is_exec_socket(sock):
                    continue
                for link in scheduler._iter_valid_links(sock.links):
                    if link.from_node.name not in dependencies:
                        dependencies.add(link.from_node.name)
                        queue.append(link.from_node)
        if node.name in dependencies:
            affected.add(loop_node.name)
            invalidated.update(body)
    queue = [ntree.nodes.get(name) for name in invalidated]
    while queue:
        current = queue.pop()
        if current is None:
            continue
        for sock in current.outputs:
            for link in scheduler._iter_valid_links(sock.links):
                if link.to_node.name not in invalidated:
                    invalidated.add(link.to_node.name)
                    queue.append(link.to_node)
    directory = Path(get_cache_dir(ntree)).resolve()
    removed = 0
    if directory.is_dir():
        for entry in directory.glob("*.json"):
            if entry.resolve().parent != directory:
                continue
            try:
                manifest = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            owner = manifest.get("zone_name")
            matches = owner in affected if owner else any(
                re.fullmatch(re.escape(_safe_name(name)) + r"_[0-9a-f]{64}\.json", entry.name)
                for name in affected)
            if matches:
                entry.unlink()
                removed += 1
    session = scheduler.get_session(ntree)
    if session:
        # Preserve unrelated upstream results, but never resurrect dirtied outputs.
        saved = deserialize_value(session.capture_resume_state())
        for values in (saved.get("actions", {}), saved.get("pure", {}),
                       session.root_frame.action_outputs, session.root_frame.pure_cache):
            for name in invalidated:
                values.pop(name, None)
        session.resume_state = serialize_value(saved)
    snapshots = scheduler._SNAPSHOTS.get(ntree.name, {})
    for name in invalidated:
        snapshots.pop(name, None)
        target = ntree.nodes.get(name)
        if target:
            scheduler._set_node_runtime(target, status='IDLE', elapsed_ms=-1.0, message="")
            if target.bl_idname in scheduler._BATCH_LOOP_IDNAMES:
                target.task_work_items = ""
    scheduler.tag_node_editors_redraw()
    return removed
