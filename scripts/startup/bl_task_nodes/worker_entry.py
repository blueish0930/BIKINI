# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Headless subprocess worker entry point for Task Node Editor PARALLEL_SUBPROCESS Loops.

Invoked as:
    blender --background <snapshot.blend> --python worker_entry.py -- <job.json> <result.json>
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback


def _atomic_write_json(path: str, data: dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def _main() -> int:
    if "--" not in sys.argv:
        sys.stderr.write("worker_entry.py: missing '-- <job.json> <result.json>' arguments\n")
        return 2

    idx = sys.argv.index("--")
    args = sys.argv[idx + 1:]
    if len(args) < 2:
        sys.stderr.write("worker_entry.py: expected <job.json> <result.json>\n")
        return 2

    job_path, result_path = args[0], args[1]

    # Ensure scripts/startup is on sys.path so `bl_task_nodes` imports cleanly.
    startup_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if startup_dir not in sys.path:
        sys.path.insert(0, startup_dir)

    t0 = time.perf_counter()
    try:
        import bpy
        from bl_task_nodes import cache, scheduler

        with open(job_path, "r", encoding="utf-8") as fh:
            job = json.load(fh)

        os.environ["BIKINI_TASK_SOURCE_BLEND_FILE"] = str(job.get("source_blend_filepath") or "")

        tree_name = str(job["tree_name"])
        loop_node_name = str(job["loop_node_name"])
        item_index = int(job["item_index"])
        item_label = str(job.get("item_label") or f"#{item_index}")
        cache_output_path = str(job.get("cache_output_path") or "")

        ntree = bpy.data.node_groups.get(tree_name)
        if ntree is None:
            raise RuntimeError(f"TaskNodeTree '{tree_name}' not found in snapshot .blend")

        raw_loop_out = job.get("loop_node_outputs") or {}
        loop_node_outputs = {
            str(k): cache.deserialize_value(v, allow_id_lookup=True)
            for k, v in raw_loop_out.items()
        }

        raw_border = job.get("outer_border_values") or {}
        outer_border_values: dict[str, dict[str, object]] = {}
        for node_name, sock_map in raw_border.items():
            outer_border_values[str(node_name)] = {
                str(sid): cache.deserialize_value(val, allow_id_lookup=True)
                for sid, val in sock_map.items()
            }

        raw_vars = job.get("initial_variables") or {}
        initial_variables = {
            str(k): cache.deserialize_value(v, allow_id_lookup=True)
            for k, v in raw_vars.items()
        }

        res = scheduler.run_loop_body_item_sync(
            ntree,
            loop_node_name=loop_node_name,
            item_index=item_index,
            item_label=item_label,
            loop_node_outputs=loop_node_outputs,
            outer_border_values=outer_border_values,
            initial_variables=initial_variables,
            cache_output_path=cache_output_path,
        )

        modified_vars = res.get("modified_variables") or {}
        payload = {
            "status": str(res.get("status") or "FAILED"),
            "elapsed_ms": float(res.get("elapsed_ms") or ((time.perf_counter() - t0) * 1000.0)),
            "error": str(res.get("error") or ""),
            "cache_output_path": str(res.get("cache_output_path") or cache_output_path),
            "modified_variables": modified_vars,
            "output_preview": str(res.get("output_preview") or ""),
            "node_snapshots": res.get("node_snapshots") or {},
            "logs": res.get("logs") or [],
        }
        _atomic_write_json(result_path, payload)
        return 0
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err_msg = f"{exc}\n{traceback.format_exc()}"
        _atomic_write_json(
            result_path,
            {
                "status": "FAILED",
                "elapsed_ms": elapsed_ms,
                "error": str(exc) or type(exc).__name__,
                "cache_output_path": "",
                "modified_variables": {},
                "output_preview": "",
                "node_snapshots": {},
                "logs": [
                    {
                        "level": "ERROR",
                        "tree_name": "",
                        "node_name": "",
                        "message": err_msg[:500],
                    }
                ],
            },
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(_main())
