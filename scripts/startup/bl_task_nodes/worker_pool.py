# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Non-blocking subprocess worker pool for Task Node Editor PARALLEL_SUBPROCESS Loops."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from typing import Any

import bpy

from . import cache
from .executors import TaskExecutionError

_WORKER_ENTRY_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_entry.py")


@dataclass
class _RunningWorker:
    item_index: int
    proc: subprocess.Popen
    job_path: str
    result_path: str
    log_path: str
    cache_output_path: str
    start_time: float


class ParallelLoopPool:
    """Manages disk-cache pre-check, snapshot .blend, and concurrent `blender -b` workers."""

    def __init__(
        self,
        *,
        session,
        frame,
        loop_node_name: str,
        work_items: list[dict[str, Any]],
        outer_border_values: dict[str, dict[str, Any]],
        initial_variables: dict[str, Any],
        loop_graph_sig: list[dict[str, Any]],
        cache_dir: str,
        cache_mode: str,
        error_policy: str,
        max_workers: int,
        pre_resolve_cache_path_fn=None,
    ) -> None:
        self.session = session
        self.frame = frame
        self.tree_name: str = frame.tree_name
        self.loop_node_name: str = loop_node_name
        self.work_items: list[dict[str, Any]] = work_items
        self.outer_border_values: dict[str, dict[str, Any]] = outer_border_values
        self.initial_variables: dict[str, Any] = dict(initial_variables)
        self.loop_graph_sig = loop_graph_sig
        self.cache_dir: str = cache_dir
        self.cache_mode: str = cache_mode
        self.error_policy: str = error_policy
        self.max_workers: int = max(1, int(max_workers or 1))
        self._pre_resolve_cache_path_fn = pre_resolve_cache_path_fn

        self.item_count: int = len(work_items)
        self.item_hashes: dict[int, str] = {}
        self.item_cache_paths: dict[int, str] = {}
        self.results: dict[int, dict[str, Any]] = {}
        self.pending_indices: list[int] = []
        self.running: list[_RunningWorker] = []

        self.work_dir: str = ""
        self.snapshot_blend: str = ""
        self.done: bool = False
        self.aborted_error: str = ""
        self._serialized_border: dict[str, dict[str, Any]] = {}
        self._serialized_vars: dict[str, Any] = {}
        self._cleaned: bool = False

    def prepare(self) -> None:
        """Pre-check disk cache for all items; snapshot .blend only if uncached work remains."""
        for idx, item in enumerate(self.work_items):
            item_hash = ""
            expected_path = ""
            if self._pre_resolve_cache_path_fn is not None:
                expected_path = self._pre_resolve_cache_path_fn(item["loop_outputs"])
            self.item_cache_paths[idx] = expected_path

            if self.cache_mode == "HASH_OUTPUT":
                item_hash = cache.compute_work_item_hash(
                    self.loop_graph_sig,
                    item["loop_outputs"],
                    self.outer_border_values,
                )
                self.item_hashes[idx] = item_hash
                hit = cache.check_cache_hit(
                    self.cache_dir,
                    self.loop_node_name,
                    item_hash,
                    expected_output_path=expected_path,
                )
                if hit is not None:
                    self.results[idx] = {
                        "status": "CACHED",
                        "elapsed_ms": 0.0,
                        "error": "",
                        "cache_output_path": hit["cache_output_path"],
                        "modified_variables": hit.get("modified_variables") or {},
                        "output_preview": hit["output_preview"],
                    }
                    self.session.update_loop_work_item(
                        self.tree_name,
                        self.loop_node_name,
                        idx,
                        status="CACHED",
                        elapsed_ms=0.0,
                        output_preview=hit["output_preview"],
                        error="",
                    )
                    self.session.record_loop_item_cached_snapshot(
                        self.tree_name,
                        self.loop_node_name,
                        idx,
                        item["loop_outputs"],
                    )
                    continue
            self.pending_indices.append(idx)

        if not self.pending_indices:
            self.done = True
            return

        # Pre-serialize outer border values & initial Tree Variables once for all jobs.
        self._serialized_border = {
            node_name: {
                sid: cache.serialize_value(val) for sid, val in sock_map.items()
            }
            for node_name, sock_map in self.outer_border_values.items()
        }
        self._serialized_vars = {
            k: cache.serialize_value(v) for k, v in self.initial_variables.items()
        }

        os.makedirs(self.cache_dir, exist_ok=True)
        self.work_dir = os.path.join(self.cache_dir, f"_parallel_{uuid.uuid4().hex[:12]}")
        os.makedirs(self.work_dir, exist_ok=True)
        self.snapshot_blend = os.path.join(self.work_dir, "snapshot.blend")

        res = bpy.ops.wm.save_as_mainfile(
            'EXEC_DEFAULT',
            False,
            filepath=self.snapshot_blend,
            copy=True,
            compress=False,
        )
        if "FINISHED" not in res or not os.path.isfile(self.snapshot_blend):
            self.cleanup()
            raise TaskExecutionError(
                f"Failed to save temporary snapshot .blend for parallel loop: {res}"
            )

        # Immediately launch initial batch up to max_workers.
        self._launch_available()

    def _launch_available(self) -> None:
        blender_exe = bpy.app.binary_path
        while len(self.running) < self.max_workers and self.pending_indices and not self.aborted_error:
            idx = self.pending_indices.pop(0)
            item = self.work_items[idx]
            job_path = os.path.join(self.work_dir, f"job_{idx}.json")
            result_path = os.path.join(self.work_dir, f"result_{idx}.json")
            log_path = os.path.join(self.work_dir, f"worker_{idx}.log")
            expected_path = self.item_cache_paths.get(idx, "")

            job_payload = {
                "tree_name": self.tree_name,
                "loop_node_name": self.loop_node_name,
                "item_index": idx,
                "item_count": self.item_count,
                "item_label": item["label"],
                "source_blend_filepath": cache.get_source_blend_filepath(),
                "cache_output_path": expected_path,
                "loop_node_outputs": {
                    k: cache.serialize_value(v)
                    for k, v in item["loop_outputs"].items()
                },
                "outer_border_values": self._serialized_border,
                "initial_variables": self._serialized_vars,
            }
            with open(job_path, "w", encoding="utf-8") as fh:
                json.dump(job_payload, fh)

            cmd = [
                blender_exe,
                "--background",
                self.snapshot_blend,
                "--python",
                _WORKER_ENTRY_PY,
                "--",
                job_path,
                result_path,
            ]
            # Redirect stdout/stderr to a log file instead of subprocess.PIPE to avoid
            # Windows pipe-buffer deadlocks when workers emit verbose output (>4 KB).
            with open(log_path, "w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            self.running.append(
                _RunningWorker(
                    item_index=idx,
                    proc=proc,
                    job_path=job_path,
                    result_path=result_path,
                    log_path=log_path,
                    cache_output_path=expected_path,
                    start_time=time.perf_counter(),
                )
            )
            self.session.update_loop_work_item(
                self.tree_name,
                self.loop_node_name,
                idx,
                status="RUNNING",
            )

    def _harvest_worker(self, worker: _RunningWorker) -> None:
        idx = worker.item_index
        try:
            worker.proc.wait(timeout=1.0)
        except Exception:
            pass

        elapsed_ms = (time.perf_counter() - worker.start_time) * 1000.0
        data: dict[str, Any] | None = None
        if os.path.isfile(worker.result_path):
            try:
                with open(worker.result_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                data = None

        if data is None:
            rc = worker.proc.returncode
            tail = ""
            if worker.log_path and os.path.isfile(worker.log_path):
                try:
                    with open(worker.log_path, "r", encoding="utf-8", errors="replace") as fh:
                        lines = fh.read().strip().splitlines()
                    if lines:
                        tail = lines[-1][:240]
                except Exception:
                    pass
            err_msg = f"Subprocess worker #{idx} exited with code {rc}"
            if tail:
                err_msg = f"{err_msg}: {tail}"
            data = {
                "status": "FAILED",
                "elapsed_ms": elapsed_ms,
                "error": err_msg,
                "cache_output_path": "",
                "modified_variables": {},
                "output_preview": "",
                "node_snapshots": {},
                "logs": [
                    {
                        "level": "ERROR",
                        "tree_name": self.tree_name,
                        "node_name": self.loop_node_name,
                        "message": err_msg,
                    }
                ],
            }

        status = str(data.get("status") or "FAILED")
        item_elapsed = float(data.get("elapsed_ms", elapsed_ms))
        error = str(data.get("error") or "")
        cache_out_path = str(data.get("cache_output_path") or worker.cache_output_path or "")
        output_preview = str(data.get("output_preview") or cache_out_path or "")
        modified_vars = data.get("modified_variables") or {}

        self.results[idx] = {
            "status": status,
            "elapsed_ms": item_elapsed,
            "error": error,
            "cache_output_path": cache_out_path,
            "modified_variables": modified_vars,
            "output_preview": output_preview,
        }

        # Merge worker logs & per-item node snapshots into main session.
        for entry in data.get("logs") or []:
            self.session.add_log(
                level=str(entry.get("level") or "INFO"),
                tree_name=str(entry.get("tree_name") or self.tree_name),
                node_name=str(entry.get("node_name") or self.loop_node_name),
                message=str(entry.get("message") or ""),
                work_item=idx,
            )

        for node_name, snap in (data.get("node_snapshots") or {}).items():
            self.session.store_external_snapshot(self.tree_name, str(node_name), snap, work_item=idx)

        self.session.update_loop_work_item(
            self.tree_name,
            self.loop_node_name,
            idx,
            status=status,
            elapsed_ms=item_elapsed,
            output_preview=output_preview,
            error=error,
        )

        # Write disk cache manifest on success when HASH_OUTPUT enabled.
        if status == "DONE" and self.cache_mode == "HASH_OUTPUT" and idx in self.item_hashes:
            cache.write_cache_manifest(
                self.cache_dir,
                self.loop_node_name,
                self.item_hashes[idx],
                cache_output_path=cache_out_path,
                modified_variables=modified_vars,
                output_preview=output_preview,
            )

        if status == "FAILED" and self.error_policy == "ABORT":
            self.aborted_error = error or f"Work item #{idx} failed"
            self.abort()

    def poll_once(self) -> bool:
        """Poll active workers non-blockingly. Returns True when pool is completely done."""
        if self.done:
            return True

        still_running: list[_RunningWorker] = []
        finished: list[_RunningWorker] = []
        for worker in self.running:
            if worker.proc.poll() is not None:
                finished.append(worker)
            else:
                still_running.append(worker)
        self.running = still_running

        for worker in finished:
            self._harvest_worker(worker)
            if self.aborted_error:
                break

        if not self.aborted_error:
            self._launch_available()

        if not self.running and (not self.pending_indices or self.aborted_error):
            self.done = True
            self.cleanup()
            return True

        return False

    def abort(self) -> None:
        """Kill all running child processes immediately and clean up temp directory."""
        self.pending_indices.clear()
        for worker in self.running:
            try:
                worker.proc.kill()
            except Exception:
                pass
            try:
                worker.proc.wait(timeout=2.0)
            except Exception:
                pass
        self.running.clear()
        self.done = True
        self.cleanup()

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        if self.work_dir and os.path.isdir(self.work_dir):
            shutil.rmtree(self.work_dir, ignore_errors=True)


# Backward-compatible alias
ParallelZonePool = ParallelLoopPool
