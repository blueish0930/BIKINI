# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Explicit opt-in background Task runner; ordinary file loads never execute tasks."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

import bpy
from . import cache, scheduler

_executed = False


def _requested_file():
    args = sys.argv[:sys.argv.index('--')] if '--' in sys.argv else sys.argv[:sys.argv.index('--task-tree')]
    files = [arg for arg in args if arg.lower().endswith(('.blend', '.blend1', '.blend2'))]
    return files[-1] if files else None


def coerce_override(variable, raw):
    if getattr(variable, 'structure_type', 'SINGLE') == 'LIST':
        values = json.loads(raw)
        if not isinstance(values, list):
            raise ValueError(f"{variable.name}: expected a JSON array")
        return [_coerce_single(variable, json.dumps(v) if variable.variable_type in {'VECTOR', 'RGBA', 'BUNDLE'}
            else ('true' if v else 'false') if isinstance(v, bool)
            else 'null' if v is None else str(v)) for v in values]
    return _coerce_single(variable, raw)


def _coerce_single(variable, raw):
    kind = variable.variable_type
    if kind in {'STRING', 'FILEPATH'}:
        return raw
    if kind == 'BOOLEAN':
        if raw.lower() not in {'true', 'false', '1', '0', 'yes', 'no'}:
            raise ValueError(f"{variable.name}: expected a boolean")
        return raw.lower() in {'true', '1', 'yes'}
    if kind == 'INT':
        return int(raw)
    if kind == 'FLOAT':
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{variable.name}: expected a finite number")
        return value
    if kind in {'VECTOR', 'RGBA'}:
        values = json.loads(raw) if raw.lstrip().startswith('[') else raw.split(',')
        size = 3 if kind == 'VECTOR' else 4
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"{variable.name}: expected {size} components")
        values = tuple(float(v) for v in values)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"{variable.name}: expected finite components")
        return values
    if kind == 'BUNDLE':
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"{variable.name}: expected a JSON object")
        return value
    collection = {'OBJECT': 'objects', 'COLLECTION': 'collections',
                  'MATERIAL': 'materials', 'IMAGE': 'images'}.get(kind)
    if collection:
        if raw.lower() == 'null':
            return None
        value = getattr(bpy.data, collection).get(raw)
        if value is None:
            raise ValueError(f"{variable.name}: {kind} datablock '{raw}' not found")
        return value
    raise ValueError(f"Unsupported variable type: {kind}")


def run_cli(arguments):
    """Run once and return an exit code. Also useful to embedded callers/tests."""
    report = dict(tree='', status='FAILED', elapsed_ms=0.0, completed=0, total=0,
                  error='', variables={}, nodes={}, logs=[])
    report_path = None
    # Recover a requested report destination even on an argparse failure.
    if '--task-report' in arguments:
        index = arguments.index('--task-report') + 1
        if index < len(arguments):
            report_path = arguments[index]
    try:
        parser = argparse.ArgumentParser(prog='Blender Task Runner', exit_on_error=False)
        parser.add_argument('--task-tree', required=True)
        parser.add_argument('--task-input', action='append', default=[])
        parser.add_argument('--task-var', action='append', default=[])
        parser.add_argument('--task-report')
        args = parser.parse_args(arguments)
        report['tree'] = args.task_tree
        tree = bpy.data.node_groups.get(args.task_tree)
        if tree is None or tree.bl_idname != 'TaskNodeTree':
            raise ValueError(f"Task Node Tree '{args.task_tree}' not found")
        from . import runner_inputs
        group_input_items = {
            s.name: s for s in runner_inputs.get_tree_input_sockets(tree)
        }
        group_input_by_id = {
            s.identifier: s for s in runner_inputs.get_tree_input_sockets(tree)
        }
        declarations = {v.name: v for v in tree.task_variables}
        input_overrides = {}
        overrides = {}
        for assignment in args.task_input:
            key, separator, raw = assignment.partition('=')
            sock_item = group_input_items.get(key) or group_input_by_id.get(key)
            if not separator or sock_item is None:
                raise ValueError(f"Unknown Task Group Input or invalid assignment: {assignment}")
            input_overrides[sock_item.identifier] = runner_inputs.coerce_cli_input(sock_item, raw)
        for assignment in args.task_var:
            key, separator, raw = assignment.partition('=')
            if not separator:
                raise ValueError(f"Invalid assignment: {assignment}")
            sock_item = group_input_items.get(key) or group_input_by_id.get(key)
            if sock_item is not None:
                input_overrides[sock_item.identifier] = runner_inputs.coerce_cli_input(sock_item, raw)
            elif key in declarations:
                overrides[key] = coerce_override(declarations[key], raw)
            else:
                raise ValueError(f"Unknown Task input/variable or invalid assignment: {assignment}")
        session = scheduler.run_sync(
            tree,
            respect_breakpoints=False,
            variable_overrides=overrides,
            input_overrides=input_overrides,
        )
        report.update(status=session.status, elapsed_ms=session.elapsed_ms,
                      completed=session.completed, total=session.total, error=session.error,
                      variables={k: cache.serialize_value(v) for k, v in session.final_variables.items()},
                      nodes=session.snapshots, logs=session.logs)
    except (Exception, SystemExit) as exc:
        report['error'] = str(exc)
    if report_path:
        try:
            destination = Path(cache.resolve_blend_path(report_path))
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.tmp')
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(destination)
        except Exception as exc:
            report.update(status='FAILED', error=f"Cannot write Task report: {exc}")
    print('TASK_REPORT ' + json.dumps(report, ensure_ascii=True), flush=True)
    return 0 if report['status'] == 'DONE' else 1


def maybe_run_from_cli(*_args):
    global _executed
    if _executed or not bpy.app.background or '--task-tree' not in sys.argv:
        return None
    requested = _requested_file()
    if requested and (not bpy.data.filepath or
        os.path.normcase(os.path.abspath(bpy.data.filepath)) != os.path.normcase(os.path.abspath(requested))):
        # load_post can fire for the startup file before Blender processes its
        # command-line .blend argument. Wait for the explicitly requested file.
        return 0.05
    _executed = True
    arguments = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[sys.argv.index('--task-tree'):]
    code = run_cli(arguments)
    # Blender catches SystemExit in load handlers and may skip timers when exiting
    # --background. Reports are flushed before exiting with the job's actual code.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


@bpy.app.handlers.persistent
def _on_load_post(*_args):
    maybe_run_from_cli()


def register():
    if bpy.app.background and '--task-tree' in sys.argv:
        if _on_load_post not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_on_load_post)
        if not bpy.app.timers.is_registered(maybe_run_from_cli):
            bpy.app.timers.register(maybe_run_from_cli, first_interval=0.05)
        if _requested_file() is None:
            # Without a file there is no load_post and background mode can quit
            # before timers fire. Still report missing trees and return failure.
            maybe_run_from_cli()


def unregister():
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if bpy.app.timers.is_registered(maybe_run_from_cli):
        bpy.app.timers.unregister(maybe_run_from_cli)
