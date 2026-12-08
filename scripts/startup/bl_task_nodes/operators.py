# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Blender operators for running, debugging, zones, and inspecting TaskNodeTree graphs."""

from __future__ import annotations

import bpy
from bpy.props import EnumProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy.types import Operator

from . import cache, scheduler


def _get_active_task_tree(context, tree_name=""):
    if tree_name:
        tree = bpy.data.node_groups.get(tree_name)
        return tree if tree and tree.bl_idname == "TaskNodeTree" else None
    if getattr(getattr(context, "space_data", None), "type", "") == 'VIEW_3D':
        runner = getattr(context.scene, "task_runner_tree", None)
        if runner:
            return runner
    space = getattr(context, "space_data", None)
    if space is not None and getattr(space, "type", "") == 'NODE_EDITOR':
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        if tree is not None and getattr(tree, "bl_idname", "") == "TaskNodeTree":
            return tree
    state = scheduler.get_state()
    if state.get("tree_name"):
        tree = bpy.data.node_groups.get(state["tree_name"])
        if tree is not None and getattr(tree, "bl_idname", "") == "TaskNodeTree":
            return tree
    for tree in bpy.data.node_groups:
        if getattr(tree, "bl_idname", "") == "TaskNodeTree":
            return tree
    return None


def _is_task_editor_context(context) -> bool:
    space = getattr(context, "space_data", None)
    if space is not None and getattr(space, "type", "") == 'NODE_EDITOR':
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        return tree is not None and getattr(tree, "bl_idname", "") == "TaskNodeTree"
    return _get_active_task_tree(context) is not None


class _TaskModalRunnerMixin:
    """Shared WM Modal Timer runner for interactive non-blocking execution."""

    _timer = None
    _session: scheduler.TaskSession | None = None

    def _start_modal(self, context, session: scheduler.TaskSession):
        if bpy.app.background or context.window is None or context.window_manager is None:
            session.run_to_pause_or_done()
            return {'FINISHED'}

        wm = context.window_manager
        self._session = session
        session.is_modal_active = True
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        scheduler.tag_node_editors_redraw()
        return {'RUNNING_MODAL'}

    def _cleanup_modal(self, context) -> None:
        if self._timer is not None and context.window_manager is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._session is not None:
            self._session.is_modal_active = False
        scheduler.tag_node_editors_redraw()

    def modal(self, context, event):
        session = self._session
        if session is None or not session.is_modal_active:
            self._cleanup_modal(context)
            return {'FINISHED'}

        if event.type == 'ESC':
            session.stop()
            self._cleanup_modal(context)
            return {'CANCELLED'}

        if event.type == 'TIMER':
            status = session.tick()
            if status in ("PAUSED", "DONE", "FAILED", "STOPPED"):
                self._cleanup_modal(context)
                return {'FINISHED'}

        return {'PASS_THROUGH'}


class NODE_OT_task_run(_TaskModalRunnerMixin, Operator):
    """Run the active Task Node Tree from its Start node(s)"""

    bl_idname = "node.task_run"
    bl_label = "Run Task Graph"
    bl_options = {'REGISTER'}

    tree_name: StringProperty(name="Task Tree", description="Task Node Tree to run or stop", default="")

    start_node: StringProperty(
        name="Start Node",
        description="Optional specific node name to start execution from",
        default="",
    )

    @classmethod
    def poll(cls, context):
        return any(t.bl_idname == "TaskNodeTree" for t in bpy.data.node_groups)

    def invoke(self, context, _event):
        ntree = _get_active_task_tree(context, self.tree_name)
        if ntree is None:
            self.report({'ERROR'}, "No active TaskNodeTree")
            return {'CANCELLED'}
        from . import event_tick
        if not self.start_node and event_tick.arm_for_run(ntree):
            if not any(n.bl_idname in {'NodeGroupInput','TaskNodeStart'} for n in ntree.nodes):
                return {'FINISHED'}
        session = scheduler.start_session(
            ntree,
            start_node=self.start_node,
            respect_breakpoints=True,
            push_undo=True,
        )
        return self._start_modal(context, session)

    def execute(self, context):
        ntree = _get_active_task_tree(context, self.tree_name)
        if ntree is None:
            self.report({'ERROR'}, "No active TaskNodeTree")
            return {'CANCELLED'}
        from . import event_tick
        if not self.start_node and event_tick.arm_for_run(ntree):
            if not any(n.bl_idname in {'NodeGroupInput','TaskNodeStart'} for n in ntree.nodes):
                return {'FINISHED'}
        session = scheduler.run_sync(
            ntree,
            start_node=self.start_node,
            respect_breakpoints=True,
        )
        if session.status == "FAILED":
            self.report({'ERROR'}, session.error or "Task graph execution failed")
        return {'FINISHED'}


class NODE_OT_task_run_to_selected(_TaskModalRunnerMixin, Operator):
    """Run the Task Node Tree and pause before executing the active/selected node"""

    bl_idname = "node.task_run_to_selected"
    bl_label = "Run To Selected"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return False
        active = ntree.nodes.active
        if active is not None:
            return True
        return any(n.select for n in ntree.nodes)

    def _target_node_name(self, ntree) -> str:
        active = ntree.nodes.active
        if active is not None and active.select:
            return active.name
        for node in ntree.nodes:
            if node.select:
                return node.name
        return active.name if active is not None else ""

    def invoke(self, context, _event):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}
        target = self._target_node_name(ntree)
        if not target:
            self.report({'WARNING'}, "No selected node to run to")
            return {'CANCELLED'}
        session = scheduler.start_session(
            ntree,
            stop_before=target,
            respect_breakpoints=True,
            push_undo=True,
        )
        return self._start_modal(context, session)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}
        target = self._target_node_name(ntree)
        if not target:
            self.report({'WARNING'}, "No selected node to run to")
            return {'CANCELLED'}
        scheduler.run_sync(
            ntree,
            stop_before=target,
            respect_breakpoints=True,
        )
        return {'FINISHED'}


class NODE_OT_task_step(Operator):
    """Step forward by one Task node (or start paused at the first node)"""

    bl_idname = "node.task_step"
    bl_label = "Step Task"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}
        session = scheduler.get_session(ntree)
        if session is None or session.status in ("IDLE", "DONE", "FAILED", "STOPPED"):
            session = scheduler.start_session(
                ntree,
                respect_breakpoints=True,
                step_once=True,
                push_undo=True,
            )
            session.run_to_pause_or_done()
        elif session.status == "PAUSED":
            session.step()
        else:
            self.report({'WARNING'}, "Task graph is already running")
            return {'CANCELLED'}
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_continue(_TaskModalRunnerMixin, Operator):
    """Continue execution of a paused Task Node Tree until next breakpoint or completion"""

    bl_idname = "node.task_continue"
    bl_label = "Continue Task"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return False
        session = scheduler.get_session(ntree)
        return session is not None and session.status == "PAUSED"

    def invoke(self, context, _event):
        ntree = _get_active_task_tree(context)
        session = scheduler.get_session(ntree) if ntree is not None else None
        if session is None or session.status != "PAUSED":
            return {'CANCELLED'}
        session.status = "RUNNING"
        return self._start_modal(context, session)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        session = scheduler.get_session(ntree) if ntree is not None else None
        if session is None or session.status != "PAUSED":
            return {'CANCELLED'}
        session.resume()
        return {'FINISHED'}


class NODE_OT_task_stop(Operator):
    """Stop active or paused Task Node Tree execution"""

    bl_idname = "node.task_stop"
    bl_label = "Stop Task"
    bl_options = {'REGISTER'}

    tree_name: StringProperty(name="Task Tree", description="Task Node Tree to run or stop", default="")

    @classmethod
    def poll(cls, context):
        return (any(s.status in {"RUNNING", "PAUSED"} for s in scheduler._SESSIONS.values()) or
                any(getattr(t, "task_tick_enabled", False) or getattr(t, "task_hooks_enabled", False)
                    for t in bpy.data.node_groups))

    def execute(self, context):
        ntree = _get_active_task_tree(context, self.tree_name)
        session = scheduler.get_session(ntree) if ntree is not None else None
        if ntree is not None and (ntree.task_tick_enabled or ntree.task_hooks_enabled):
            from . import event_tick
            event_tick.enable(ntree, False)
            event_tick.enable_hooks(ntree, False)
            if session is None or session.status not in {'RUNNING','PAUSED'}:
                return {'FINISHED'}
        if session is None or session.status not in {"RUNNING", "PAUSED"}:
            return {'CANCELLED'}
        session.stop()
        return {'FINISHED'}


class NODE_OT_task_toggle_breakpoint(Operator):
    """Toggle breakpoint on selected (or active) Task nodes"""

    bl_idname = "node.task_toggle_breakpoint"
    bl_label = "Toggle Breakpoint"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}

        targets = [
            n for n in ntree.nodes
            if n.select and hasattr(n, "task_breakpoint")
        ]
        if not targets:
            active = ntree.nodes.active
            if active is not None and hasattr(active, "task_breakpoint"):
                targets = [active]

        if not targets:
            return {'CANCELLED'}

        new_val = not all(bool(n.task_breakpoint) for n in targets)
        for node in targets:
            node.task_breakpoint = new_val

        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_clear_cache(Operator):
    """Clear Task execution state, disk hash cache, timing badges, snapshots, and logs"""

    bl_idname = "node.task_clear_cache"
    bl_label = "Clear Task Cache"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        scheduler.clear_state(ntree)
        return {'FINISHED'}


class NODE_OT_task_focus_log_node(Operator):
    """Select and focus the node referenced by a Task log entry"""

    bl_idname = "node.task_focus_log_node"
    bl_label = "Focus Log Node"
    bl_options = {'INTERNAL'}

    tree_name: StringProperty(
        name="Tree Name",
        description="Name of the Task node tree",
        default="",
    )
    node_name: StringProperty(
        name="Node Name",
        description="Name of the node to focus",
        default="",
    )

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name) if self.tree_name else _get_active_task_tree(context)
        if tree is None:
            return {'CANCELLED'}
        node = tree.nodes.get(self.node_name) if self.node_name else None
        if node is None:
            return {'CANCELLED'}

        for n in tree.nodes:
            n.select = False
        node.select = True
        tree.nodes.active = node

        space = getattr(context, "space_data", None)
        if space is not None and getattr(space, "type", "") == 'NODE_EDITOR':
            try:
                bpy.ops.node.view_selected('EXEC_DEFAULT', False)
            except Exception:
                pass

        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_select_work_item(Operator):
    """Select a loop work item to inspect its per-item snapshots and logs"""

    bl_idname = "node.task_select_work_item"
    bl_label = "Select Work Item"
    bl_options = {'INTERNAL'}

    item_index: IntProperty(
        name="Item Index",
        description="Work item index (-1 for latest)",
        default=-1,
    )
    zone_node: StringProperty(
        name="Loop Node",
        description="Optional loop node name",
        default="",
    )

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}
        scheduler.set_selected_work_item(ntree, self.item_index, zone_node=self.zone_node)
        return {'FINISHED'}


_VARIABLE_TYPE_ITEMS = [
    ("FLOAT", "Float", "Floating-point number variable"),
    ("INT", "Integer", "Integer number variable"),
    ("BOOLEAN", "Boolean", "Boolean true/false variable"),
    ("STRING", "String", "Text string variable"),
    ("FILEPATH", "File Path", "File path string variable"),
    ("VECTOR", "Vector", "3D vector variable"),
    ("RGBA", "Color", "RGBA color variable"),
    ("OBJECT", "Object", "Blender Object datablock variable"),
    ("COLLECTION", "Collection", "Blender Collection datablock variable"),
    ("MATERIAL", "Material", "Blender Material datablock variable"),
    ("IMAGE", "Image", "Blender Image datablock variable"),
    ("BUNDLE", "Bundle", "Key-value bundle dictionary variable"),
]


class NODE_OT_task_variable_add(Operator):
    """Add a new persistent variable to the active Task Node Tree"""

    bl_idname = "node.task_variable_add"
    bl_label = "Add Variable"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty(
        name="Name",
        description="Name for the new variable",
        default="Var",
    )
    variable_type: EnumProperty(
        name="Type",
        description="Data type for the new variable",
        items=_VARIABLE_TYPE_ITEMS,
        default="FLOAT",
    )
    structure_type: EnumProperty(
        name="Structure",
        description="Store a single value or a list in the new variable",
        items=[('SINGLE', 'Single', 'Single value'), ('LIST', 'List', 'List of values')],
        default='SINGLE',
    )

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None or not hasattr(ntree, "task_variables"):
            return {'CANCELLED'}
        variable = ntree.task_variables.new(name=self.name or "Var", variable_type=self.variable_type)
        variable.structure_type = self.structure_type
        ntree.active_task_variable_index = max(0, len(ntree.task_variables) - 1)
        ntree.update_tag()
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_variable_remove(Operator):
    """Remove the active variable from the active Task Node Tree"""

    bl_idname = "node.task_variable_remove"
    bl_label = "Remove Variable"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ntree = _get_active_task_tree(context)
        return ntree is not None and hasattr(ntree, "task_variables") and len(ntree.task_variables) > 0

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None or not hasattr(ntree, "task_variables"):
            return {'CANCELLED'}
        vars_col = ntree.task_variables
        idx = int(getattr(ntree, "active_task_variable_index", -1))
        if not (0 <= idx < len(vars_col)):
            return {'CANCELLED'}
        vars_col.remove(item=vars_col[idx])
        ntree.active_task_variable_index = min(idx, max(0, len(vars_col) - 1))
        ntree.update_tag()
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_variable_move(Operator):
    """Reorder the active variable up or down in the list"""

    bl_idname = "node.task_variable_move"
    bl_label = "Move Variable"
    bl_options = {'REGISTER', 'UNDO'}

    direction: EnumProperty(
        name="Direction",
        description="Direction to move the active variable",
        items=[
            ("UP", "Up", "Move the active variable up"),
            ("DOWN", "Down", "Move the active variable down"),
        ],
        default="UP",
    )

    @classmethod
    def poll(cls, context):
        ntree = _get_active_task_tree(context)
        return ntree is not None and hasattr(ntree, "task_variables") and len(ntree.task_variables) > 1

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None or not hasattr(ntree, "task_variables"):
            return {'CANCELLED'}
        vars_col = ntree.task_variables
        idx = int(getattr(ntree, "active_task_variable_index", -1))
        if not (0 <= idx < len(vars_col)):
            return {'CANCELLED'}
        target = idx - 1 if self.direction == "UP" else idx + 1
        if not (0 <= target < len(vars_col)):
            return {'CANCELLED'}
        vars_col.move(from_index=idx, to_index=target)
        ntree.active_task_variable_index = target
        ntree.update_tag()
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_variable_node(Operator):
    """Create a Get or Set node for the selected tree variable"""

    bl_idname = "node.task_variable_node"
    bl_label = "Get / Set Variable"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(
        name="Action",
        description="Choose whether to create a Get Variable or Set Variable node",
        items=[('GET', 'Get Variable', 'Get Variable'),
               ('SET', 'Set Variable', 'Set Variable')],
    )

    @classmethod
    def poll(cls, context):
        if not _is_task_editor_context(context) or not context.area or context.area.type != 'NODE_EDITOR':
            return False
        tree = _get_active_task_tree(context)
        return tree is not None and 0 <= tree.active_task_variable_index < len(tree.task_variables)

    def _add(self, context, invoke):
        tree = _get_active_task_tree(context)
        variable = tree.task_variables[tree.active_task_variable_index]
        region = next(r for r in context.area.regions if r.type == 'WINDOW')
        with context.temp_override(region=region):
            return bpy.ops.node.add_node(
                'INVOKE_DEFAULT' if invoke else 'EXEC_DEFAULT',
                type='TaskNodeGetVariable' if self.action == 'GET' else 'TaskNodeSetVariable',
                use_transform=invoke,
                settings=[{'name': 'variable_name', 'value': repr(variable.name)}],
            )

    def invoke(self, context, event):
        self._add(context, True)
        return {'FINISHED'}

    def execute(self, context):
        return self._add(context, False)


class NODE_OT_task_variable_drop(Operator):
    """Drop a variable into the graph; Ctrl gets it and Alt sets it"""

    bl_idname = "node.task_variable_drop"
    bl_label = "Get / Set Variable"
    bl_options = {'REGISTER', 'UNDO'}

    variable_name: StringProperty(
        name='Variable',
        description='Name of the tree variable dropped into the graph',
        options={'SKIP_SAVE'},
    )
    tree_name: StringProperty(
        name='Task Tree',
        description='Name of the Task Node Tree receiving the variable node',
        options={'SKIP_SAVE'},
    )
    action: EnumProperty(
        name='Action',
        description='Choose whether to prompt or directly create a Get or Set Variable node',
        items=[
            ('ASK', 'Choose Get / Set', 'Choose Get Variable or Set Variable'),
            ('GET', 'Get Variable', 'Get Variable'),
            ('SET', 'Set Variable', 'Set Variable'),
        ],
        default='ASK',
    )
    location: FloatVectorProperty(
        name='Location',
        description='Canvas position where the dropped variable node will be placed',
        size=2,
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'NODE_EDITOR' and
                _is_task_editor_context(context))

    def execute(self, context):
        tree = _get_active_task_tree(context)
        if (tree is None or tree.name != self.tree_name or not tree.is_editable or
                tree.task_variables.get(self.variable_name) is None or self.action == 'ASK'):
            return {'CANCELLED'}
        result = bpy.ops.node.add_node(
            'EXEC_DEFAULT', type='TaskNodeGetVariable' if self.action == 'GET' else 'TaskNodeSetVariable',
            use_transform=False, settings=[{'name': 'variable_name', 'value': repr(self.variable_name)}])
        if result == {'FINISHED'}:
            tree.nodes.active.location = self.location
        return result

    def invoke(self, context, event):
        region = context.region
        if region is None or region.type != 'WINDOW':
            return {'CANCELLED'}
        context.space_data.cursor_location_from_region(event.mouse_x-region.x, event.mouse_y-region.y)
        self.location = context.space_data.cursor_location
        if self.action != 'ASK':
            return self.execute(context)
        name, tree_name, location = self.variable_name, self.tree_name, tuple(self.location)
        def choose(menu, _context):
            menu.layout.operator_context = 'EXEC_REGION_WIN'
            for action, text, icon in (('GET', 'Get Variable', 'IMPORT'), ('SET', 'Set Variable', 'EXPORT')):
                op = menu.layout.operator('node.task_variable_drop', text=text, icon=icon)
                op.variable_name, op.tree_name, op.action, op.location = name, tree_name, action, location
        context.window_manager.popup_menu(choose, title=name, icon='NODE')
        return {'FINISHED'}


_SCRIPT_SOCKET_TYPE_ITEMS = [
    ("FLOAT", "Float", "Floating-point number socket"),
    ("INT", "Integer", "Integer number socket"),
    ("BOOLEAN", "Boolean", "Boolean true/false socket"),
    ("VECTOR", "Vector", "3D vector socket"),
    ("RGBA", "Color", "RGBA color socket"),
    ("STRING", "String", "Text string socket"),
    ("OBJECT", "Object", "Blender Object datablock socket"),
    ("COLLECTION", "Collection", "Blender Collection datablock socket"),
    ("MATERIAL", "Material", "Blender Material datablock socket"),
    ("IMAGE", "Image", "Blender Image datablock socket"),
    ("BUNDLE", "Bundle", "Key-value bundle dictionary socket"),
]


_PYTHON_SCRIPT_TEMPLATE = (
    "# Task Node Python Script\n"
    "# Available variables:\n"
    "#   bpy     - Blender Python API\n"
    "#   context - Active bpy.context\n"
    "#   inputs  - dict of dynamic input socket values\n"
    "#   outputs - dict to populate dynamic output socket values\n"
    "#   log(msg, level='INFO') - write an entry to the Task Log\n"
    "\n"
    "log(f'Running Python Script with inputs: {list(inputs.keys())}')\n"
)


class NODE_OT_task_new_script(Operator):
    """Create a new template Python Text datablock and assign it to this Python Script node"""

    bl_idname = "node.task_new_script"
    bl_label = "New Script"
    bl_description = (
        "Create a new template Python Text datablock and assign it to this Python Script node"
    )
    bl_options = {'REGISTER', 'UNDO'}

    tree_name: StringProperty(
        name="Tree Name",
        description="Name of the Task node tree containing the Python Script node",
        default="",
    )
    node_name: StringProperty(
        name="Node Name",
        description="Name of the Python Script node to assign the new script to",
        default="",
    )

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = (
            bpy.data.node_groups.get(self.tree_name)
            if self.tree_name
            else _get_active_task_tree(context)
        )
        if ntree is None or getattr(ntree, "bl_idname", "") != "TaskNodeTree":
            return {'CANCELLED'}

        node = ntree.nodes.get(self.node_name) if self.node_name else None
        if node is None:
            active = ntree.nodes.active
            if active is not None and active.bl_idname == "TaskNodePythonScript":
                node = active
            else:
                for cand in ntree.nodes:
                    if cand.select and cand.bl_idname == "TaskNodePythonScript":
                        node = cand
                        break
        if node is None or node.bl_idname != "TaskNodePythonScript":
            return {'CANCELLED'}

        txt = bpy.data.texts.new(f"{node.name}.py")
        txt.write(_PYTHON_SCRIPT_TEMPLATE)
        txt.cursor_set(0)

        script_sock = node.inputs.get("Script")
        if script_sock is not None:
            script_sock.default_value = txt

        ntree.update_tag()
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_sync_sockets(Operator):
    """Refresh dynamic sockets on Task bridge/script/zone/bundle nodes"""

    bl_idname = "node.task_sync_sockets"
    bl_label = "Sync Task Node Sockets"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(
        name="Action",
        description="Dynamic socket synchronization or item editing action",
        items=[
            ("SYNC", "Sync", "Refresh dynamic sockets from referenced node tree"),
            ("ADD_INPUT", "Add Input", "Add a dynamic input item"),
            ("REMOVE_INPUT", "Remove Input", "Remove active input item"),
            ("ADD_OUTPUT", "Add Output", "Add a dynamic output item"),
            ("REMOVE_OUTPUT", "Remove Output", "Remove active output item"),
        ],
        default="SYNC",
    )
    socket_type: EnumProperty(
        name="Socket Type",
        description="Data type for the new dynamic socket",
        items=_SCRIPT_SOCKET_TYPE_ITEMS,
        default="FLOAT",
    )
    item_name: StringProperty(
        name="Name",
        description="Display name for the new dynamic socket",
        default="Value",
    )

    @classmethod
    def poll(cls, context):
        return _is_task_editor_context(context)

    def execute(self, context):
        ntree = _get_active_task_tree(context)
        if ntree is None:
            return {'CANCELLED'}

        targets = [n for n in ntree.nodes if n.select]
        if not targets and ntree.nodes.active is not None:
            targets = [ntree.nodes.active]
        if not targets:
            return {'CANCELLED'}

        updated = False
        for node in targets:
            bid = node.bl_idname
            if bid in ("TaskNodeRunGeometryNodes", "TaskNodeRunImageNodes"):
                ref = getattr(node, "node_tree", None)
                node.node_tree = ref
                updated = True
            elif bid == "TaskNodePythonScript":
                if self.action == "ADD_INPUT" and hasattr(node, "input_items"):
                    node.input_items.new(self.socket_type, self.item_name or "Input")
                    updated = True
                elif self.action == "REMOVE_INPUT" and hasattr(node, "input_items"):
                    items = node.input_items
                    idx = getattr(node, "active_input_index", -1)
                    if 0 <= idx < len(items):
                        items.remove(items[idx])
                        updated = True
                elif self.action == "ADD_OUTPUT" and hasattr(node, "output_items"):
                    node.output_items.new(self.socket_type, self.item_name or "Output")
                    updated = True
                elif self.action == "REMOVE_OUTPUT" and hasattr(node, "output_items"):
                    items = node.output_items
                    idx = getattr(node, "active_output_index", -1)
                    if 0 <= idx < len(items):
                        items.remove(items[idx])
                        updated = True
                elif self.action == "SYNC":
                    updated = True
            elif bid in ("TaskNodeMakeBundle", "TaskNodeBreakBundle"):
                if self.action in ("ADD_INPUT", "ADD_OUTPUT") and hasattr(node, "bundle_items"):
                    node.bundle_items.new(self.socket_type, self.item_name or "Item")
                    updated = True
                elif self.action in ("REMOVE_INPUT", "REMOVE_OUTPUT") and hasattr(node, "bundle_items"):
                    items = node.bundle_items
                    idx = getattr(node, "active_bundle_index", -1)
                    if 0 <= idx < len(items):
                        items.remove(items[idx])
                        updated = True
                elif self.action == "SYNC":
                    if bid == 'TaskNodeBreakBundle':
                        from . import bundle_sync
                        bundle_sync.sync_node(node)
                    updated = True
            elif bid in ("TaskNodeGetVariable", "TaskNodeSetVariable"):
                updated = True
            elif bid == "TaskNodeWedge":
                if self.action in ("ADD_INPUT", "ADD_OUTPUT") and hasattr(node, "wedge_items"):
                    stype = self.socket_type if self.socket_type in ("INT", "FLOAT", "STRING", "BOOLEAN") else "INT"
                    node.wedge_items.new(stype, self.item_name or "Var")
                    updated = True
                elif self.action in ("REMOVE_INPUT", "REMOVE_OUTPUT") and hasattr(node, "wedge_items"):
                    items = node.wedge_items
                    idx = getattr(node, "active_wedge_index", -1)
                    if 0 <= idx < len(items):
                        items.remove(items[idx])
                        updated = True
                elif self.action == "SYNC":
                    updated = True

        if updated:
            ntree.update_tag()
            scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


class NODE_OT_task_run_from_selected(_TaskModalRunnerMixin, Operator):
    """Run downstream from the selected action using the previous session values"""
    bl_idname = "node.task_run_from_selected"
    bl_label = "Run From Selected"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        tree = _get_active_task_tree(context)
        node = tree.nodes.active if tree else None
        return node is not None and (node.bl_idname == "TaskNodeStart" or
            any(scheduler._is_exec_socket(s) for s in node.inputs))

    def _session(self, context):
        tree = _get_active_task_tree(context)
        node = tree.nodes.active
        # A loop body needs an active iteration frame; starting inside it is invalid.
        for loop_node in tree.nodes:
            if loop_node.bl_idname in scheduler._ALL_LOOP_IDNAMES:
                body, _ = scheduler._collect_loop_body_nodes(tree, loop_node)
                if node.name in body and node != loop_node:
                    self.report({'ERROR'}, "Start from the loop node to preserve work item context")
                    return None
        return scheduler.start_session(tree, start_node=node.name, reuse_session_state=True)

    def invoke(self, context, _event):
        session = self._session(context)
        return self._start_modal(context, session) if session else {'CANCELLED'}

    def execute(self, context):
        session = self._session(context)
        if not session:
            return {'CANCELLED'}
        session.run_to_pause_or_done()
        if session.status == 'FAILED':
            self.report({'ERROR'}, session.error or "Task graph execution failed")
            return {'CANCELLED'}
        return {'FINISHED'}


class NODE_OT_task_dirty_selected(Operator):
    """Invalidate selected nodes' loop cache manifests while preserving output files"""
    bl_idname = "node.task_dirty_selected"
    bl_label = "Dirty Selected Cache"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        tree = _get_active_task_tree(context)
        session = scheduler.get_session(tree) if tree else None
        return bool(tree and (tree.nodes.active or any(n.select for n in tree.nodes)) and
                    (not session or session.status not in {"RUNNING", "PAUSED"}))

    def execute(self, context):
        tree = _get_active_task_tree(context)
        nodes = [n for n in tree.nodes if n.select] or [tree.nodes.active]
        for node in nodes:
            cache.invalidate_node_cache(tree, node)
        return {'FINISHED'}


classes = (
    NODE_OT_task_run_from_selected,
    NODE_OT_task_dirty_selected,
    NODE_OT_task_run,
    NODE_OT_task_run_to_selected,
    NODE_OT_task_step,
    NODE_OT_task_continue,
    NODE_OT_task_stop,
    NODE_OT_task_toggle_breakpoint,
    NODE_OT_task_clear_cache,
    NODE_OT_task_focus_log_node,
    NODE_OT_task_select_work_item,
    NODE_OT_task_variable_add,
    NODE_OT_task_variable_remove,
    NODE_OT_task_variable_move,
    NODE_OT_task_variable_node,
    NODE_OT_task_variable_drop,
    NODE_OT_task_new_script,
    NODE_OT_task_sync_sockets,
)
