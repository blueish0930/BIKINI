# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Task blueprint workspace: scrolling log, variables, and debugger in a permanent left region."""

import json
import textwrap
from datetime import datetime

import bpy
from bpy.app.translations import pgettext_iface as iface_
from bpy.props import (StringProperty, IntProperty, BoolProperty, FloatProperty,
                       FloatVectorProperty, EnumProperty, PointerProperty, CollectionProperty)
from . import scheduler

_TOKENS = {}


@bpy.app.handlers.persistent
def _before_save(_dummy):
    # UI mirrors are session data. Actual variable defaults live in their own persistent storage.
    for tree in bpy.data.node_groups:
        if hasattr(tree,'task_ui_log_entries'):
            tree.task_ui_log_entries.clear();tree.task_ui_list_entries.clear()
    _TOKENS.clear()


@bpy.app.handlers.persistent
def _before_load(_dummy):
    _TOKENS.clear()


def _tree(context):
    space = context.space_data
    if space and space.type=='VIEW_3D':return context.scene.task_runner_tree
    return space.edit_tree if space and space.type == 'NODE_EDITOR' and space.tree_type == 'TaskNodeTree' else None


class TaskWorkspaceLogEntry(bpy.types.PropertyGroup):
    node_name: StringProperty()
    level: StringProperty()
    message: StringProperty()
    time_label: StringProperty()


class TaskWorkspaceListEntry(bpy.types.PropertyGroup):
    label: StringProperty()
    element_index: IntProperty()


class NODE_UL_task_default_list(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row=layout.row(align=True)
        op=row.operator('node.task_list_default',text=item.label,emboss=False,translate=False)
        op.action='EDIT';op.index=item.element_index
        op=row.operator('node.task_list_default',text='',icon='X',emboss=False)
        op.action='REMOVE';op.index=item.element_index


class NODE_UL_task_chat_log(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        col = layout.column(align=True)
        col.alert = item.level == 'ERROR'
        row = col.row(align=True)
        row.label(text=item.time_label, icon={'ERROR':'ERROR','WARNING':'ERROR','INFO':'INFO'}.get(item.level,'DOT'))
        row.label(text=item.node_name, translate=False)
        op = col.operator('node.task_log_message', text=item.message.replace('\n',' '), emboss=False, translate=False)
        op.message = item.message
        op.node_name = item.node_name


class NODE_OT_task_log_message(bpy.types.Operator):
    """Inspect the complete log message and focus its node"""
    bl_idname = 'node.task_log_message'
    bl_label = 'Log Message'
    message: StringProperty(
        name="Message",
        description="Complete log message text to display",
        options={'SKIP_SAVE'},
    )
    node_name: StringProperty(
        name="Node Name",
        description="Name of the node that emitted this log entry",
        options={'SKIP_SAVE'},
    )

    @classmethod
    def description(cls, context, properties):
        return properties.message

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=480)

    def draw(self, context):
        for line in self.message.splitlines() or ['']:
            for part in textwrap.wrap(line, 68) or ['']:
                self.layout.label(text=part, translate=False)

    def execute(self, context):
        tree = _tree(context)
        if tree and tree.nodes.get(self.node_name):
            for node in tree.nodes:node.select=(node.name==self.node_name)
            tree.nodes.active=tree.nodes[self.node_name]
            region=next((r for r in context.area.regions if r.type=='WINDOW'),None)
            if region:
                with context.temp_override(region=region):bpy.ops.node.view_selected()
        return {'FINISHED'}


class NODE_OT_task_clear_log(bpy.types.Operator):
    """Clear the visible tree's log without clearing execution results"""
    bl_idname='node.task_clear_log'
    bl_label='Clear Log'
    def execute(self,context):
        tree=_tree(context)
        if tree:scheduler._LOGS.pop(tree.name,None)
        scheduler.tag_node_editors_redraw()
        return {'FINISHED'}


def _variable(context):
    tree=_tree(context)
    idx=tree.active_task_variable_index if tree else -1
    return tree.task_variables[idx] if tree and 0<=idx<len(tree.task_variables) else None


def _default_item(kind):
    return {'FLOAT':0.0,'INT':0,'BOOLEAN':False,'VECTOR':[0.,0.,0.],
            'RGBA':[0.,0.,0.,1.],'BUNDLE':{}}.get(kind, None if kind in {'OBJECT','COLLECTION','MATERIAL','IMAGE'} else '')


class NODE_OT_task_list_default(bpy.types.Operator):
    """Add, edit, or remove an element of a variable's default list"""
    bl_idname='node.task_list_default'
    bl_label='List Element'
    bl_options={'REGISTER','UNDO'}
    action:EnumProperty(
        name='Action',
        description='Operation to perform on the variable default list',
        items=[('ADD','Add','Add a list element'),('EDIT','Edit','Edit a list element'),('REMOVE','Remove','Remove a list element')],
    )
    index:IntProperty(name='Index',description='Index of the list element to edit or remove',default=-1)
    value_float:FloatProperty(name='Value',description='Floating-point value for the list element')
    value_int:IntProperty(name='Value',description='Integer value for the list element')
    value_bool:BoolProperty(name='Value',description='Boolean value for the list element')
    value_string:StringProperty(name='Value',description='Text or JSON value for the list element')
    value_id:StringProperty(name='Value',description='Datablock name for the list element')
    value_vector:FloatVectorProperty(name='Value',description='3D vector value for the list element',size=3,subtype='XYZ')
    value_color:FloatVectorProperty(name='Value',description='RGBA color value for the list element',size=4,subtype='COLOR',default=(0.,0.,0.,1.))

    @classmethod
    def poll(cls,context):
        var=_variable(context)
        return var is not None and var.structure_type=='LIST'

    def _prop(self,var):
        return {'FLOAT':'value_float','INT':'value_int','BOOLEAN':'value_bool','VECTOR':'value_vector',
                'RGBA':'value_color','OBJECT':'value_id','COLLECTION':'value_id',
                'MATERIAL':'value_id','IMAGE':'value_id'}.get(var.variable_type,'value_string')

    def invoke(self,context,event):
        var=_variable(context)
        try:values=json.loads(var.default_list or '[]')
        except ValueError:values=[]
        if self.action=='REMOVE':return self.execute(context)
        value=values[self.index] if self.action=='EDIT' and 0<=self.index<len(values) else _default_item(var.variable_type)
        prop=self._prop(var)
        if var.variable_type in {'OBJECT','COLLECTION','MATERIAL','IMAGE'}:
            collection={'OBJECT':'objects','COLLECTION':'collections','MATERIAL':'materials','IMAGE':'images'}[var.variable_type]
            value=value or ''
        elif var.variable_type=='BUNDLE':value=json.dumps(value,ensure_ascii=False)
        setattr(self,prop,value)
        return context.window_manager.invoke_props_dialog(self,width=340)

    def draw(self,context):
        var=_variable(context)
        if var.variable_type in {'OBJECT','COLLECTION','MATERIAL','IMAGE'}:
            collection={'OBJECT':'objects','COLLECTION':'collections','MATERIAL':'materials','IMAGE':'images'}[var.variable_type]
            self.layout.prop_search(self,'value_id',bpy.data,collection,text='Value')
        else:
            self.layout.prop(self,self._prop(var))

    def execute(self,context):
        var=_variable(context)
        try:
            values=json.loads(var.default_list or '[]')
            if self.action=='REMOVE':
                if not 0<=self.index<len(values):raise ValueError('List element no longer exists')
                values.pop(self.index)
            else:
                value=getattr(self,self._prop(var))
                if var.variable_type in {'OBJECT','COLLECTION','MATERIAL','IMAGE'}:value=value or None
                elif var.variable_type in {'VECTOR','RGBA'}:value=list(value)
                elif var.variable_type=='BUNDLE':value=json.loads(value)
                if self.action=='ADD':values.append(value)
                elif 0<=self.index<len(values):values[self.index]=value
                else:raise ValueError('List element no longer exists')
            raw=json.dumps(values,ensure_ascii=False,separators=(',',':'))
            limit=var.bl_rna.properties['default_list'].length_max
            if limit and len(raw.encode('utf-8'))>=limit:raise ValueError('Default list is too large; initialize long lists in the graph')
            from .cli import coerce_override
            coerce_override(var,raw)
            var.default_list=raw
        except (ValueError,TypeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class NODE_OT_task_edit_list_defaults(bpy.types.Operator):
    """Edit the elements of an exposed list variable"""
    bl_idname='node.task_edit_list_defaults'
    bl_label='List Defaults'
    variable_name:StringProperty(name='Variable Name',description='Name of the exposed list variable to edit')

    def invoke(self,context,event):
        tree=_tree(context)
        if not tree:return {'CANCELLED'}
        index=next((i for i,v in enumerate(tree.task_variables) if v.name==self.variable_name),-1)
        if index<0:return {'CANCELLED'}
        tree.active_task_variable_index=index
        return context.window_manager.invoke_popup(self,width=340)

    def draw(self,context):
        var=_variable(context)
        if var:draw_list_default(self.layout,var,context)

    def execute(self,context):return {'FINISHED'}


def draw_list_default(layout,var,context):
    try:values=json.loads(var.default_list or '[]')
    except ValueError:values=[]
    row=layout.row(align=True)
    row.label(text=iface_("{} elements").format(len(values)),translate=False)
    op=row.operator('node.task_list_default',text='',icon='ADD');op.action='ADD'
    tree=_tree(context)
    layout.template_list('NODE_UL_task_default_list','',tree,'task_ui_list_entries',tree,'task_ui_list_index',rows=3,maxrows=3)


class NODE_PT_task_workspace(bpy.types.Panel):
    bl_idname='NODE_PT_task_workspace_log'
    bl_space_type='NODE_EDITOR'
    bl_region_type='CHANNELS'
    bl_label='Task Log'
    bl_order=0
    bl_options=set()

    def draw_header(self,context):
        self.layout.template_node_socket(color=(0.22,0.64,1.0,1.0))

    def draw_header_preset(self,context):
        tree=_tree(context)
        if tree:self.layout.label(text=str(len(tree.task_ui_log_entries)),translate=False)

    @classmethod
    def poll(cls,context):
        return context.space_data and context.space_data.tree_type=='TaskNodeTree'

    def draw(self,context):
        layout=self.layout; tree=_tree(context)
        if not tree:
            layout.label(text='Select a Task Node Tree',icon='NODETREE');return
        row=layout.row(align=True)
        row.prop(tree,'task_ui_log_filter',text='')
        row.prop(tree,'task_ui_log_follow',text='',icon='TRACKING_FORWARDS_SINGLE')
        row.operator('node.task_clear_log',text='',icon='TRASH')
        layout.template_list('NODE_UL_task_chat_log','',tree,'task_ui_log_entries',tree,'task_ui_log_index',rows=4,maxrows=4)



class NODE_PT_task_variables_left(bpy.types.Panel):
    bl_idname='NODE_PT_task_workspace_variables'
    bl_space_type='NODE_EDITOR'
    bl_region_type='CHANNELS'
    bl_label='Local Variables'
    bl_order=2
    bl_options=set()

    def draw_header(self,context):
        self.layout.template_node_socket(color=(0.70,0.43,1.0,1.0))

    def draw_header_preset(self,context):
        tree=_tree(context)
        if tree:self.layout.label(text=str(len(tree.task_variables)),translate=False)
    @classmethod
    def poll(cls,context):return NODE_PT_task_workspace.poll(context)

    def draw(self,context):
        from bl_ui.node_add_menu_task import _VARIABLE_DEFAULT_PROP
        layout=self.layout;tree=_tree(context)
        if not tree:return
        row=layout.row(align=True)
        row.operator('node.task_variable_add',text='Add Local Variable',icon='ADD')
        row.operator('node.task_variable_remove',text='',icon='REMOVE')
        row.operator('node.task_variable_move',text='',icon='TRIA_UP').direction='UP'
        row.operator('node.task_variable_move',text='',icon='TRIA_DOWN').direction='DOWN'
        rows=max(1,min(4,len(tree.task_variables)))
        layout.template_list('NODE_UL_task_variables','',tree,'task_variables',tree,'active_task_variable_index',rows=rows,maxrows=rows)
        var=_variable(context)
        if var:
            fields=layout.column(align=True)
            fields.use_property_split=True;fields.use_property_decorate=False
            fields.prop(var,'name',text='Name')
            fields.prop(var,'variable_type',text='Type')
            fields.prop(var,'structure_type',text='Structure')
            if var.structure_type=='LIST':draw_list_default(layout,var,context)
            else:
                default=_VARIABLE_DEFAULT_PROP.get(var.variable_type)
                if default:fields.prop(var,default,text='Default')

        # Zone state/capture container controls are available beside variable editing.
        node=tree.nodes.active
        if node:
            data_node=getattr(node,'paired_output',None) or node
            items=getattr(data_node,'state_items',None) or getattr(data_node,'capture_items',None)
            if items:
                head,body=layout.panel('task_zone_data',default_closed=True)
                head.label(text='Zone Data',icon='NODETREE')
                if body:
                    for item in items:
                        row=body.row(align=True);row.prop(item,'name',text='');row.prop(item,'socket_type',text='');row.prop(item,'structure_type',text='')

class NODE_PT_task_debugger(bpy.types.Panel):
    bl_idname='NODE_PT_task_workspace_debug'
    bl_space_type='NODE_EDITOR'
    bl_region_type='CHANNELS'
    bl_label='Breakpoints & Debug'
    bl_order=1
    bl_options=set()

    def draw_header(self,context):
        self.layout.template_node_socket(color=(1.0,0.48,0.12,1.0))

    def draw_header_preset(self,context):
        tree=_tree(context)
        if tree:
            state=scheduler.get_state(tree)
            label = state["status"].title()
            if tree.task_hooks_enabled and state["status"] not in {"RUNNING", "PAUSED"}:
                label = "Listening"
            self.layout.label(text=iface_(label), translate=False)
    @classmethod
    def poll(cls,context):return NODE_PT_task_workspace.poll(context)

    def draw(self,context):
        layout=self.layout;tree=_tree(context)
        if not tree:return
        node=tree.nodes.active
        state=scheduler.get_state(tree)
        row=layout.row(align=True);row.scale_y=1.2
        if state['status']=='PAUSED':
            row.operator('node.task_continue',text='Continue',icon='PLAY')
        else:
            row.operator('node.task_run',text='Run',icon='PLAY')
        if state['status']=='PAUSED':row.operator('node.task_run',text='',icon='FILE_REFRESH')
        row.operator('node.task_stop',text='',icon='CANCEL')
        row.operator('node.task_clear_cache',text='',icon='TRASH')
        row=layout.row(align=True)
        row.operator('node.task_step',text='Step',icon='FRAME_NEXT')
        row.operator('node.task_run_to_selected',text='Run To',icon='TRACKING_FORWARDS_SINGLE')
        row.operator('node.task_run_from_selected',text='Run From',icon='PLAY')
        row=layout.row(align=True)
        if node:row.prop(node,'task_breakpoint',text='Breakpoint',toggle=True,icon='RADIOBUT_ON')
        row.operator('node.task_dirty_selected',text='Dirty Cache',icon='FILE_REFRESH')
        total=max(state['completed'],state['total'],1)
        layout.progress(factor=state['completed']/total,type='BAR',text=f"{iface_(state['status'].title())} · {state['completed']}/{state['total']}")
        breakpoints=[n for n in tree.nodes if n.task_breakpoint]
        for n in breakpoints[:4]:
            row=layout.row(align=True);row.prop(n,'task_breakpoint',text='',icon='RADIOBUT_ON');row.label(text=n.label or n.name,translate=False)


class NODE_PT_task_details_left(bpy.types.Panel):
    bl_idname='NODE_PT_task_workspace_evaluation'
    bl_space_type='NODE_EDITOR'
    bl_region_type='CHANNELS'
    bl_label='Node Details'
    bl_order=3
    bl_options=set()

    @classmethod
    def poll(cls,context):return NODE_PT_task_workspace.poll(context)

    def draw_header(self,context):
        self.layout.template_node_socket(color=(0.30,0.80,0.55,1.0))

    def draw(self,context):
        from bl_ui.node_add_menu_task import NODE_PT_task_inspector
        NODE_PT_task_inspector.draw(self,context)


def _refresh():
    wm=bpy.context.window_manager
    if not wm:return 0.25
    trees={}
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type=='NODE_EDITOR' and area.spaces.active.tree_type=='TaskNodeTree':
                tree=area.spaces.active.edit_tree
                if tree:trees[tree.name]=tree
            elif area.type=='VIEW_3D':
                tree=getattr(window.scene,'task_runner_tree',None)
                if tree:trees[tree.name]=tree
    for name,tree in trees.items():
        index=tree.active_task_variable_index
        var=tree.task_variables[index] if 0<=index<len(tree.task_variables) else None
        list_token=(var.name,var.structure_type,var.default_list) if var else None
        list_key=(name,'list')
        if _TOKENS.get(list_key)!=list_token:
            _TOKENS[list_key]=list_token
            tree.task_ui_list_entries.clear()
            if var and var.structure_type=='LIST':
                try:values=json.loads(var.default_list or '[]')
                except ValueError:values=[]
                for i,value in enumerate(values):
                    row=tree.task_ui_list_entries.add();row.label=f"{i}: {value}";row.element_index=i
            scheduler.tag_node_editors_redraw()
        logs=scheduler.get_logs(tree)
        level=tree.task_ui_log_filter
        logs=[entry for entry in logs if level=='ALL' or entry.get('level')==level]
        token=(len(logs),logs[-1].get('index') if logs else -1,level)
        if _TOKENS.get(name)==token:continue
        _TOKENS[name]=token
        tree.task_ui_log_entries.clear()
        for entry in logs[-500:]:
            row=tree.task_ui_log_entries.add()
            row.node_name=entry.get('node_name','');row.level=entry.get('level','INFO');row.message=entry.get('message','')
            row.time_label=datetime.fromtimestamp(entry.get('timestamp',0)).strftime('%H:%M:%S')
        if tree.task_ui_log_follow:tree.task_ui_log_index=max(0,len(tree.task_ui_log_entries)-1)
        scheduler.tag_node_editors_redraw()
    for name in list(_TOKENS):
        tree_name=name[0] if isinstance(name,tuple) else name
        if tree_name not in bpy.data.node_groups:_TOKENS.pop(name,None)
    return 0.2


classes=(TaskWorkspaceLogEntry,TaskWorkspaceListEntry,NODE_UL_task_chat_log,NODE_UL_task_default_list,NODE_OT_task_log_message,
         NODE_OT_task_clear_log,NODE_OT_task_list_default,NODE_OT_task_edit_list_defaults,
         NODE_PT_task_workspace,NODE_PT_task_debugger,NODE_PT_task_variables_left,NODE_PT_task_details_left)


def register():
    for cls in classes:bpy.utils.register_class(cls)
    T=bpy.types.NodeTree
    T.task_ui_log_entries=CollectionProperty(type=TaskWorkspaceLogEntry,options={'SKIP_SAVE'})
    T.task_ui_log_index=IntProperty(default=0,options={'SKIP_SAVE'})
    T.task_ui_list_entries=CollectionProperty(type=TaskWorkspaceListEntry,options={'SKIP_SAVE'})
    T.task_ui_list_index=IntProperty(default=0,options={'SKIP_SAVE'})
    T.task_ui_log_filter=EnumProperty(name='Log Level',description='Filter Task Log entries by severity level',items=[('ALL','All','All log levels'),('INFO','Info','Information messages'),('WARNING','Warning','Warnings'),('ERROR','Error','Errors')],options={'SKIP_SAVE'})
    T.task_ui_log_follow=BoolProperty(name='Follow Log',description='Scroll to the latest message',default=True,options={'SKIP_SAVE'})
    if not bpy.app.background:bpy.app.timers.register(_refresh,first_interval=0.3,persistent=True)
    bpy.app.handlers.save_pre.append(_before_save)
    bpy.app.handlers.load_pre.append(_before_load)


def unregister():
    if bpy.app.timers.is_registered(_refresh):bpy.app.timers.unregister(_refresh)
    _TOKENS.clear()
    for handler,callback in ((bpy.app.handlers.save_pre,_before_save),(bpy.app.handlers.load_pre,_before_load)):
        if callback in handler:handler.remove(callback)
    for name in ('task_ui_log_entries','task_ui_log_index','task_ui_log_filter','task_ui_log_follow','task_ui_list_entries','task_ui_list_index'):
        if hasattr(bpy.types.NodeTree,name):delattr(bpy.types.NodeTree,name)
    for cls in reversed(classes):bpy.utils.unregister_class(cls)
