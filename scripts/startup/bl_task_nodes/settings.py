# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later

"""RNA-backed, typed modifier settings bundles. No scene objects are retained."""

import bpy
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator


_COMMON = {
    'SUBSURF': ('levels', 'render_levels', 'subdivision_type'),
    'BEVEL': ('width', 'segments', 'limit_method', 'angle_limit'),
    'SOLIDIFY': ('thickness', 'offset', 'use_even_offset'),
    'ARRAY': ('count', 'relative_offset_displace', 'use_merge_vertices'),
    'MIRROR': ('use_axis', 'use_clip', 'use_mirror_merge', 'merge_threshold'),
    'DECIMATE': ('decimate_type', 'ratio', 'iterations'),
    'SMOOTH': ('factor', 'iterations', 'use_x', 'use_y', 'use_z'),
    'REMESH': ('mode', 'voxel_size', 'octree_depth'),
    'SIMPLE_DEFORM': ('deform_method', 'deform_axis', 'angle', 'factor'),
    'DISPLACE': ('strength', 'mid_level', 'direction'),
    'TRIANGULATE': ('quad_method', 'ngon_method', 'min_vertices'),
}
_SKIP = {'rna_type', 'name', 'type', 'show_viewport', 'show_render', 'show_expanded',
         'show_in_editmode', 'show_on_cage', 'is_active', 'is_override_data',
         'use_apply_on_spline', 'execution_time', 'persistent_uid'}
_SCHEMAS = {}
_SEARCH_ITEMS = []  # RNA enum strings must outlive the callback.


def _socket_spec(prop, value):
    if prop.type == 'ENUM':
        return ('STRING', repr(sorted(value)) if prop.is_enum_flag else value)
    if prop.type == 'POINTER':
        ident = prop.fixed_type.identifier
        kind = {'Object': 'OBJECT', 'Collection': 'COLLECTION', 'Material': 'MATERIAL',
                'Image': 'IMAGE'}.get(ident)
        return (kind, value) if kind else None
    if getattr(prop, 'is_array', False):
        if prop.type == 'FLOAT' and prop.array_length == 3:
            return ('VECTOR', tuple(value))
        # Per-axis boolean controls are represented as x/y/z fields by the executor.
        return None
    kind = {'FLOAT': 'FLOAT', 'INT': 'INT', 'BOOLEAN': 'BOOLEAN', 'STRING': 'STRING'}.get(prop.type)
    return (kind, value) if kind else None


def modifier_schema(modifier_type):
    if modifier_type in _SCHEMAS:
        return _SCHEMAS[modifier_type]
    mesh = bpy.data.meshes.new('_TaskSettingsSchema')
    obj = bpy.data.objects.new('_TaskSettingsSchema', mesh)
    try:
        mod = obj.modifiers.new('_TaskSettingsSchema', modifier_type)
        if mod is None:
            raise ValueError(f'{modifier_type} is not supported on a mesh object')
        schema = {}
        for prop in mod.bl_rna.properties:
            if prop.identifier in _SKIP or prop.is_readonly or prop.type == 'COLLECTION':
                continue
            value = getattr(mod, prop.identifier)
            spec = _socket_spec(prop, value)
            if spec:
                enum_values = tuple(item.identifier for item in prop.enum_items) if prop.type == 'ENUM' else ()
                schema[prop.identifier] = (*spec, prop.name, prop.description, enum_values)
            elif prop.type == 'BOOLEAN' and prop.is_array and prop.array_length == 3:
                for axis, v in enumerate(value):
                    schema[f'{prop.identifier}[{axis}]'] = ('BOOLEAN', bool(v),
                        f'{prop.name} {"XYZ"[axis]}', prop.description, ())
        _SCHEMAS[modifier_type] = schema
        return schema
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)


def add_setting(bundle, identifier, schema):
    if identifier in {item.name for item in bundle.bundle_items}:
        return
    kind, value, _label, _description, _enum = schema[identifier]
    item = bundle.bundle_items.new(kind, identifier)
    sock = bundle.inputs[f'in_{item.identifier}']
    if hasattr(sock, 'default_value') and value is not None:
        sock.default_value = value


def create_legacy_settings_bundle(tree, target):
    type_socket = target.inputs['Modifier Type']
    if type_socket.is_linked:
        raise ValueError('Choose a local Modifier Type before creating its settings bundle')
    modifier_type = type_socket.default_value
    schema = modifier_schema(modifier_type)
    bundle = tree.nodes.new('TaskNodeMakeBundle')
    bundle['task_modifier_type'] = modifier_type
    bundle.label = f'{modifier_type.title()} Settings'
    bundle.location = (target.location.x - 270, target.location.y - 60)
    bundle.width = 240
    names = _COMMON.get(modifier_type) or tuple(schema)[:8]
    for name in names:
        if name in schema:
            add_setting(bundle, name, schema)
        else:
            for axis in range(3):
                path = f'{name}[{axis}]'
                if path in schema:
                    add_setting(bundle, path, schema)
    if 'Settings Mode' in target.inputs:
        target.inputs['Settings Mode'].default_value = 'BUNDLE'
    tree.links.new(bundle.outputs['Bundle'], target.inputs['Settings Bundle'])
    tree.nodes.active = bundle
    return bundle


def create_settings_bundle(tree, target):
    """Create the unified Settings node bound to this action's current configuration."""
    node = tree.nodes.new('TaskNodeSettings')
    node.bind_to(target)
    node.location = (target.location.x - 440, target.location.y)
    node.width = 360
    mode = next((s for s in target.inputs if s.identifier == 'Settings Mode'), None)
    if mode is not None:
        mode.default_value = 'SETTINGS' if target.bl_idname=='TaskNodeModifyModifiers' else 'BUNDLE'
    socket = next(s for s in target.inputs if s.identifier == 'Settings Bundle')
    tree.links.new(node.outputs['Settings'], socket)
    tree.nodes.active = node
    return node


def modifier_signature(node):
    """Capture native settings, including nested profiles, for cache invalidation."""
    source = node.settings_object
    if source is None or not source.modifiers:
        raise ValueError('Modifier settings have not been initialized')
    def encode(value, depth=0):
        if value is None or isinstance(value, (str, bool, int, float, bpy.types.ID)):
            return value
        if isinstance(value, set):
            return sorted(value)
        if isinstance(value, (tuple, list, bpy.types.bpy_prop_array)):
            return [encode(v, depth + 1) for v in value]
        if depth > 5:
            return None
        if hasattr(value, 'bl_rna'):
            result = {}
            for prop in value.bl_rna.properties:
                if prop.identifier in _SKIP or prop.identifier.startswith('bl_'):
                    continue
                try:
                    child = getattr(value, prop.identifier)
                    if prop.type == 'COLLECTION':
                        result[prop.identifier] = [encode(v, depth + 1) for v in child]
                    else:
                        result[prop.identifier] = encode(child, depth + 1)
                except (AttributeError, TypeError, RuntimeError):
                    pass
            return result
        try:
            return list(value)
        except TypeError:
            return None
    return encode(source.modifiers[0])


def _tree(context, name):
    if name:
        return bpy.data.node_groups.get(name)
    from .operators import _get_active_task_tree
    return _get_active_task_tree(context)


class NODE_OT_task_modifier_settings(Operator):
    """Create a native Modifier Settings node connected to this Modify Modifiers node"""
    bl_idname = 'node.task_modifier_settings'
    bl_label = 'Settings'
    bl_options = {'REGISTER', 'UNDO'}
    node_name: StringProperty(name='Node Name', description='Name of the Modify Modifiers node')
    tree_name: StringProperty(name='Tree Name', description='Name of the Task node tree')

    def execute(self, context):
        tree = _tree(context, self.tree_name)
        node = tree.nodes.get(self.node_name) if tree else None
        if node is None or node.bl_idname != 'TaskNodeModifyModifiers':
            return {'CANCELLED'}
        try:
            create_settings_bundle(tree, node)
        except (ValueError, TypeError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def _property_items(self, context):
    global _SEARCH_ITEMS
    tree = _tree(context, self.tree_name)
    node = tree.nodes.get(self.node_name) if tree else None
    schema = modifier_schema(node.get('task_modifier_type', 'SUBSURF')) if node else {}
    used = {item.name for item in node.bundle_items} if node else set()
    _SEARCH_ITEMS = [(key, f'{label}  ({key})', description)
                     for key, (_kind, _default, label, description, _enum) in schema.items()
                     if key not in used]
    return _SEARCH_ITEMS


class NODE_OT_task_add_modifier_setting(Operator):
    """Search all supported writable RNA properties for this modifier"""
    bl_idname = 'node.task_add_modifier_setting'
    bl_label = 'Add Modifier Property'
    bl_options = {'REGISTER', 'UNDO'}
    bl_property = 'property_name'
    node_name: StringProperty(name='Node Name', description='Name of the Make Bundle node')
    tree_name: StringProperty(name='Tree Name', description='Name of the Task node tree')
    property_name: EnumProperty(
        name='Property',
        description='Modifier RNA property to add to this bundle',
        items=_property_items,
    )

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        tree = _tree(context, self.tree_name)
        node = tree.nodes.get(self.node_name) if tree else None
        if node is None:
            return {'CANCELLED'}
        schema = modifier_schema(node.get('task_modifier_type', 'SUBSURF'))
        if self.property_name not in schema:
            return {'CANCELLED'}
        add_setting(node, self.property_name, schema)
        return {'FINISHED'}


classes = (NODE_OT_task_modifier_settings, NODE_OT_task_add_modifier_setting)


def setting_search(socket, context, edit_text):
    node = socket.node
    modifier_type = node.get('task_modifier_type')
    if not modifier_type:
        return []
    spec = modifier_schema(modifier_type).get(socket.name)
    return list(spec[4]) if spec else []


def register_properties():
    bpy.types.NodeSocketString.task_setting_value = StringProperty(
        name='Value',
        description='Modifier setting enum value',
        get=lambda self: self.default_value,
        set=lambda self, value: setattr(self, 'default_value', value),
        search=setting_search,
        search_options={'SORT'},
    )


def unregister_properties():
    if hasattr(bpy.types.NodeSocketString, 'task_setting_value'):
        del bpy.types.NodeSocketString.task_setting_value


def migrate_legacy_settings():
    """Upgrade local legacy settings while retaining files with driven legacy inputs."""
    from . import executors, scheduler
    migrated = []
    for tree in bpy.data.node_groups:
        if tree.bl_idname != 'TaskNodeTree' or tree.library:
            continue
        for old in list(tree.nodes):
            if old.bl_idname not in {'TaskNodeModifierSettings', 'TaskNodeExportSettings'}:
                continue
            # A legacy exporter with linked convenience controls must keep its old conversion semantics.
            if any(s.is_linked for s in old.inputs):
                continue
            new = tree.nodes.new('TaskNodeSettings')
            new.parent = old.parent
            new.location = old.location
            new.width = old.width
            new.label = old.label
            if old.bl_idname == 'TaskNodeModifierSettings':
                new.modifier_type = old.modifier_type
                old.copy_to(new.settings_object, new.settings_object.modifiers[0].name)
                modifier=new.settings_object.modifiers[0]
                for socket in new.inputs:
                    if socket.type=='CURVE' and socket.identifier=='custom_profile':
                        mapping=socket.default_value;mapping.initialize()
                        curve=mapping.curves[0]
                        points=sorted((1.0-p.location[0],p.location[1]) for p in modifier.custom_profile.points)
                        while len(curve.points)>2:curve.points.remove(curve.points[1])
                        curve.points[0].location=points[0];curve.points[-1].location=points[-1]
                        for x,y in points[1:-1]:curve.points.new(x,y)
                        mapping.update()
                        continue
                    if hasattr(socket,'default_value') and hasattr(modifier,socket.identifier):
                        try:socket.default_value=getattr(modifier,socket.identifier)
                        except (TypeError,ValueError,AttributeError):pass
                for index in range(16):
                    setattr(new, f'panel_{index}', getattr(old, f'panel_{index}'))
            else:
                values = {s.identifier: scheduler._read_socket_default(old, s)
                          for s in old.inputs if not s.is_unavailable}
                options = executors._exec_export_settings(old, values, None)['Settings']
                new.target = 'EXPORT'
                new.file_format = options.pop('__task_export_format__')
                if not new.inputs:
                    tree.nodes.remove(new)
                    continue
                for socket in new.inputs:
                    if socket.identifier in options and hasattr(socket, 'default_value'):
                        socket.default_value = options[socket.identifier]
            for link in list(tree.links):
                if link.from_node == old:
                    mode = next((s for s in link.to_node.inputs if s.identifier == 'Settings Mode'), None)
                    previous_mode = mode.default_value if mode else None
                    tree.links.new(new.outputs['Settings'], link.to_socket)
                    if mode is not None and previous_mode:
                        mode.default_value = previous_mode
            name = old.name
            tree.nodes.remove(old)
            new.name = name
            migrated.append((tree.name, name))
    return migrated


@bpy.app.handlers.persistent
def migrate_settings_on_load(_unused):
    # Loading keeps the on-disk file untouched until the user saves normally.
    migrate_legacy_settings()
