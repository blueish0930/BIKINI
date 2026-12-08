# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Common artist operations with explicit targets and restored Blender context."""

from contextlib import contextmanager
import math
import bpy
from mathutils import Vector
from .executors import TaskExecutionError


def _op(operator, **kwargs):
    result = operator('EXEC_DEFAULT', False, **kwargs)
    if 'FINISHED' not in result:
        raise TaskExecutionError(f"{operator.idname()} did not finish: {sorted(result)}")


def _targets(inputs, ctx, *, mesh=False):
    ctx.bpy_context.view_layer.update()
    objects = inputs.get('Objects')
    if not objects:
        socket = next((s for s in getattr(ctx.node, 'inputs', ()) if s.identifier == 'Objects'), None)
        if socket is not None and socket.is_linked:
            raise TaskExecutionError('The connected Objects input produced no target objects')
        objects = [o for o in ctx.bpy_context.view_layer.objects if o.select_get()]
    if isinstance(objects, bpy.types.Object):
        objects = [objects]
    result = []
    for obj in objects:
        if not isinstance(obj, bpy.types.Object):
            raise TaskExecutionError('Objects must contain Blender objects')
        if obj.name not in ctx.bpy_context.view_layer.objects:
            raise TaskExecutionError(f"Target '{obj.name}' is outside the current view layer")
        if obj.library is not None or not obj.is_editable:
            raise TaskExecutionError(f"Target '{obj.name}' is not editable")
        if mesh and obj.type != 'MESH':
            raise TaskExecutionError(f"Target '{obj.name}' must be a mesh")
        if mesh and not obj.data.is_editable:
            raise TaskExecutionError(f"Mesh data on '{obj.name}' is not editable")
        if obj not in result:
            result.append(obj)
    if not result:
        raise TaskExecutionError('No target objects: connect Objects or select objects in the scene')
    return result


def _alive(obj):
    try:
        return obj is not None and bpy.data.objects.get(obj.name) == obj
    except ReferenceError:
        return False


@contextmanager
def _object_context(ctx, objects, *, edit=False, preserve_mesh_selection=False):
    """Restore active object, object selection, mode, cursor and UV-sync on all exits.

    Native operators can delete a target (Join) or replace it (Convert), so removed
    object references are checked before restoration. The first surviving result
    is the fallback active object when the previous active object was consumed.
    """
    context = ctx.bpy_context
    layer = context.view_layer
    active = layer.objects.active
    selected = [o for o in layer.objects if o.select_get()]
    previous_mode = active.mode if active else 'OBJECT'
    cursor = context.scene.cursor.location.copy()
    sync = context.scene.tool_settings.use_uv_select_sync
    mesh_selection = {}
    try:
        if active and active.mode != 'OBJECT':
            _op(bpy.ops.object.mode_set, mode='OBJECT')
        if preserve_mesh_selection:
            for obj in objects:
                if obj.type == 'MESH':
                    mesh_selection[obj.data] = [[e.select for e in seq] for seq in (obj.data.vertices, obj.data.edges, obj.data.polygons)]
        for obj in layer.objects:
            obj.select_set(False)
        for obj in objects:
            if not obj.visible_get(view_layer=layer):
                raise TaskExecutionError(f"Target '{obj.name}' is hidden in the current view layer")
            obj.select_set(True)
        layer.objects.active = objects[0] if objects else None
        if edit:
            _op(bpy.ops.object.mode_set, mode='EDIT')
            _op(bpy.ops.mesh.select_all, action='SELECT')
        yield
    finally:
        current = layer.objects.active
        if current and current.mode != 'OBJECT':
            _op(bpy.ops.object.mode_set, mode='OBJECT')
        for obj in layer.objects:
            obj.select_set(False)
        for obj in selected:
            if _alive(obj) and obj.name in layer.objects:
                obj.select_set(True)
        for mesh, flags in mesh_selection.items():
            for elements, saved in zip((mesh.vertices, mesh.edges, mesh.polygons), flags):
                if len(elements) == len(saved):
                    for element, select in zip(elements, saved):
                        element.select = select
        restored_active = active if _alive(active) else next((o for o in objects if _alive(o)), None)
        layer.objects.active = restored_active
        context.scene.cursor.location = cursor
        context.scene.tool_settings.use_uv_select_sync = sync
        if restored_active and previous_mode != 'OBJECT':
            restored_active.select_set(True)
            _op(bpy.ops.object.mode_set, mode=previous_mode)
        layer.update()


def set_origin(node, inputs, ctx):
    operation = str(inputs.get('Operation') or 'ORIGIN_TO_GEOMETRY')
    objects = _targets(inputs, ctx)
    with _object_context(ctx, objects):
        # Changing origin must never mutate another object's shared geometry.
        for obj in objects:
            if obj.data is not None and obj.data.users > 1:
                obj.data = obj.data.copy()
        if operation == 'ORIGIN_TO_BOTTOM':
            for obj in objects:
                if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}:
                    raise TaskExecutionError(f"Bottom-center origin is unavailable for '{obj.type}'")
                for other in ctx.bpy_context.view_layer.objects:
                    other.select_set(False)
                obj.select_set(True)
                ctx.bpy_context.view_layer.objects.active = obj
                points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
                lo = Vector(tuple(min(p[i] for p in points) for i in range(3)))
                hi = Vector(tuple(max(p[i] for p in points) for i in range(3)))
                ctx.bpy_context.scene.cursor.location = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)
                _op(bpy.ops.object.origin_set, type='ORIGIN_CURSOR')
        else:
            modes = {
                'ORIGIN_TO_GEOMETRY': ('ORIGIN_GEOMETRY', 'MEDIAN'),
                'ORIGIN_TO_BOUNDS': ('ORIGIN_GEOMETRY', 'BOUNDS'),
                'ORIGIN_TO_CENTER_OF_MASS': ('ORIGIN_CENTER_OF_MASS', 'MEDIAN'),
                'ORIGIN_TO_CURSOR': ('ORIGIN_CURSOR', 'MEDIAN'),
                'GEOMETRY_TO_ORIGIN': ('GEOMETRY_ORIGIN', 'MEDIAN'),
            }
            if operation not in modes:
                raise TaskExecutionError(f'Unsupported origin operation: {operation}')
            mode, center = modes[operation]
            _op(bpy.ops.object.origin_set, type=mode, center=center)
    return {}


def _id_collections():
    for prop in bpy.data.bl_rna.properties:
        if prop.type == 'COLLECTION':
            collection = getattr(bpy.data, prop.identifier, None)
            if collection is not None:
                yield prop.identifier, collection


def _resources():
    for _, collection in _id_collections():
        for value in collection:
            if isinstance(value, bpy.types.ID) and hasattr(value, 'filepath') and not value.library:
                yield value


def scene_cleanup(node, inputs, ctx):
    operation = str(inputs.get('Operation') or 'PURGE_UNUSED_DATA')
    if operation == 'PURGE_UNUSED_DATA':
        kind = str(inputs.get('Data Type') or 'ALL')
        collections = dict(_id_collections())
        if kind not in {'ALL', 'MESHES', 'MATERIALS', 'IMAGES'}:
            raise TaskExecutionError(f'Unsupported data type: {kind}')
        # Executing task assets are a program, not disposable orphan data.
        protected = [t for t in bpy.data.node_groups if t.bl_idname == 'TaskNodeTree' and not t.use_fake_user]
        for tree in protected:
            tree.use_fake_user = True
        try:
            if kind == 'ALL':
                count = bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
            else:
                collection = collections[kind.lower()]
                count = 0
                while True:
                    unused = [d for d in collection if d.users == 0 and not d.use_fake_user and not d.library]
                    if not unused:
                        break
                    for data in unused:
                        collection.remove(data)
                        count += 1
        finally:
            for tree in protected:
                tree.use_fake_user = False
        return {'Count': count}
    if operation == 'MAKE_SINGLE_USER':
        objects = _targets(inputs, ctx)
        count = 0
        with _object_context(ctx, objects):
            for obj in objects:
                changed = False
                if inputs.get('Object Data', True) and obj.data is not None and obj.data.users > 1:
                    obj.data = obj.data.copy()
                    changed = True
                if inputs.get('Materials', False):
                    for slot in obj.material_slots:
                        if slot.material and slot.material.users > 1:
                            # Object-linked slots avoid changing another object's material binding.
                            material = slot.material.copy()
                            slot.link = 'OBJECT'
                            slot.material = material
                            changed = True
                count += int(changed)
        return {'Count': count}
    if operation in {'UNPACK_ALL_RESOURCES', 'MAKE_PATHS_RELATIVE'} and not bpy.data.filepath:
        raise TaskExecutionError('Save the blend file before unpacking resources or making paths relative')
    before = {value: (value.filepath, bool(getattr(value, 'packed_file', None))) for value in _resources()}
    operations = {
        'PACK_ALL_RESOURCES': (bpy.ops.file.pack_all, {}),
        'UNPACK_ALL_RESOURCES': (bpy.ops.file.unpack_all, {'method': 'USE_LOCAL'}),
        'MAKE_PATHS_RELATIVE': (bpy.ops.file.make_paths_relative, {}),
        'MAKE_PATHS_ABSOLUTE': (bpy.ops.file.make_paths_absolute, {}),
    }
    if operation not in operations:
        raise TaskExecutionError(f'Unsupported cleanup operation: {operation}')
    op, kwargs = operations[operation]
    _op(op, **kwargs)
    count = sum((value.filepath, bool(getattr(value, 'packed_file', None))) != state for value, state in before.items())
    return {'Count': count}


HANDLERS = {
    'TaskNodeSetOrigin': set_origin,
    'TaskNodeSceneCleanup': scene_cleanup,
}
