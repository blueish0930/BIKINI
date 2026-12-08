# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Scene-independent geometry values owned by one Task execution session."""

import hashlib
import json
import math
import random

import bmesh
import bpy

from .executors import TaskExecutionError


COLLECTIONS = {'MESH': 'meshes', 'CURVE': 'hair_curves', 'POINTCLOUD': 'pointclouds'}
OBJECT_KINDS = {'MESH': 'MESH', 'CURVE': 'CURVE', 'CURVES': 'CURVE',
                'SURFACE': 'CURVE', 'FONT': 'CURVE', 'POINTCLOUD': 'POINTCLOUD'}


class GeometryValue:
    """One or more native geometry components; never an Object or a scene link."""

    def __init__(self, components):
        self.components = {kind: data for kind, data in components.items() if data is not None}

    def __repr__(self):
        return '<Geometry: ' + ', '.join(self.components) + '>'

    def fingerprint(self):
        result = {}
        for kind, data in sorted(self.components.items()):
            attributes = []
            for attr in sorted(data.attributes, key=lambda a: a.name):
                values = []
                for item in attr.data:
                    for field in ('value', 'vector', 'color'):
                        if hasattr(item, field):
                            value = getattr(item, field)
                            if isinstance(value, bytes):
                                value = 'bytes:' + value.hex()
                            values.append(list(value) if hasattr(value, '__len__') and not isinstance(value, str) else value)
                            break
                attributes.append((attr.name, attr.domain, attr.data_type, values))
            topology = ([p.loop_total for p in data.polygons] if kind == 'MESH' else
                        [c.points_length for c in data.curves] if kind == 'CURVE' else [])
            payload = (attributes, topology, [m.name_full if m else None for m in data.materials])
            result[kind] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return {'__geometry__': result}


class GeometryPool:
    def __init__(self):
        self.data = {}
        self.primitives = {}

    def own(self, data):
        if data is not None:
            self.data[data.as_pointer()] = data
            # Protect live task data from Scene Cleanup / Purge Orphans.
            data.use_fake_user = True
        return data

    def clear(self):
        self.primitives.clear()
        for data in self.data.values():
            try:
                data.use_fake_user = False
                if data.users == 0:
                    if isinstance(data, bpy.types.Mesh):
                        bpy.data.meshes.remove(data)
                    elif isinstance(data, bpy.types.Curves):
                        bpy.data.hair_curves.remove(data)
                    elif isinstance(data, bpy.types.PointCloud):
                        bpy.data.pointclouds.remove(data)
            except ReferenceError:
                pass
        self.data.clear()


def _pool(ctx):
    if not hasattr(ctx.session, '_geometry_data_pool'):
        ctx.session._geometry_data_pool = GeometryPool()
    return ctx.session._geometry_data_pool


def _number(inputs, key, default, minimum=0):
    value = float(inputs.get(key, default))
    if not math.isfinite(value) or value < minimum:
        raise TaskExecutionError(f'{key} must be finite and at least {minimum}')
    return value


def _mesh(kind, inputs, pool):
    size = _number(inputs, 'Size', 2)
    radius = _number(inputs, 'Radius', 1)
    depth = _number(inputs, 'Depth', 2)
    segments = max(3, min(1024, int(inputs.get('Segments', 32))))
    rings = max(3, min(1024, int(inputs.get('Rings', 16))))
    data = pool.own(bpy.data.meshes.new('Task Geometry'))
    if kind == 'TORUS':
        minor = _number(inputs, 'Minor Radius', .25)
        vertices = []
        for i in range(segments):
            u = math.tau * i / segments
            for j in range(rings):
                v = math.tau * j / rings
                r = radius + minor * math.cos(v)
                vertices.append((r * math.cos(u), r * math.sin(u), minor * math.sin(v)))
        faces = [(i * rings + j, ((i + 1) % segments) * rings + j,
                  ((i + 1) % segments) * rings + (j + 1) % rings, i * rings + (j + 1) % rings)
                 for i in range(segments) for j in range(rings)]
        data.from_pydata(vertices, [], faces)
        uv = data.uv_layers.new(name='UVMap')
        for face in data.polygons:
            i, j = divmod(face.index, rings)
            for loop, coord in zip(face.loop_indices, ((i / segments, j / rings),
                    ((i + 1) / segments, j / rings), ((i + 1) / segments, (j + 1) / rings),
                    (i / segments, (j + 1) / rings))):
                uv.data[loop].uv = coord
        data.update()
        return data
    bm = bmesh.new()
    try:
        bm.loops.layers.uv.new('UVMap')
        if kind == 'CUBE':
            bmesh.ops.create_cube(bm, size=size, calc_uvs=True)
        elif kind in {'PLANE', 'GRID'}:
            x = max(2, min(1024, int(inputs.get('Vertices X', 8)))) if kind == 'GRID' else 2
            y = max(2, min(1024, int(inputs.get('Vertices Y', 8)))) if kind == 'GRID' else 2
            bmesh.ops.create_grid(bm, x_segments=x - 1, y_segments=y - 1, size=size / 2, calc_uvs=True)
        elif kind == 'UV_SPHERE':
            bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius, calc_uvs=True)
        elif kind == 'ICO_SPHERE':
            bmesh.ops.create_icosphere(bm, subdivisions=max(1, min(8, int(inputs.get('Subdivisions', 2)))), radius=radius, calc_uvs=True)
        elif kind in {'CYLINDER', 'CONE'}:
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                                 radius1=radius, radius2=radius if kind == 'CYLINDER' else _number(inputs, 'Top Radius', 0),
                                 depth=depth, calc_uvs=True)
        elif kind == 'MONKEY':
            bmesh.ops.create_monkey(bm, calc_uvs=True)
        else:
            raise TaskExecutionError(f'Unsupported mesh primitive: {kind}')
        bm.to_mesh(data)
        data.update()
    finally:
        bm.free()
    return data


def _attribute(data, name, data_type, domain, values, field='value'):
    attr = data.attributes.get(name) or data.attributes.new(name, data_type, domain)
    attr.data.foreach_set(field, values)
    return attr


def _curve(kind, inputs, pool):
    radius = _number(inputs, 'Radius', 1)
    resolution = max(3, min(4096, int(inputs.get('Resolution', 32))))
    if kind == 'LINE':
        half = _number(inputs, 'Length', 2) / 2
        positions = [(-half, 0, 0), (half, 0, 0)]
    elif kind == 'BEZIER':
        positions = [tuple(inputs.get('Start', (-1, 0, 0))), tuple(inputs.get('End', (1, 0, 0)))]
    elif kind in {'CIRCLE', 'ARC', 'SPIRAL'}:
        start = float(inputs.get('Start Angle', 0)) if kind == 'ARC' else 0
        sweep = float(inputs.get('Sweep Angle', math.pi)) if kind == 'ARC' else math.tau
        height = 0
        count = resolution if kind == 'CIRCLE' else resolution + 1
        if kind == 'SPIRAL':
            turns = _number(inputs, 'Turns', 3, .01)
            count = math.ceil(turns * resolution) + 1
            sweep = math.tau * turns
            height = float(inputs.get('Height', 2))
        positions = [(radius * math.cos(start + sweep * i / (count if kind == 'CIRCLE' else count - 1)),
                      radius * math.sin(start + sweep * i / (count if kind == 'CIRCLE' else count - 1)),
                      height * i / max(1, count - 1)) for i in range(count)]
    else:
        raise TaskExecutionError(f'Unsupported curve primitive: {kind}')
    if any(not math.isfinite(v) for p in positions for v in p):
        raise TaskExecutionError('Curve coordinates must be finite')
    data = pool.own(bpy.data.hair_curves.new('Task Geometry'))
    data.add_curves([len(positions)])
    data.set_types(type='BEZIER' if kind == 'BEZIER' else 'POLY')
    _attribute(data, 'position', 'FLOAT_VECTOR', 'POINT', [v for p in positions for v in p], 'vector')
    _attribute(data, 'cyclic', 'BOOLEAN', 'CURVE', [kind == 'CIRCLE'])
    _attribute(data, 'resolution', 'INT', 'CURVE', [resolution])
    if kind == 'BEZIER':
        start, end = positions
        sh = tuple(inputs.get('Start Handle', (-.33, 1, 0)))
        eh = tuple(inputs.get('End Handle', (.33, 1, 0)))
        left = [2 * a - b for a, b in zip(start, sh)] + list(eh)
        right = list(sh) + [2 * a - b for a, b in zip(end, eh)]
        _attribute(data, 'handle_left', 'FLOAT_VECTOR', 'POINT', left, 'vector')
        _attribute(data, 'handle_right', 'FLOAT_VECTOR', 'POINT', right, 'vector')
        _attribute(data, 'handle_type_left', 'INT8', 'POINT', [0, 0])
        _attribute(data, 'handle_type_right', 'INT8', 'POINT', [0, 0])
    return data


def _pointcloud(kind, inputs, pool):
    count = max(0, min(1000000, int(inputs.get('Count', 64))))
    size = _number(inputs, 'Size', 2)
    radius = _number(inputs, 'Radius', 1)
    point_radius = _number(inputs, 'Point Radius', .05)
    if kind == 'GRID':
        side = math.ceil(count ** (1 / 3)) if count else 0
        positions = [tuple(size * (a / (side - 1) - .5) if side > 1 else 0
                           for a in (i % side, (i // side) % side, i // (side * side))) for i in range(count)]
    elif kind == 'SPHERE':
        positions = []
        for i in range(count):
            z = 1 - 2 * (i + .5) / count
            r = math.sqrt(max(0, 1 - z * z))
            angle = i * math.pi * (3 - math.sqrt(5))
            positions.append((radius * r * math.cos(angle), radius * r * math.sin(angle), radius * z))
    elif kind == 'RANDOM':
        rng = random.Random(int(inputs.get('Seed', 0)))
        positions = [tuple(rng.uniform(-size / 2, size / 2) for _ in range(3)) for _ in range(count)]
    else:
        raise TaskExecutionError(f'Unsupported point cloud primitive: {kind}')
    data = pool.own(bpy.data.pointclouds.new('Task Geometry'))
    data.resize(count)
    _attribute(data, 'position', 'FLOAT_VECTOR', 'POINT', [v for p in positions for v in p], 'vector')
    _attribute(data, 'radius', 'FLOAT', 'POINT', [point_radius] * count)
    return data


def create_primitive(node, inputs, ctx):
    pool = _pool(ctx)
    data_type = node.data_type
    primitive = str(inputs.get('Primitive') or {'MESH': 'CUBE', 'CURVE': 'LINE', 'POINTCLOUD': 'GRID'}[data_type])
    key = (data_type, primitive, tuple(sorted((key, tuple(value) if hasattr(value, '__iter__') and not isinstance(value, str) else value)
                                            for key, value in inputs.items())))
    if key not in pool.primitives:
        generator = {'MESH': _mesh, 'CURVE': _curve, 'POINTCLOUD': _pointcloud}[data_type]
        pool.primitives[key] = GeometryValue({data_type: generator(primitive, inputs, pool)})
    return {'Geometry': pool.primitives[key]}


def get_object_data(node, inputs, ctx):
    obj = inputs.get('Object')
    if not isinstance(obj, bpy.types.Object):
        raise TaskExecutionError('Connect an Object to read geometry')
    pool = _pool(ctx)
    components = {kind: pool.own(ctx.tree.geometry_read(object=obj, component=kind,
                   evaluated=bool(inputs.get('Evaluated', False)))) for kind in COLLECTIONS}
    value = GeometryValue(components)
    if not value.components:
        raise TaskExecutionError(f"Object '{obj.name}' contains no supported geometry")
    return {'Geometry': value}


def _materials(data, materials):
    incoming = list(data.materials)
    merged = list(materials)
    for material in incoming:
        if material not in merged:
            merged.append(material)
    mapping = [merged.index(material) for material in incoming]
    data.materials.clear()
    for material in merged:
        data.materials.append(material)
    if isinstance(data, bpy.types.Mesh):
        for face in data.polygons:
            face.material_index = mapping[face.material_index] if face.material_index < len(mapping) else 0
    else:
        attr = data.attributes.get('material_index')
        if attr:
            for item in attr.data:
                item.value = mapping[item.value] if 0 <= item.value < len(mapping) else 0


def set_object_data(node, inputs, ctx):
    from .artist_tools import _targets, _object_context
    value = inputs.get('Geometry')
    if not isinstance(value, GeometryValue) or not value.components:
        raise TaskExecutionError('Connect a Geometry value to Set Object Data')
    objects = _targets(inputs, ctx)
    mode = inputs.get('Mode', 'REPLACE')
    if mode not in {'REPLACE', 'APPEND'}:
        raise TaskExecutionError(f'Unsupported geometry mode: {mode}')
    plan = []
    for obj in objects:
        if obj.type not in OBJECT_KINDS:
            raise TaskExecutionError(f"Target '{obj.name}' must already be a geometry object; use Create Object or Convert Object first")
        kind = OBJECT_KINDS.get(obj.type)
        if kind not in value.components:
            raise TaskExecutionError(f"Geometry type mismatch on '{obj.name}': {obj.type}; use Convert Object to change its type")
        if mode == 'APPEND' and obj.data is not None and OBJECT_KINDS.get(obj.type) != kind:
            raise TaskExecutionError('Append requires matching geometry types')
        plan.append((obj, kind))
    pool = _pool(ctx)
    shared = {}
    with _object_context(ctx, objects):
        for obj, kind in plan:
            source = value.components[kind]
            keep = bool(inputs.get('Keep Materials', True))
            original_slots = [(slot.link, slot.material) for slot in obj.material_slots]
            materials = [material for _, material in original_slots] if keep else []
            key = (source.as_pointer(), mode, obj.data.as_pointer() if mode == 'APPEND' and obj.data else 0,
                   tuple(material.as_pointer() if material else 0 for material in materials))
            data = shared.get(key) if inputs.get('Share Data', False) else None
            if data is None:
                data = pool.own(source.copy())
                if mode == 'APPEND' and obj.data is not None:
                    base = pool.own(ctx.tree.geometry_read(object=obj, component=kind, evaluated=False))
                    if base is None:
                        raise TaskExecutionError(f"Cannot append to '{obj.name}'")
                    if keep:
                        _materials(base, materials)
                    else:
                        base.materials.clear()
                    data = pool.own(ctx.tree.geometry_join(first=base, second=data))
                elif keep:
                    _materials(data, materials)
                shared[key] = data
            if not ctx.tree.geometry_assign(object=obj, data=data):
                raise TaskExecutionError(f"Cannot assign geometry to '{obj.name}'")
            if keep:
                for slot, (link, material) in zip(obj.material_slots, original_slots):
                    slot.link = link
                    slot.material = material
    return {}


def convert_object(node, inputs, ctx):
    from .artist_tools import _targets, _object_context, _op, _alive
    objects = _targets(inputs, ctx)
    target = inputs.get('Type', 'MESH')
    if target not in COLLECTIONS:
        raise TaskExecutionError(f'Unsupported conversion target: {target}')
    converted = []
    with _object_context(ctx, objects):
        temporary_tree = None
        temporary_modifiers = []
        original_data = {obj.data.as_pointer() for obj in objects if obj.data is not None}
        try:
            # Blender's conversion operator can remap shared data users. Isolate the
            # explicitly selected targets so unrelated objects keep their original type/data.
            for obj in objects:
                if obj.type not in OBJECT_KINDS:
                    raise TaskExecutionError(f"Object '{obj.name}' has no convertible geometry")
                if obj.data is not None:
                    obj.data = _pool(ctx).own(obj.data.copy())
            if any(OBJECT_KINDS.get(obj.type) != target for obj in objects):
                temporary_tree = bpy.data.node_groups.new('_TaskExplicitConversion', 'GeometryNodeTree')
                temporary_tree.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
                temporary_tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
                entry = temporary_tree.nodes.new('NodeGroupInput')
                realize = temporary_tree.nodes.new('GeometryNodeRealizeInstances')
                separate = temporary_tree.nodes.new('GeometryNodeSeparateComponents')
                join = temporary_tree.nodes.new('GeometryNodeJoinGeometry')
                end = temporary_tree.nodes.new('NodeGroupOutput')
                temporary_tree.links.new(entry.outputs['Geometry'], realize.inputs['Geometry'])
                temporary_tree.links.new(realize.outputs['Geometry'], separate.inputs['Geometry'])
                socket_name = {'MESH':'Mesh','CURVE':'Curve','POINTCLOUD':'Point Cloud'}[target]
                temporary_tree.links.new(separate.outputs[socket_name], join.inputs['Geometry'])
                recipes = {
                    'MESH': [('GeometryNodeCurveToMesh','Curve','Curve','Mesh'),
                             ('GeometryNodePointsToVertices','Point Cloud','Points','Mesh')],
                    'CURVE': [('GeometryNodeMeshToCurve','Mesh','Mesh','Curve'),
                              ('GeometryNodePointsToCurves','Point Cloud','Points','Curves')],
                    'POINTCLOUD': [('GeometryNodeMeshToPoints','Mesh','Mesh','Points'),
                                   ('GeometryNodeCurveToPoints','Curve','Curve','Points')],
                }
                for node_type, source, input_name, output_name in recipes[target]:
                    converter = temporary_tree.nodes.new(node_type)
                    if node_type == 'GeometryNodeMeshToPoints': converter.mode = 'VERTICES'
                    if node_type == 'GeometryNodeCurveToPoints': converter.mode = 'EVALUATED'
                    temporary_tree.links.new(separate.outputs[source], converter.inputs[input_name])
                    temporary_tree.links.new(converter.outputs[output_name], join.inputs['Geometry'])
                temporary_tree.links.new(join.outputs['Geometry'], end.inputs['Geometry'])
                for obj in objects:
                    if obj.type not in OBJECT_KINDS:
                        raise TaskExecutionError(f"Object '{obj.name}' has no convertible geometry")
                    mod = obj.modifiers.new('_TaskExplicitConversion', 'NODES')
                    mod.node_group = temporary_tree
                    temporary_modifiers.append((obj, mod.name))
            ctx.bpy_context.view_layer.update()
            pool = _pool(ctx)
            prepared = {}
            for obj in objects:
                data = pool.own(ctx.tree.geometry_read(object=obj, component=target, evaluated=True))
                if data is None:
                    raise TaskExecutionError(f"Object '{obj.name}' produced no {target} geometry to convert")
                prepared[obj.name] = data
            _op(bpy.ops.object.convert, target='CURVES' if target == 'CURVE' else target)
            ctx.bpy_context.view_layer.update()
            converted = [obj for obj in ctx.bpy_context.selected_objects if _alive(obj)]
            if not converted or any(OBJECT_KINDS.get(obj.type) != target for obj in converted):
                raise TaskExecutionError(f'Blender could not convert the targets to {target}')
            for obj in converted:
                if obj.data is not None and obj.data.as_pointer() not in original_data:
                    pool.own(obj.data)
                data = prepared.get(obj.name)
                if data is None or not ctx.tree.geometry_assign(object=obj, data=data):
                    raise TaskExecutionError(f"Cannot finalize explicit conversion of '{obj.name}'")
        finally:
            for obj, name in temporary_modifiers:
                if _alive(obj) and name in obj.modifiers: obj.modifiers.remove(obj.modifiers[name])
            if temporary_tree is not None and temporary_tree.users == 0:
                bpy.data.node_groups.remove(temporary_tree)
    return {'Objects': converted}


HANDLERS = {
    'TaskNodeConvertObject': convert_object,
    'TaskNodeCreatePrimitive': create_primitive,
    'TaskNodeGetObjectData': get_object_data,
    'TaskNodeSetObjectData': set_object_data,
}
