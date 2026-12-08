# SPDX-License-Identifier: GPL-2.0-or-later
"""Data library assembly and physics setup for task graphs."""

from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path

import bpy

from .production_common import TaskExecutionError, _object_context, run, targets


def _blend_file(value):
    filename = Path(bpy.path.abspath(str(value or ""))).resolve()
    if filename.suffix.lower() != ".blend" or not filename.is_file():
        raise TaskExecutionError(f"Blender file not found: {filename}")
    return filename


def manage_library(node, inputs, ctx):
    context = ctx.bpy_context
    scene = context.scene
    operation = inputs.get("Operation", "LINK")
    if operation in {"LINK", "APPEND"}:
        filename = _blend_file(inputs.get("Blend File"))
        kind = inputs.get("Data Type", "COLLECTIONS").lower()
        pattern = inputs.get("Name Pattern") or "*"
        with bpy.data.libraries.load(str(filename), link=operation == "LINK") as (source, result):
            names = [name for name in getattr(source, kind) if fnmatchcase(name, pattern)]
            if not names:
                raise TaskExecutionError(f"No {kind} match {pattern}")
            setattr(result, kind, names)
        loaded = getattr(result, kind)
        if any(item is None for item in loaded):
            raise TaskExecutionError(f"Cannot load every requested {kind} from {filename}")
        objects = []
        collection = inputs.get("Target Collection") or scene.collection
        if kind == "objects":
            objects = loaded
            if inputs.get("Link to Scene", True):
                for obj in objects:
                    if obj not in collection.objects[:]:
                        collection.objects.link(obj)
        elif kind == "collections":
            for item in loaded:
                if inputs.get("Link to Scene", True) and item not in collection.children[:]:
                    collection.children.link(item)
                objects.extend(item.all_objects)
        return {"Imported Objects": list(dict.fromkeys(objects)), "Count": len(loaded)}

    if operation in {"MAKE_OVERRIDE", "MAKE_LOCAL"}:
        collection = inputs.get("Collection")
        items = list(inputs.get("Objects") or [])
        if collection is not None:
            items.append(collection)
        if not items:
            raise TaskExecutionError("Select linked objects or a collection")
        linked = [item for item in dict.fromkeys(items) if item.library is not None]
        for item in linked:
            if operation == "MAKE_OVERRIDE":
                item.override_hierarchy_create(scene, context.view_layer, do_fully_editable=True)
            else:
                item.make_local()
        return {"Count": len(linked)}

    reference = str(inputs.get("Library Name") or "")
    library = bpy.data.libraries.get(reference)
    if library is None:
        library = next((lib for lib in bpy.data.libraries if lib.filepath == reference), None)
    if library is None:
        raise TaskExecutionError(f"Linked library not found: {reference}")
    if operation == "RELOAD_LIBRARY":
        library.reload()
    else:
        filename = _blend_file(inputs.get("New Blend Path"))
        run(
            bpy.ops.wm.lib_relocate,
            library=library.name,
            filepath=str(filename),
            directory=str(filename.parent),
            filename=filename.name,
        )
    return {"Count": 1}


@contextmanager
def _active_object(ctx, obj):
    with _object_context(ctx, [obj]):
        with ctx.bpy_context.temp_override(
            object=obj, active_object=obj, selected_objects=[obj], selected_editable_objects=[obj]
        ):
            yield


def setup_rigid_body(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    operation = inputs.get("Operation", "ADD_OR_CONFIGURE")
    if operation == "SETUP_WORLD":
        if scene.rigidbody_world is None:
            run(bpy.ops.rigidbody.world_add)
        world = scene.rigidbody_world
        world.substeps_per_frame = inputs.get("Substeps Per Frame", 10)
        world.solver_iterations = inputs.get("Solver Iterations", 10)
        world.time_scale = inputs.get("Time Scale", 1)
        scene.gravity = inputs.get("Gravity", (0, 0, -9.81))
        return {}
    if operation == "ADD_CONSTRAINT":
        host = inputs.get("Constraint Object")
        body_one, body_two = inputs.get("Object 1"), inputs.get("Object 2")
        if host is None or body_one is None or body_two is None or body_one == body_two:
            raise TaskExecutionError("Choose a constraint object and two different rigid bodies")
        if any(body.rigid_body is None for body in (body_one, body_two)):
            raise TaskExecutionError("Both constrained objects must have rigid bodies")
        kind = inputs.get("Constraint Type", "FIXED")
        if host.rigid_body_constraint is None:
            with _active_object(ctx, host):
                run(bpy.ops.rigidbody.constraint_add, type=kind)
        constraint = host.rigid_body_constraint
        constraint.type = kind
        constraint.object1, constraint.object2 = body_one, body_two
        constraint.use_breaking = inputs.get("Breakable", False)
        constraint.breaking_threshold = inputs.get("Breaking Threshold", 10)
        return {}
    for obj in targets(inputs, ctx, "MESH"):
        if operation == "REMOVE":
            if obj.rigid_body is not None:
                with _active_object(ctx, obj):
                    run(bpy.ops.rigidbody.object_remove)
            continue
        kind = inputs.get("Body Type", "ACTIVE")
        if obj.rigid_body is None:
            with _active_object(ctx, obj):
                run(bpy.ops.rigidbody.object_add, type=kind)
        body = obj.rigid_body
        body.type = kind
        body.collision_shape = inputs.get("Collision Shape", "CONVEX_HULL")
        body.mass = inputs.get("Mass", 1)
        body.friction = inputs.get("Friction", 0.5)
        body.restitution = inputs.get("Bounciness", 0)
        body.use_margin = True
        body.collision_margin = inputs.get("Collision Margin", 0.04)
        body.enabled = inputs.get("Dynamic", True)
        body.kinematic = inputs.get("Animated", False)
    return {}


def setup_force_field(node, inputs, ctx):
    operation = inputs.get("Operation", "ADD_OR_CONFIGURE")
    for obj in targets(inputs, ctx):
        field = obj.field
        if operation == "REMOVE":
            if field is not None:
                field.type = "NONE"
            continue
        if field is None:
            with _active_object(ctx, obj):
                run(bpy.ops.object.forcefield_toggle)
            field = obj.field
        field.type = inputs.get("Field Type", "FORCE")
        field.strength = inputs.get("Strength", 1)
        field.flow = inputs.get("Flow", 0)
        field.noise = inputs.get("Noise Amount", 0)
        field.size = inputs.get("Size", 1)
        field.falloff_power = inputs.get("Falloff Power", 0)
        field.use_max_distance = inputs.get("Use Max Distance", False)
        if field.use_max_distance:
            field.distance_max = inputs.get("Max Distance", 10)
    return {}


HANDLERS = {
    "TaskNodeManageLibrary": manage_library,
    "TaskNodeSetupRigidBody": setup_rigid_body,
    "TaskNodeSetupForceField": setup_force_field,
}
