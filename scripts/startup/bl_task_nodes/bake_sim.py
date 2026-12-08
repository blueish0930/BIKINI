# SPDX-License-Identifier: GPL-2.0-or-later
"""Native GN bake and physics cache actions, with restored operator context."""

from urllib.parse import quote

import bpy
from .production_common import targets, frame_range, path, run, _object_context, TaskExecutionError


def bake_geometry_nodes(node, inputs, ctx):
    objects = targets(inputs, ctx)
    operation = inputs.get("Operation", "BAKE")
    count = 0
    modifier_name = str(inputs.get("Modifier Name") or "")
    node_name = str(inputs.get("Node Name") or "")
    selected = []
    for obj in objects:
        for modifier in obj.modifiers:
            if modifier.type != "NODES" or (modifier_name and modifier.name != modifier_name):
                continue
            for bake in modifier.bakes:
                if inputs.get("Bake Target") == "BY_NODE_NAME" and (
                    not bake.node or bake.node.name != node_name
                ):
                    continue
                selected.append((obj, modifier, bake))
    if not selected:
        raise TaskExecutionError("No matching Geometry Nodes simulation or bake nodes found")
    op = {
        "BAKE": bpy.ops.object.geometry_node_bake_single,
        "DELETE_BAKE": bpy.ops.object.geometry_node_bake_delete_single,
        "PACK": bpy.ops.object.geometry_node_bake_pack_single,
        "UNPACK": bpy.ops.object.geometry_node_bake_unpack_single,
    }[operation]
    for obj, modifier, bake in selected:
        if operation == "BAKE":
            storage = inputs.get("Bake Storage", "INHERIT")
            if inputs.get("Override Frame Range"):
                bake.use_custom_simulation_frame_range = True
                bake.frame_start, bake.frame_end = frame_range(inputs, ctx.bpy_context.scene)
            if storage != "PACKED" and inputs.get("Bake Directory"):
                root = path(inputs["Bake Directory"], directory=True)
                object_dir = f"Object_{quote(obj.name, safe='')}_"
                modifier_dir = f"Modifier_{quote(modifier.name, safe='')}_"
                bake.directory = str(root / object_dir / modifier_dir / str(bake.bake_id))
                bake.use_custom_path = True
                bake.bake_target = "DISK"
            elif storage != "INHERIT":
                bake.bake_target = storage
        with _object_context(ctx, [obj]):
            options = {"method": "USE_ORIGINAL"} if operation == "UNPACK" else {}
            run(
                op, session_uid=obj.session_uid, modifier_name=modifier.name,
                bake_id=bake.bake_id, **options,
            )
        if operation == "PACK" and bake.bake_target != "PACKED":
            raise TaskExecutionError(f"No disk bake to pack on {obj.name}: {modifier.name}")
        count += 1
    return {"Baked Count": count}


def _caches(obj, kind):
    result = []
    for modifier in obj.modifiers:
        if kind not in {"AUTO", modifier.type}:
            continue
        if modifier.type in {"CLOTH", "SOFT_BODY"}:
            result.append((modifier.type, modifier.point_cache))
        elif modifier.type == "DYNAMIC_PAINT" and modifier.canvas_settings:
            result.extend(
                ("DYNAMIC_PAINT", surface.point_cache)
                for surface in modifier.canvas_settings.canvas_surfaces
            )
        elif modifier.type == "FLUID" and modifier.fluid_type == "DOMAIN":
            result.append(("FLUID", modifier.domain_settings))
    if kind in {"AUTO", "PARTICLES"}:
        result.extend(("PARTICLES", system.point_cache) for system in obj.particle_systems)
    return result


def _set_cache_directory(cache, kind, directory):
    if kind == "FLUID":
        cache.cache_directory = directory
        return
    if cache.is_baked:
        if cache.use_custom_directory and cache.filepath == directory:
            return
        raise TaskExecutionError("Free the existing bake before changing its directory")
    if cache.use_external:
        raise TaskExecutionError("Disable External on the point cache before baking to a directory")
    cache.filepath = directory
    cache.use_custom_directory = True
    cache.use_disk_cache = True
    if not cache.use_disk_cache:
        raise TaskExecutionError("This simulation does not support a disk cache")


def bake_physics(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    operation = inputs.get("Operation", "BAKE")
    kind = inputs.get("Physics Type", "AUTO")
    baking = operation in {"BAKE", "BAKE_ALL_DYNAMICS"}
    directory = (
        str(path(inputs["Bake Directory"], directory=True))
        if baking and inputs.get("Bake Directory")
        else ""
    )
    if operation in {"BAKE_ALL_DYNAMICS", "FREE_ALL_DYNAMICS"}:
        caches = [pc for obj in scene.objects for typ, pc in _caches(obj, "AUTO") if typ != "FLUID"]
        if scene.rigidbody_world:
            caches.append(scene.rigidbody_world.point_cache)
        if directory:
            for pc in caches:
                _set_cache_directory(pc, "POINT_CACHE", directory)
        if baking and inputs.get("Override Frame Range"):
            for pc in caches:
                pc.frame_start, pc.frame_end = frame_range(inputs, scene)
        run(bpy.ops.ptcache.bake_all, bake=True) if baking else run(bpy.ops.ptcache.free_bake_all)
        return {"Baked Count": len(caches)}
    if kind == "RIGID_BODY_WORLD":
        if not scene.rigidbody_world:
            raise TaskExecutionError("The scene has no Rigid Body World")
        pairs = [(None, "RIGID_BODY_WORLD", scene.rigidbody_world.point_cache)]
    else:
        pairs = [(obj, typ, pc) for obj in targets(inputs, ctx) for typ, pc in _caches(obj, kind)]
    if not pairs:
        raise TaskExecutionError("No matching physics simulation cache found")
    count = 0
    for obj, typ, pc in pairs:
        if directory:
            _set_cache_directory(pc, typ, directory)
        if baking and inputs.get("Override Frame Range"):
            start, end = frame_range(inputs, scene)
            if typ == "FLUID":
                pc.cache_frame_start = start
                pc.cache_frame_end = end
            else:
                pc.frame_start = start
                pc.frame_end = end
        if typ == "FLUID":
            if not pc.cache_directory:
                raise TaskExecutionError("Set a Fluid domain cache directory before baking")
            stage = inputs.get("Fluid Stage", "ALL").lower()
            prefix = "bake_" if baking else "free_"
            with _object_context(ctx, [obj]):
                run(getattr(bpy.ops.fluid, prefix + stage))
        else:
            override = {"point_cache": pc}
            if obj:
                override.update(object=obj, active_object=obj)
            with ctx.bpy_context.temp_override(**override):
                run(bpy.ops.ptcache.bake, bake=True) if baking else run(bpy.ops.ptcache.free_bake)
        count += 1
    return {"Baked Count": count}


def bake_animation(node, inputs, ctx):
    objects = targets(inputs, ctx)
    start, end = frame_range(inputs, ctx.bpy_context.scene)
    step = int(inputs.get("Frame Step", 1))
    if step < 1:
        raise TaskExecutionError("Frame Step must be positive")
    pose = inputs.get("Bake Data", "OBJECT") == "POSE"
    if pose and any(o.type != "ARMATURE" for o in objects):
        raise TaskExecutionError("Pose baking requires armatures")
    frame = ctx.bpy_context.scene.frame_current
    subframe = ctx.bpy_context.scene.frame_subframe
    try:
        with _object_context(ctx, objects):
            if pose:
                run(bpy.ops.object.mode_set, mode="POSE")
                run(bpy.ops.pose.select_all, action="SELECT")
            run(
                bpy.ops.nla.bake,
                frame_start=start,
                frame_end=end,
                step=step,
                only_selected=True,
                visual_keying=bool(inputs.get("Visual Keying", True)),
                clear_constraints=bool(inputs.get("Clear Constraints", False)),
                clear_parents=bool(inputs.get("Clear Parents", False)),
                use_current_action=bool(inputs.get("Overwrite Current Action", True)),
                clean_curves=bool(inputs.get("Clean Curves", False)),
                bake_types={"POSE" if pose else "OBJECT"},
            )
    finally:
        ctx.bpy_context.scene.frame_set(frame, subframe=subframe)
    return {}


HANDLERS = {
    "TaskNodeBakeGeometryNodes": bake_geometry_nodes,
    "TaskNodeBakePhysics": bake_physics,
    "TaskNodeBakeAnimation": bake_animation,
}
