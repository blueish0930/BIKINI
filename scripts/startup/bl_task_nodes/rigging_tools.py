# SPDX-License-Identifier: GPL-2.0-or-later
"""Constraint, pose and weight actions using typed Settings and explicit owners."""

import fnmatch, math
import bpy
from .production_common import targets, run, _object_context, TaskExecutionError
from .executors import _require_settings_target, _clean_settings, _apply_rna_settings


def modify_constraints(node, inputs, ctx):
    objects = targets(inputs, ctx)
    owner = inputs.get("Owner", "OBJECT")
    operation = inputs.get("Operation", "ADD")
    bone_name = str(inputs.get("Bone Name") or "")
    name = str(inputs.get("Constraint Name") or "")
    settings = dict(inputs.get("Settings") or {})
    _require_settings_target(settings, {"CONSTRAINT"})
    constraint_type = settings.pop("__task_constraint_type__", None)
    settings = _clean_settings(settings)
    if operation == "ADD" and not constraint_type:
        raise TaskExecutionError("Connect Settings in Constraint mode before adding constraints")
    owners = []
    for obj in objects:
        if owner == "POSE_BONE":
            bone = obj.pose.bones.get(bone_name) if obj.type == "ARMATURE" and obj.pose else None
            if not bone:
                raise TaskExecutionError(f"Pose bone not found on {obj.name}: {bone_name}")
            owners.append((obj, bone.constraints))
        else:
            owners.append((obj, obj.constraints))
    for obj, constraints in owners:
        if operation == "CLEAR_ALL":
            for constraint in list(constraints):
                constraints.remove(constraint)
            continue
        constraint = constraints.get(name) if name else None
        if operation == "ADD":
            constraint = constraints.new(constraint_type)
            if name:
                constraint.name = name
        elif constraint is None:
            raise TaskExecutionError(f"Constraint not found on {obj.name}: {name}")
        if operation in {"ADD", "CONFIGURE"}:
            if constraint_type and constraint.type != constraint_type:
                raise TaskExecutionError(
                    "Constraint Settings type does not match the existing constraint"
                )
            _apply_rna_settings(constraint, settings)
            constraint.influence = float(inputs.get("Influence", 1))
            constraint.mute = not bool(inputs.get("Enabled", True))
        elif operation == "REMOVE":
            constraints.remove(constraint)
        elif operation == "APPLY":
            with _object_context(ctx, [obj]):
                if owner == "POSE_BONE":
                    run(bpy.ops.object.mode_set, mode="POSE")
                    obj.data.bones.active = obj.data.bones[bone_name]
                run(bpy.ops.constraint.apply, constraint=constraint.name, owner=owner)
    ctx.bpy_context.view_layer.update()
    return {}


def armature_pose(node, inputs, ctx):
    objects = targets(inputs, ctx, "ARMATURE")
    operation = inputs.get("Operation", "RESET_TRANSFORMS")
    for obj in objects:
        if operation in {"SET_POSE_POSITION", "SET_REST_POSITION"}:
            obj.data.pose_position = "POSE" if operation == "SET_POSE_POSITION" else "REST"
        elif operation == "RESET_TRANSFORMS":
            for bone in obj.pose.bones:
                if not fnmatch.fnmatchcase(bone.name, str(inputs.get("Bone Pattern") or "*")):
                    continue
                if inputs.get("Reset Location", True):
                    bone.location = (0, 0, 0)
                if inputs.get("Reset Rotation", True):
                    bone.rotation_quaternion = (1, 0, 0, 0)
                    bone.rotation_euler = (0, 0, 0)
                    bone.rotation_axis_angle = (0, 0, 1, 0)
                if inputs.get("Reset Scale", True):
                    bone.scale = (1, 1, 1)
        else:
            with _object_context(ctx, [obj]):
                run(bpy.ops.object.mode_set, mode="POSE")
                run(bpy.ops.pose.armature_apply, selected=False)
    ctx.bpy_context.view_layer.update()
    return {}


def bind_weight(node, inputs, ctx):
    objects = targets(inputs, ctx, "MESH")
    operation = inputs.get("Operation", "BIND_ARMATURE")
    if operation == "BIND_ARMATURE":
        armature = inputs.get("Armature")
        if not isinstance(armature, bpy.types.Object) or armature.type != "ARMATURE":
            raise TaskExecutionError("Armature must be an armature object")
        if armature.name not in ctx.bpy_context.view_layer.objects:
            raise TaskExecutionError("Armature is outside the current view layer")
        with _object_context(ctx, [armature, *objects]):
            run(bpy.ops.object.parent_set, type=inputs.get("Bind Mode", "ARMATURE_AUTO"))
        if any(obj.parent != armature for obj in objects):
            raise TaskExecutionError("Armature binding did not finish")
        return {}
    for obj in objects:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        if operation == "TRANSFER_WEIGHTS":
            source = inputs.get("Source Object")
            if not isinstance(source, bpy.types.Object) or source.type != "MESH" or source == obj:
                raise TaskExecutionError(
                    "Source Object must be a different mesh with vertex groups"
                )
            modifier = obj.modifiers.new("_Task_Weight_Transfer", "DATA_TRANSFER")
            modifier_name = modifier.name
            try:
                modifier.object = source
                modifier.use_vert_data = True
                modifier.data_types_verts = {"VGROUP_WEIGHTS"}
                modifier.vert_mapping = inputs.get("Mapping", "NEAREST")
                modifier.layers_vgroup_select_src = "ALL"
                modifier.layers_vgroup_select_dst = "NAME"
                with _object_context(ctx, [obj]):
                    run(
                        bpy.ops.object.datalayout_transfer,
                        modifier=modifier.name,
                        data_type="VGROUP_WEIGHTS",
                        use_delete=False,
                    )
                    run(bpy.ops.object.modifier_apply, modifier=modifier.name)
            finally:
                remaining = obj.modifiers.get(modifier_name)
                if remaining is not None:
                    obj.modifiers.remove(remaining)
            continue
        threshold = float(inputs.get("Threshold", 0.001))
        limit = int(inputs.get("Limit", 4))
        if not math.isfinite(threshold) or threshold < 0:
            raise TaskExecutionError("Threshold must be finite and nonnegative")
        if limit < 1:
            raise TaskExecutionError("Limit must be positive")
        groups = {g.index: g for g in obj.vertex_groups}
        for vertex in obj.data.vertices:
            weights = [(g.group, g.weight) for g in vertex.groups if g.group in groups]
            locked = [(i, w) for i, w in weights if groups[i].lock_weight]
            editable = [(i, w) for i, w in weights if not groups[i].lock_weight]
            if operation == "CLEAN_WEIGHTS":
                for i, w in editable:
                    if w < threshold:
                        groups[i].remove([vertex.index])
            elif operation == "LIMIT_TOTAL":
                if len(locked) > limit:
                    raise TaskExecutionError(
                        "Locked vertex groups exceed the requested influence limit"
                    )
                for i, w in sorted(editable, key=lambda x: (-x[1], x[0]))[limit - len(locked) :]:
                    groups[i].remove([vertex.index])
            else:
                total = sum(w for i, w in editable)
                remaining = max(0, 1 - sum(w for i, w in locked))
                if total > 0:
                    for i, w in editable:
                        groups[i].add([vertex.index], w * remaining / total, "REPLACE")
    ctx.bpy_context.view_layer.update()
    return {}


HANDLERS = {
    "TaskNodeModifyConstraints": modify_constraints,
    "TaskNodeArmaturePose": armature_pose,
    "TaskNodeBindWeight": bind_weight,
}
