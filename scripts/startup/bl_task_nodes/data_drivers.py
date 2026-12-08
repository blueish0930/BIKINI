# SPDX-License-Identifier: GPL-2.0-or-later
"""Driver bindings, custom properties, and mesh data layers for task graphs."""

import bpy

from .production_common import TaskExecutionError, targets


def manage_drivers(node, inputs, ctx):
    objects = targets(inputs, ctx)
    operation = inputs.get("Operation", "ADD_OR_UPDATE")
    if operation == "CLEAR_ALL":
        for obj in objects:
            if obj.animation_data:
                drivers = obj.animation_data.drivers
                for curve in list(drivers):
                    drivers.remove(curve)
        return {}
    data_path = str(inputs.get("Data Path") or "").strip()
    index = int(inputs.get("Index", -1))
    if not data_path or index < -1:
        raise TaskExecutionError("Choose a Data Path and an Index of -1 or greater")
    target = inputs.get("Target Object")
    kind = inputs.get("Variable Type", "SINGLE_PROP")
    other = inputs.get("Second Target")
    if operation == "ADD_OR_UPDATE":
        if target is None:
            raise TaskExecutionError("Choose the object that provides the driver variable")
        if kind in {"ROTATION_DIFF", "LOC_DIFF"} and other is None:
            raise TaskExecutionError("Difference variables require a Second Target")
        if kind == "SINGLE_PROP":
            source_path = str(inputs.get("Target Path") or "")
            if not source_path:
                raise TaskExecutionError("Single Property requires Target Path")
            target.path_resolve(source_path)
    for obj in objects:
        if operation == "REMOVE":
            obj.driver_remove(data_path, index)
            continue
        obj.path_resolve(data_path)
        added = obj.driver_add(data_path, index)
        for curve in added if isinstance(added, (tuple, list)) else [added]:
            driver = curve.driver
            driver.type = "SCRIPTED"
            name = inputs.get("Variable Name") or "var"
            variable = next((item for item in driver.variables if item.name == name), None)
            if variable is None:
                variable = driver.variables.new()
                variable.name = name
            variable.type = kind
            first = variable.targets[0]
            first.id = target
            if kind == "SINGLE_PROP":
                first.data_path = source_path
            else:
                first.bone_target = inputs.get("Target Bone") or ""
                if kind == "TRANSFORMS":
                    first.transform_type = inputs.get("Transform Type", "LOC_X")
                    first.transform_space = inputs.get("Transform Space", "WORLD_SPACE")
                else:
                    second = variable.targets[1]
                    second.id = other
                    second.bone_target = inputs.get("Second Bone") or ""
            expression = str(inputs.get("Expression") or "")
            if expression:
                driver.expression = expression
    return {}


def _property_owners(inputs, ctx):
    owner_type = inputs.get("Target Type", "OBJECT")
    if owner_type == "OBJECT":
        return targets(inputs, ctx)
    if owner_type == "POSE_BONE":
        name = inputs.get("Bone Name") or ""
        bones = [obj.pose.bones.get(name) for obj in targets(inputs, ctx, "ARMATURE")]
        if None in bones:
            raise TaskExecutionError(f"Pose bone not found: {name}")
        return bones
    if owner_type == "SCENE":
        name = inputs.get("Scene Name")
        owner = bpy.data.scenes.get(name) if name else ctx.bpy_context.scene
    else:
        owner = inputs.get(owner_type.title())
    if owner is None:
        raise TaskExecutionError(f"Select the {owner_type.lower()} that owns the property")
    return [owner]


def custom_properties(node, inputs, ctx):
    name = str(inputs.get("Property Name") or "").strip()
    if not name:
        raise TaskExecutionError("Property Name is required")
    owners = _property_owners(inputs, ctx)
    if inputs.get("Operation") == "REMOVE":
        for owner in owners:
            if name in owner:
                del owner[name]
                (owner if isinstance(owner, bpy.types.ID) else owner.id_data).update_tag()
        return {}
    value_type = inputs.get("Value Type", "FLOAT").title()
    value = inputs[value_type]
    if value_type in {"Color", "Vector"}:
        value = list(value)
    meta = {}
    if inputs.get("Configure UI"):
        description = str(inputs.get("Description") or "")
        if description:
            meta["description"] = description
        if value_type in {"Float", "Int", "Vector", "Color"}:
            cast = int if value_type == "Int" else float
            low, high = cast(inputs.get("Min", 0)), cast(inputs.get("Max", 1))
            if low > high:
                raise TaskExecutionError("Min must be no greater than Max")
            meta.update(min=low, max=high, soft_min=low, soft_max=high)
            meta["subtype"] = inputs.get("Subtype", "NONE")
    for owner in owners:
        owner[name] = value
        if meta:
            owner.id_properties_ui(name).update(**meta)
        (owner if isinstance(owner, bpy.types.ID) else owner.id_data).update_tag()
    return {}


def _mesh_layer(obj, kind):
    if kind == "VERTEX_GROUP":
        return obj.vertex_groups
    if kind == "UV_MAP":
        return obj.data.uv_layers
    if kind == "COLOR_ATTRIBUTE":
        return obj.data.color_attributes
    return obj.data.attributes


def mesh_data_layers(node, inputs, ctx):
    kind = inputs.get("Layer Type", "UV_MAP")
    operation = inputs.get("Operation", "ADD")
    name = str(inputs.get("Layer Name") or "").strip()
    if not name:
        raise TaskExecutionError("Layer Name is required")
    new_name = str(inputs.get("New Name") or "").strip()
    if operation == "RENAME" and not new_name:
        raise TaskExecutionError("New Name is required")
    if operation == "FILL" and kind not in {"VERTEX_GROUP", "COLOR_ATTRIBUTE"}:
        raise TaskExecutionError("Fill is available for vertex groups and color attributes")
    for obj in targets(inputs, ctx, "MESH"):
        if obj.mode != "OBJECT":
            raise TaskExecutionError("Mesh data layers must be edited in Object Mode")
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        collection = _mesh_layer(obj, kind)
        layer = collection.get(name)
        if operation == "ADD":
            if layer is None:
                if kind in {"UV_MAP", "VERTEX_GROUP"}:
                    collection.new(name=name)
                else:
                    data_type = (
                        "FLOAT_COLOR"
                        if kind == "COLOR_ATTRIBUTE"
                        else inputs.get("Data Type", "FLOAT")
                    )
                    collection.new(name=name, type=data_type, domain=inputs.get("Domain", "POINT"))
            continue
        if layer is None:
            raise TaskExecutionError(f"Layer not found on {obj.name}: {name}")
        if operation == "REMOVE":
            collection.remove(layer)
        elif operation == "RENAME":
            layer.name = new_name
        elif operation == "FILL":
            if kind == "VERTEX_GROUP":
                layer.add(
                    list(range(len(obj.data.vertices))), inputs.get("Fill Weight", 1), "REPLACE"
                )
            else:
                color = tuple(inputs.get("Fill Color", (1, 1, 1, 1)))
                layer.data.foreach_set("color", color * len(layer.data))
        elif operation == "SET_ACTIVE":
            if kind in {"UV_MAP", "VERTEX_GROUP"}:
                collection.active_index = collection.find(name)
            elif kind == "COLOR_ATTRIBUTE":
                obj.data.attributes.active_color = layer
            else:
                obj.data.attributes.active = layer
        elif kind == "UV_MAP":
            layer.active_render = True
        elif kind == "COLOR_ATTRIBUTE":
            obj.data.attributes.default_color_name = name
        else:
            raise TaskExecutionError("Active Render is available for UV maps and color attributes")
        obj.data.update()
    return {}


HANDLERS = {
    "TaskNodeManageDrivers": manage_drivers,
    "TaskNodeCustomProperties": custom_properties,
    "TaskNodeMeshDataLayers": mesh_data_layers,
}
