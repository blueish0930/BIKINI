# SPDX-License-Identifier: GPL-2.0-or-later
"""Material, world, light, and camera task actions."""

import math
from pathlib import Path

import bpy
from mathutils import Vector

from .production_common import TaskExecutionError, targets


def _image(filename, storage):
    source = Path(bpy.path.abspath(filename))
    if not source.is_file():
        raise TaskExecutionError(f"Image file not found: {source}")
    image = bpy.data.images.load(str(source), check_existing=True)
    if storage and image.colorspace_settings.name != storage:
        if image.users:
            image = image.copy()
        image.colorspace_settings.name = storage
    return image


def build_pbr_material(node, inputs, ctx):
    name = str(inputs.get("Material Name") or "Material").strip()
    if not name:
        raise TaskExecutionError("Material Name cannot be empty")
    material = bpy.data.materials.get(name)
    if material is None or inputs.get("Overwrite Existing", True):
        images = {}
        for channel in (
            "Base Color",
            "Metallic",
            "Roughness",
            "Normal",
            "Displacement",
            "Emission",
        ):
            filename = inputs.get(channel + " Map")
            if filename:
                storage = "sRGB" if channel in {"Base Color", "Emission"} else "Non-Color"
                images[channel] = _image(filename, storage)
        if material is None:
            material = bpy.data.materials.new(name)
        tree = material.node_tree
        if tree is None:
            material.use_nodes = True
            tree = material.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
        shader.location = (200, 150)
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        output.location = (560, 150)
        tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
        for source, socket, fallback in (
            ("Base Color", "Base Color", (0.8, 0.8, 0.8, 1)),
            ("Metallic", "Metallic", 0),
            ("Roughness", "Roughness", 0.5),
            ("Emission Color", "Emission Color", (0, 0, 0, 1)),
            ("Emission Strength", "Emission Strength", 0),
        ):
            shader.inputs[socket].default_value = inputs.get(source, fallback)
        if images:
            box = inputs.get("Mapping Mode") == "BOX_PROJECTION"
            coordinates = tree.nodes.new("ShaderNodeTexCoord")
            coordinates.location = (-1080, 150)
            mapping = tree.nodes.new("ShaderNodeMapping")
            mapping.location = (-820, 150)
            mapping.inputs["Scale"].default_value = inputs.get("UV Scale", (1, 1, 1))
            tree.links.new(
                coordinates.outputs["Generated" if box else "UV"], mapping.inputs["Vector"]
            )
            for index, (channel, image) in enumerate(images.items()):
                texture = tree.nodes.new("ShaderNodeTexImage")
                texture.image = image
                texture.label = channel
                texture.location = (-540, 150 - index * 310)
                if box:
                    texture.projection = "BOX"
                    texture.projection_blend = 0.2
                tree.links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
                if channel == "Normal":
                    normal = tree.nodes.new("ShaderNodeNormalMap")
                    normal.location = (-240, texture.location.y)
                    normal.inputs["Strength"].default_value = inputs.get("Normal Strength", 1)
                    tree.links.new(texture.outputs["Color"], normal.inputs["Color"])
                    tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
                elif channel == "Displacement":
                    displacement = tree.nodes.new("ShaderNodeDisplacement")
                    displacement.location = (-240, texture.location.y)
                    displacement.inputs["Scale"].default_value = inputs.get(
                        "Displacement Scale", 0.1
                    )
                    tree.links.new(texture.outputs["Color"], displacement.inputs["Height"])
                    tree.links.new(
                        displacement.outputs["Displacement"], output.inputs["Displacement"]
                    )
                else:
                    tree.links.new(
                        texture.outputs["Color"],
                        shader.inputs["Emission Color" if channel == "Emission" else channel],
                    )
    for obj in inputs.get("Assign Objects") or []:
        if not hasattr(obj.data, "materials"):
            raise TaskExecutionError(f"Object has no material slots: {obj.name}")
        if all(slot != material for slot in obj.data.materials):
            obj.data.materials.append(material)
    return {"Material": material}


def _socket(sockets, name):
    if name.isdecimal() and int(name) < len(sockets):
        return sockets[int(name)]
    port = next((s for s in sockets if s.identifier == name), None) or sockets.get(name)
    if port is None or not port.enabled:
        raise TaskExecutionError(f"Shader socket not found: {name}")
    return port


def edit_shader_nodes(node, inputs, ctx):
    if inputs.get("Target Type") == "WORLD":
        datablock = bpy.data.worlds.get(inputs.get("World Name") or "")
    else:
        datablock = inputs.get("Material")
    if datablock is None or datablock.node_tree is None or not datablock.is_editable:
        raise TaskExecutionError("Select an editable material or world with nodes")
    tree = datablock.node_tree
    operation = inputs.get("Operation", "SET_INPUT")
    name = inputs.get("Node Name") or ""
    kind = inputs.get("Node Type") or ""
    if operation == "ADD_NODE":
        if not kind:
            raise TaskExecutionError("Node Type is required to add a shader node")
        add = tree.nodes.new(kind)
        if name:
            add.name = name
        add.location = tuple(inputs.get("Location", (0, 0, 0)))[:2]
        return {"Node Name": add.name}
    if operation in {"LINK_SOCKETS", "UNLINK_SOCKETS"}:
        source = tree.nodes.get(inputs.get("From Node") or "")
        target = tree.nodes.get(inputs.get("To Node") or "")
        if source is None or target is None:
            raise TaskExecutionError("Both shader nodes must exist")
        src = _socket(source.outputs, str(inputs.get("From Socket") or ""))
        dst = _socket(target.inputs, str(inputs.get("To Socket") or ""))
        links = [link for link in dst.links if link.from_socket == src]
        if operation == "UNLINK_SOCKETS":
            for link in links:
                tree.links.remove(link)
        elif not links:
            tree.links.new(src, dst)
        return {}
    if not name and not kind:
        raise TaskExecutionError("Specify Node Name or Node Type")
    matches = (
        [item for item in tree.nodes if item.name == name]
        if name
        else [item for item in tree.nodes if item.bl_idname == kind]
    )
    if not matches:
        raise TaskExecutionError(f"No shader node matches {name or kind}")
    if operation == "REMOVE_NODE":
        for item in matches:
            tree.nodes.remove(item)
    elif operation == "SET_INPUT":
        ports = [_socket(item.inputs, str(inputs.get("Socket Name") or "")) for item in matches]
        value_type = inputs.get("Value Type", "FLOAT").title()
        for port in ports:
            port.default_value = inputs[value_type]
    else:
        if any(not hasattr(item, "image") for item in matches):
            raise TaskExecutionError("SWAP_IMAGE requires image texture nodes")
        choice = inputs.get("Color Space", "KEEP")
        storage = None if choice == "KEEP" else choice
        image = inputs.get("Image")
        filename = inputs.get("Image Path")
        if image is None:
            if not filename:
                raise TaskExecutionError("Provide an image or an image file")
            image = _image(filename, storage)
        elif storage and image.colorspace_settings.name != storage:
            image = image.copy()
            image.colorspace_settings.name = storage
        for item in matches:
            item.image = image
    return {}


def setup_world(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    mode = inputs.get("Mode", "HDRI")
    image = _image(inputs.get("HDRI Path") or "", None) if mode == "HDRI" else None
    name = str(inputs.get("World Name") or "").strip()
    world = bpy.data.worlds.get(name) if name else scene.world
    if world is None:
        world = bpy.data.worlds.new(name or "Task World")
    tree = world.node_tree
    if tree is None:
        world.use_nodes = True
        tree = world.node_tree
    output = next(
        (n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputWorld" and n.is_active_output),
        None,
    )
    for old in [n for n in tree.nodes if n.get("_task_world_setup")]:
        tree.nodes.remove(old)
    if output is None:
        output = tree.nodes.new("ShaderNodeOutputWorld")
        output.location = (630, 100)

    def create(kind, x, y):
        item = tree.nodes.new(kind)
        item["_task_world_setup"] = True
        item.location = (x, y)
        return item

    background = create("ShaderNodeBackground", 40, 100)
    background.inputs["Strength"].default_value = inputs.get("Strength", 1)
    if mode == "HDRI":
        env = create("ShaderNodeTexEnvironment", -270, 100)
        env.image = image
        mapping = create("ShaderNodeMapping", -510, 100)
        coordinates = create("ShaderNodeTexCoord", -760, 100)
        mapping.inputs["Rotation"].default_value[2] = inputs.get("Rotation Z", 0)
        tree.links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        tree.links.new(env.outputs["Color"], background.inputs["Color"])
    elif mode == "NISHITA_SKY":
        sky = create("ShaderNodeTexSky", -280, 100)
        choices = sky.bl_rna.properties["sky_type"].enum_items
        sky.sky_type = "NISHITA" if "NISHITA" in choices else "MULTIPLE_SCATTERING"
        sky.sun_elevation = inputs.get("Sun Elevation", math.radians(15))
        sky.sun_rotation = inputs.get("Sun Rotation", 0)
        sky.air_density = inputs.get("Air Density", 1)
        sky.aerosol_density = inputs.get("Dust Density", 1)
        tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    else:
        background.inputs["Color"].default_value = inputs.get("Color", (0.05, 0.05, 0.05, 1))
    surface = background.outputs[0]
    hide_from_camera = inputs.get("Hide From Camera", False)
    if hide_from_camera:
        light_path = create("ShaderNodeLightPath", 20, -150)
        transparent = create("ShaderNodeBackground", 30, -610)
        transparent.inputs["Strength"].default_value = 0
        mix = create("ShaderNodeMixShader", 380, 100)
        tree.links.new(light_path.outputs["Is Camera Ray"], mix.inputs[0])
        tree.links.new(surface, mix.inputs[1])
        tree.links.new(transparent.outputs[0], mix.inputs[2])
        surface = mix.outputs[0]

    tree.links.new(surface, output.inputs["Surface"])
    if inputs.get("Set Active World", True):
        scene.world = world
        scene.render.film_transparent = hide_from_camera
    return {}


def setup_light(node, inputs, ctx):
    operation = inputs.get("Operation", "CONFIGURE")
    for obj in targets(inputs, ctx, "LIGHT"):
        linking = obj.light_linking
        if operation == "CLEAR_LINKING":
            linking.receiver_collection = None
            linking.blocker_collection = None
        elif operation in {"SET_LIGHT_LINKING", "SET_SHADOW_LINKING"}:
            attr = (
                "receiver_collection" if operation == "SET_LIGHT_LINKING" else "blocker_collection"
            )
            collection = inputs.get("Target Collection") or getattr(linking, attr)
            objects = inputs.get("Target Objects") or []
            if collection is None:
                if not objects:
                    raise TaskExecutionError("Choose a linking collection or target objects")
                collection = bpy.data.collections.new(f"{obj.name} {attr}")
            for target in objects:
                if target not in collection.objects[:]:
                    collection.objects.link(target)
                index = list(collection.objects).index(target)
                member = collection.collection_objects[index]
                member.light_linking.link_state = inputs.get("Link State", "INCLUDE")
            setattr(linking, attr, collection)
        else:
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            light = obj.data
            if inputs.get("Light Type", "KEEP") != "KEEP":
                light.type = inputs["Light Type"]
                light = obj.data
            light.energy = inputs.get("Energy", 1000)
            light.color = tuple(inputs.get("Color", (1, 1, 1, 1)))[:3]
            light.use_temperature = inputs.get("Use Color Temperature", False)
            light.temperature = inputs.get("Temperature (K)", 6500)
            light.use_shadow = inputs.get("Cast Shadows", True)
            size = inputs.get("Radius / Size", 0.25)
            if light.type == "AREA":
                light.shape = inputs.get("Area Shape", "SQUARE")
                light.size = size
                if light.shape in {"RECTANGLE", "ELLIPSE"}:
                    light.size_y = size
            elif light.type == "SUN":
                light.angle = size
            elif hasattr(light, "shadow_soft_size"):
                light.shadow_soft_size = size
            if light.type == "SPOT":
                light.spot_size = inputs.get("Spot Angle", math.pi / 4)
                light.spot_blend = inputs.get("Spot Blend", 0.15)
    return {}


def setup_camera(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    obj = inputs.get("Camera") or scene.camera
    if not isinstance(obj, bpy.types.Object) or obj.type != "CAMERA":
        raise TaskExecutionError("Select a camera object")
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    camera = obj.data
    operation = inputs.get("Operation", "CONFIGURE")
    if operation == "CONFIGURE":
        camera.type = inputs.get("Projection", "PERSP")
        if camera.type == "PERSP":
            camera.lens = inputs.get("Focal Length (mm)", 50)
        else:
            camera.ortho_scale = inputs.get("Ortho Scale", 6)
        camera.sensor_width = inputs.get("Sensor Width", 36)
        camera.clip_start = inputs.get("Clip Start", 0.1)
        camera.clip_end = inputs.get("Clip End", 1000)
        camera.shift_x = inputs.get("Shift X", 0)
        camera.shift_y = inputs.get("Shift Y", 0)
        if inputs.get("Set Active Camera"):
            scene.camera = obj
        return {}
    if operation == "SET_DOF":
        camera.dof.use_dof = inputs.get("Use DOF", True)
        focus = inputs.get("Focus Object")
        if focus is not None:
            camera.dof.focus_object = focus
        camera.dof.focus_distance = inputs.get("Focus Distance", 10)
        camera.dof.aperture_fstop = inputs.get("F-Stop", 2.8)
        return {}
    objects = inputs.get("Target Objects") or []
    if not objects:
        raise TaskExecutionError("Frame Objects requires target objects")
    ctx.bpy_context.view_layer.update()
    depsgraph = ctx.bpy_context.evaluated_depsgraph_get()
    corners = []
    for target in objects:
        evaluated = target.evaluated_get(depsgraph)
        corners.extend(evaluated.matrix_world @ Vector(co) for co in evaluated.bound_box)
    center = Vector((min(p[i] for p in corners) + max(p[i] for p in corners)) / 2 for i in range(3))
    radius = max(0.001, max((point - center).length for point in corners))
    az = inputs.get("Azimuth", math.pi / 4)
    el = inputs.get("Elevation", math.radians(25))
    direction = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    padding = inputs.get("Padding", 1.25)
    if camera.type == "ORTHO":
        aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x) / (
            scene.render.resolution_y * scene.render.pixel_aspect_y
        )
        camera.ortho_scale = 2 * radius * padding * max(aspect, 1 / aspect)
        distance = 2 * radius * max(1.0, padding)
    else:
        frame = camera.view_frame(scene=scene)
        half_fov = math.atan(min(max(abs(v[i] / v.z) for v in frame) for i in (0, 1)))
        distance = max(radius * padding / math.sin(half_fov), radius + camera.clip_start)
    matrix = (-direction).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    matrix.translation = center + direction * distance
    obj.matrix_world = matrix
    camera.dof.focus_distance = distance
    return {"Focus Distance": distance}


HANDLERS = {
    "TaskNodeBuildPBRMaterial": build_pbr_material,
    "TaskNodeEditShaderNodes": edit_shader_nodes,
    "TaskNodeSetupWorld": setup_world,
    "TaskNodeSetupLight": setup_light,
    "TaskNodeSetupCamera": setup_camera,
}
