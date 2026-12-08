# SPDX-License-Identifier: GPL-2.0-or-later
"""Render setup, scene sequencer editing, and Grease Pencil task actions."""

from pathlib import Path

import bpy

from .pipeline_tools import _natural_key
from .production_common import TaskExecutionError, fcurves, path, run, targets


def color_render_setup(node, inputs, ctx):
    context = ctx.bpy_context
    scene = context.scene
    operation = inputs.get("Operation", "COLOR_MANAGEMENT")
    if operation == "COLOR_MANAGEMENT":
        for key, owner, prop in (
            ("Display Device", scene.display_settings, "display_device"),
            ("View Transform", scene.view_settings, "view_transform"),
            ("Look", scene.view_settings, "look"),
        ):
            if inputs.get(key):
                setattr(owner, prop, inputs[key])
        scene.view_settings.exposure = inputs.get("Exposure", 0)
        scene.view_settings.gamma = inputs.get("Gamma", 1)
        return {}
    if operation == "RENDER_ENGINE":
        scene.render.engine = inputs.get("Engine", "CYCLES")
        scene.render.film_transparent = inputs.get("Transparent Film", False)
        if scene.render.engine == "CYCLES":
            scene.cycles.device = inputs.get("Device", "CPU")
            scene.cycles.samples = inputs.get("Samples", 64)
            scene.cycles.use_denoising = inputs.get("Use Denoise", True)
        else:
            scene.eevee.taa_render_samples = inputs.get("Samples", 64)
        return {}
    layer_name = inputs.get("View Layer Name")
    layer = scene.view_layers.get(layer_name) if layer_name else context.view_layer
    name = str(inputs.get("Name") or "").strip()
    if layer is None or not name:
        raise TaskExecutionError("Choose a view layer and enter an AOV or light group name")
    if operation in {"ADD_AOV", "REMOVE_AOV"}:
        entry = layer.aovs.get(name)
        if operation == "ADD_AOV":
            if entry is None:
                entry = layer.aovs.add()
                entry.name = name
            entry.type = inputs.get("AOV Type", "COLOR")
        elif entry is not None:
            layer.aovs.remove(entry)
    else:
        group = layer.lightgroups.get(name)
        if group is None:
            layer.lightgroups.add(name=name)
        if operation == "ASSIGN_LIGHT_GROUP":
            for obj in targets(inputs, ctx):
                obj.lightgroup = name
    return {}


def _media_file(value):
    filename = Path(bpy.path.abspath(str(value or ""))).resolve()
    if not filename.is_file():
        raise TaskExecutionError(f"Media file not found: {filename}")
    return str(filename)


def _crossfade(scene, editor, name, channel, start, duration, inputs):
    sources = []
    for field in ("From Strip", "To Strip"):
        ref = str(inputs.get(field) or "")
        if ref:
            source = editor.strips.get(ref)
            if source is None:
                raise TaskExecutionError(f"Sequencer strip not found: {ref}")
            sources.append(source)
    if not sources:
        sources = sorted(
            (
                strip
                for strip in editor.strips
                if strip.type != "SOUND"
                and strip.channel < channel
                and strip.left_handle <= start < strip.right_handle
            ),
            key=lambda strip: (strip.channel, strip.left_handle),
        )[-2:]
    if len(sources) != 2 or sources[0] == sources[1]:
        raise TaskExecutionError("Choose two overlapping video or image strips for the crossfade")
    end = min(start + duration, *(strip.right_handle for strip in sources))
    if end <= start or any(strip.left_handle > start for strip in sources):
        raise TaskExecutionError("Both source strips must cover the crossfade start")
    strip = editor.strips.new_effect(
        name=name,
        type="CROSS",
        channel=channel,
        frame_start=start,
        length=end - start,
        input1=sources[0],
        input2=sources[1],
    )
    if (start, end) != (strip.left_handle, strip.right_handle):
        # Strip bounds follow the source overlap. Animate the mix over the requested subrange.
        strip.use_default_fade = False
        for frame, factor in ((start, 0.0), (end - 1, 1.0)):
            strip.effect_fader = factor
            strip.keyframe_insert(data_path="effect_fader", frame=frame)
        data_path = strip.path_from_id("effect_fader")
        for curve in fcurves(scene):
            if curve.data_path == data_path:
                for key in curve.keyframe_points:
                    key.interpolation = "LINEAR"
                break
    return strip


def vse_sequencer(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    operation = inputs.get("Operation", "ADD_MOVIE")
    if operation == "RENDER_TIMELINE":
        render = scene.render
        previous_path, previous_sequencer = render.filepath, render.use_sequencer
        try:
            if inputs.get("Output Path"):
                render.filepath = str(path(inputs["Output Path"]))
            render.use_sequencer = True
            run(bpy.ops.render.render, animation=True, scene=scene.name)
        finally:
            render.filepath, render.use_sequencer = previous_path, previous_sequencer
        return {}

    channel = int(inputs.get("Channel", 1))
    if not 1 <= channel <= 128:
        raise TaskExecutionError("Channel must be between 1 and 128")
    editor = scene.sequence_editor
    if operation in {"CLEAR_CHANNEL", "CLEAR_ALL"}:
        if editor is not None:
            names = [
                strip.name
                for strip in editor.strips
                if operation == "CLEAR_ALL" or strip.channel == channel
            ]
            for name in names:
                strip = editor.strips.get(name)
                if strip is not None:
                    editor.strips.remove(strip)
        return {}
    if editor is None:
        editor = scene.sequence_editor_create()
    strips = editor.strips
    start = int(inputs.get("Start Frame", 1))
    duration = int(inputs.get("Duration", 60))
    if operation in {"ADD_TEXT", "ADD_COLOR", "ADD_CROSSFADE"} and duration < 1:
        raise TaskExecutionError("Duration must be positive")
    name = str(inputs.get("Strip Name") or operation[4:].replace("_", " ").title())
    if operation in {"ADD_MOVIE", "ADD_AUDIO"}:
        filename = _media_file(inputs.get("File Path"))
        creator = strips.new_movie if operation == "ADD_MOVIE" else strips.new_sound
        strip = creator(name=name, filepath=filename, channel=channel, frame_start=start)
        if operation == "ADD_AUDIO":
            strip.volume = inputs.get("Volume", 1)
    elif operation == "ADD_IMAGE_SEQUENCE":
        folder = Path(bpy.path.abspath(str(inputs.get("Image Directory") or ""))).resolve()
        if not folder.is_dir() or not inputs.get("Image Directory"):
            raise TaskExecutionError("Choose the image sequence folder")
        files = sorted(
            (
                file
                for file in folder.glob(inputs.get("File Pattern") or "*.png")
                if file.is_file() and file.parent == folder
            ),
            key=lambda file: _natural_key(file.name),
        )
        if not files:
            raise TaskExecutionError("No images match the sequence pattern")
        strip = strips.new_image(
            name=name, filepath=str(files[0]), channel=channel, frame_start=start
        )
        for file in files[1:]:
            strip.elements.append(file.name)
        strip.duration = len(files)
    elif operation == "ADD_CROSSFADE":
        strip = _crossfade(scene, editor, name, channel, start, duration, inputs)
    else:
        kind = "TEXT" if operation == "ADD_TEXT" else "COLOR"
        strip = strips.new_effect(
            name=name, type=kind, channel=channel, frame_start=start, length=duration
        )
        if kind == "TEXT":
            strip.text = inputs.get("Text") or ""
            strip.font_size = inputs.get("Font Size", 48)
            strip.color = inputs.get("Text Color", (1, 1, 1, 1))
            strip.location = (inputs.get("Location X", 0.5), inputs.get("Location Y", 0.1))
            strip.blend_type = "ALPHA_OVER"
        else:
            strip.color = tuple(inputs.get("Strip Color", (0, 0, 0, 1)))[:3]
    return {"End Frame": strip.right_handle}


def grease_pencil(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    operation = inputs.get("Operation", "CREATE_GP_OBJECT")
    if operation == "CREATE_GP_OBJECT":
        name = inputs.get("Name") or "GreasePencil"
        obj = bpy.data.objects.new(name, bpy.data.grease_pencils.new(name))
        collection = inputs.get("Collection") or scene.collection
        collection.objects.link(obj)
        return {"GP Object": obj}
    obj = inputs.get("GP Object")
    if obj is None or obj.type != "GREASEPENCIL":
        raise TaskExecutionError("Choose a Grease Pencil object")
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    layers = obj.data.layers
    name = inputs.get("Layer Name") or "Lines"
    layer = layers.get(name)
    if operation == "MANAGE_LAYER":
        action = inputs.get("Layer Action", "ADD")
        if action == "REMOVE":
            if layer is not None:
                layers.remove(layer)
            return {}
        if layer is None:
            if action != "ADD":
                raise TaskExecutionError(f"Drawing layer not found: {name}")
            layer = layers.new(name, set_active=True)
        layer.opacity = inputs.get("Opacity", 1)
        layer.hide = inputs.get("Hide", False)
        layer.lock = inputs.get("Lock", False)
        return {}

    source = inputs.get("Source Type", "SCENE")
    source_item = inputs.get("Source Collection" if source == "COLLECTION" else "Source Object")
    if source != "SCENE" and (source_item is None or source_item == obj):
        raise TaskExecutionError("Choose the source geometry for Line Art")
    if layer is None:
        layer = layers.new(name, set_active=True)
    material = inputs.get("Material")
    if material is None:
        material = next((mat for mat in obj.data.materials if mat and mat.is_grease_pencil), None)
    if material is None:
        material = bpy.data.materials.new("Task Line Art")
        bpy.data.materials.create_gpencil_data(material)
        material.grease_pencil.color = (0, 0, 0, 1)
    if not material.is_grease_pencil:
        raise TaskExecutionError("Line Art requires a Grease Pencil material")
    if material not in obj.data.materials[:]:
        obj.data.materials.append(material)
    modifier = next(
        (m for m in obj.modifiers if m.type == "LINEART" and m.name == "Task Line Art"), None
    )
    if modifier is None:
        modifier = obj.modifiers.new("Task Line Art", "LINEART")
    modifier.source_type = source
    if source == "COLLECTION":
        modifier.source_collection = source_item
    elif source == "OBJECT":
        modifier.source_object = source_item
    modifier.target_layer = layer.name
    modifier.target_material = material
    modifier.radius = inputs.get("Thickness", 25) * 0.001
    modifier.crease_threshold = inputs.get("Crease Threshold", 2.4434609528)
    modifier.use_contour = inputs.get("Use Contour", True)
    modifier.use_crease = inputs.get("Use Crease", True)
    modifier.use_intersection = inputs.get("Use Intersection", True)
    return {}


HANDLERS = {
    "TaskNodeColorRenderSetup": color_render_setup,
    "TaskNodeVSESequencer": vse_sequencer,
    "TaskNodeGreasePencil": grease_pencil,
}
