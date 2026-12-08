# SPDX-License-Identifier: GPL-2.0-or-later
"""Object diagnostics, animation editing, text and viewport previews for Task nodes."""

from fnmatch import fnmatchcase
import math
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

from .production_common import (
    TaskExecutionError,
    _object_context,
    fcurves,
    frame_range,
    path,
    run,
    targets,
)


def inspect_object(node, inputs, ctx):
    obj = inputs.get("Object")
    zero = (0.0, 0.0, 0.0)
    result = dict.fromkeys(("Name", "Type"), "")
    result.update(
        dict.fromkeys(
            (
                "Location",
                "Rotation",
                "Scale",
                "Dimensions",
                "Bounds Min",
                "Bounds Max",
                "Bounds Center",
            ),
            zero,
        )
    )
    result.update(
        dict.fromkeys(
            (
                "Vertex Count",
                "Face Count",
                "Triangle Count",
                "Ngon Count",
                "UV Count",
                "Material Count",
                "Modifier Count",
            ),
            0,
        )
    )
    result["Has Non-Uniform Scale"] = False
    if obj is None:
        return result

    context = ctx.bpy_context
    context.view_layer.update()
    evaluated = inputs.get("Evaluated", False)
    depsgraph = context.evaluated_depsgraph_get() if evaluated else None
    geometry_obj = obj.evaluated_get(depsgraph) if evaluated else obj
    matrix = geometry_obj.matrix_world
    basis_scale = matrix.to_scale()
    bbox = list(geometry_obj.bound_box)
    points = (
        [matrix @ Vector(corner) for corner in bbox]
        if bbox and not all(tuple(corner) == (-1.0, -1.0, -1.0) for corner in bbox)
        else [matrix.translation]
    )
    lower = Vector(min(point[axis] for point in points) for axis in range(3))
    upper = Vector(max(point[axis] for point in points) for axis in range(3))
    if geometry_obj.rotation_mode == "QUATERNION":
        rotation = geometry_obj.rotation_quaternion.to_euler()
    elif geometry_obj.rotation_mode == "AXIS_ANGLE":
        angle, *axis = geometry_obj.rotation_axis_angle
        rotation = Quaternion(axis, angle).to_euler()
    else:
        rotation = geometry_obj.rotation_euler
    result.update(
        {
            "Name": obj.name,
            "Type": obj.type,
            "Location": tuple(geometry_obj.location),
            "Rotation": tuple(rotation),
            "Scale": tuple(geometry_obj.scale),
            "Dimensions": tuple(upper - lower),
            "Bounds Min": tuple(lower),
            "Bounds Max": tuple(upper),
            "Bounds Center": tuple((lower + upper) * 0.5),
            "Material Count": len(geometry_obj.material_slots),
            "Modifier Count": len(obj.modifiers),
            "Has Non-Uniform Scale": not math.isclose(
                min(basis_scale), max(basis_scale), rel_tol=1e-5, abs_tol=1e-6
            ),
        }
    )
    if geometry_obj.type == "MESH":
        mesh = (
            geometry_obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            if evaluated
            else geometry_obj.data
        )
        try:
            result.update(
                {
                    "Vertex Count": len(mesh.vertices),
                    "Face Count": len(mesh.polygons),
                    "Triangle Count": len(mesh.loop_triangles),
                    "Ngon Count": sum(face.loop_total >= 5 for face in mesh.polygons),
                    "UV Count": len(mesh.uv_layers),
                }
            )
        finally:
            if evaluated:
                geometry_obj.to_mesh_clear()
    return result


def _sample_curve(curve, start, end, step):
    if curve.sampled_points:
        curve.convert_to_keyframes(start, end + 1)
    frames = list(range(start, end + 1, step))
    if frames[-1] != end:
        frames.append(end)
    samples = [(frame, curve.evaluate(frame)) for frame in frames]
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    keys = curve.keyframe_points
    for key in list(reversed(list(keys))):
        if start <= key.co.x <= end:
            keys.remove(key, fast=True)
    for frame, value in samples:
        keys.insert(frame, value, options={"FAST"}).interpolation = "LINEAR"
    curve.update()


def edit_fcurves(node, inputs, ctx):
    objects = targets(inputs, ctx)
    operation = inputs.get("Operation", "ADD_CYCLES")
    pattern = inputs.get("Data Path Filter") or "*"
    curves = {
        curve.as_pointer(): curve
        for obj in objects
        for curve in fcurves(obj)
        if fnmatchcase(curve.data_path, pattern)
    }
    if not curves:
        raise TaskExecutionError(f"No action curve matches {pattern}")
    if operation == "SAMPLE_TO_KEYS":
        start, end = frame_range(inputs, ctx.bpy_context.scene)
        step = int(inputs.get("Frame Step", 1))
        if step < 1:
            raise TaskExecutionError("Frame Step must be at least one")
    if operation == "ADD_CYCLES" and any(
        curve.modifiers and curve.modifiers[0].type != "CYCLES" for curve in curves.values()
    ):
        raise TaskExecutionError("Cycles must be the first modifier on each matching curve")
    for curve in curves.values():
        if operation == "ADD_CYCLES":
            cycle = next((m for m in curve.modifiers if m.type == "CYCLES"), None)
            if cycle is None:
                cycle = curve.modifiers.new("CYCLES")
            cycle.mode_before = inputs.get("Before Mode", "REPEAT")
            cycle.mode_after = inputs.get("After Mode", "REPEAT")
        elif operation == "ADD_NOISE":
            noise = curve.modifiers.new("NOISE")
            noise.scale = inputs.get("Noise Scale", 10.0)
            noise.strength = inputs.get("Noise Strength", 1.0)
            noise.phase = inputs.get("Noise Phase", 0.0)
            noise.blend_type = inputs.get("Blend Type", "REPLACE")
        elif operation == "CLEAR_MODIFIERS":
            for modifier in list(curve.modifiers):
                curve.modifiers.remove(modifier)
        elif operation in {"SHIFT_TIME", "SCALE_TIME"}:
            offset = inputs.get("Frame Offset", 0.0) if operation == "SHIFT_TIME" else 0.0
            scale = inputs.get("Time Scale", 1.0) if operation == "SCALE_TIME" else 1.0
            pivot = inputs.get("Pivot Frame", 1.0)
            if not math.isfinite(scale) or scale <= 0:
                raise TaskExecutionError("Time Scale must be positive")
            if curve.sampled_points:
                raise TaskExecutionError(
                    "Convert sampled data to keys before changing keyframe time"
                )
            for key in curve.keyframe_points:
                coordinates = (key.co.x, key.handle_left.x, key.handle_right.x)
                key.co.x, key.handle_left.x, key.handle_right.x = (
                    pivot + (frame - pivot) * scale + offset for frame in coordinates
                )
            curve.update()
        elif operation == "SET_INTERPOLATION":
            for key in curve.keyframe_points:
                key.interpolation = inputs.get("Interpolation", "BEZIER")
            curve.update()
        else:
            _sample_curve(curve, start, end, step)
    for obj in objects:
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data.action.update_tag()
            obj.update_tag()
    return {}


def edit_armature(node, inputs, ctx):
    operation = inputs.get("Operation", "ADD_BONE")
    name = inputs.get("Bone Name") or ""
    context = ctx.bpy_context
    if operation in {"ADD_BONE", "SET_BONE", "REMOVE_BONE"} and not name:
        raise TaskExecutionError("Bone Name is required")
    rigs = {obj.data.as_pointer(): obj for obj in targets(inputs, ctx, "ARMATURE")}
    for obj in rigs.values():
        if not obj.data.is_editable:
            raise TaskExecutionError(f"Armature data on {obj.name} is not editable")
        with _object_context(ctx, [obj]), context.temp_override(
            object=obj, active_object=obj, selected_objects=[obj], selected_editable_objects=[obj]
        ):
            run(bpy.ops.object.mode_set, mode="EDIT")
            try:
                bones = obj.data.edit_bones
                bone = bones.get(name)
                if name and bone is None and operation != "ADD_BONE":
                    raise TaskExecutionError(f"Bone not found: {name}")
                if operation in {"ADD_BONE", "SET_BONE"}:
                    head = Vector(inputs.get("Head", (0, 0, 0)))
                    tail = Vector(inputs.get("Tail", (0, 0, 1)))
                    if (tail - head).length_squared < 1e-12:
                        raise TaskExecutionError("Bone head and tail must differ")
                    parent_name = inputs.get("Parent Bone") or ""
                    parent = (
                        bones.get(parent_name) if parent_name else (bone.parent if bone else None)
                    )
                    if parent_name and parent is None:
                        raise TaskExecutionError(f"Parent bone not found: {parent_name}")
                    ancestor = parent
                    while ancestor:
                        if ancestor == bone:
                            raise TaskExecutionError("A bone cannot be its own ancestor")
                        ancestor = ancestor.parent
                    if bone is None:
                        bone = bones.new(name)
                    bone.use_connect = False
                    bone.head, bone.tail = head, tail
                    bone.roll = inputs.get("Roll", 0.0)
                    bone.parent = parent
                    bone.use_connect = bool(parent and inputs.get("Use Connect"))
                    bone.use_deform = inputs.get("Use Deform", True)
                elif operation == "REMOVE_BONE":
                    bones.remove(bone)
                else:
                    selection = {
                        item.name: (item.select, item.select_head, item.select_tail)
                        for item in bones
                    }
                    try:
                        for item in bones:
                            selected = not name or item.name == name
                            item.select = item.select_head = item.select_tail = selected
                        selected_bones = [item for item in bones if item.select]
                        with context.temp_override(edit_object=obj, selected_bones=selected_bones):
                            if operation == "SYMMETRIZE":
                                run(
                                    bpy.ops.armature.symmetrize,
                                    direction=inputs.get("Direction", "NEGATIVE_X"),
                                )
                            else:
                                run(
                                    bpy.ops.armature.calculate_roll,
                                    type=inputs.get("Roll Type", "GLOBAL_POS_Z"),
                                )
                    finally:
                        for item in bones:
                            item.select, item.select_head, item.select_tail = selection.get(
                                item.name, (False, False, False)
                            )
            finally:
                run(bpy.ops.object.mode_set, mode="OBJECT")
    return {}


def setup_text(node, inputs, ctx):
    objects = targets(inputs, ctx, "FONT")
    if any(not obj.data.is_editable for obj in objects):
        raise TaskExecutionError("All selected text data must be editable")
    filename = inputs.get("Font File")
    font = None
    if filename:
        source = Path(bpy.path.abspath(filename))
        if not source.is_file():
            raise TaskExecutionError(f"Font file not found: {source}")
        font = bpy.data.fonts.load(str(source), check_existing=True)
    for obj in objects:
        text = obj.data
        text.body = inputs.get("Body Text", "")
        text.size = inputs.get("Size", 1.0)
        text.extrude = inputs.get("Extrude", 0.0)
        text.bevel_depth = inputs.get("Bevel Depth", 0.0)
        text.align_x = inputs.get("Align X", "LEFT")
        text.align_y = inputs.get("Align Y", "TOP_BASELINE")
        if font is not None:
            text.font = font
    return {}


def viewport_display(node, inputs, ctx):
    for obj in targets(inputs, ctx):
        display = inputs.get("Display Type", "KEEP")
        if display != "KEEP":
            obj.display_type = display
        obj.show_wire = inputs.get("Show Wire", False)
        obj.show_name = inputs.get("Show Name", False)
        obj.show_in_front = inputs.get("Show In Front", False)
        obj.hide_viewport = inputs.get("Hide Viewport", False)
        obj.hide_render = inputs.get("Hide Render", False)
        obj.hide_select = not inputs.get("Selectable", True)
        if inputs.get("Set Object Color", False):
            obj.color = inputs.get("Object Color", (1.0, 1.0, 1.0, 1.0))
    return {}


def _viewport(context, scene):
    for window in (
        context.window_manager.windows if context.window and not bpy.app.background else ()
    ):
        if window.scene != scene:
            continue
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                return (
                    window,
                    area,
                    next(region for region in area.regions if region.type == "WINDOW"),
                )
    return None


def viewport_playblast(node, inputs, ctx):
    context = ctx.bpy_context
    scene = context.scene
    render = scene.render
    output = str(path(inputs.get("Output Path") or "//playblast/preview.png"))
    camera = inputs.get("Camera")
    if camera is not None and (camera.type != "CAMERA" or camera.name not in scene.objects):
        raise TaskExecutionError("Choose a camera from the current scene")
    animation = inputs.get("Animation", False)
    shading = inputs.get("Shading Mode", "SOLID")
    viewport = _viewport(context, scene)
    properties = (
        "filepath",
        "use_stamp",
        "use_stamp_frame",
        "use_stamp_camera",
        "use_stamp_filename",
        "use_stamp_note",
        "stamp_note_text",
        "engine",
        "use_sequencer",
        "use_compositing",
    )
    saved = {name: getattr(render, name) for name in properties}
    image = render.image_settings
    original_format = (image.file_format, image.color_mode, image.color_depth)
    still_formats = {
        ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".exr": "OPEN_EXR",
        ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF", ".bmp": "BMP",
    }
    still_format = still_formats.get(Path(output).suffix.lower())
    old_camera = scene.camera
    old_frame = (scene.frame_current, scene.frame_subframe)
    old_shading = scene.display.shading.color_type
    try:
        if camera:
            scene.camera = camera
        render.filepath = output
        if not animation and (still_format or render.is_movie_format):
            image.file_format = still_format or "PNG"
        render.use_stamp = inputs.get("Burn-In Stamp", True)
        note = inputs.get("Stamp Note") or ""
        render.use_stamp_frame = render.use_stamp_camera = render.use_stamp_filename = True
        render.use_stamp_note = bool(note)
        if note:
            render.stamp_note_text = note
        if viewport:
            window, area, region = viewport
            space = area.spaces.active
            overlay = space.overlay
            rv3d = space.region_3d
            original = (
                space.shading.type,
                overlay.show_overlays,
                overlay.show_wireframes,
                rv3d.view_perspective,
            )
            old_local_camera = space.camera if space.use_local_camera else None
            try:
                if camera and space.use_local_camera:
                    space.camera = camera
                space.shading.type = shading
                overlay.show_overlays = inputs.get("Show Overlays", True)
                overlay.show_wireframes = inputs.get("Show Wireframe", False)
                if camera:
                    rv3d.view_perspective = "CAMERA"
                with context.temp_override(window=window, area=area, region=region):
                    run(
                        bpy.ops.render.opengl,
                        animation=animation,
                        write_still=True,
                        view_context=True,
                    )
            finally:
                if camera and space.use_local_camera:
                    space.camera = old_local_camera
                (
                    space.shading.type,
                    overlay.show_overlays,
                    overlay.show_wireframes,
                    rv3d.view_perspective,
                ) = original
        else:
            if scene.camera is None:
                raise TaskExecutionError("Workbench playblast requires an active scene camera")
            render.engine = "BLENDER_WORKBENCH"
            scene.display.shading.color_type = "OBJECT"
            if shading != "SOLID" or inputs.get("Show Wireframe", False):
                ctx.log(
                    "Workbench uses solid shading when no 3D viewport is available", level="WARNING"
                )
            render.use_sequencer = render.use_compositing = False
            run(
                bpy.ops.render.render,
                animation=animation,
                write_still=not animation,
                scene=scene.name,
            )
        destination = (
            bpy.path.ensure_ext(output, render.file_extension)
            if render.use_file_extension
            else output
        )
    finally:
        scene.camera = old_camera
        scene.display.shading.color_type = old_shading
        if image.file_format != original_format[0]:
            image.file_format, image.color_mode, image.color_depth = original_format
        for name, value in saved.items():
            setattr(render, name, value)
        if (scene.frame_current, scene.frame_subframe) != old_frame:
            scene.frame_set(old_frame[0], subframe=old_frame[1])
    return {"Output Path": output if animation else destination}


HANDLERS = {
    "TaskNodeInspectObject": inspect_object,
    "TaskNodeEditFCurves": edit_fcurves,
    "TaskNodeEditArmature": edit_armature,
    "TaskNodeViewportPlayblast": viewport_playblast,
    "TaskNodeSetupText": setup_text,
    "TaskNodeViewportDisplay": viewport_display,
}
