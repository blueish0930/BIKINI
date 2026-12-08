# SPDX-License-Identifier: GPL-2.0-or-later
"""Scene/layer routing, asset/image management and isolated media delivery."""

from itertools import count as count_from
from pathlib import Path
import re, uuid
import bpy
from .production_common import targets, path, fps, run, TaskExecutionError


def _layer_collection(root, collection):
    if root.collection == collection:
        return root
    for child in root.children:
        result = _layer_collection(child, collection)
        if result:
            return result
    return None


def scene_view_layer(node, inputs, ctx):
    context = ctx.bpy_context
    scene = context.scene
    operation = inputs.get("Operation", "SWITCH_SCENE")
    if operation == "SWITCH_SCENE":
        name = str(inputs.get("Scene Name") or "")
        if not name:
            raise TaskExecutionError("Scene Name is required")
        target = bpy.data.scenes.get(name)
        if target is None and inputs.get("Create If Missing"):
            target = bpy.data.scenes.new(name)
        if target is None:
            raise TaskExecutionError(f"Scene not found: {name}")
        if context.window:
            context.window.scene = target
        else:
            ctx.session.active_scene = target
            ctx.session.active_view_layer = target.view_layers[0]
    elif operation == "SET_CAMERA":
        camera = inputs.get("Camera")
        if not isinstance(camera, bpy.types.Object) or camera.type != "CAMERA":
            raise TaskExecutionError("Camera must be a camera object")
        scene.camera = camera
    elif operation == "SET_WORLD":
        name = str(inputs.get("World Name") or "")
        if name and name not in bpy.data.worlds:
            raise TaskExecutionError(f"World not found: {name}")
        scene.world = bpy.data.worlds.get(name)
    else:
        name = str(inputs.get("View Layer Name") or "")
        layer = scene.view_layers.get(name) if name else context.view_layer
        if layer is None:
            raise TaskExecutionError(f"View Layer not found: {name}")
        if operation == "SET_VIEW_LAYER":
            if context.window:
                context.window.view_layer = layer
            else:
                ctx.session.active_scene = scene
                ctx.session.active_view_layer = layer
        elif operation == "COLLECTION_LAYER_VISIBILITY":
            collection = inputs.get("Collection")
            entry = _layer_collection(layer.layer_collection, collection)
            if entry is None:
                raise TaskExecutionError("Collection is not present in this View Layer")
            entry.exclude = bool(inputs.get("Exclude", False))
            entry.holdout = bool(inputs.get("Holdout", False))
            entry.indirect_only = bool(inputs.get("Indirect Only", False))
        elif operation == "SET_RENDER_PASSES":
            for field, prop in [
                ("Z", "use_pass_z"),
                ("Mist", "use_pass_mist"),
                ("Normal", "use_pass_normal"),
                ("AO", "use_pass_ambient_occlusion"),
                ("Cryptomatte Object", "use_pass_cryptomatte_object"),
                ("Cryptomatte Material", "use_pass_cryptomatte_material"),
            ]:
                if hasattr(layer, prop):
                    setattr(layer, prop, bool(inputs.get(field, False)))
                elif inputs.get(field, False):
                    raise TaskExecutionError(f"{field} pass is unavailable in this build")
            if hasattr(layer, "cycles"):
                layer.cycles.denoising_store_passes = bool(inputs.get("Denoising Data", False))
    return {}


def _asset_datablock(reference):
    kind, separator, name = str(reference or "").partition(":")
    if not separator or not name:
        raise TaskExecutionError("Select an Asset Datablock or enter TYPE:Name")
    for prop in bpy.data.bl_rna.properties:
        if prop.type != "COLLECTION":
            continue
        item = getattr(bpy.data, prop.identifier).get((name, None))
        if isinstance(item, bpy.types.ID) and item.id_type == kind.upper():
            return item
    raise TaskExecutionError(f"Local datablock not found: {reference}")


def manage_asset(node, inputs, ctx):
    kind = inputs.get("Target Type", "OBJECT")
    operation = inputs.get("Operation", "MARK_ASSET")
    if kind == "OBJECT":
        items = targets(inputs, ctx)
    elif kind == "DATABLOCK":
        items = [_asset_datablock(inputs.get("Asset Datablock"))]
    else:
        item = (
            inputs.get("Collection")
            if kind == "COLLECTION"
            else (
                inputs.get("Material")
                if kind == "MATERIAL"
                else bpy.data.actions.get(str(inputs.get("Target Name") or ""))
            )
        )
        if item is None:
            raise TaskExecutionError(f"{kind.title()} target is required")
        items = [item]
    catalog = str(inputs.get("Catalog UUID") or "").strip()
    if catalog:
        try:
            catalog = str(uuid.UUID(catalog))
        except ValueError:
            raise TaskExecutionError("Catalog UUID must be a valid UUID") from None
    for item in items:
        if not item.is_editable:
            raise TaskExecutionError(f"{item.name} is not editable")
        if operation == "CLEAR_ASSET":
            item.asset_clear()
            continue
        if operation == "MARK_ASSET":
            item.asset_mark()
        if not item.asset_data:
            raise TaskExecutionError(f"Mark {item.name} as an asset first")
        if operation in {"MARK_ASSET", "SET_METADATA"}:
            data = item.asset_data
            replace_blanks = bool(inputs.get("Clear Empty Fields", False))
            for name, prop in (("Author", "author"), ("Description", "description")):
                value = str(inputs.get(name) or "")
                if value.strip() or replace_blanks:
                    setattr(data, prop, value)
            if catalog or replace_blanks:
                data.catalog_id = catalog or "00000000-0000-0000-0000-000000000000"
            tags = dict.fromkeys(
                tag.strip() for tag in str(inputs.get("Tags") or "").split(",") if tag.strip()
            )
            if tags or replace_blanks:
                for tag in list(data.tags):
                    data.tags.remove(tag)
                for tag in tags:
                    data.tags.new(tag)
        elif operation == "GENERATE_PREVIEW":
            item.asset_generate_preview()
        elif operation == "LOAD_PREVIEW":
            filename = path(inputs.get("Preview Image Path"))
            if not filename.is_file():
                raise TaskExecutionError(f"Preview image not found: {filename}")
            with ctx.bpy_context.temp_override(id=item):
                run(bpy.ops.ed.lib_id_load_custom_preview, filepath=str(filename))
    return {}


def _save_converted_image(image, scene, output, extension):
    stem = bpy.path.clean_name(Path(image.name).stem)
    for index in count_from():
        suffix = f"_{index:03d}" if index else ""
        destination = output / (stem + suffix + extension)
        try:
            destination.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            image.save_render(filepath=str(destination), scene=scene)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        return destination


def manage_image(node, inputs, ctx):
    operation = inputs.get("Operation", "RELOAD")
    all_images = inputs.get("Scope", "SINGLE_IMAGE") == "ALL_IMAGES"
    images = list(bpy.data.images) if all_images else [inputs.get("Image")]
    if not all_images and not isinstance(images[0], bpy.types.Image):
        raise TaskExecutionError("Image is required")
    images = [i for i in images if i.type not in {"RENDER_RESULT", "COMPOSITING"}]
    width = int(inputs.get("Width", 1024))
    height = int(inputs.get("Height", 1024))
    if operation == "RESIZE" and (width < 1 or height < 1):
        raise TaskExecutionError("Image dimensions must be positive")
    output = (
        path(inputs.get("Output Directory"), directory=True)
        if operation == "CONVERT_FORMAT"
        else None
    )
    scene = bpy.data.scenes.new("_Task_Image_Conversion") if output else None
    count = 0
    try:
        for image in images:
            if operation == "RELOAD":
                if image.source not in {"FILE", "SEQUENCE", "MOVIE"}:
                    if all_images:
                        continue
                    raise TaskExecutionError("Reload requires an image backed by a file")
                image.reload()
            elif operation == "PACK":
                image.pack()
            elif operation == "UNPACK":
                if not image.packed_file:
                    continue
                image.unpack(method="USE_LOCAL")
            elif operation == "RESIZE":
                image.scale(width, height)
            elif operation == "CONVERT_FORMAT":
                fmt = inputs.get("File Format", "PNG")
                scene.render.image_settings.file_format = fmt
                extension = {
                    "PNG": ".png",
                    "OPEN_EXR": ".exr",
                    "JPEG": ".jpg",
                    "WEBP": ".webp",
                    "TIFF": ".tif",
                }[fmt]
                destination = _save_converted_image(image, scene, output, extension)
                if inputs.get("Relink Image", False):
                    if image.packed_file:
                        image.unpack(method="REMOVE")
                    image.source = "FILE"
                    image.filepath = str(destination)
                    image.file_format = fmt
                    image.reload()
            count += 1
    finally:
        if scene:
            bpy.data.scenes.remove(scene)
    return {"Processed Count": count} if all_images else {}


def run_compositor(node, inputs, ctx):
    scene = ctx.bpy_context.scene
    operation = inputs.get("Operation", "RENDER_COMPOSITE")
    if operation in {"ADD_EFFECT", "CONFIGURE_EFFECT", "REMOVE_EFFECT"}:
        effects = scene.compositor_effects
        name = str(inputs.get("Effect Name") or "").strip()
        effect = effects.get(name) if name else effects.active
        if operation == "REMOVE_EFFECT":
            if effect is None:
                raise TaskExecutionError(f"Compositor effect not found: {name or 'active effect'}")
            effects.remove(effect)
            return {}
        group_name = str(inputs.get("Compositor Group") or "").strip()
        group = bpy.data.node_groups.get(group_name) if group_name else None
        if group_name and (group is None or group.bl_idname != "CompositorNodeTree"):
            raise TaskExecutionError(f"Compositor node group not found: {group_name}")
        if operation == "ADD_EFFECT":
            if group is None:
                raise TaskExecutionError("Select a Compositor Group to add to the stack")
            effect = effects.new(name=name or group.name)
        elif effect is None:
            raise TaskExecutionError(f"Compositor effect not found: {name or 'active effect'}")
        if group is not None:
            effect.node_group = group
        effect.enable_for_render = bool(inputs.get("Enable for Render", True))
        effect.enable_for_preview = bool(inputs.get("Enable for Preview", True))
        return {}

    scene.render.use_compositing = bool(inputs.get("Use Nodes", True))
    if operation == "ENABLE_DISABLE":
        return {}
    previous = scene.render.filepath
    destination = inputs.get("Output Path")
    if destination:
        scene.render.filepath = str(path(destination))
    try:
        run(
            bpy.ops.render.render,
            scene=scene.name,
            animation=bool(inputs.get("Animation", False)),
            write_still=bool(inputs.get("Write Still", True)),
        )
        return {"Output Path": str(Path(bpy.path.abspath(scene.render.filepath)))}
    finally:
        scene.render.filepath = previous


def _natural_key(filename):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", filename)]


def encode_video(node, inputs, ctx):
    directory = Path(bpy.path.abspath(str(inputs.get("Image Directory") or ""))).resolve()
    if not directory.is_dir():
        raise TaskExecutionError("Image Directory does not exist")
    files = sorted(
        [p for p in directory.glob(str(inputs.get("File Pattern") or "*.png")) if p.is_file()],
        key=lambda p: _natural_key(p.name),
    )
    if not files:
        raise TaskExecutionError("No images match File Pattern")
    if any(p.parent != directory for p in files):
        raise TaskExecutionError("Image sequence files must be in one directory")
    container = inputs.get("Container", "MPEG4")
    codec = inputs.get("Codec", "H264")
    if codec == "PRORES" and container != "QUICKTIME":
        raise TaskExecutionError("ProRes requires the QuickTime container")
    if codec == "WEBM" and container != "MKV":
        raise TaskExecutionError("WebM codec requires the MKV container")
    if codec == "PRORES" and inputs.get("Quality") == "LOSSLESS":
        raise TaskExecutionError(
            "ProRes does not provide a lossless mode; choose High or Perceptually Lossless"
        )
    destination = path(inputs.get("Output Path"))
    scene = bpy.data.scenes.new("_Task_Encode_Video")
    loaded = None
    sounds_before = {s.as_pointer() for s in bpy.data.sounds}
    try:
        loaded = bpy.data.images.load(str(files[0]), check_existing=False)
        width, height = loaded.size[:]
        if width < 1 or height < 1:
            raise TaskExecutionError("Cannot read image sequence resolution")
        if codec == "H264" and (width % 2 or height % 2):
            raise TaskExecutionError("H.264 image dimensions must be even")
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        editor = scene.sequence_editor_create()
        strip = editor.strips.new_image(
            name="Task Image Sequence", filepath=str(files[0]), channel=1, frame_start=1
        )
        for filename in files[1:]:
            strip.elements.append(filename.name)
        strip.frame_final_duration = len(files)
        audio = str(inputs.get("Audio File") or "")
        if audio:
            audio_path = Path(bpy.path.abspath(audio)).resolve()
            if not audio_path.is_file():
                raise TaskExecutionError("Audio File does not exist")
            editor.strips.new_sound(
                name="Task Audio", filepath=str(audio_path), channel=2, frame_start=1
            )
        scene.frame_start = 1
        scene.frame_end = len(files)
        fps(scene, inputs.get("FPS", 24))
        scene.render.use_sequencer = True
        scene.render.use_compositing = False
        scene.render.image_settings.media_type = "VIDEO"
        scene.render.ffmpeg.format = container
        scene.render.ffmpeg.codec = codec
        scene.render.ffmpeg.constant_rate_factor = inputs.get("Quality", "HIGH")
        if codec == "PRORES":
            scene.render.ffmpeg.ffmpeg_prores_profile = (
                "422_STD"
                if inputs.get("Quality") == "MEDIUM"
                else "4444_XQ" if inputs.get("Quality") == "PERC_LOSSLESS" else "422_HQ"
            )
        scene.render.ffmpeg.audio_codec = (
            "AAC" if audio and codec != "WEBM" else "VORBIS" if audio else "NONE"
        )
        scene.render.filepath = str(destination)
        scene.render.use_file_extension = False
        with ctx.bpy_context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            run(bpy.ops.render.render, animation=True, scene=scene.name)
        if not destination.is_file() or destination.stat().st_size == 0:
            raise TaskExecutionError("Video encoding produced no output file")
        return {"Output Path": str(destination), "Frame Count": len(files)}
    finally:
        bpy.data.scenes.remove(scene)
        if loaded and loaded.users == 0:
            bpy.data.images.remove(loaded)
        for sound in list(bpy.data.sounds):
            if sound.as_pointer() not in sounds_before and sound.users == 0:
                bpy.data.sounds.remove(sound)


HANDLERS = {
    "TaskNodeSceneViewLayer": scene_view_layer,
    "TaskNodeManageAsset": manage_asset,
    "TaskNodeManageImage": manage_image,
    "TaskNodeRunCompositor": run_compositor,
    "TaskNodeEncodeVideo": encode_video,
}
