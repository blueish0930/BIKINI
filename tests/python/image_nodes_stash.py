# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""GTE Stash: explicit capture, refresh, persistence, and return to live input."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np


def rgba_source(tree, name, rgba):
    height, width = rgba.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(np.asarray(rgba, dtype=np.float32).ravel())
    image.pack()
    source = tree.nodes.new("CompositorNodeImage")
    source.image = image
    source.inputs["Native Resolution"].default_value = True
    return source


def set_source(image_name, rgba):
    image = bpy.data.images[image_name]
    image.pixels.foreach_set(np.asarray(rgba, dtype=np.float32).ravel())
    image.pack()
    image.update()


def pixels(name):
    image = bpy.data.images[name]
    width, height = image.size
    data = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)


def evaluate(area, tree):
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)


def capture(area, tree, stash):
    tree.nodes.active = stash
    with bpy.context.temp_override(area=area):
        assert bpy.ops.node.image_stash_capture() == {"FINISHED"}
    evaluate(area, tree)


def color(r, g, b):
    rgba = np.ones((6, 8, 4), dtype=np.float32)
    rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2] = r, g, b
    return rgba


def main():
    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"
    area.spaces.active.image_resolution = (8, 6)

    tree = bpy.data.node_groups.new("Stash test", "ImageNodeTree")
    src = rgba_source(tree, "Stash source", color(0.25, 0.5, 0.75))
    stash = tree.nodes.new("ImageNodeStash")
    stash.inputs["Name"].default_value = "Stash store"
    out = tree.nodes.new("ImageNodeFileOutput")
    out.inputs["Name"].default_value = "Stash result"
    tree.links.new(src.outputs[0], stash.inputs["Image"])
    tree.links.new(stash.outputs[0], out.inputs["Image"])

    # 1) An empty stash is live. Only the capture operator creates a packed snapshot.
    evaluate(area, tree)
    np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.25, 0.5, 0.75), atol=1e-3)
    assert "Stash store" not in bpy.data.images
    capture(area, tree, stash)
    assert "Stash store" in bpy.data.images
    assert bpy.data.images["Stash store"].packed_file is not None

    # 2) Upstream editing does not replace the captured pixels.
    set_source("Stash source", color(0.9, 0.1, 0.2))
    evaluate(area, tree)
    np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.25, 0.5, 0.75), atol=1e-3)

    # 3) Capture again: refresh the snapshot while Use Stash is still enabled.
    capture(area, tree, stash)
    np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.9, 0.1, 0.2), atol=1e-3)

    # 4) The new snapshot holds until the user disables/clears it or captures again.
    set_source("Stash source", color(0.0, 1.0, 0.0))
    evaluate(area, tree)
    np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.9, 0.1, 0.2), atol=1e-3)

    # 5) Save + reload: stash is read from the packed image, not recomputed.
    with TemporaryDirectory(prefix="gte_stash_") as directory:
        path = str(Path(directory) / "stash.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        window = bpy.context.window_manager.windows[0]
        area = next(a for a in window.screen.areas if a.type == "NODE_EDITOR")
        tree = bpy.data.node_groups["Stash test"]
        set_source("Stash source", color(0.0, 0.0, 1.0))
        with bpy.context.temp_override(window=window):
            evaluate(area, tree)
        np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.9, 0.1, 0.2), atol=1e-3)
        with bpy.context.temp_override(window=window, area=area):
            assert bpy.ops.node.image_stash_clear() == {"FINISHED"}
            evaluate(area, tree)
        np.testing.assert_allclose(pixels("Stash result")[2, 3, :3], (0.0, 0.0, 1.0), atol=1e-3)
    print("GTE_STASH_OK", flush=True)


if __name__ == "__main__":
    main()
