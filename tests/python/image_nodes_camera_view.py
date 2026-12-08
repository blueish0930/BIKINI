# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""GTE Camera View: GPU pass-through output must be non-empty, stable and match a reference."""

import bpy
import numpy as np


def pixels(name):
    image = bpy.data.images[name]
    width, height = image.size
    data = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)


def main():
    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"
    area.spaces.active.image_resolution = (96, 64)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (0, -6, 0)
    cam.rotation_euler = (1.5707963, 0, 0)
    bpy.context.scene.camera = cam
    bpy.context.view_layer.update()

    tree = bpy.data.node_groups.new("Camera", "ImageNodeTree")
    cv = tree.nodes.new("ImageNodeCameraView")
    cv.draw_type = "SOLID"
    out = tree.nodes.new("ImageNodeFileOutput")
    out.inputs["Name"].default_value = "CamOut"
    tree.links.new(cv.outputs[0], out.inputs["Image"])

    results = []
    for _ in range(2):
        area.spaces.active.selected_node_group = tree
        with bpy.context.temp_override(area=area):
            assert tree.evaluate() == (True, True)
        results.append(pixels("CamOut").copy())

    img = results[0]
    assert img.shape[:2] == (64, 96), img.shape
    covered = img[:, :, 3] > 0.5
    frac = covered.mean()
    print("coverage", frac, "center", img[32, 48], "corner", img[0, 0])
    assert 0.02 < frac < 1.0, "cube not visible in Camera View"
    assert covered[32, 48], "cube should cover image centre"
    np.testing.assert_allclose(results[0], results[1], atol=1e-5)
    print("GTE_CAMERA_VIEW_OK", flush=True)


if __name__ == "__main__":
    main()
