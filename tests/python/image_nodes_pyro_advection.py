# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check 3D volumetric Pyro advection translation and MacCormack preservation."""

import bpy
import numpy as np


def evaluate(area, tree):
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)


def check_3d_translation(area, voxel_res, out_size):
    tree = bpy.data.node_groups.new(f"Pyro3D Advect {voxel_res}", "ImageNodeTree")
    tree.image_resolution = (out_size, out_size)

    bg_vel = tree.nodes.new("ImageNodePyroEmit")
    bg_vel.inputs["Voxel Resolution"].default_value = voxel_res
    bg_vel.inputs["Shape"].default_value = "Box"
    bg_vel.inputs["Center"].default_value = (0.5, 0.5, 0.5)
    bg_vel.inputs["Radius"].default_value = (2.5, 2.5, 2.5)
    bg_vel.inputs["Noise Amplitude"].default_value = 0.0
    bg_vel.inputs["Density Scale"].default_value = 0.0
    bg_vel.inputs["Temperature Scale"].default_value = 0.0
    bg_vel.inputs["Fuel Scale"].default_value = 0.0
    bg_vel.inputs["Divergence Scale"].default_value = 0.0
    bg_vel.inputs["Radial Burst"].default_value = 0.0
    bg_vel.inputs["Velocity Noise"].default_value = 0.0
    bg_vel.inputs["Source Velocity"].default_value = (0.8, 0.0, 0.0)

    emit = tree.nodes.new("ImageNodePyroEmit")
    emit.inputs["Voxel Resolution"].default_value = voxel_res
    emit.inputs["Shape"].default_value = "Sphere"
    emit.inputs["Center"].default_value = (0.35, 0.45, 0.50)
    emit.inputs["Radius"].default_value = (0.12, 0.12, 0.12)
    emit.inputs["Mode"].default_value = "Add"
    emit.inputs["Noise Amplitude"].default_value = 0.0
    emit.inputs["Density Scale"].default_value = 4.0
    emit.inputs["Temperature Scale"].default_value = 0.0
    emit.inputs["Fuel Scale"].default_value = 0.0
    emit.inputs["Divergence Scale"].default_value = 0.0
    emit.inputs["Radial Burst"].default_value = 0.0
    emit.inputs["Velocity Noise"].default_value = 0.0
    emit.inputs["Source Velocity"].default_value = (0.0, 0.0, 0.0)
    tree.links.new(bg_vel.outputs["Volume"], emit.inputs["Volume"])

    light_src = tree.nodes.new("ImageNodePyroLight")
    light_src.inputs["Camera Yaw"].default_value = 0.0
    light_src.inputs["Camera Pitch"].default_value = 0.0
    light_src.inputs["Camera Distance"].default_value = 1.8
    light_src.inputs["Steps"].default_value = 32
    tree.links.new(emit.outputs["Volume"], light_src.inputs["Volume"])

    out_before = tree.nodes.new("ImageNodeFileOutput")
    before_name = f"Pyro3D Before {voxel_res}"
    out_before.inputs["Name"].default_value = before_name
    tree.links.new(light_src.outputs["Alpha"], out_before.inputs["Image"])

    advect = tree.nodes.new("ImageNodePyroAdvect")
    advect.inputs["Target Field"].default_value = "Density"
    advect.inputs["Method"].default_value = "MacCormack"
    advect.inputs["Time Step"].default_value = 0.25
    advect.inputs["Dissipation"].default_value = 0.0
    tree.links.new(emit.outputs["Volume"], advect.inputs["Volume"])

    light_dst = tree.nodes.new("ImageNodePyroLight")
    light_dst.inputs["Camera Yaw"].default_value = 0.0
    light_dst.inputs["Camera Pitch"].default_value = 0.0
    light_dst.inputs["Camera Distance"].default_value = 1.8
    light_dst.inputs["Steps"].default_value = 32
    tree.links.new(advect.outputs["Volume"], light_dst.inputs["Volume"])

    out_after = tree.nodes.new("ImageNodeFileOutput")
    after_name = f"Pyro3D After {voxel_res}"
    out_after.inputs["Name"].default_value = after_name
    tree.links.new(light_dst.outputs["Alpha"], out_after.inputs["Image"])

    evaluate(area, tree)

    def centroid_x(img_name):
        img = bpy.data.images[img_name]
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        alpha = buf.reshape(h, w, 4)[:, :, 0]
        assert np.isfinite(alpha).all()
        mass = float(alpha.sum())
        assert mass > 1.0, (img_name, mass)
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        return float((alpha * xs).sum() / mass), mass

    x0, m0 = centroid_x(before_name)
    x1, m1 = centroid_x(after_name)
    shift = x1 - x0
    assert shift > 0.05, (voxel_res, x0, x1, shift)
    assert abs(m1 - m0) / m0 < 0.35, (voxel_res, m0, m1)
    print(f"Pyro3D {voxel_res}^3: centroid x {x0:.4f} -> {x1:.4f} (shift +{shift:.4f}), mass {m0:.1f} -> {m1:.1f}")


def main():
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        area = max(window.screen.areas, key=lambda a: a.width * a.height)
        area.type = "NODE_EDITOR"
        area.spaces.active.tree_type = "ImageNodeTree"
        check_3d_translation(area, 48, 128)
    print("GTE_PYRO_ADVECTION_OK")


if __name__ == "__main__":
    main()
