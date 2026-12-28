import math
from pathlib import Path
import sys
import time
import bpy
import numpy as np

OUT_BLEND = Path(r"e:\build_windows_Full_x64_vc17_Release\bin\Release\rayleigh_taylor_flip.blend")


def set_inputs(node, **kwargs):
    tree = node.id_data
    for name, val in kwargs.items():
        if name not in node.inputs:
            continue
        sock = node.inputs[name]
        if isinstance(val, bpy.types.NodeSocket):
            tree.links.new(val, sock)
        else:
            sock.default_value = val


def make_rt_material():
    mat = bpy.data.materials.new("Mat_Rayleigh_Taylor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.25
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "density"
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 750.0
    mr.inputs["From Max"].default_value = 1500.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.10, 0.85, 0.95, 1.0)  # Light 750 kg/m3: bright cyan
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (0.90, 0.12, 0.22, 1.0)  # Heavy 1500 kg/m3: deep crimson
    nt.links.new(attr.outputs[2], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_wave_slab_geo(tree, is_top, x=-900, y=0):
    """Build bottom (z < 1 + 0.04*cos(3*pi*x)) or top (z >= 1 + 0.04*cos(3*pi*x)) watertight cube with sinusoidal interface."""
    cube = tree.nodes.new("GeometryNodeMeshCube")
    cube.location = (x, y)
    set_inputs(cube, Size=(1.59, 0.27, 0.98), **{"Vertices X": 48, "Vertices Y": 6, "Vertices Z": 2})
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.location = (x + 180, y)
    set_inputs(xf, Geometry=cube.outputs["Mesh"], Translation=(0.0, 0.0, 1.50 if is_top else 0.50))

    pos = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(pos.outputs["Position"], sep.inputs["Vector"])

    # wave = 1.0 + 0.04 * cos(3*pi*x)
    mul_pi = tree.nodes.new("ShaderNodeMath"); mul_pi.operation = "MULTIPLY"
    tree.links.new(sep.outputs["X"], mul_pi.inputs[0]); mul_pi.inputs[1].default_value = 3.0 * math.pi
    cos_n = tree.nodes.new("ShaderNodeMath"); cos_n.operation = "COSINE"
    tree.links.new(mul_pi.outputs["Value"], cos_n.inputs[0])
    mul_amp = tree.nodes.new("ShaderNodeMath"); mul_amp.operation = "MULTIPLY"
    tree.links.new(cos_n.outputs["Value"], mul_amp.inputs[0]); mul_amp.inputs[1].default_value = 0.04
    wave_z = tree.nodes.new("ShaderNodeMath"); wave_z.operation = "ADD"
    tree.links.new(mul_amp.outputs["Value"], wave_z.inputs[0]); wave_z.inputs[1].default_value = 1.0

    # Top slab interface is z < 1.1; bottom slab interface is z > 0.9
    cmp_z = tree.nodes.new("FunctionNodeCompare"); cmp_z.data_type = "FLOAT"
    cmp_z.operation = "LESS_THAN" if is_top else "GREATER_THAN"
    tree.links.new(sep.outputs["Z"], cmp_z.inputs["A"])
    cmp_z.inputs["B"].default_value = 1.1 if is_top else 0.9

    sw_z = tree.nodes.new("GeometryNodeSwitch"); sw_z.input_type = "FLOAT"
    tree.links.new(cmp_z.outputs["Result"], sw_z.inputs["Switch"])
    tree.links.new(sep.outputs["Z"], sw_z.inputs["False"])
    tree.links.new(wave_z.outputs["Value"], sw_z.inputs["True"])

    comb = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(sep.outputs["X"], comb.inputs["X"])
    tree.links.new(sep.outputs["Y"], comb.inputs["Y"])
    tree.links.new(sw_z.outputs["Output"], comb.inputs["Z"])

    sp = tree.nodes.new("GeometryNodeSetPosition")
    sp.location = (x + 380, y)
    tree.links.new(xf.outputs["Geometry"], sp.inputs["Geometry"])
    tree.links.new(comb.outputs["Vector"], sp.inputs["Position"])
    return sp.outputs["Geometry"]


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Rayleigh_Taylor_FLIP"
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120

    bpy.ops.object.camera_add(location=(0.0, -3.2, 1.0), rotation=(math.pi * 0.5, 0.0, 0.0))
    scene.camera = bpy.context.active_object
    bpy.ops.object.light_add(type="SUN", location=(2.0, -4.0, 5.0))
    bpy.context.active_object.data.energy = 3.0

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = "Rayleigh_Taylor_FLIP"
    mod = obj.modifiers.new("GeometryNodes", "NODES")
    bpy.ops.node.new_geometry_node_group_assign()
    tree = mod.node_group
    tree.name = "GN_Rayleigh_Taylor_FLIP"
    for n in list(tree.nodes):
        if n.bl_idname not in ("NodeGroupInput", "NodeGroupOutput"):
            tree.nodes.remove(n)
    g_out = [n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"][0]

    psep = 0.020
    dom = tree.nodes.new("GeometryNodeFlipDomain")
    dom.location = (-400, 260)
    set_inputs(dom, **{"Bounds Mode": "Box", "Domain Min": (-0.8, -0.14, 0.0), "Domain Max": (0.8, 0.14, 2.0), "Particle Separation": psep, "Kill Outside": False})

    bot_geo = make_wave_slab_geo(tree, is_top=False, x=-1050, y=-20)
    top_geo = make_wave_slab_geo(tree, is_top=True, x=-1050, y=-280)

    src_bot = tree.nodes.new("GeometryNodeFlipSource")
    src_bot.location = (-400, -20)
    set_inputs(src_bot, Geometry=bot_geo, **{"Emit Mode": "Initial Fill", "Particle Separation": psep, "Enable Narrow Band": False, "Override Density": True, "Density": 750.0})

    src_top = tree.nodes.new("GeometryNodeFlipSource")
    src_top.location = (-400, -280)
    set_inputs(src_top, Geometry=top_geo, **{"Emit Mode": "Initial Fill", "Particle Separation": psep, "Enable Narrow Band": False, "Override Density": True, "Density": 1500.0})

    pc_ctrl = tree.nodes.new("GeometryNodeFlipParticleControl")
    pc_ctrl.location = (-400, -540)
    set_inputs(pc_ctrl, **{"Enable Reseeding": False, "Enable Separation": True, "Separation Strength": 0.45})

    jb = tree.nodes.new("NodeJoinBundle")
    jb.location = (-140, 20)
    tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    tree.links.new(src_bot.outputs["Source"], jb.inputs["Bundle"])
    tree.links.new(src_top.outputs["Source"], jb.inputs["Bundle"])
    tree.links.new(pc_ctrl.outputs["Particles"], jb.inputs["Bundle"])

    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    sim_in.location = (80, 20)
    sim_out.location = (620, 20)
    sim_out.state_items.clear()
    sim_out.state_items.new("BUNDLE", "World")

    fsol = tree.nodes.new("GeometryNodeFlipSolver")
    fsol.location = (340, 20)
    set_inputs(fsol, **{"Max Substeps": 3})
    tree.links.new(jb.outputs["Bundle"], sim_in.inputs["World"])
    tree.links.new(sim_in.outputs["World"], fsol.inputs["World"])
    tree.links.new(sim_in.outputs["Delta Time"], fsol.inputs["Delta Time"])
    tree.links.new(fsol.outputs["World"], sim_out.inputs["World"])

    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    ext.location = (840, 20)
    set_inputs(ext, Domain="FLIP")
    tree.links.new(sim_out.outputs["World"], ext.inputs["World"])

    spr = tree.nodes.new("GeometryNodeSetPointRadius")
    spr.location = (1040, 20)
    spr.inputs["Radius"].default_value = 0.013
    tree.links.new(ext.outputs["Geometry"], spr.inputs["Points"])

    mat = make_rt_material()
    sm = tree.nodes.new("GeometryNodeSetMaterial")
    sm.location = (1240, 20)
    sm.inputs["Material"].default_value = mat
    tree.links.new(spr.outputs["Points"], sm.inputs["Geometry"])
    tree.links.new(sm.outputs["Geometry"], g_out.inputs["Geometry"])
    g_out.location = (1440, 20)

    # Save clean lightweight .blend at Frame 1 before stepping 80-frame verification
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"SAVED: {OUT_BLEND}", flush=True)

    # Verify frames 1..80, volume conservation, and Rayleigh-Taylor inversion
    times_ms = []
    heavy_z_f1 = light_z_f1 = avg_z_f1 = z_max_f1 = None
    heavy_z_f80 = light_z_f80 = avg_z_f80 = z_max_f80 = None
    pts_f1 = pts_f80 = 0
    for f in range(1, 81):
        t0 = time.perf_counter()
        scene.frame_set(f)
        geo = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if f >= 5:
            times_ms.append(dt_ms)
        if f in (1, 80):
            pc = geo.pointcloud
            assert pc is not None and len(pc.points) > 1000, f"Expected real PointCloud points at frame {f}, got {pc}"
            n_pts = len(pc.points)
            pos_arr = np.empty(n_pts * 3, dtype=np.float32)
            pc.attributes["position"].data.foreach_get("vector", pos_arr)
            pos_arr = pos_arr.reshape((-1, 3))
            dens_arr = np.empty(n_pts, dtype=np.float32)
            pc.attributes["density"].data.foreach_get("value", dens_arr)
            assert np.isfinite(pos_arr).all() and np.isfinite(dens_arr).all()
            light_mask = dens_arr < 1100.0
            heavy_mask = dens_arr >= 1100.0
            lz = float(pos_arr[light_mask, 2].mean())
            hz = float(pos_arr[heavy_mask, 2].mean())
            az = float(pos_arr[:, 2].mean())
            zmx = float(pos_arr[:, 2].max())
            if f == 1:
                pts_f1, light_z_f1, heavy_z_f1, avg_z_f1, z_max_f1 = n_pts, lz, hz, az, zmx
            else:
                pts_f80, light_z_f80, heavy_z_f80, avg_z_f80, z_max_f80 = n_pts, lz, hz, az, zmx

    dz_light = light_z_f80 - light_z_f1
    dz_heavy = heavy_z_f80 - heavy_z_f1
    avg_ms = float(np.mean(times_ms))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(f"[RT_FLIP] pts_f1={pts_f1}, pts_f80={pts_f80}, avg_z: {avg_z_f1:.3f}->{avg_z_f80:.3f}, z_max: {z_max_f1:.3f}->{z_max_f80:.3f}, light_z: {light_z_f1:.3f}->{light_z_f80:.3f} (dz={dz_light:+.3f} m), heavy_z: {heavy_z_f1:.3f}->{heavy_z_f80:.3f} (dz={dz_heavy:+.3f} m), avg_ms={avg_ms:.2f}, fps={fps:.2f}", flush=True)
    assert 0.90 <= avg_z_f80 <= 1.10, f"Volume conservation failed: avg_z_f80={avg_z_f80:.4f}"
    assert dz_light > 0.20, f"Light fluid did not rise enough: dz_light={dz_light:.4f}"
    assert dz_heavy < -0.20, f"Heavy fluid did not sink enough: dz_heavy={dz_heavy:.4f}"


if __name__ == "__main__":
    main()
