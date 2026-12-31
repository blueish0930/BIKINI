import math
import os
import sys
import time
import bpy
import numpy as np
from mathutils import Euler, Vector


OUT_PATH = r"E:\BIKINI Demo Files\V4\Physics\dam_break_1M_flip.blend"


def make_material(name: str, base_color, roughness=0.4, transmission=0.0, ior=1.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = transmission
        elif "Transmission" in bsdf.inputs:
            bsdf.inputs["Transmission"].default_value = transmission
        bsdf.inputs["IOR"].default_value = ior
    return mat


def add_box_prop(name: str, location, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "DamBreak_1M_FLIP"
    scene.frame_start = 1
    scene.frame_end = 150
    scene.render.fps = 30
    scene.frame_set(1)

    # Dark gray world background
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.05, 0.055, 0.065, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Materials
    tray_mat = make_material("Tray_Wood", (0.48, 0.36, 0.24), roughness=0.55)
    water_mat = make_material(
        "Water_TealCyan", (0.08, 0.55, 0.78), roughness=0.05, transmission=0.90, ior=1.333
    )

    # Shallow tray prop (base slab below z=0 + 0.18m perimeter rails around x=+-2.42, y=+-1.22)
    add_box_prop("Tray_Base", (0.0, 0.0, -0.04), (4.92, 2.52, 0.08), tray_mat)
    add_box_prop("Tray_Rail_NegX", (-2.42, 0.0, 0.09), (0.04, 2.52, 0.18), tray_mat)
    add_box_prop("Tray_Rail_PosX", (2.42, 0.0, 0.09), (0.04, 2.52, 0.18), tray_mat)
    add_box_prop("Tray_Rail_NegY", (0.0, -1.22, 0.09), (4.80, 0.04, 0.18), tray_mat)
    add_box_prop("Tray_Rail_PosY", (0.0, 1.22, 0.09), (4.80, 0.04, 0.18), tray_mat)

    # Sun + soft rim light
    sun_data = bpy.data.lights.new("Sun_Key", type="SUN")
    sun_data.energy = 3.5
    sun_data.angle = math.radians(3.0)
    sun_obj = bpy.data.objects.new("Sun_Key", sun_data)
    sun_obj.rotation_euler = Euler((math.radians(48.0), math.radians(15.0), math.radians(-35.0)))
    scene.collection.objects.link(sun_obj)

    rim_data = bpy.data.lights.new("Rim_Area", type="AREA")
    rim_data.energy = 120.0
    rim_data.size = 4.0
    rim_obj = bpy.data.objects.new("Rim_Area", rim_data)
    rim_obj.location = (3.5, 3.2, 3.5)
    direction = Vector((0.0, 0.0, 0.6)) - rim_obj.location
    rim_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(rim_obj)

    # 3/4 view camera watching water collapse left-to-right
    cam_data = bpy.data.cameras.new("Main_Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Main_Camera", cam_data)
    cam_obj.location = (0.35, -5.6, 2.85)
    cam_dir = Vector((0.0, 0.0, 0.75)) - cam_obj.location
    cam_obj.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Fluid simulation object
    mesh = bpy.data.meshes.new("DamBreak_Fluid")
    fluid_obj = bpy.data.objects.new("DamBreak_Fluid", mesh)
    fluid_obj.data.materials.append(water_mat)
    scene.collection.objects.link(fluid_obj)

    mod = fluid_obj.modifiers.new("FLIP_DamBreak", "NODES")
    ng = bpy.data.node_groups.new("GN_DamBreak_1M_FLIP", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    dom = ng.nodes.new("GeometryNodeFlipDomain")
    dom.location = (-600, 150)
    dom.inputs["Domain Min"].default_value = (-2.4, -1.2, 0.0)
    dom.inputs["Domain Max"].default_value = (2.4, 1.2, 2.4)
    dom.inputs["Particle Separation"].default_value = 0.0192
    if "Grid Scale" in dom.inputs:
        dom.inputs["Grid Scale"].default_value = 2.0
    if "Kill Outside" in dom.inputs:
        dom.inputs["Kill Outside"].default_value = False
    for wname in ("Wall -X", "Wall +X", "Wall -Y", "Wall +Y", "Wall -Z", "Wall +Z"):
        if wname in dom.inputs:
            dom.inputs[wname].default_value = True

    cube = ng.nodes.new("GeometryNodeMeshCube")
    cube.location = (-950, -100)
    cube.inputs["Size"].default_value = (1.76, 2.32, 1.76)

    tr = ng.nodes.new("GeometryNodeTransform")
    tr.location = (-780, -100)
    tr.inputs["Translation"].default_value = (-1.48, 0.0, 0.92)
    ng.links.new(cube.outputs["Mesh"], tr.inputs["Geometry"])

    src = ng.nodes.new("GeometryNodeFlipSource")
    src.location = (-600, -100)
    if "Mode" in src.inputs:
        src.inputs["Mode"].default_value = "Initial Fill"
    ng.links.new(tr.outputs["Geometry"], src.inputs["Geometry"])

    jb = ng.nodes.new("NodeJoinBundle")
    jb.location = (-350, 50)
    ng.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    ng.links.new(src.outputs["Source"], jb.inputs["Bundle"])

    si = ng.nodes.new("GeometryNodeSimulationInput")
    si.location = (-150, 50)
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    so.location = (450, 50)
    si.pair_with_output(so)
    so.state_items.remove(so.state_items[0])
    so.state_items.new("BUNDLE", "World")
    ng.links.new(jb.outputs["Bundle"], si.inputs["World"])

    pf = ng.nodes.new("GeometryNodeMultiPhysicsForce")
    pf.location = (50, -150)
    if "Mode" in pf.inputs:
        pf.inputs["Mode"].default_value = "Gravity"
    if "Gravity" in pf.inputs:
        pf.inputs["Gravity"].default_value = (0.0, 0.0, -9.81)

    fs = ng.nodes.new("GeometryNodeFlipSolver")
    fs.location = (220, 50)
    if "Velocity Transfer" in fs.inputs:
        fs.inputs["Velocity Transfer"].default_value = "APIC"
    if "Min Substeps" in fs.inputs:
        fs.inputs["Min Substeps"].default_value = 1
    if "Max Substeps" in fs.inputs:
        fs.inputs["Max Substeps"].default_value = 3
    if "CFL Number" in fs.inputs:
        fs.inputs["CFL Number"].default_value = 1.5
    if "Pressure Iterations" in fs.inputs:
        fs.inputs["Pressure Iterations"].default_value = 150

    ng.links.new(si.outputs["World"], fs.inputs["World"])
    ng.links.new(pf.outputs["Force"], fs.inputs["Effectors"])
    ng.links.new(si.outputs["Delta Time"], fs.inputs["Delta Time"])
    ng.links.new(fs.outputs["World"], so.inputs["World"])

    ex = ng.nodes.new("GeometryNodeMultiPhysicsExtract")
    ex.location = (650, 50)
    ex.inputs["Domain"].default_value = "FLIP"
    ng.links.new(so.outputs["World"], ex.inputs["World"])

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (850, 50)
    set_mat.inputs["Material"].default_value = water_mat
    ng.links.new(ex.outputs["Geometry"], set_mat.inputs["Geometry"])

    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (1050, 50)
    ng.links.new(set_mat.outputs["Geometry"], gout.inputs["Geometry"])

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_PATH)
    print(f"SAVED: {OUT_PATH}", flush=True)
    return scene, fluid_obj


def verify_gpu_120():
    bpy.ops.wm.open_mainfile(filepath=OUT_PATH)
    scene = bpy.context.scene
    fluid_obj = bpy.data.objects["DamBreak_Fluid"]
    times = []
    for f in range(1, 121):
        t0 = time.perf_counter()
        scene.frame_set(f)
        _ = fluid_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        times.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = float(np.mean(times[1:]))
    fps = 1000.0 / avg_ms
    print(f"[DAM_1M_GPU] frames=1..120, F1={times[0]:.2f} ms, avg_F2_120={avg_ms:.2f} ms ({fps:.2f} FPS), F120={times[-1]:.2f} ms", flush=True)


def verify_cpu_120():
    bpy.ops.wm.open_mainfile(filepath=OUT_PATH)
    scene = bpy.context.scene
    fluid_obj = bpy.data.objects["DamBreak_Fluid"]
    for f in range(1, 121):
        scene.frame_set(f)
        if f in (1, 30, 60, 90, 120):
            dg = bpy.context.evaluated_depsgraph_get()
            geom = fluid_obj.evaluated_get(dg).evaluated_geometry()
            pc = geom.pointcloud
            n = len(pc.points) if pc else 0
            pos = np.empty(n * 3, dtype=np.float32)
            pc.attributes["position"].data.foreach_get("vector", pos)
            pos = pos.reshape(-1, 3)
            vmax = 0.0
            if "velocity" in pc.attributes:
                vel = np.empty(n * 3, dtype=np.float32)
                pc.attributes["velocity"].data.foreach_get("vector", vel)
                vmax = float(np.linalg.norm(vel.reshape(-1, 3), axis=1).max())
            print(
                f"  [CPU F{f:03d}] n_pts={n}, min_z={float(pos[:,2].min()):.4f}, max_z={float(pos[:,2].max()):.4f}, avg_z={float(pos[:,2].mean()):.4f}, max_x={float(pos[:,0].max()):.4f}, vmax={vmax:.3f}",
                flush=True,
            )


def main():
    if "--verify-cpu" in sys.argv:
        verify_cpu_120()
    else:
        build_scene()
        verify_gpu_120()


if __name__ == "__main__":
    main()
