import math
from pathlib import Path
import time
import bpy
import numpy as np

OUT_BLEND = Path(r"e:\build_windows_Full_x64_vc17_Release\bin\Release\multi_physics_coupling_demos.blend")


def set_inputs(node, **kwargs):
    tree = node.id_data
    for name, val in kwargs.items():
        sock = active_socket(node.inputs, name) if name in node.inputs else None
        if sock is None:
            continue
        if isinstance(val, bpy.types.NodeSocket):
            tree.links.new(val, sock)
        else:
            sock.default_value = val


def active_socket(sockets, name):
    for s in sockets:
        if s.name == name and s.enabled:
            return s
    return sockets[name]


def make_bsdf_mat(name, color, roughness=0.35, transmission=0.0, ior=1.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = transmission
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = ior
    return mat


def make_volume_mat(name, density=1.4, blackbody=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.88, 0.90, 0.94, 1.0)
    vol.inputs["Density"].default_value = density
    if "Blackbody Intensity" in vol.inputs:
        vol.inputs["Blackbody Intensity"].default_value = blackbody
    if "Temperature" in vol.inputs:
        vol.inputs["Temperature"].default_value = 1800.0
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def setup_camera_and_light(scene, loc=(4.2, -4.2, 2.7), target=(0.0, 0.0, 0.75)):
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    direction = np.array(target) - np.array(loc)
    rot_quat = cam.location.to_track_quat("-Z", "Y")
    from mathutils import Vector
    cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(3.0, -3.0, 6.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.rotation_euler = (0.55, 0.15, 0.65)


def load_complex_asset_objects():
    assets = {}
    bpy.ops.mesh.primitive_monkey_add(size=1.0)
    suz = bpy.context.active_object
    suz.name = "Asset_Suzanne"
    suz.hide_viewport = True
    suz.hide_render = True
    assets["Suzanne"] = suz

    startup_blend = Path(bpy.utils.resource_path("USER")) / "config" / "startup.blend"
    if startup_blend.exists():
        with bpy.data.libraries.load(str(startup_blend), link=False) as (data_from, data_to):
            want = [n for n in data_from.objects if any(k in n.lower() for k in ("rubbertoy", "pighead", "squab"))]
            data_to.objects = want
        for obj in data_to.objects:
            if obj is None or obj.type != "MESH":
                continue
            bpy.context.scene.collection.objects.link(obj)
            obj.hide_viewport = True
            obj.hide_render = True
            low = obj.name.lower()
            if "rubbertoy" in low and "RubberToy" not in assets:
                assets["RubberToy"] = obj
            elif "pighead" in low and "PigHead" not in assets:
                assets["PigHead"] = obj
            elif "squab" in low and "Squab" not in assets:
                assets["Squab"] = obj
    return assets


def create_gn_scene_object(scene, name):
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = name
    mod = obj.modifiers.new("GeometryNodes", "NODES")
    bpy.ops.node.new_geometry_node_group_assign()
    tree = mod.node_group
    tree.name = f"GN_{name}"
    for n in list(tree.nodes):
        if n.bl_idname not in ("NodeGroupInput", "NodeGroupOutput"):
            tree.nodes.remove(n)
    g_in = [n for n in tree.nodes if n.bl_idname == "NodeGroupInput"][0]
    g_out = [n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"][0]
    return obj, tree, g_in, g_out


def create_sim_zone(tree, x=-40, y=40):
    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    sim_in.location = (x, y)
    sim_out.location = (x + 760, y)
    sim_out.state_items.clear()
    sim_out.state_items.new("BUNDLE", "World")
    return sim_in, sim_out


def set_mat_node(tree, geo_sock, mat, x=1500, y=0):
    sm = tree.nodes.new("GeometryNodeSetMaterial")
    sm.location = (x, y)
    tree.links.new(geo_sock, sm.inputs["Geometry"])
    sm.inputs["Material"].default_value = mat
    return sm.outputs["Geometry"]


def extract_rbd_geo(tree, rbd_world_sock, x=1060, y=180):
    sep = tree.nodes.new("NodeSeparateBundle")
    sep.location = (x, y)
    sep.bundle_items.new("GEOMETRY", "bodies")
    tree.links.new(rbd_world_sock, sep.inputs["Bundle"])
    realize = tree.nodes.new("GeometryNodeRealizeInstances")
    realize.location = (x + 200, y)
    tree.links.new(sep.outputs["bodies"], realize.inputs["Geometry"])
    sep_comp = tree.nodes.new("GeometryNodeSeparateComponents")
    sep_comp.location = (x + 380, y)
    tree.links.new(realize.outputs["Geometry"], sep_comp.inputs["Geometry"])
    return sep_comp.outputs["Mesh"]


def make_asset_geo(tree, asset_obj, scale=0.4, center=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), x=0, y=0):
    oi = tree.nodes.new("GeometryNodeObjectInfo")
    oi.location = (x, y)
    oi.inputs["Object"].default_value = asset_obj
    oi.inputs["As Instance"].default_value = False
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.location = (x + 180, y)
    set_inputs(xf, Geometry=oi.outputs["Geometry"], Translation=center, Rotation=rot, Scale=(scale, scale, scale))
    return xf.outputs["Geometry"]


def make_cube(tree, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), x=0, y=0):
    c = tree.nodes.new("GeometryNodeMeshCube")
    c.location = (x, y)
    set_inputs(c, Size=size)
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.location = (x + 180, y)
    set_inputs(xf, Geometry=c.outputs["Mesh"], Translation=center)
    return xf.outputs["Geometry"]


def make_grid(tree, sx=1.0, sy=1.0, vx=16, vy=16, center=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), x=0, y=0):
    g = tree.nodes.new("GeometryNodeMeshGrid")
    g.location = (x, y)
    set_inputs(g, **{"Size X": sx, "Size Y": sy, "Vertices X": vx, "Vertices Y": vy})
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.location = (x + 180, y)
    set_inputs(xf, Geometry=g.outputs["Mesh"], Translation=center, Rotation=rot)
    return xf.outputs["Geometry"]


def wire_deferred_solver(tree, sim_in, setup_sock, solver_type, m_sol, x=220, y=0):
    sol = tree.nodes.new(solver_type)
    sol.location = (x, y)
    tree.links.new(setup_sock, sol.inputs["World"])
    tree.links.new(sim_in.outputs["Delta Time"], sol.inputs["Delta Time"])
    tree.links.new(sol.outputs["World"], m_sol.inputs["Worlds"])
    return sol


def build_flip_world(tree, bmin, bmax, psep, emit_mode="Water Tank", water_level=0.7,
                     src_geo=None, vel=(0.0, 0.0, 0.0), extra_src=None, x=0, y=0):
    dom = tree.nodes.new("GeometryNodeFlipDomain")
    dom.location = (x, y)
    set_inputs(dom, **{"Bounds Mode": "Box", "Domain Min": bmin, "Domain Max": bmax, "Particle Separation": psep})
    src = tree.nodes.new("GeometryNodeFlipSource")
    src.location = (x, y - 280)
    kw = {"Emit Mode": emit_mode, "Particle Separation": psep, "Water Level": water_level, "Velocity": vel, "Enable Narrow Band": False}
    if src_geo is not None:
        kw["Geometry"] = src_geo
    set_inputs(src, **kw)
    jb = tree.nodes.new("NodeJoinBundle")
    jb.location = (x + 240, y - 120)
    tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    if extra_src is not None:
        tree.links.new(extra_src, jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


def build_detailed_pyro_world(tree, center, size, voxel_size=0.022, burst_origin=(0.0, 0.0, 0.30),
                              smoke=3.2, fire=1.8, impulse=1.8, vort=1.8, turb=1.2, dist=0.9, x=0, y=0):
    dom = tree.nodes.new("GeometryNodePyroDomain")
    dom.location = (x, y)
    set_inputs(dom, **{"Bounds Mode": "Size & Center", "Center": center, "Size": size, "Voxel Size": voxel_size})

    burst = tree.nodes.new("GeometryNodePyroBurstSource")
    burst.location = (x, y - 240)
    set_inputs(
        burst,
        **{
            "Preset": "Ground Blast",
            "Origin": burst_origin,
            "Start Frame": 1,
            "Duration": 12,
            "Scale": 0.85,
            "Impulse": impulse,
            "Smoke": smoke,
            "Fire": fire,
            "Breakup": 1.4,
            "Afterburn": 1.5,
            "Burn Expansion": 1.4,
            "Shredding": 5.0,
            "Micro Detail": 1.4,
        },
    )

    comb = tree.nodes.new("GeometryNodePyroCombustion"); comb.location = (x, y - 480)
    set_inputs(comb, **{"Enable": True, "Burn Rate": 4.0, "Heat Emit": 5.0, "Smoke Emit": 2.8, "Expansion Rate": 2.4, "Flame Emit": 2.0})
    buoy = tree.nodes.new("GeometryNodePyroBuoyancy"); buoy.location = (x, y - 620)
    set_inputs(buoy, **{"Buoyancy Lift": 4.5, "Density Weight": 0.35})
    nv = tree.nodes.new("GeometryNodePyroVorticity"); nv.location = (x, y - 760)
    set_inputs(nv, Strength=vort)
    nt = tree.nodes.new("GeometryNodePyroTurbulence"); nt.location = (x, y - 900)
    set_inputs(nt, Strength=turb, Scale=2.6)
    nd = tree.nodes.new("GeometryNodePyroDisturbance"); nd.location = (x, y - 1040)
    set_inputs(nd, Strength=dist, Scale=3.5)
    ndis = tree.nodes.new("GeometryNodePyroDissipation"); ndis.location = (x, y - 1180)
    set_inputs(ndis, **{"Density Dissipation": 0.005, "Temperature Dissipation": 0.02})
    shaping = tree.nodes.new("GeometryNodePyroShaping"); shaping.location = (x, y - 1320)
    set_inputs(shaping, **{
        "Enable Buoyancy": False,
        "Enable Vorticity": False,
        "Enable Turbulence": False,
        "Enable Disturbance": False,
        "Enable Shredding": True,
        "Shredding": 3.5,
        "Micro Detail": 1.5,
        "Enable Dissipation": False,
    })

    jb = tree.nodes.new("NodeJoinBundle")
    jb.location = (x + 260, y - 440)
    for out_s in (dom.outputs["Domain"], burst.outputs["Source"], comb.outputs["Combustion"],
                  buoy.outputs["Buoyancy"], nv.outputs["Vorticity"],
                  nt.outputs["Turbulence"], nd.outputs["Disturbance"], ndis.outputs["Dissipation"],
                  shaping.outputs["Shaping"]):
        tree.links.new(out_s, jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


def build_mpm_world(tree, bmin, bmax, src_geo, psep=0.025, vel=(0.0, 0.0, 0.0), preset="Snow", density=450.0,
                    youngs=140000.0, crit_comp=0.025, crit_stretch=0.008, hardening=10.0, x=0, y=0):
    cont = tree.nodes.new("GeometryNodeMpmContainer")
    cont.location = (x, y)
    set_inputs(cont, **{"Bounds Mode": "Box", "Domain Min": bmin, "Domain Max": bmax, "Particle Separation": psep})
    mat = tree.nodes.new("GeometryNodeMpmMaterial")
    mat.location = (x, y - 220)
    set_inputs(mat, Preset=preset, Density=density, **{
        "Young's Modulus": youngs,
        "Critical Compression": crit_comp,
        "Critical Stretch": crit_stretch,
        "Hardening": hardening,
    })
    src = tree.nodes.new("GeometryNodeMpmSource")
    src.location = (x, y - 440)
    set_inputs(src, Geometry=src_geo, Material=mat.outputs["Material"], Velocity=vel, **{"Particle Separation": psep})
    jb = tree.nodes.new("NodeJoinBundle")
    jb.location = (x + 240, y - 220)
    tree.links.new(cont.outputs["Container"], jb.inputs["Bundle"])
    tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


def extract_domain_geo(tree, world_sock, domain, x=1140, y=0):
    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    ext.location = (x, y)
    set_inputs(ext, Domain=domain)
    tree.links.new(world_sock, ext.inputs["World"])
    return ext.outputs["Geometry"]


def extract_flip_surface_mesh(tree, world_sock, mat, x=1140, y=-160):
    pts = extract_domain_geo(tree, world_sock, "FLIP", x=x, y=y)
    flip_surf = tree.nodes.new("GeometryNodeFlipSurface")
    flip_surf.location = (x + 200, y)
    tree.links.new(pts, flip_surf.inputs["Points"])
    return set_mat_node(tree, flip_surf.outputs["Mesh"], mat, x=x + 400, y=y)


def extract_pyro_lit_vol(tree, world_sock, mat, fire=True, x=1140, y=-180):
    vol = extract_domain_geo(tree, world_sock, "Pyro", x=x, y=y)
    pyro_lighting = tree.nodes.new("GeometryNodePyroBakeVolume")
    pyro_lighting.location = (x + 200, y)
    tree.links.new(vol, pyro_lighting.inputs["Volume"])
    if "Enable Fire" in pyro_lighting.inputs:
        pyro_lighting.inputs["Enable Fire"].default_value = bool(fire)
    if "Density" in pyro_lighting.inputs:
        pyro_lighting.inputs["Density"].default_value = 3.5
    if "Shadow" in pyro_lighting.inputs:
        pyro_lighting.inputs["Shadow"].default_value = 2.2
    if "Intensity" in pyro_lighting.inputs:
        pyro_lighting.inputs["Intensity"].default_value = 2.0
    if "Steps" in pyro_lighting.inputs:
        pyro_lighting.inputs["Steps"].default_value = 192.0
    return set_mat_node(tree, pyro_lighting.outputs["Volume"], mat, x=x + 400, y=y)


def add_tank_walls(tree, jb_rbd, bx, by, bz_top, x=-1280, y=620):
    wall_specs = [
        ((bx * 2.0 + 0.4, by * 2.0 + 0.4, 0.2), (0.0, 0.0, -0.1)),
        ((0.2, by * 2.0 + 0.4, bz_top + 0.2), (-bx - 0.1, 0.0, bz_top * 0.5)),
        ((0.2, by * 2.0 + 0.4, bz_top + 0.2), (bx + 0.1, 0.0, bz_top * 0.5)),
        ((bx * 2.0 + 0.4, 0.2, bz_top + 0.2), (0.0, -by - 0.1, bz_top * 0.5)),
        ((bx * 2.0 + 0.4, 0.2, bz_top + 0.2), (0.0, by + 0.1, bz_top * 0.5)),
    ]
    for i, (wsz, wctr) in enumerate(wall_specs):
        wg = make_cube(tree, size=wsz, center=wctr, x=x, y=y - i * 100)
        ws = tree.nodes.new("GeometryNodeJoltSetRigidBody")
        ws.location = (x + 380, y - i * 100)
        set_inputs(ws, Geometry=wg, **{"Body Type": "Static", "Shape": "Bounding Box"})
        tree.links.new(ws.outputs["World"], jb_rbd.inputs["Bundle"])


def build_scene_01(mats, assets):
    scene = bpy.context.scene
    scene.name = "01_Superhero_Cape_RBD_Tear_FLIP"
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120
    setup_camera_and_light(scene, loc=(4.0, -4.0, 2.6), target=(0.0, 0.0, 0.75))

    obj, tree, g_in, g_out = create_gn_scene_object(scene, "01_Superhero_Cape_RBD_Tear_FLIP")
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-360, 260)
    add_tank_walls(tree, jb_rbd, 1.4, 1.1, 1.8)

    hero_key = "RubberToy" if "RubberToy" in assets else "Suzanne"
    proj_key = "Suzanne" if "Suzanne" in assets else hero_key
    hero_g = make_asset_geo(tree, assets[hero_key], scale=0.45, center=(0.0, 0.0, 1.30), x=-960, y=220)
    hero_rbd = tree.nodes.new("GeometryNodeJoltSetRigidBody"); hero_rbd.location = (-580, 220)
    set_inputs(hero_rbd, Geometry=hero_g, Density=520.0, **{"Shape": "Convex Hull"})
    tree.links.new(hero_rbd.outputs["World"], jb_rbd.inputs["Bundle"])

    proj_g = make_asset_geo(tree, assets[proj_key], scale=0.35, center=(-1.05, 0.0, 1.32), x=-960, y=80)
    proj_rbd = tree.nodes.new("GeometryNodeJoltSetRigidBody"); proj_rbd.location = (-580, 80)
    set_inputs(proj_rbd, Geometry=proj_g, Density=1200.0, Velocity=(5.5, 0.0, 0.2), **{"Shape": "Convex Hull"})
    tree.links.new(proj_rbd.outputs["World"], jb_rbd.inputs["Bundle"])

    cape_g = make_grid(tree, sx=0.85, sy=1.10, vx=16, vy=20, center=(0.0, -0.35, 1.32), rot=(math.pi * 0.42, 0.0, 0.0), x=-940, y=-140)
    vc = tree.nodes.new("GeometryNodeVellumConstraints"); vc.location = (-640, -140)
    set_inputs(vc, Geometry=cape_g, **{"Constraint Type": "Cloth", "Density": 380.0, "Stiffness": 0.02, "Stretch Stiffness": 0.02, "Enable Tearing": True, "Tear Threshold": 0.22})
    pos = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(pos.outputs["Position"], sep.inputs["Vector"])
    cmp_z = tree.nodes.new("FunctionNodeCompare"); cmp_z.data_type = "FLOAT"; cmp_z.operation = "GREATER_THAN"
    tree.links.new(sep.outputs["Z"], cmp_z.inputs["A"]); cmp_z.inputs["B"].default_value = 1.62
    tree.links.new(cmp_z.outputs["Result"], active_socket(vc.inputs, "Pin"))

    flip_w = build_flip_world(tree, (-1.4, -1.1, 0.0), (1.4, 1.1, 1.8), 0.04, water_level=0.65, x=-640, y=-400)

    sim_in, sim_out = create_sim_zone(tree, x=-40, y=40)
    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (480, 40)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    wire_deferred_solver(tree, sim_in, jb_rbd.outputs["Bundle"], "GeometryNodeJoltSolver", m_sol, x=220, y=240)
    wire_deferred_solver(tree, sim_in, vc.outputs["World"], "GeometryNodeVellumSolver", m_sol, x=220, y=40)
    wire_deferred_solver(tree, sim_in, flip_w, "GeometryNodeFlipSolver", m_sol, x=220, y=-160)
    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    wood_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "RBD", x=1140, y=220), mats["wood"], x=1540, y=220)
    cape_out = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "Vellum", x=1140, y=40), mats["cape"], x=1540, y=40)
    water_geo = extract_flip_surface_mesh(tree, sim_out.outputs["World"], mats["water"], x=1140, y=-140)

    join_out = tree.nodes.new("GeometryNodeJoinGeometry"); join_out.location = (1760, 40)
    for s in (wood_geo, cape_out, water_geo):
        tree.links.new(s, join_out.inputs["Geometry"])
    g_out.location = (1960, 40)
    tree.links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])
    return scene, obj


def build_scene_02(mats, assets):
    scene = bpy.data.scenes.new("02_Cloth_Hammock_Water_RBD_Tear")
    bpy.context.window.scene = scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120
    setup_camera_and_light(scene, loc=(3.2, -3.2, 2.2), target=(0.0, 0.0, 0.65))

    obj, tree, g_in, g_out = create_gn_scene_object(scene, "02_Cloth_Hammock_Water_RBD_Tear")
    cloth_g = make_grid(tree, sx=1.7, sy=1.7, vx=30, vy=30, center=(0.0, 0.0, 0.85), x=-940, y=280)
    vc = tree.nodes.new("GeometryNodeVellumConstraints"); vc.location = (-640, 280)
    set_inputs(vc, Geometry=cloth_g, **{"Constraint Type": "Cloth", "Density": 500.0, "Stiffness": 0.015, "Stretch Stiffness": 0.015, "Enable Tearing": True, "Tear Threshold": 0.24})
    pos = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(pos.outputs["Position"], sep.inputs["Vector"])
    abs_x = tree.nodes.new("ShaderNodeMath"); abs_x.operation = "ABSOLUTE"; tree.links.new(sep.outputs["X"], abs_x.inputs[0])
    abs_y = tree.nodes.new("ShaderNodeMath"); abs_y.operation = "ABSOLUTE"; tree.links.new(sep.outputs["Y"], abs_y.inputs[0])
    cmp_x = tree.nodes.new("FunctionNodeCompare"); cmp_x.data_type = "FLOAT"; cmp_x.operation = "GREATER_THAN"; tree.links.new(abs_x.outputs["Value"], cmp_x.inputs["A"]); cmp_x.inputs["B"].default_value = 0.72
    cmp_y = tree.nodes.new("FunctionNodeCompare"); cmp_y.data_type = "FLOAT"; cmp_y.operation = "GREATER_THAN"; tree.links.new(abs_y.outputs["Value"], cmp_y.inputs["A"]); cmp_y.inputs["B"].default_value = 0.72
    b_and = tree.nodes.new("FunctionNodeBooleanMath"); b_and.operation = "AND"
    tree.links.new(cmp_x.outputs["Result"], b_and.inputs[0]); tree.links.new(cmp_y.outputs["Result"], b_and.inputs[1])
    tree.links.new(b_and.outputs["Boolean"], active_socket(vc.inputs, "Pin"))

    asset_keys = [k for k in ("Suzanne", "RubberToy", "PigHead") if k in assets]
    while len(asset_keys) < 3:
        asset_keys.append("Suzanne")
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-340, 80)
    for i, (akey, ctr) in enumerate(zip(asset_keys, [(-0.14, 0.0, 1.25), (0.14, 0.06, 1.42), (0.0, -0.14, 1.58)])):
        g = make_asset_geo(tree, assets[akey], scale=0.20, center=ctr, x=-940, y=140 - i * 110)
        rs = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rs.location = (-560, 140 - i * 110)
        set_inputs(rs, Geometry=g, Density=650.0, **{"Shape": "Convex Hull"})
        tree.links.new(rs.outputs["World"], jb_rbd.inputs["Bundle"])

    water_src_geo = make_cube(tree, size=(0.22, 0.22, 0.20), center=(0.0, 0.0, 1.26), x=-900, y=-260)
    flip_w = build_flip_world(tree, (-1.1, -1.1, 0.0), (1.1, 1.1, 1.7), 0.035,
                              emit_mode="Continuous Emitter", src_geo=water_src_geo, vel=(0.0, 0.0, -0.8), x=-600, y=-260)

    sim_in, sim_out = create_sim_zone(tree, x=-40, y=40)
    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (480, 40)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    wire_deferred_solver(tree, sim_in, jb_rbd.outputs["Bundle"], "GeometryNodeJoltSolver", m_sol, x=220, y=260)
    wire_deferred_solver(tree, sim_in, vc.outputs["World"], "GeometryNodeVellumSolver", m_sol, x=220, y=40)
    wire_deferred_solver(tree, sim_in, flip_w, "GeometryNodeFlipSolver", m_sol, x=220, y=-180)
    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    wood_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "RBD", x=1140, y=240), mats["wood"], x=1540, y=240)
    cloth_out = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "Vellum", x=1140, y=40), mats["sail"], x=1540, y=40)
    water_geo = extract_flip_surface_mesh(tree, sim_out.outputs["World"], mats["water"], x=1140, y=-160)

    join_out = tree.nodes.new("GeometryNodeJoinGeometry"); join_out.location = (1760, 40)
    for s in (wood_geo, cloth_out, water_geo):
        tree.links.new(s, join_out.inputs["Geometry"])
    g_out.location = (1960, 40)
    tree.links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])
    return scene, obj


def build_scene_03(mats, assets):
    scene = bpy.data.scenes.new("03_Pyro_Detail_Fan_&_Debris")
    bpy.context.window.scene = scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120
    setup_camera_and_light(scene, loc=(3.8, -3.8, 2.5), target=(0.0, 0.0, 1.05))

    obj, tree, g_in, g_out = create_gn_scene_object(scene, "03_Pyro_Detail_Fan_&_Debris")
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-360, 220)

    st = tree.nodes.new("GeometryNodeInputSceneTime"); st.location = (-1040, 120)
    mul = tree.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.location = (-860, 120)
    tree.links.new(st.outputs["Seconds"], mul.inputs[0]); mul.inputs[1].default_value = 7.0
    cxyz = tree.nodes.new("ShaderNodeCombineXYZ"); cxyz.location = (-700, 120)
    tree.links.new(mul.outputs["Value"], cxyz.inputs["Z"])

    for idx, bsize in enumerate(((1.6, 0.16, 0.24), (0.16, 1.6, 0.24))):
        bc = tree.nodes.new("GeometryNodeMeshCube"); bc.location = (-1260, 380 - idx * 140)
        set_inputs(bc, Size=bsize)
        bxf = tree.nodes.new("GeometryNodeTransform"); bxf.location = (-700, 380 - idx * 140)
        set_inputs(bxf, Geometry=bc.outputs["Mesh"], Translation=(0.0, 0.0, 1.20), Rotation=cxyz.outputs["Vector"])
        rbd_b = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_b.location = (-500, 380 - idx * 140)
        set_inputs(rbd_b, Geometry=bxf.outputs["Geometry"], Density=1000.0, **{"Body Type": "Kinematic", "Animated": True, "Shape": "Convex Hull"})
        tree.links.new(rbd_b.outputs["World"], jb_rbd.inputs["Bundle"])

    asset_keys = [k for k in ("Suzanne", "RubberToy", "PigHead") if k in assets]
    while len(asset_keys) < 3:
        asset_keys.append("Suzanne")
    for i, (akey, ctr) in enumerate(zip(asset_keys, [(-0.42, 0.0, 1.85), (0.42, 0.0, 2.05), (0.0, 0.45, 2.25)])):
        g = make_asset_geo(tree, assets[akey], scale=0.28, center=ctr, x=-960, y=20 - i * 110)
        rs = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rs.location = (-560, 20 - i * 110)
        set_inputs(rs, Geometry=g, Density=700.0, **{"Shape": "Convex Hull"})
        tree.links.new(rs.outputs["World"], jb_rbd.inputs["Bundle"])

    pyro_w = build_detailed_pyro_world(
        tree, (0.0, 0.0, 1.45), (2.4, 2.4, 2.8), voxel_size=0.022,
        burst_origin=(0.0, 0.0, 0.30), smoke=3.5, fire=2.0, impulse=2.0, vort=1.8, turb=1.2, dist=0.9, x=-640, y=-340,
    )

    sim_in, sim_out = create_sim_zone(tree, x=-40, y=40)
    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (480, 40)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    wire_deferred_solver(tree, sim_in, jb_rbd.outputs["Bundle"], "GeometryNodeJoltSolver", m_sol, x=220, y=180)
    wire_deferred_solver(tree, sim_in, pyro_w, "GeometryNodePyroSolver", m_sol, x=220, y=-80)
    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    fan_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "RBD", x=1140, y=180), mats["metal"], x=1540, y=180)
    vol_geo = extract_pyro_lit_vol(tree, sim_out.outputs["World"], mats["fire"], fire=True, x=1140, y=-80)

    join_out = tree.nodes.new("GeometryNodeJoinGeometry"); join_out.location = (1760, 40)
    tree.links.new(fan_geo, join_out.inputs["Geometry"]); tree.links.new(vol_geo, join_out.inputs["Geometry"])
    g_out.location = (1960, 40)
    tree.links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])
    return scene, obj


def build_scene_04(mats, assets):
    scene = bpy.data.scenes.new("04_MPM_Snow_Sand_RBD_FLIP_Pyro")
    bpy.context.window.scene = scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120
    setup_camera_and_light(scene, loc=(4.2, -4.2, 2.7), target=(0.0, 0.0, 0.70))

    obj, tree, g_in, g_out = create_gn_scene_object(scene, "04_MPM_Snow_Sand_RBD_FLIP_Pyro")
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-360, 260)
    add_tank_walls(tree, jb_rbd, 1.3, 1.0, 1.8)

    for i, (akey, ctr, vel) in enumerate(zip(("PigHead" if "PigHead" in assets else "Suzanne", "Suzanne"), [(-0.85, 0.0, 0.55), (0.60, 0.15, 1.35)], ((6.5, 0.0, 0.2), (0.0, 0.0, -1.0)))):
        g = make_asset_geo(tree, assets[akey], scale=0.36, center=ctr, x=-960, y=140 - i * 110)
        rs = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rs.location = (-580, 140 - i * 110)
        set_inputs(rs, Geometry=g, Density=1600.0, Velocity=vel, **{"Shape": "Convex Hull"})
        tree.links.new(rs.outputs["World"], jb_rbd.inputs["Bundle"])

    mpm_wall = make_cube(tree, size=(0.38, 1.25, 0.85), center=(0.15, 0.0, 0.44), x=-940, y=-120)
    mpm_w = build_mpm_world(tree, (-1.3, -1.0, 0.0), (1.3, 1.0, 1.8), mpm_wall, psep=0.025, preset="Snow", density=450.0, youngs=140000.0, crit_comp=0.025, crit_stretch=0.008, hardening=10.0, x=-640, y=-120)

    wash_geo = make_cube(tree, size=(0.35, 1.2, 0.45), center=(-1.05, 0.0, 0.90), x=-940, y=-380)
    flip_w = build_flip_world(tree, (-1.3, -1.0, 0.0), (1.3, 1.0, 1.8), 0.045,
                              emit_mode="Initial Fill", src_geo=wash_geo, vel=(2.5, 0.0, -0.5), x=-640, y=-380)

    pyro_w = build_detailed_pyro_world(
        tree, (0.0, 0.0, 1.05), (2.2, 1.8, 2.0), voxel_size=0.024,
        burst_origin=(-0.75, 0.0, 0.55), smoke=3.2, fire=1.8, impulse=1.6, vort=1.6, turb=1.1, dist=0.8, x=-640, y=-680,
    )

    sim_in, sim_out = create_sim_zone(tree, x=-40, y=40)
    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (480, 40)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    wire_deferred_solver(tree, sim_in, jb_rbd.outputs["Bundle"], "GeometryNodeJoltSolver", m_sol, x=220, y=280)
    wire_deferred_solver(tree, sim_in, mpm_w, "GeometryNodeMpmSolver", m_sol, x=220, y=100)
    wire_deferred_solver(tree, sim_in, flip_w, "GeometryNodeFlipSolver", m_sol, x=220, y=-80)
    wire_deferred_solver(tree, sim_in, pyro_w, "GeometryNodePyroSolver", m_sol, x=220, y=-260)
    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    wood_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "RBD", x=1140, y=280), mats["wood"], x=1540, y=280)
    mpm_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "MPM", x=1140, y=100), mats["sand"], x=1540, y=100)
    water_geo = extract_flip_surface_mesh(tree, sim_out.outputs["World"], mats["water"], x=1140, y=-60)
    vol_geo = extract_pyro_lit_vol(tree, sim_out.outputs["World"], mats["smoke"], fire=False, x=1140, y=-240)

    join_out = tree.nodes.new("GeometryNodeJoinGeometry"); join_out.location = (1780, 40)
    for s in (wood_geo, mpm_geo, water_geo, vol_geo):
        tree.links.new(s, join_out.inputs["Geometry"])
    g_out.location = (1980, 40)
    tree.links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])
    return scene, obj


def build_scene_05(mats, assets):
    scene = bpy.data.scenes.new("05_Ultra_All5_Coupled_Showcase")
    bpy.context.window.scene = scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 120
    setup_camera_and_light(scene, loc=(4.5, -4.5, 2.8), target=(0.0, 0.0, 0.80))

    obj, tree, g_in, g_out = create_gn_scene_object(scene, "05_Ultra_All5_Coupled_Showcase")
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-360, 260)
    add_tank_walls(tree, jb_rbd, 1.5, 1.2, 1.9)

    asset_keys = [k for k in ("Suzanne", "RubberToy", "PigHead", "Squab") if k in assets]
    while len(asset_keys) < 4:
        asset_keys.append("Suzanne")
    for i, (akey, ctr, dens) in enumerate(zip(asset_keys, [(-0.90, -0.55, 0.95), (0.90, 0.55, 1.05), (-0.90, 0.55, 1.10), (0.90, -0.55, 0.98)], (520.0, 560.0, 600.0, 540.0))):
        g = make_asset_geo(tree, assets[akey], scale=0.30, center=ctr, x=-960, y=220 - i * 100)
        rs = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rs.location = (-580, 220 - i * 100)
        set_inputs(rs, Geometry=g, Density=dens, **{"Shape": "Convex Hull"})
        tree.links.new(rs.outputs["World"], jb_rbd.inputs["Bundle"])

    banner = make_grid(tree, sx=1.1, sy=0.85, vx=14, vy=12, center=(-0.45, 0.0, 1.15), rot=(math.pi * 0.5, 0.0, 0.0), x=-940, y=-180)
    vc = tree.nodes.new("GeometryNodeVellumConstraints"); vc.location = (-640, -180)
    set_inputs(vc, Geometry=banner, **{"Constraint Type": "Cloth", "Density": 500.0, "Stiffness": 0.03, "Stretch Stiffness": 0.03})
    pos = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ"); tree.links.new(pos.outputs["Position"], sep.inputs["Vector"])
    cmp_z = tree.nodes.new("FunctionNodeCompare"); cmp_z.data_type = "FLOAT"; cmp_z.operation = "GREATER_THAN"
    tree.links.new(sep.outputs["Z"], cmp_z.inputs["A"]); cmp_z.inputs["B"].default_value = 1.48
    tree.links.new(cmp_z.outputs["Result"], active_socket(vc.inputs, "Pin"))

    mpm_w = build_mpm_world(tree, (-1.5, -1.2, 0.0), (1.5, 1.2, 1.9), make_cube(tree, size=(0.75, 0.75, 0.45), center=(0.45, 0.0, 0.25), x=-940, y=-460), psep=0.032, density=1600.0, x=-640, y=-460)

    wf_geo = make_cube(tree, size=(0.24, 0.24, 0.24), center=(-0.30, 0.0, 1.50), x=-940, y=-620)
    wf_src = tree.nodes.new("GeometryNodeFlipSource"); wf_src.location = (-640, -620)
    set_inputs(wf_src, Geometry=wf_geo, **{"Emit Mode": "Continuous Emitter", "Particle Separation": 0.045, "Velocity": (0.3, 0.0, -1.4), "Enable Narrow Band": False})
    flip_w = build_flip_world(tree, (-1.5, -1.2, 0.0), (1.5, 1.2, 1.9), 0.045, water_level=0.55, extra_src=wf_src.outputs["Source"], x=-640, y=-780)

    pyro_w = build_detailed_pyro_world(
        tree, (0.0, 0.0, 1.20), (2.4, 2.0, 2.2), voxel_size=0.028,
        burst_origin=(0.0, 0.0, 0.65), smoke=3.2, fire=1.8, impulse=1.6, vort=1.6, turb=1.1, dist=0.8, x=-640, y=-1040,
    )

    sim_in, sim_out = create_sim_zone(tree, x=-40, y=40)
    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (480, 40)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    wire_deferred_solver(tree, sim_in, jb_rbd.outputs["Bundle"], "GeometryNodeJoltSolver", m_sol, x=220, y=340)
    wire_deferred_solver(tree, sim_in, vc.outputs["World"], "GeometryNodeVellumSolver", m_sol, x=220, y=160)
    wire_deferred_solver(tree, sim_in, mpm_w, "GeometryNodeMpmSolver", m_sol, x=220, y=-20)
    wire_deferred_solver(tree, sim_in, flip_w, "GeometryNodeFlipSolver", m_sol, x=220, y=-200)
    wire_deferred_solver(tree, sim_in, pyro_w, "GeometryNodePyroSolver", m_sol, x=220, y=-380)
    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    wood_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "RBD", x=1140, y=360), mats["wood"], x=1540, y=360)
    sail_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "Vellum", x=1140, y=180), mats["sail"], x=1540, y=180)
    mpm_geo = set_mat_node(tree, extract_domain_geo(tree, sim_out.outputs["World"], "MPM", x=1140, y=0), mats["sand"], x=1540, y=0)
    water_geo = extract_flip_surface_mesh(tree, sim_out.outputs["World"], mats["water"], x=1140, y=-180)
    vol_geo = extract_pyro_lit_vol(tree, sim_out.outputs["World"], mats["fire"], fire=True, x=1140, y=-360)

    join_out = tree.nodes.new("GeometryNodeJoinGeometry"); join_out.location = (1780, 40)
    for s in (wood_geo, sail_geo, mpm_geo, water_geo, vol_geo):
        tree.links.new(s, join_out.inputs["Geometry"])
    g_out.location = (1980, 40)
    tree.links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])
    return scene, obj


def verify_60_frames(scene, obj):
    bpy.context.window.scene = scene
    times_ms = []
    verts_f1 = verts_f60 = 0
    min_z_f60 = max_z_f60 = 0.0
    max_abs_all = 0.0
    has_vol = False
    fan_prev = None
    fan_disps = []
    fan_f1 = None
    fan_f10_disp = 0.0

    for f in range(1, 61):
        t0 = time.perf_counter()
        scene.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        eo = obj.evaluated_get(deps)
        geo = eo.evaluated_geometry()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if f >= 6:
            times_ms.append(dt_ms)
        chunks = []
        if geo.mesh and len(geo.mesh.vertices) > 0:
            c = np.empty(len(geo.mesh.vertices) * 3, dtype=np.float32)
            geo.mesh.vertices.foreach_get("co", c)
            chunks.append(c.reshape((-1, 3)))
        for inst in deps.object_instances:
            if inst.is_instance and inst.parent == eo and inst.object.type == "MESH":
                m = inst.object.data
                if m and len(m.vertices) > 0:
                    c = np.empty(len(m.vertices) * 3, dtype=np.float32)
                    m.vertices.foreach_get("co", c)
                    c = c.reshape((-1, 3))
                    mat = np.array(inst.matrix_world, dtype=np.float32)
                    chunks.append((c @ mat[:3, :3].T) + mat[:3, 3])
        if chunks:
            co = np.vstack(chunks)
            assert np.isfinite(co).all(), f"{scene.name}: NaN/Inf at frame {f}"
            frame_max_abs = float(np.abs(co).max())
            if frame_max_abs > max_abs_all:
                max_abs_all = frame_max_abs
            if f == 1:
                verts_f1 = len(co)
            if scene.name.startswith("03_"):
                if f == 1:
                    fan_f1 = co.copy()
                if f == 10 and fan_f1 is not None:
                    fan_f10_disp = float(np.linalg.norm(co - fan_f1, axis=1).max())
                if fan_prev is not None and f <= 15:
                    fan_disps.append(round(float(np.linalg.norm(co - fan_prev, axis=1).max()), 4))
                fan_prev = co.copy()
            if f == 60:
                verts_f60 = len(co)
                min_z_f60 = float(co[:, 2].min())
                max_z_f60 = float(co[:, 2].max())
                has_vol = geo.volume is not None
        elif f == 60:
            has_vol = geo.volume is not None

    avg_ms = float(np.mean(times_ms))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(f"[DEMO] {scene.name}: verts_f1={verts_f1}, verts_f60={verts_f60}, z_range=({min_z_f60:.3f},{max_z_f60:.3f}), max_abs={max_abs_all:.3f}, has_vol={has_vol}, avg_ms={avg_ms:.2f}, fps={fps:.2f}", flush=True)
    if scene.name.startswith("03_"):
        print(f"       fan_f1_to_f10_max_disp={fan_f10_disp:.4f} m, per_frame_disps(f2..15)={fan_disps}", flush=True)
        assert fan_f10_disp > 0.3, f"Fan did not rotate! disp={fan_f10_disp}"
    if scene.name.startswith(("03_", "04_", "05_")):
        assert has_vol, f"{scene.name}: expected Pyro volume output"
    assert max_abs_all < 50.0, f"{scene.name}: explosion detected max_abs={max_abs_all}"


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assets = load_complex_asset_objects()
    print(f"Loaded assets: {list(assets.keys())}", flush=True)
    mats = {
        "water": make_bsdf_mat("Mat_Water", (0.08, 0.42, 0.65), roughness=0.05, transmission=0.92, ior=1.333),
        "wood": make_bsdf_mat("Mat_Wood", (0.48, 0.28, 0.13), roughness=0.55),
        "cape": make_bsdf_mat("Mat_Cape", (0.85, 0.12, 0.14), roughness=0.65),
        "sail": make_bsdf_mat("Mat_Cloth", (0.92, 0.88, 0.78), roughness=0.75),
        "metal": make_bsdf_mat("Mat_Fan_Metal", (0.65, 0.68, 0.72), roughness=0.3),
        "xpbd": make_bsdf_mat("Mat_XPBD_Elastic", (0.85, 0.32, 0.22), roughness=0.45),
        "sand": make_bsdf_mat("Mat_MPM_Sand", (0.82, 0.74, 0.54), roughness=0.80),
        "smoke": make_volume_mat("Mat_Smoke_Volume", density=1.4, blackbody=0.0),
        "fire": make_volume_mat("Mat_Fire_Volume", density=1.6, blackbody=1.0),
    }

    scenes = [
        build_scene_01(mats, assets),
        build_scene_02(mats, assets),
        build_scene_03(mats, assets),
        build_scene_04(mats, assets),
        build_scene_05(mats, assets),
    ]

    for s, o in scenes:
        verify_60_frames(s, o)
        s.frame_set(1)

    bpy.context.window.scene = scenes[0][0]
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"SAVED: {OUT_BLEND}", flush=True)


if __name__ == "__main__":
    main()
