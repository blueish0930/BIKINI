import bpy
import os
import sys
import time
import numpy as np


def run_tier(label: str, psep: float, frames: int = 15, max_substeps: int = 0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new(f"Dam_{label}")
    obj = bpy.data.objects.new(f"Dam_{label}", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("FLIP_Bench", "NODES")
    ng = bpy.data.node_groups.new(f"GN_{label}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    dom = ng.nodes.new("GeometryNodeFlipDomain")
    dom.inputs["Domain Min"].default_value = (0.0, 0.0, 0.0)
    dom.inputs["Domain Max"].default_value = (2.0, 1.0, 1.2)
    dom.inputs["Particle Separation"].default_value = psep
    if "Grid Scale" in dom.inputs:
        dom.inputs["Grid Scale"].default_value = 2.0

    cube = ng.nodes.new("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = (1.0, 0.98, 1.0)
    tr = ng.nodes.new("GeometryNodeTransform")
    tr.inputs["Translation"].default_value = (0.52, 0.50, 0.52)
    ng.links.new(cube.outputs["Mesh"], tr.inputs["Geometry"])

    src = ng.nodes.new("GeometryNodeFlipSource")
    if "Mode" in src.inputs:
        src.inputs["Mode"].default_value = "Initial Fill"
    ng.links.new(tr.outputs["Geometry"], src.inputs["Geometry"])

    jb = ng.nodes.new("NodeJoinBundle")
    ng.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    ng.links.new(src.outputs["Source"], jb.inputs["Bundle"])

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.remove(so.state_items[0])
    so.state_items.new("BUNDLE", "World")
    ng.links.new(jb.outputs["Bundle"], si.inputs["World"])

    fs = ng.nodes.new("GeometryNodeFlipSolver")
    if max_substeps > 0 and "Max Substeps" in fs.inputs:
        fs.inputs["Max Substeps"].default_value = max_substeps
    ng.links.new(si.outputs["World"], fs.inputs["World"])
    ng.links.new(si.outputs["Delta Time"], fs.inputs["Delta Time"])
    ng.links.new(fs.outputs["World"], so.inputs["World"])

    ex = ng.nodes.new("GeometryNodeMultiPhysicsExtract")
    ex.inputs["Domain"].default_value = "FLIP"
    gout = ng.nodes.new("NodeGroupOutput")
    ng.links.new(so.outputs["World"], ex.inputs["World"])
    ng.links.new(ex.outputs["Geometry"], gout.inputs["Geometry"])

    s = bpy.context.scene
    times = []
    for f in range(1, frames + 1):
        t0 = time.perf_counter()
        s.frame_set(f)
        _ = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        times.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(times[1:])) if len(times) > 1 else float(times[0])
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(f"[BENCH_{label}] psep={psep:.5f}, avg_F2_{frames}={avg_ms:.2f} ms, fps={fps:.2f}, F1={times[0]:.2f} ms, F{frames}={times[-1]:.2f} ms", flush=True)


def main():
    max_substeps = 0
    if "--substeps" in sys.argv:
        idx = sys.argv.index("--substeps")
        if idx + 1 < len(sys.argv):
            max_substeps = int(sys.argv[idx + 1])
    print(f"BLENDER_ALLOW_BG_GPU_PROXY={os.environ.get('BLENDER_ALLOW_BG_GPU_PROXY', '0')} max_substeps={max_substeps}", flush=True)
    for label, psep in [("500K", 0.0126), ("1M", 0.0100), ("2M", 0.00794)]:
        run_tier(label, psep, frames=15, max_substeps=max_substeps)


if __name__ == "__main__":
    main()
