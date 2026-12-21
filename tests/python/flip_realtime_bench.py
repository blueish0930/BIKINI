"""Real-time GPU benchmark & long-horizon stability harness for BIKINI FLIP.

Measures continuous post-warmup frame execution (default: 10 warmup + 120 measured frames)
with clean timing (sync diagnostics OFF) across:
  - T07_NB / T07_FULL (small tank, including 120-frame narrow-band tile & volume drift check)
  - 100K / 500K / 1M particles dynamic dam break
Separately benchmarks three output/consumer pipelines:
  - particles  : Simulation Zone -> Group Output (viewport PointCloud preview)
  - nb_surface : Narrow-Band surface SDF extraction (Screen-Space / SDF consumer)
  - mesh       : FLIP Surface -> Group Output (real reconstructed Mesh)

Run with:
  blender.exe --background --python E:\\Blender_Source\\tests\\python\\flip_realtime_bench.py -- [options]
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flip_houdini_parity_test as parity  # noqa: E402


SCALES = {
    "T07_NB": {"kind": "t07", "narrow_band": True, "psep": 0.04},
    "T07_FULL": {"kind": "t07", "narrow_band": False, "psep": 0.04},
    "100K": {"kind": "dambreak", "narrow_band": False, "psep": 0.0215},
    "500K": {"kind": "dambreak", "narrow_band": False, "psep": 0.0126},
    "1M": {"kind": "dambreak", "narrow_band": False, "psep": 0.0100},
}


def build_bench_scene(scale_name, mode, use_gpu=True, profile_mode=False):
    cfg = SCALES[scale_name]
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object(f"Bench_{scale_name}_{mode}")
    psep = cfg["psep"]
    narrow_band = cfg["narrow_band"] or (mode == "nb_surface")

    if cfg["kind"] == "t07":
        bmin, bmax = parity.domain_bounds((0.0, 0.0, 1.0), (2.0, 2.0, 2.0))
        source = tree.nodes.new("GeometryNodeFlipSource")
        parity.set_inputs(
            source,
            **{
                "Emit Mode": "Water Tank",
                "Particle Separation": psep,
                "Water Level": 1.2,
                "Enable Narrow Band": narrow_band,
                "Narrow Band Width": 3.0,
            },
        )
        max_substeps = 8
        p_iters = 200
    else:
        bmin, bmax = parity.domain_bounds((1.2, 0.5, 1.1), (2.4, 1.0, 2.2))
        col_geo = parity.make_cube_node(tree, size=(1.0, 1.0, 1.0), center=(0.5, 0.5, 0.5))
        source = tree.nodes.new("GeometryNodeFlipSource")
        parity.set_inputs(
            source,
            Geometry=col_geo,
            **{
                "Emit Mode": "Initial Fill",
                "Particle Separation": psep,
                "Enable Narrow Band": narrow_band,
                "Narrow Band Width": 3.0,
            },
        )
        max_substeps = 8
        p_iters = 200

    _, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=psep,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        particle_control_cfg={
            "Enable Reseeding": True,
            "Max Particles / Cell": 12,
            "Enable Narrow Band": narrow_band,
            "Narrow Band Width": 3.0,
        },
        solver_kwargs={
            "Velocity Transfer": "APIC",
            "CFL Number": 1.0,
            "Max Substeps": max_substeps,
            "Pressure Iterations": p_iters,
            "Pressure Tolerance": 1e-4,
            "Use Multigrid": True,
            "Use GPU": use_gpu,
        },
    )

    if mode == "particles":
        tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])
    elif mode == "nb_surface":
        probed = parity.attach_grid_probe(
            tree, sim_out.outputs["Geometry"], "surface", [(0.5, 0.5, 0.5)], "probe_surface"
        )
        tree.links.new(probed, g_out.inputs["Geometry"])
    elif mode == "mesh":
        surface = tree.nodes.new("GeometryNodeFlipSurface")
        parity.set_inputs(
            surface,
            World=sim_out.outputs["World"],
            Particles=sim_out.outputs["Geometry"],
            **{
                "Method": "Average Position",
                "Particle Separation": psep,
                "Grid Scale": 2.0,
                "Union Narrow Band": True,
                "Clip to Domain": True,
                "Transfer Attributes": True,
                "Attributes": "velocity",
                "Use GPU": use_gpu,
            },
        )
        tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return scene, obj


def compute_percentiles(vals):
    arr = np.array(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "dropped_30fps": int(np.sum(arr > 33.333)),
        "dropped_60fps": int(np.sum(arr > 16.667)),
    }


def run_benchmark_case(scale_name, mode, warmup, frames, use_gpu=True):
    scene, obj = build_bench_scene(scale_name, mode, use_gpu=use_gpu)
    total_frames = warmup + frames
    scene.frame_end = max(scene.frame_end, total_frames + 1)

    # Frame 1 initializes state.
    scene.frame_set(1)
    bpy.context.view_layer.update()

    warmup_times = []
    for f in range(2, warmup + 2):
        t0 = time.perf_counter()
        scene.frame_set(f)
        bpy.context.view_layer.update()
        warmup_times.append((time.perf_counter() - t0) * 1000.0)

    mid_pc = None
    if mode == "particles":
        mid_pc = parity.extract_pointcloud_data(obj)

    frame_times = []
    start_f = warmup + 2
    end_f = start_f + frames
    t_bench0 = time.perf_counter()
    for f in range(start_f, end_f):
        t0 = time.perf_counter()
        scene.frame_set(f)
        bpy.context.view_layer.update()
        frame_times.append((time.perf_counter() - t0) * 1000.0)
    wall_total_s = time.perf_counter() - t_bench0

    stats = compute_percentiles(frame_times)
    fps_eff = frames / max(1e-9, wall_total_s)
    rtf_24hz = fps_eff / 24.0

    result = {
        "scale": scale_name,
        "mode": mode,
        "gpu": use_gpu,
        "warmup_frames": warmup,
        "measured_frames": frames,
        "unique_new_sim_frames": frames,
        "fps": fps_eff,
        "realtime_factor_24hz": rtf_24hz,
        "warmup_first_ms": warmup_times[0] if warmup_times else 0.0,
        **stats,
    }

    if mode == "particles":
        if mid_pc:
            result["particles_start"] = int(mid_pc["count"])
        pc = parity.extract_pointcloud_data(obj)
        result["particles_end"] = int(pc["count"])
        if pc["count"] > 0:
            parity.assert_finite(pc["positions"], f"{scale_name}_pos")
            parity.assert_finite(pc["velocity"], f"{scale_name}_vel")
            result["ke_end"] = float(0.5 * np.mean(np.sum(pc["velocity"] ** 2, axis=1)))
            result["com_end"] = pc["positions"].mean(axis=0).tolist()
            if scale_name == "T07_NB" and mid_pc and mid_pc["count"] > 0:
                com_drift = float(np.linalg.norm(pc["positions"].mean(axis=0) - mid_pc["positions"].mean(axis=0)))
                count_drift = abs(pc["count"] - mid_pc["count"]) / max(1, mid_pc["count"])
                result["t07_com_drift"] = com_drift
                result["t07_count_drift"] = count_drift
    elif mode == "mesh":
        m = parity.extract_mesh_data(obj, extra_attrs=("velocity",))
        result["verts_end"] = int(m["verts_num"])
        result["polys_end"] = int(m["polys_num"])
        result["mesh_volume_end"] = float(m["volume"])
        if m["verts_num"] > 0:
            parity.assert_finite(m["positions"], f"{scale_name}_mesh_pos")

    return result


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="BIKINI FLIP Real-Time GPU Benchmark")
    parser.add_argument("--scales", nargs="*", default=["T07_NB", "100K", "500K", "1M"])
    parser.add_argument("--modes", nargs="*", default=["particles", "mesh"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    use_gpu = not args.cpu
    all_results = []
    for scale in args.scales:
        if scale not in SCALES:
            raise ValueError(f"Unknown scale: {scale}")
        for mode in args.modes:
            res = run_benchmark_case(scale, mode, args.warmup, args.frames, use_gpu=use_gpu)
            all_results.append(res)
            print(
                f"[BENCH] {scale:8s} {mode:10s} "
                f"mean={res['mean_ms']:6.2f}ms p50={res['p50_ms']:6.2f}ms "
                f"p95={res['p95_ms']:6.2f}ms p99={res['p99_ms']:6.2f}ms "
                f"fps={res['fps']:5.1f} rtf={res['realtime_factor_24hz']:.2f}x "
                f"drop30={res['dropped_30fps']}/{args.frames} drop60={res['dropped_60fps']}/{args.frames} "
                f"extra={ {k: res[k] for k in ('particles_start', 'particles_end', 'verts_end', 'polys_end', 't07_com_drift', 't07_count_drift') if k in res} }",
                flush=True,
            )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
