# SPDX-FileCopyrightText: 2006 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

set(INC
  PUBLIC .
  PUBLIC xpbd
  ../makesrna
  ../../../intern/eigen
  ../../../intern/iksolver/extern
  ../draw/intern
  ../gpu
)

set(INC_SYS
  ${EIGEN3_INCLUDE_DIRS}
)

set(SRC
  GEO_bijective_uv_solver.hh
  GEO_nurbs_surface.hh
  nurbs/nurbs_brep_solid.cc
  nurbs/nurbs_builders.cc
  nurbs/nurbs_continuity_morph.cc
  nurbs/nurbs_curve_ops.cc
  nurbs/nurbs_intersect_trim.cc
  nurbs/nurbs_knot_degree.cc
  nurbs/nurbs_primitives.cc
  nurbs/nurbs_tessellate_io.cc
  intern/add_curves_on_mesh.cc
  intern/armature_constraints.cc
  intern/armature_motionclip.cc
  intern/armature_ragdoll_dembones.cc
  intern/armature_skinning.cc
  intern/armature_tools.cc
  intern/rig_surface.cc
  intern/bone_heat_weighting.cc
  intern/curve_constraints.cc
  intern/curves_remove_and_split.cc
  intern/extend_curves.cc
  intern/extract_elements.cc
  intern/fillet_curves.cc
  intern/fit_curves.cc
  intern/flip_narrowband.cc
  intern/flip_particles.cc
  intern/flip_pressure.cc
  intern/flip_solver.cc
  intern/flip_solver_collision.cc
  intern/flip_sparse_grid.cc
  intern/flip_surface_meshing.cc
  intern/flip_viscosity.cc
  intern/foreach_geometry.cc
  intern/interpolate_curves.cc
  intern/join_geometries.cc
  intern/merge_curves.cc
  intern/merge_layers.cc
  intern/mesh_bevel.cc
  intern/mesh_boolean.cc
  intern/mesh_boolean_manifold.cc
  intern/mesh_clip_plane.cc
  intern/mesh_copy_selection.cc
  intern/mesh_dissolve.cc
  intern/mesh_from_bmesh_operator.cc
  intern/mesh_laplacian.cc
  intern/mesh_instant_meshes.cc
  intern/mesh_triangle_remesh.cc
  intern/mesh_cgal.cc
  intern/mesh_make_it_stand.cc
  intern/mesh_winding_number.cc
  intern/mesh_quadwild.cc
  intern/mesh_graph_coloring.cc
  intern/mesh_tangent_field.cc
  intern/mesh_loop_subdivide.cc
  intern/mesh_merge_verts.cc
  intern/mesh_primitive_cuboid.cc
  intern/mesh_primitive_cylinder_cone.cc
  intern/mesh_primitive_grid.cc
  intern/mesh_primitive_line.cc
  intern/mesh_primitive_uv_sphere.cc
  intern/mesh_primitive_ico_sphere.cc
  intern/mesh_selection.cc
  intern/mesh_split_edges.cc
  intern/mesh_to_curve_convert.cc
  intern/mesh_to_volume.cc
  intern/mesh_triangulate.cc
  intern/mix_geometries.cc
  intern/multi_physics_coupling.cc
  intern/mpm_solver.cc
  intern/point_merge.cc
  intern/points_to_volume.cc
  intern/pyro_brick_solver.cc
  intern/pyro_solver.cc
  intern/randomize.cc
  intern/realize_instances.cc
  intern/reorder.cc
  intern/resample_curves.cc
  intern/reverse_uv_sampler.cc
  intern/separate_geometry.cc
  intern/set_curve_type.cc
  intern/simplify_curves.cc
  intern/smooth_curves.cc
  intern/subdivide_curves.cc
  intern/transform.cc
  intern/trim_curves.cc
  intern/uv_pack.cc
  intern/uv_parametrizer.cc
  intern/deformable_coloring.cc
  intern/deformable_ipc_solver.cc
  intern/deformable_nedo_weights.cc
  intern/deformable_solver.cc
  intern/deformable_tetgen.cc
  intern/volume_grid_resample.cc

  xpbd/intern/xpbd_constraint_coloring.cc

  GEO_add_curves_on_mesh.hh
  GEO_armature_constraints.hh
  GEO_armature_motionclip.hh
  GEO_armature_ragdoll_dembones.hh
  GEO_armature_skinning.hh
  GEO_armature_tools.hh
  GEO_rig_surface.hh
  GEO_bone_heat_weighting.hh
  GEO_curve_constraints.hh
  GEO_curves_remove_and_split.hh
  GEO_deformable_solver.hh
  intern/deformable_cuda.hh
  intern/deformable_nedo_weights.hh
  intern/deformable_types.hh
  GEO_extend_curves.hh
  GEO_extract_elements.hh
  GEO_fillet_curves.hh
  GEO_fit_curves.hh
  GEO_flip_solver.hh
  GEO_flip_surface.hh
  intern/flip_cuda.hh
  intern/flip_solver_private.hh
  intern/flip_sparse_grid.hh
  GEO_pyro_bricks.hh
  GEO_pyro_solver.hh
  intern/pyro_cuda.hh
  intern/pyro_sparse_grid.hh
  GEO_foreach_geometry.hh
  GEO_grid_samplers.hh
  GEO_interpolate_curves.hh
  GEO_join_geometries.hh
  GEO_merge_curves.hh
  GEO_merge_layers.hh
  GEO_mesh_bevel.hh
  GEO_mesh_boolean.hh
  GEO_mesh_clip_plane.hh
  GEO_mesh_copy_selection.hh
  GEO_mesh_dissolve.hh
  GEO_mesh_from_bmesh_operator.hh
  GEO_mesh_laplacian.hh
  GEO_mesh_instant_meshes.hh
  GEO_mesh_triangle_remesh.hh
  GEO_cgal.hh
  GEO_make_it_stand.hh
  GEO_winding_number.hh
  GEO_mesh_quadwild.hh
  GEO_mesh_graph_coloring.hh
  GEO_mesh_tangent_field.hh
  GEO_mesh_loop_subdivide.hh
  GEO_mesh_merge_verts.hh
  GEO_mesh_primitive_cuboid.hh
  GEO_mesh_primitive_cylinder_cone.hh
  GEO_mesh_primitive_grid.hh
  GEO_mesh_primitive_line.hh
  GEO_mesh_primitive_ico_sphere.hh
  GEO_mesh_primitive_uv_sphere.hh
  GEO_mesh_selection.hh
  GEO_mesh_split_edges.hh
  GEO_mesh_to_curve.hh
  GEO_mesh_to_volume.hh
  GEO_mesh_triangulate.hh
  GEO_mix_geometries.hh
  GEO_mpm_solver.hh
  GEO_multi_physics_coupling.hh
  intern/mpm_cuda.hh
  GEO_point_merge.hh
  GEO_points_to_volume.hh
  GEO_randomize.hh
  GEO_realize_instances.hh
  GEO_reorder.hh
  GEO_resample_curves.hh
  GEO_reverse_uv_sampler.hh
  GEO_separate_geometry.hh
  GEO_set_curve_type.hh
  GEO_simplify_curves.hh
  GEO_smooth_curves.hh
  GEO_subdivide_curves.hh
  GEO_transform.hh
  GEO_trim_curves.hh
  GEO_uv_pack.hh
  GEO_uv_parametrizer.hh
  GEO_volume_grid_resample.hh

  xpbd/GEO_xpbd_constraint_align_rotations.hh
  xpbd/GEO_xpbd_constraint_collision_edge.hh
  xpbd/GEO_xpbd_constraint_collision_face.hh
  xpbd/GEO_xpbd_constraint_coloring.hh
  xpbd/GEO_xpbd_constraint_coloring_utils.hh
  xpbd/GEO_xpbd_constraint_damping_angular.hh
  xpbd/GEO_xpbd_constraint_damping_linear.hh
  xpbd/GEO_xpbd_constraint_distance.hh
  xpbd/GEO_xpbd_constraint_friction_edge.hh
  xpbd/GEO_xpbd_constraint_friction_face.hh
  xpbd/GEO_xpbd_constraint_math.hh
  xpbd/GEO_xpbd_constraint_pin_position.hh
  xpbd/GEO_xpbd_constraint_pin_rotation.hh
  xpbd/GEO_xpbd_constraint_rod_bend_twist.hh
  xpbd/GEO_xpbd_constraint_rod_stretch_shear.hh
  xpbd/GEO_xpbd_constraint_set.hh
  xpbd/GEO_xpbd_constraint_set_params.hh
  xpbd/GEO_xpbd_constraint_set_templated.hh
  xpbd/GEO_xpbd_geometry_ref.hh
  xpbd/GEO_xpbd_updater_gauss_seidel.hh
  xpbd/GEO_xpbd_updater_velocity.hh

  intern/mesh_boolean_intern.hh
  intern/mesh_boolean_manifold.hh
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::blenlib
  PRIVATE bf::blentranslation
  PRIVATE bf::bmesh
  PRIVATE bf::dna
  PRIVATE bf::functions
  PRIVATE bf::nodes
  PRIVATE bf_intern_eigen
  PRIVATE bf_intern_iksolver
  PRIVATE bf::intern::guardedalloc
  PRIVATE bf::intern::profile
  PRIVATE bf::extern::curve_fit_nd
  PRIVATE bf::dependencies::optional::manifold
  PRIVATE bf::dependencies::optional::gmp
)

if(WIN32 AND CUDA_NVCC_EXECUTABLE)
  # These objects are built directly by nvcc, independently of Cycles.
  execute_process(
    COMMAND "${CUDA_NVCC_EXECUTABLE}" --list-gpu-code
    OUTPUT_VARIABLE solver_gpu_codes
    COMMAND_ERROR_IS_FATAL ANY
  )
  string(REGEX MATCHALL "sm_[0-9]+[af]?" solver_gpu_codes "${solver_gpu_codes}")
  set(solver_cuda_flags --threads=2)
  foreach(arch 60 61 70 75 80 86 89 90 120)
    if("sm_${arch}" IN_LIST solver_gpu_codes)
      list(APPEND solver_cuda_flags "-gencode=arch=compute_${arch},code=sm_${arch}")
      if(arch LESS_EQUAL 89)
        set(solver_ptx_arch ${arch})
      endif()
    endif()
  endforeach()
  if(NOT DEFINED solver_ptx_arch)
    message(FATAL_ERROR "No supported CUDA architecture for FLIP and Pyro")
  endif()
  list(APPEND solver_cuda_flags
    "-gencode=arch=compute_${solver_ptx_arch},code=compute_${solver_ptx_arch}"
  )
  message(STATUS "FLIP and Pyro CUDA targets: ${solver_cuda_flags}")

  set(FLIP_CUDA_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/flip_solver_cuda.obj")
  add_custom_command(
    OUTPUT "${FLIP_CUDA_OBJECT}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" -std=c++17 -O3 ${solver_cuda_flags} -use_fast_math -cudart static
            -Xcompiler=/MD
            -c "${CMAKE_CURRENT_SOURCE_DIR}/intern/flip_solver_cuda.cu"
            -o "${FLIP_CUDA_OBJECT}"
    DEPENDS
      "${CMAKE_CURRENT_LIST_FILE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/flip_solver_cuda.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/flip_solver_cuda_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/fluid_brick_pool.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/flip_cuda.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/flip_sparse_grid.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_flip_solver.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_multi_physics_coupling.hh"
    VERBATIM
  )
  set_source_files_properties("${FLIP_CUDA_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SRC "${FLIP_CUDA_OBJECT}")

  set(PYRO_CUDA_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/pyro_solver_cuda.obj")
  add_custom_command(
    OUTPUT "${PYRO_CUDA_OBJECT}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" -std=c++17 -O3 ${solver_cuda_flags} -use_fast_math -cudart static
            -Xcompiler=/MD
            -c "${CMAKE_CURRENT_SOURCE_DIR}/intern/pyro_solver_cuda.cu"
            -o "${PYRO_CUDA_OBJECT}"
    DEPENDS
      "${CMAKE_CURRENT_LIST_FILE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/pyro_solver_cuda.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/pyro_solver_cuda_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/fluid_brick_pool.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/pyro_cuda.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/pyro_sparse_grid.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_pyro_solver.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_multi_physics_coupling.hh"
    VERBATIM
  )
  set_source_files_properties("${PYRO_CUDA_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SRC "${PYRO_CUDA_OBJECT}")

  set(DEFORMABLE_CUDA_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/deformable_solver_cuda.obj")
  add_custom_command(
    OUTPUT "${DEFORMABLE_CUDA_OBJECT}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" -std=c++17 -O3 ${solver_cuda_flags} -use_fast_math -cudart static
            -Xcompiler=/MD
            -c "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_solver_cuda.cu"
            -o "${DEFORMABLE_CUDA_OBJECT}"
    DEPENDS
      "${CMAKE_CURRENT_LIST_FILE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_solver_cuda.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_solver_cuda_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_tension.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_surface_contact.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_xpbd_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_cuda.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_multi_physics_coupling.hh"
    VERBATIM
  )
  set_source_files_properties("${DEFORMABLE_CUDA_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SRC "${DEFORMABLE_CUDA_OBJECT}")

  set(DEFORMABLE_NEDO_CUDA_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/deformable_nedo_cuda.obj")
  add_custom_command(
    OUTPUT "${DEFORMABLE_NEDO_CUDA_OBJECT}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" -std=c++17 -O3 ${solver_cuda_flags} -use_fast_math -cudart static
            -Xcompiler=/MD
            -c "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_nedo_cuda.cu"
            -o "${DEFORMABLE_NEDO_CUDA_OBJECT}"
    DEPENDS
      "${CMAKE_CURRENT_LIST_FILE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_nedo_cuda.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_nedo_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_tension.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_surface_contact.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/deformable_cuda.hh"
    VERBATIM
  )
  set_source_files_properties("${DEFORMABLE_NEDO_CUDA_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SRC "${DEFORMABLE_NEDO_CUDA_OBJECT}")

  set(MPM_CUDA_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/mpm_solver_cuda.obj")
  add_custom_command(
    OUTPUT "${MPM_CUDA_OBJECT}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" -std=c++17 -O3 ${solver_cuda_flags} -use_fast_math -cudart static
            -Xcompiler=/MD
            -c "${CMAKE_CURRENT_SOURCE_DIR}/intern/mpm_solver_cuda.cu"
            -o "${MPM_CUDA_OBJECT}"
    DEPENDS
      "${CMAKE_CURRENT_LIST_FILE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/mpm_solver_cuda.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/mpm_solver_cuda_kernels.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/intern/mpm_cuda.hh"
      "${CMAKE_CURRENT_SOURCE_DIR}/GEO_multi_physics_coupling.hh"
    VERBATIM
  )
  set_source_files_properties("${MPM_CUDA_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SRC "${MPM_CUDA_OBJECT}")

  list(APPEND LIB "${CUDA_TOOLKIT_ROOT_DIR}/lib/x64/cudart_static.lib")
  add_definitions(-DWITH_FLIP_CUDA -DWITH_DEFORMABLE_CUDA -DWITH_MPM_CUDA)
endif()

if(WITH_INSTANT_MESHES)
  list(APPEND INC
    ../../../intern/instant_meshes
  )
  list(APPEND LIB
    bf_intern_instant_meshes
  )
  add_definitions(-DWITH_INSTANT_MESHES)
endif()

if(WITH_PMP_REMESH)
  list(APPEND INC
    ../../../intern/pmp_remesh
  )
  list(APPEND LIB
    bf_intern_pmp_remesh
  )
  add_definitions(-DWITH_PMP_REMESH)
endif()

if(WITH_CGAL)
  list(APPEND INC
    ../../../intern/cgal_bridge
    ../../../intern/cgal_volume_bridge
  )
  list(APPEND LIB
    bf_intern_cgal_bridge
    bf_intern_cgal_volume
  )
  add_definitions(-DWITH_CGAL)
endif()

if(WITH_DIRECTIONAL)
  list(APPEND LIB
    bf::extern::directional
  )
  add_definitions(-DWITH_DIRECTIONAL)
endif()

if(WITH_UV_SLIM)
  list(APPEND INC
    ../../../intern/slim
  )
  add_definitions(-DWITH_UV_SLIM)
endif()

if(WITH_MANIFOLD)
  add_definitions(-DWITH_MANIFOLD)
endif()

blender_add_lib(bf_geometry "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
add_library(bf::geometry ALIAS bf_geometry)

if(WITH_GTESTS)
  set(TEST_INC
  )
  set(TEST_SRC
    tests/GEO_grid_samplers_test.cc
    tests/GEO_interpolate_curves_test.cc
    tests/GEO_merge_curves_test.cc
    tests/GEO_mesh_laplacian_test.cc
    tests/GEO_rasterize_points_test.cc
    tests/GEO_realize_instances_test.cc

    tests/GEO_test_utils.hh
  )
  set(TEST_LIB
    PRIVATE bf::intern::clog
  )
  blender_add_test_suite_lib(bf_geometry_tests "${TEST_SRC}" "${INC};${TEST_INC}" "${INC_SYS}" "${LIB};${TEST_LIB}")
endif()
