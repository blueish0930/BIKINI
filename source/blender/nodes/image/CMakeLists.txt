# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# IMAGE_NODES_MVP: GPU image node tree module (Compositor/Copernicus-style).
# Remove this whole directory + CMake add_subdirectory/link when reverting.

set(INC
  .
  ..
  include
  ../intern
  ../geometry/include
  ../shader/include
  ../../blenloader
  ../../blenloader_core
  ../../editors/include
  ../../compositor
  ../../compositor/algorithms
  ../../compositor/cached_resources
  ../../compositor/derived_resources
  ../../compositor/utilities
  ../../draw
  ../../gpu/intern
  ../../makesrna
  ../../render/intern

  # RNA_prototypes.hh
  ${CMAKE_BINARY_DIR}/source/blender/makesrna
)

set(INC_SYS
)

set(SRC
  nodes/node_image_brightness_contrast.cc
  nodes/node_image_bake_image.cc
  nodes/node_image_flip.cc
  nodes/node_image_fft.cc
  nodes/node_image_height_to_normal.cc
  nodes/node_image_histogram.cc
  nodes/node_image_import_points.cc
  nodes/node_image_import_geo.cc
  nodes/node_image_normal_blend.cc
  nodes/node_image_normal_to_height.cc
  nodes/node_image_regions.cc
  nodes/node_image_point_stamp.cc
  nodes/node_image_rasterize_curves.cc
  nodes/node_image_rasterize_geometry.cc
  nodes/node_image_rasterize_setup.cc
  nodes/node_image_sdf_shape.cc
  nodes/node_image_geo_sdf.cc
  nodes/node_image_fractal_primitive.cc
  nodes/node_image_shadertoy.cc
  nodes/node_image_group.cc
  nodes/node_image_paint.cc
  nodes/node_image_gradient.cc
  nodes/node_image_island_uv.cc
  nodes/node_image_divergence.cc
  nodes/node_image_sample_at_pixel.cc
  nodes/node_image_write_at_pixel.cc
  nodes/node_image_scene_frame.cc
  nodes/node_image_camera_view.cc
  nodes/node_image_viewer.cc
  nodes/node_image_wrangle.cc
  nodes/node_image_file_output.cc
  nodes/node_image_sim_zone_common.cc
  nodes/node_image_pyro_sim.cc
  nodes/node_image_flow_sim.cc
  nodes/node_image_attr_sample_adjacency.cc
  nodes/node_image_bend.cc
  nodes/node_image_cache.cc
  nodes/node_image_compare.cc
  nodes/node_image_curl.cc
  nodes/node_image_curvature.cc
  nodes/node_image_denoise_tvd.cc
  nodes/node_image_distort_adjacency.cc
  nodes/node_image_eikonal.cc
  nodes/node_image_extrapolate_adjacency.cc
  nodes/node_image_extrapolate_pixels.cc
  nodes/node_image_fill_connected.cc
  nodes/node_image_filter_frequencies.cc
  nodes/node_image_flow_block.cc
  nodes/node_image_font.cc
  nodes/node_image_geo_to_adjacency.cc
  nodes/node_image_height_to_ao.cc
  nodes/node_image_height_to_caustics.cc
  nodes/node_image_height_to_shadow.cc
  nodes/node_image_lattice_deform.cc
  nodes/node_image_non_divergent.cc
  nodes/node_image_ocean_evaluate.cc
  nodes/node_image_ocean_spectrum.cc
  nodes/node_image_polar_coordinates.cc
  nodes/node_image_prefix_sum.cc
  nodes/node_image_pyro_advect.cc
  nodes/node_image_pyro_buoyancy.cc
  nodes/node_image_pyro_combustion.cc
  nodes/node_image_pyro_dissipate.cc
  nodes/node_image_pyro_disturbance.cc
  nodes/node_image_pyro_emit.cc
  nodes/node_image_pyro_from_volume.cc
  nodes/node_image_pyro_light.cc
  nodes/node_image_pyro_turbulence.cc
  nodes/node_image_pyro_volume3d.cc
  nodes/node_image_reaction_diffusion.cc
  nodes/node_image_ripple.cc
  nodes/node_image_smooth_fill.cc
  nodes/node_image_solve_poisson.cc
  nodes/node_image_space_transform_adjacency.cc
  nodes/node_image_sphere_sample.cc
  nodes/node_image_star_glow.cc
  nodes/node_image_streak_blur.cc
  nodes/node_image_swirl.cc
  nodes/node_image_time_shift.cc
  nodes/node_image_transform_3d.cc

  image_geometry_cache.cc
  image_nodes_evaluate.cc
  image_points.cc
  node_image_tree.cc
  node_image_util.cc

  include/NOD_image_bake.hh
  include/NOD_image_cache.hh
  include/NOD_image_pyro_volume3d.hh
  include/NOD_image_sim_zone.hh
  include/NOD_image_geometry_cache.hh
  include/NOD_image_points.hh
  include/NOD_image_paint.hh
  include/NOD_image_wrangle.hh
  node_image_util.hh
)

set(LIB
  PRIVATE bf::blenfont
  PRIVATE bf::blenkernel
  PRIVATE bf::blenlib
  PRIVATE bf::blentranslation
  PRIVATE bf::depsgraph
  PRIVATE bf::dna
  PRIVATE bf::functions
  PRIVATE bf::geometry
  PRIVATE bf::gpu
  PRIVATE bf::imbuf
  PRIVATE bf::intern::guardedalloc
  bf_compositor
  PRIVATE bf::render
  PRIVATE bf::windowmanager
  PRIVATE bf::dependencies::optional::fftw3
)

add_node_discovery(
  bf_nodes_image_generated
  "${SRC}"
  ${CMAKE_CURRENT_BINARY_DIR}/register_image_nodes.cc
  register_image_nodes
)

list(APPEND LIB
  bf_nodes_image_generated
)

blender_add_lib(bf_nodes_image "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
target_link_libraries(bf_nodes_image_generated bf_nodes_image)

# RNA_prototypes.hh
add_dependencies(bf_nodes_image bf_rna)

# Optional runtime backend. Keep the portable GTE path for machines without CUDA.
if(WIN32 AND WITH_VULKAN_BACKEND)
  set_property(SOURCE nodes/node_image_pyro_volume3d.cc APPEND PROPERTY COMPILE_DEFINITIONS GTE_PYRO_VK)
endif()
if(WIN32 AND CUDA_NVCC_EXECUTABLE)
  set(gte_pool_dir "${EXECUTABLE_OUTPUT_PATH}")
  if(CMAKE_CONFIGURATION_TYPES)
    string(APPEND gte_pool_dir "/$<CONFIG>")
  endif()
  set(gte_pool_dll "${gte_pool_dir}/gte_pyro_pool.dll")
  set(gte_pool_src "${CMAKE_CURRENT_SOURCE_DIR}/nodes/pyro_brick_pool.cu")
  execute_process(COMMAND "${CUDA_NVCC_EXECUTABLE}" --list-gpu-code OUTPUT_VARIABLE gte_pool_codes)
  string(REGEX MATCHALL "sm_[0-9]+[af]?" gte_pool_code_list "${gte_pool_codes}")
  set(gte_pool_flags)
  foreach(arch 75 80 86 89 90 120)
    if("sm_${arch}" IN_LIST gte_pool_code_list)
      list(APPEND gte_pool_flags "-gencode=arch=compute_${arch},code=sm_${arch}")
      if(arch LESS_EQUAL 89)
        set(gte_pool_ptx_arch ${arch})
      endif()
    endif()
  endforeach()
  if(DEFINED gte_pool_ptx_arch)
    list(APPEND gte_pool_flags "-gencode=arch=compute_${gte_pool_ptx_arch},code=compute_${gte_pool_ptx_arch}")
  endif()
  add_custom_command(
    OUTPUT "${gte_pool_dll}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${gte_pool_dir}"
    COMMAND "${CUDA_NVCC_EXECUTABLE}" --allow-unsupported-compiler -std=c++17 -O3
            --use_fast_math --threads=0 ${gte_pool_flags} -shared -Xcompiler=/MT
            "-Xlinker=/IMPLIB:${CMAKE_CURRENT_BINARY_DIR}/gte_pyro_pool.lib"
            -o "${gte_pool_dll}" "${gte_pool_src}"
    DEPENDS "${gte_pool_src}" "${CMAKE_CURRENT_SOURCE_DIR}/nodes/pyro_brick_pool.h"
            "${CMAKE_CURRENT_LIST_FILE}"
    VERBATIM
  )
  add_custom_target(gte_pyro_pool DEPENDS "${gte_pool_dll}")
  add_dependencies(bf_nodes_image gte_pyro_pool)
  install(FILES "${gte_pool_dll}" DESTINATION ".")
endif()
