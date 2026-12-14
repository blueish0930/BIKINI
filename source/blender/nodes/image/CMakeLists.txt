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
