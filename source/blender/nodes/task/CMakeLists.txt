# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

set(INC
  .
  ..
  ../intern
  ../../blenloader
  ../../editors/include
  ../../makesrna
  ../../geometry

  # RNA_prototypes.hh
  ${CMAKE_BINARY_DIR}/source/blender/makesrna
)

set(INC_SYS
)

set(SRC
  node_task_production_visibility.cc
  nodes/node_task_bake_sim.cc
  nodes/node_task_animation.cc
  nodes/node_task_rigging.cc
  nodes/node_task_pipeline.cc
  nodes/node_task_workflow_ext.cc
  nodes/node_task_shading_lighting.cc
  nodes/node_task_library_physics.cc
  nodes/node_task_data_drivers.cc
  nodes/node_task_media_gp.cc
  nodes/node_task_settings.cc
  nodes/node_task_artist_tools.cc
  nodes/node_task_constants.cc
  nodes/node_task_make_list.cc
  nodes/node_task_assert.cc
  nodes/node_task_assign_material.cc
  nodes/node_task_bake_texture.cc
  nodes/node_task_branch.cc
  nodes/node_task_break_bundle.cc
  nodes/node_task_create_object.cc
  nodes/node_task_event_tick.cc
  nodes/node_task_convert_object.cc
  nodes/node_task_delete_object.cc
  nodes/node_task_duplicate_object.cc
  nodes/node_task_export_asset.cc
  nodes/node_task_export_settings.cc
  nodes/node_task_file_op.cc
  nodes/node_task_find_files.cc
  nodes/node_task_foreach.cc
  nodes/node_task_get_property.cc
  nodes/node_task_group.cc
  nodes/node_task_http_request.cc
  nodes/node_task_import_asset.cc
  nodes/node_task_list_op.cc
  nodes/node_task_log.cc
  nodes/node_task_make_bundle.cc
  nodes/node_task_manage_collection.cc
  nodes/node_task_modify_modifiers.cc
  nodes/node_task_modifier_settings.cc
  nodes/node_task_notify.cc
  nodes/node_task_python_script.cc
  nodes/node_task_query_objects.cc
  nodes/node_task_range.cc
  nodes/node_task_read_data.cc
  nodes/node_task_render.cc
  nodes/node_task_repeat.cc
  nodes/node_task_run_geometry_nodes.cc
  nodes/node_task_run_image_nodes.cc
  nodes/node_task_run_operator.cc
  nodes/node_task_save_blend.cc
  nodes/node_task_scene_info.cc
  nodes/node_task_sequence.cc
  nodes/node_task_set_parent.cc
  nodes/node_task_set_property.cc
  nodes/node_task_shell_command.cc
  nodes/node_task_split_path.cc
  nodes/node_task_start.cc
  nodes/node_task_switch.cc
  nodes/node_task_transform_object.cc
  nodes/node_task_try.cc
  nodes/node_task_variables.cc
  nodes/node_task_wait.cc
  nodes/node_task_wedge.cc
  nodes/node_task_while.cc
  nodes/node_task_write_data.cc

  node_task_tree.cc
  node_task_util.cc
  task_multi_function_eval.cc
  task_geometry_data.cc

  node_task_util.hh
  node_task_production_util.hh
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::blenlib
  PRIVATE bf::blenloader
  PRIVATE bf::blentranslation
  PRIVATE bf::depsgraph
  PRIVATE bf::dna
  PRIVATE bf::functions
  PRIVATE bf::geometry
  PRIVATE bf::intern::guardedalloc
  PRIVATE bf::windowmanager
)

add_node_discovery(
  bf_nodes_task_generated
  "${SRC}"
  ${CMAKE_CURRENT_BINARY_DIR}/register_task_nodes.cc
  register_task_nodes
)

list(APPEND LIB
  bf_nodes_task_generated
)

blender_add_lib(bf_nodes_task "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
target_link_libraries(bf_nodes_task_generated bf_nodes_task)

# RNA_prototypes.hh
add_dependencies(bf_nodes_task bf_rna)
