/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup blenloader
 */

#define DNA_DEPRECATED_ALLOW

#include <algorithm>

#include "DNA_ID.h"
#include "DNA_brush_types.h"
#include "DNA_camera_types.h"
#include "DNA_image_types.h"
#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_tree_interface_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_view3d_types.h"
#include "DNA_windowmanager_types.h"
#include "DNA_workspace_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_set.hh"
#include "BLI_string.hh"
#include "BLI_sys_types.hh"
#include "BLI_vector.hh"
#include "BLT_translation.hh"

#include "BKE_brush.hh"
#include "BKE_idprop.hh"
#include "BKE_idtype.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_remap.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_paint.hh"
#include "BKE_screen.hh"
#include "BKE_workspace.hh"

#include "NOD_geometry_nodes_srna.hh"

#include "readfile.hh"

#include "versioning_common.hh"

// #include "CLG_log.h"

namespace blender {

// static CLG_LogRef LOG = {"blend.doversion"};

/**
 * Modifier inputs created for Layer Selection sockets used to get the Value type, even though the
 * modifier only displayed the layer name.
 */
static void version_layer_selection_modifier_inputs(NodesModifierData &nmd)
{
  if (!nmd.node_group || !nmd.modifier.system_properties) {
    return;
  }
  IDProperty *inputs = IDP_GetPropertyTypeFromGroup(
      nmd.modifier.system_properties, "inputs", IDP_GROUP);
  if (!inputs) {
    return;
  }
  const bNodeTree &ntree = *nmd.node_group;
  ntree.ensure_interface_cache();
  for (const bNodeTreeInterfaceSocket *input : ntree.interface_inputs()) {
    if (!(input->flag & NODE_INTERFACE_SOCKET_LAYER_SELECTION) ||
        !STREQ(input->socket_type, "NodeSocketBool"))
    {
      continue;
    }
    IDProperty *group = IDP_GetPropertyTypeFromGroup(inputs, input->identifier, IDP_GROUP);
    if (!group) {
      continue;
    }
    IDProperty *type = IDP_GetPropertyTypeFromGroup(group, "type", IDP_INT);
    if (type && IDP_int_get(type) == int(nodes::GeometryNodesInputType::Value)) {
      IDP_int_set(type, int(nodes::GeometryNodesInputType::Layer));
    }
  }
}

static void version_image_editor_render_viewer(Main &bmain)
{
  for (bScreen &screen : bmain.screens) {
    for (ScrArea &area : screen.areabase) {
      for (SpaceLink &sl : area.spacedata) {
        if (sl.spacetype != SPACE_IMAGE) {
          continue;
        }
        /* Switch from showing Render Result to Render Viewer. */
        SpaceImage &sima = reinterpret_cast<SpaceImage &>(sl);
        if (sima.image && ELEM(sima.image->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
          if (sima.mode != SI_MODE_UV) {
            sima.mode_prev = sima.mode;
          }
          /* Same as #ED_space_image_render_viewer_set, which keeps mask mode. */
          if (sima.mode != SI_MODE_MASK) {
            sima.mode = SI_MODE_VIEW;
          }
          sima.flag |= SI_RENDER_VIEWER;
          sima.iuser.render_stage = IMA_RENDER_STAGE_COMPOSITOR;
          if (sima.image->type == IMA_TYPE_R_RESULT) {
            if (sima.iuser.flag & IMA_SHOW_SEQUENCER_SCENE) {
              sima.iuser.render_stage = IMA_RENDER_STAGE_SEQUENCER;
            }
            else if (sima.iuser.layer > 0) {
              /* Layer 0 used to be the composite result, followed by the render layers. Assume
               * there was a composite result, as the render result is not saved. */
              sima.iuser.render_stage = IMA_RENDER_STAGE_LAYERS;
              sima.iuser.layer -= 1;
            }
          }
          sima.render_display_compositor = (sima.image->type == IMA_TYPE_COMPOSITE) ?
                                               SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER :
                                               SI_RENDER_DISPLAY_COMPOSITOR_OUTPUT;
          sima.image = nullptr;
        }
      }
    }
  }
}

static void do_version_flip_modular_504(Main *bmain)
{
  FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
    if (ntree->type != NTREE_GEOMETRY) {
      continue;
    }

    bool has_flip_node = false;
    for (bNode &node : ntree->nodes) {
      if (StringRef(node.idname).startswith("GeometryNodeFlip")) {
        has_flip_node = true;
        break;
      }
    }
    if (!has_flip_node) {
      continue;
    }

    /* Populate node typeinfo / type_legacy before reading legacy sockets and adding modular
     * nodes; blo_do_versions_504 runs before ntree_blend_read_after_liblink strips old sockets. */
    bke::node_tree_set_type(*ntree);

    for (bNode &node : ntree->nodes) {
      if (node.type_legacy == GEO_NODE_FLIP_SOURCE) {
        if (!bke::node_find_socket(node, SOCK_IN, "Emit Mode"_ustr)) {
          if (bNodeSocket *mode_sock = bke::node_find_socket(node, SOCK_IN, "Mode"_ustr)) {
            if (mode_sock->default_value) {
              auto *mval = static_cast<bNodeSocketValueMenu *>(mode_sock->default_value);
              if (mval->value == 1) {
                mval->value = 3; /* WaterTank -> Emit Mode 3 */
              }
            }
          }
          version_node_input_socket_name(ntree, GEO_NODE_FLIP_SOURCE, "Mode", "Emit Mode");
          version_node_input_socket_name(
              ntree, GEO_NODE_FLIP_SOURCE, "Particle Spacing", "Particle Separation");
        }
      }
      else if (node.type_legacy == GEO_NODE_FLIP_SURFACE) {
        version_node_input_socket_name(ntree, GEO_NODE_FLIP_SURFACE, "Fluid", "Particles");
        version_node_input_socket_name(
            ntree, GEO_NODE_FLIP_SURFACE, "Enable Filtering", "Filtering");
        version_node_input_socket_name(
            ntree, GEO_NODE_FLIP_SURFACE, "Subtract Collisions", "Subtract Colliders");
        version_node_input_socket_name(
            ntree, GEO_NODE_FLIP_SURFACE, "Final Smooth Iterations", "Smooth Iterations");
        version_node_input_socket_name(
            ntree, GEO_NODE_FLIP_SURFACE, "Particle Spacing", "Particle Separation");
      }
    }

    /* Upgrade legacy multi-socket FLIP Solver nodes into modular World + Join Bundle graphs. */
    Vector<bNode *> legacy_solvers;
    for (bNode &node : ntree->nodes) {
      if ((node.type_legacy == GEO_NODE_FLIP_SOLVER ||
           STREQ(node.idname, "GeometryNodeFlipSolver")) &&
          bke::node_find_socket(node, SOCK_IN, "Domain Min"_ustr) != nullptr)
      {
        legacy_solvers.append(&node);
      }
    }

    if (legacy_solvers.is_empty()) {
      continue;
    }

    version_node_input_socket_name(
        ntree, GEO_NODE_FLIP_SOLVER, "Max Pressure Iterations", "Pressure Iterations");
    version_node_input_socket_name(
        ntree, GEO_NODE_FLIP_SOLVER, "Use Multigrid Preconditioner", "Use Multigrid");
    version_node_input_socket_name(
        ntree, GEO_NODE_FLIP_SOLVER, "Persistent GPU Cache", "Persistent Cache");

    auto get_float = [](bNode &n, const char *name, const float def) -> float {
      bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name));
      return (s && s->default_value) ?
                 static_cast<const bNodeSocketValueFloat *>(s->default_value)->value :
                 def;
    };
    auto get_int = [](bNode &n, const char *name, const int def) -> int {
      bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name));
      return (s && s->default_value) ?
                 static_cast<const bNodeSocketValueInt *>(s->default_value)->value :
                 def;
    };
    auto get_bool = [](bNode &n, const char *name, const bool def) -> bool {
      bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name));
      return (s && s->default_value) ?
                 (static_cast<const bNodeSocketValueBoolean *>(s->default_value)->value != 0) :
                 def;
    };
    auto get_menu = [](bNode &n, const char *name, const int def) -> int {
      bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name));
      return (s && s->default_value) ?
                 static_cast<const bNodeSocketValueMenu *>(s->default_value)->value :
                 def;
    };
    auto get_vec3 = [](bNode &n, const char *name, const float def[3], float r_out[3]) {
      copy_v3_v3(r_out, def);
      bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name));
      if (s && s->default_value) {
        copy_v3_v3(r_out, static_cast<const bNodeSocketValueVector *>(s->default_value)->value);
      }
    };
    auto set_float = [](bNode &n, const char *name, const float v) {
      if (bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name))) {
        if (s->default_value) {
          static_cast<bNodeSocketValueFloat *>(s->default_value)->value = v;
        }
      }
    };
    auto set_int = [](bNode &n, const char *name, const int v) {
      if (bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name))) {
        if (s->default_value) {
          static_cast<bNodeSocketValueInt *>(s->default_value)->value = v;
        }
      }
    };
    auto set_bool = [](bNode &n, const char *name, const bool v) {
      if (bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name))) {
        if (s->default_value) {
          static_cast<bNodeSocketValueBoolean *>(s->default_value)->value = v;
        }
      }
    };
    auto set_menu = [](bNode &n, const char *name, const int v) {
      if (bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name))) {
        if (s->default_value) {
          static_cast<bNodeSocketValueMenu *>(s->default_value)->value = v;
        }
      }
    };
    auto set_vec3 = [](bNode &n, const char *name, const float v[3]) {
      if (bNodeSocket *s = bke::node_find_socket(n, SOCK_IN, UString(name))) {
        if (s->default_value) {
          copy_v3_v3(static_cast<bNodeSocketValueVector *>(s->default_value)->value, v);
        }
      }
    };

    for (bNode *solver_ptr : legacy_solvers) {
      bNode &solver = *solver_ptr;
      const float def_min[3] = {-1.0f, -1.0f, 0.0f};
      const float def_max[3] = {1.0f, 1.0f, 2.0f};
      const float def_grav[3] = {0.0f, 0.0f, -9.81f};
      float dmin[3], dmax[3], grav[3];
      get_vec3(solver, "Domain Min", def_min, dmin);
      get_vec3(solver, "Domain Max", def_max, dmax);
      get_vec3(solver, "Gravity", def_grav, grav);

      const bool open_top = get_bool(solver, "Open Top (+Z)", false);
      const int res_mode = get_menu(solver, "Resolution Mode", 0);
      const float cell_size = get_float(solver, "Cell Size", 0.1f);
      const float p_spacing = get_float(solver, "Particle Spacing", 0.05f);
      const float grid_scale = get_float(solver, "Grid Scale", 2.0f);
      const float effective_psep = (res_mode == 1) ?
                                       std::max(1.0e-4f, p_spacing) :
                                       std::max(1.0e-4f, cell_size / std::max(0.25f, grid_scale));
      const bool kill_outside = get_bool(solver, "Kill Outside Domain", true);

      const float drag = get_float(solver, "Drag", 0.0f);
      const float vorticity = get_float(solver, "Vorticity Confinement", 0.0f);

      const float visc = get_float(solver, "Viscosity", 0.0f);
      const bool varying_visc = get_bool(solver, "Varying Viscosity", false);
      const bool pre_proj_visc = get_bool(solver, "Pre-Project Viscosity", false);
      const int visc_iters = get_int(solver, "Max Viscosity Iterations", 200);
      const float visc_tol = get_float(solver, "Viscosity Tolerance", 1.0e-4f);
      const bool enable_slip = get_bool(solver, "Enable Slip", false);
      const float slip_scale = get_float(solver, "Slip Scale", 0.1f);

      const float surf_tension = get_float(solver, "Surface Tension", 0.0f);

      const bool enable_reseed = get_bool(solver, "Enable Reseeding", true);
      const int min_ppc = get_int(solver, "Min Particles / Cell", 4);
      const int target_ppc = get_int(solver, "Target Particles / Cell", 8);
      const int max_ppc = get_int(solver, "Max Particles / Cell", 12);
      const bool enable_sep = get_bool(solver, "Enable Particle Separation", false);
      const float sep_amount = get_float(solver, "Separation Amount", 1.0f);
      const bool detect_droplets = get_bool(solver, "Detect Droplets", false);
      const bool enable_nb = get_bool(solver, "Enable Narrow Band", false);
      const float nb_width = get_float(solver, "Narrow Band Width", 3.0f);

      const int col_mode = get_menu(solver, "Collision Mode", 0);
      const float col_thickness = get_float(solver, "Collider Thickness", 0.0f);
      const float col_friction = get_float(solver, "Collider Friction", 0.0f);
      const bool enable_stick = get_bool(solver, "Enable Stick on Collision", false);
      const float stick_scale = get_float(solver, "Stick Scale", 0.1f);

      if (bke::node_find_socket(solver, SOCK_IN, "Use Adaptive Substeps"_ustr) != nullptr &&
          !get_bool(solver, "Use Adaptive Substeps", true))
      {
        const int fixed_sub = std::max(1, get_int(solver, "Substeps", 1));
        set_int(solver, "Min Substeps", fixed_sub);
        set_int(solver, "Max Substeps", fixed_sub);
      }

      bNodeSocket *world_sock = version_node_add_socket_if_not_exist(
          ntree, &solver, SOCK_IN, SOCK_BUNDLE, PROP_NONE, "World", "World");

      bNode *join_node = bke::node_add_node(nullptr, *ntree, "NodeJoinBundle"_ustr);
      join_node->parent = solver.parent;
      join_node->location[0] = solver.location[0] - 240.0f;
      join_node->location[1] = solver.location[1] + 60.0f;
      bNodeSocket *join_in = bke::node_find_socket(*join_node, SOCK_IN, "Bundle"_ustr);
      bNodeSocket *join_out = bke::node_find_socket(*join_node, SOCK_OUT, "Bundle"_ustr);
      version_node_add_link(*ntree, *join_node, *join_out, solver, *world_sock);

      float y_off = 220.0f;
      auto next_y = [&]() {
        float y = solver.location[1] + y_off;
        y_off -= 160.0f;
        return y;
      };

      /* 1. FLIP Domain */
      {
        bNode *dom = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipDomain"_ustr);
        dom->parent = solver.parent;
        dom->location[0] = solver.location[0] - 520.0f;
        dom->location[1] = next_y();
        set_menu(*dom, "Bounds Mode", 0);
        set_vec3(*dom, "Domain Min", dmin);
        set_vec3(*dom, "Domain Max", dmax);
        set_float(*dom, "Particle Separation", effective_psep);
        set_float(*dom, "Grid Scale", std::max(0.25f, grid_scale));
        set_bool(*dom, "Kill Outside", kill_outside);
        set_bool(*dom, "Wall +Z", !open_top);
        if (bNodeSocket *s_out = bke::node_find_socket(*dom, SOCK_OUT, "Domain"_ustr)) {
          version_node_add_link(*ntree, *dom, *s_out, *join_node, *join_in);
        }
      }

      /* 2. FLIP Force */
      {
        bNode *frc = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipForce"_ustr);
        frc->parent = solver.parent;
        frc->location[0] = solver.location[0] - 520.0f;
        frc->location[1] = next_y();
        set_bool(*frc, "Enable", true);
        set_menu(*frc, "Mode", 0);
        set_vec3(*frc, "Gravity", grav);
        set_float(*frc, "Drag", drag);
        set_float(*frc, "Vorticity Confinement", vorticity);
        if (bNodeSocket *old_g = bke::node_find_socket(solver, SOCK_IN, "Gravity"_ustr)) {
          if (bNodeSocket *new_g = bke::node_find_socket(*frc, SOCK_IN, "Gravity"_ustr)) {
            for (bNodeLink &link : ntree->links.items_mutable()) {
              if (link.tosock == old_g) {
                version_node_add_link(*ntree, *link.fromnode, *link.fromsock, *frc, *new_g);
                bke::node_remove_link(ntree, link);
              }
            }
          }
        }
        if (bNodeSocket *s_out = bke::node_find_socket(*frc, SOCK_OUT, "Force"_ustr)) {
          version_node_add_link(*ntree, *frc, *s_out, *join_node, *join_in);
        }
      }

      /* 3. Colliders links -> FLIP Collider -> Join Bundle */
      bNodeSocket *old_col_sock = bke::node_find_socket(solver, SOCK_IN, "Colliders"_ustr);
      bNodeSocket *old_prev_col_sock = bke::node_find_socket(
          solver, SOCK_IN, "Previous Colliders"_ustr);
      bNodeLink *prev_col_link = nullptr;
      if (old_prev_col_sock) {
        for (bNodeLink &link : ntree->links) {
          if (link.tosock == old_prev_col_sock) {
            prev_col_link = &link;
            break;
          }
        }
      }
      if (old_col_sock) {
        for (bNodeLink &link : ntree->links.items_mutable()) {
          if (link.tosock != old_col_sock) {
            continue;
          }
          if (link.fromnode && link.fromnode->type_legacy == GEO_NODE_FLIP_COLLIDE) {
            bNodeSocket *col_b_out = version_node_add_socket_if_not_exist(
                ntree, link.fromnode, SOCK_OUT, SOCK_BUNDLE, PROP_NONE, "Collider", "Collider");
            version_node_add_link(*ntree, *link.fromnode, *col_b_out, *join_node, *join_in);
          }
          else {
            bNode *col = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipCollide"_ustr);
            col->parent = solver.parent;
            col->location[0] = solver.location[0] - 520.0f;
            col->location[1] = next_y();
            set_bool(*col, "Enable", col_mode != 0);
            set_menu(*col, "Motion Mode", col_mode == 0 ? 0 : col_mode);
            set_float(*col, "Friction", col_friction);
            set_float(*col, "Stick", enable_stick ? stick_scale : 0.0f);
            set_float(*col, "Solid Offset", col_thickness);
            if (bNodeSocket *col_in = bke::node_find_socket(*col, SOCK_IN, "Geometry"_ustr)) {
              version_node_add_link(*ntree, *link.fromnode, *link.fromsock, *col, *col_in);
            }
            if (prev_col_link) {
              if (bNodeSocket *p_in = bke::node_find_socket(
                      *col, SOCK_IN, "Previous Geometry"_ustr))
              {
                version_node_add_link(
                    *ntree, *prev_col_link->fromnode, *prev_col_link->fromsock, *col, *p_in);
              }
            }
            if (bNodeSocket *s_out = bke::node_find_socket(*col, SOCK_OUT, "Collider"_ustr)) {
              version_node_add_link(*ntree, *col, *s_out, *join_node, *join_in);
            }
          }
          bke::node_remove_link(ntree, link);
        }
      }
      if (prev_col_link) {
        bke::node_remove_link(ntree, *prev_col_link);
      }

      /* 4. Emitters / Sinks links -> FLIP Source / Boundary -> Join Bundle */
      if (bNodeSocket *old_emit_sock = bke::node_find_socket(
              solver, SOCK_IN, "Emitters / Sinks"_ustr))
      {
        for (bNodeLink &link : ntree->links.items_mutable()) {
          if (link.tosock != old_emit_sock) {
            continue;
          }
          if (link.fromnode && link.fromnode->type_legacy == GEO_NODE_FLIP_BOUNDARY) {
            bNodeSocket *bnd_out = version_node_add_socket_if_not_exist(
                ntree, link.fromnode, SOCK_OUT, SOCK_BUNDLE, PROP_NONE, "Boundary", "Boundary");
            version_node_add_link(*ntree, *link.fromnode, *bnd_out, *join_node, *join_in);
          }
          else {
            bNode *src = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipSource"_ustr);
            src->parent = solver.parent;
            src->location[0] = solver.location[0] - 520.0f;
            src->location[1] = next_y();
            set_menu(*src, "Emit Mode", 1);
            set_menu(*src, "Boundary Type", 1);
            if (bNodeSocket *s_in = bke::node_find_socket(*src, SOCK_IN, "Geometry"_ustr)) {
              version_node_add_link(*ntree, *link.fromnode, *link.fromsock, *src, *s_in);
            }
            if (bNodeSocket *s_out = bke::node_find_socket(*src, SOCK_OUT, "Source"_ustr)) {
              version_node_add_link(*ntree, *src, *s_out, *join_node, *join_in);
            }
          }
          bke::node_remove_link(ntree, link);
        }
      }

      /* 5. Forces volume link -> FLIP Force (Mode = Volume Force) */
      if (bNodeSocket *old_frc_sock = bke::node_find_socket(solver, SOCK_IN, "Forces"_ustr)) {
        for (bNodeLink &link : ntree->links.items_mutable()) {
          if (link.tosock != old_frc_sock) {
            continue;
          }
          bNode *vfrc = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipForce"_ustr);
          vfrc->parent = solver.parent;
          vfrc->location[0] = solver.location[0] - 520.0f;
          vfrc->location[1] = next_y();
          set_bool(*vfrc, "Enable", true);
          set_menu(*vfrc, "Mode", 2);
          if (bNodeSocket *v_in = bke::node_find_socket(*vfrc, SOCK_IN, "Volume Force"_ustr)) {
            version_node_add_link(*ntree, *link.fromnode, *link.fromsock, *vfrc, *v_in);
          }
          if (bNodeSocket *s_out = bke::node_find_socket(*vfrc, SOCK_OUT, "Force"_ustr)) {
            version_node_add_link(*ntree, *vfrc, *s_out, *join_node, *join_in);
          }
          bke::node_remove_link(ntree, link);
        }
      }

      /* 6. Optional Viscosity, Surface Tension, Particle Control */
      if (visc > 0.0f || varying_visc) {
        bNode *vn = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipViscosity"_ustr);
        vn->parent = solver.parent;
        vn->location[0] = solver.location[0] - 520.0f;
        vn->location[1] = next_y();
        set_bool(*vn, "Enable", true);
        set_float(*vn, "Viscosity", visc);
        set_float(*vn, "Wall Slip", enable_slip ? slip_scale : 0.0f);
        set_int(*vn, "Max Iterations", visc_iters);
        set_float(*vn, "Tolerance", visc_tol);
        set_bool(*vn, "Pre-Project", pre_proj_visc);
        if (bNodeSocket *s_out = bke::node_find_socket(*vn, SOCK_OUT, "Viscosity"_ustr)) {
          version_node_add_link(*ntree, *vn, *s_out, *join_node, *join_in);
        }
      }

      if (surf_tension > 0.0f) {
        bNode *stn = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipSurfaceTension"_ustr);
        stn->parent = solver.parent;
        stn->location[0] = solver.location[0] - 520.0f;
        stn->location[1] = next_y();
        set_bool(*stn, "Enable", true);
        set_float(*stn, "Surface Tension", surf_tension);
        if (bNodeSocket *s_out = bke::node_find_socket(*stn, SOCK_OUT, "Surface Tension"_ustr)) {
          version_node_add_link(*ntree, *stn, *s_out, *join_node, *join_in);
        }
      }

      if (enable_reseed || enable_sep || detect_droplets || enable_nb) {
        bNode *pcn = bke::node_add_node(nullptr, *ntree, "GeometryNodeFlipParticleControl"_ustr);
        pcn->parent = solver.parent;
        pcn->location[0] = solver.location[0] - 520.0f;
        pcn->location[1] = next_y();
        set_bool(*pcn, "Enable Reseeding", enable_reseed);
        set_int(*pcn, "Min Particles / Cell", min_ppc);
        set_int(*pcn, "Target Particles / Cell", target_ppc);
        set_int(*pcn, "Max Particles / Cell", max_ppc);
        set_bool(*pcn, "Enable Separation", enable_sep);
        set_float(*pcn, "Separation Strength", sep_amount);
        set_bool(*pcn, "Detect Droplets", detect_droplets);
        set_bool(*pcn, "Enable Narrow Band", enable_nb);
        set_float(*pcn, "Narrow Band Width", nb_width);
        if (bNodeSocket *s_out = bke::node_find_socket(*pcn, SOCK_OUT, "Particles"_ustr)) {
          version_node_add_link(*ntree, *pcn, *s_out, *join_node, *join_in);
        }
      }
    }
  }
  FOREACH_NODETREE_END;
}

static void version_remove_viewer_images(Main &bmain)
{
  /* Library mains are still split here, only local data can reference local images. */
  if (bmain.curlib) {
    return;
  }

  Vector<ID *> images;
  for (Image &ima : bmain.images) {
    if (ima.source == IMA_SRC_VIEWER && ELEM(ima.type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
      images.append(&ima.id);
    }
  }

  /* Camera backgrounds now refer to the scene images through their source. */
  for (Camera &camera : bmain.cameras) {
    for (CameraBGImage &bgpic : camera.bg_images) {
      if (bgpic.source != CAM_BGIMG_SOURCE_IMAGE || !bgpic.ima || !images.contains(&bgpic.ima->id))
      {
        continue;
      }
      bgpic.source = (bgpic.ima->type == IMA_TYPE_R_RESULT) ? CAM_BGIMG_SOURCE_RENDER_RESULT :
                                                              CAM_BGIMG_SOURCE_VIEWER_NODE;
    }
  }

  /* Deleting IDs is not allowed while library data is split into separate Mains, since users in
   * other Mains would not be remapped. That is not an issue here, since only local data can use
   * these local images. */
  bmain.is_locked_for_linking = false;
  for (ID *id : images) {
    BKE_id_delete(
        &bmain,
        id,
        {.extra_remapping_flags = (ID_REMAP_FORCE_UI_POINTERS | ID_REMAP_SKIP_USER_REFCOUNT |
                                   ID_REMAP_SKIP_UPDATE_TAGGING | ID_REMAP_SKIP_USER_CLEAR),
         .prevent_liboverride_revalidation = true,
         .prevent_invariants_update = true});
  }
  bmain.is_locked_for_linking = true;
}

/**
 * The wireframe threshold moved from the 3D viewport overlay settings to the scene. Use the value
 * from the first 3D viewport displaying each scene in a window, if any.
 */
static void version_wireframe_threshold_to_scene(Main &bmain)
{
  for (Scene &scene : bmain.scenes) {
    scene.display.wireframe_threshold = 1.0f;
  }
  Set<const Scene *> scenes_done;
  for (wmWindowManager &wm : bmain.wm) {
    for (wmWindow &win : wm.windows) {
      Scene *scene = win.scene;
      if (!scene || scenes_done.contains(scene)) {
        continue;
      }
      const bScreen *screen = BKE_workspace_active_screen_get(win.workspace_hook);
      if (!screen) {
        continue;
      }
      for (const ScrArea &area : screen->areabase) {
        const SpaceLink *space = area.spacedata.first();
        if (space && space->spacetype == SPACE_VIEW3D) {
          const View3D &v3d = *reinterpret_cast<const View3D *>(space);
          scene->display.wireframe_threshold = v3d.overlay.wireframe_threshold_legacy;
          scenes_done.add(scene);
          break;
        }
      }
    }
  }
}

void do_versions_after_linking_504(FileData * /*fd*/, Main *bmain)
{
  /* Official 503.30 (5.3 release branch). BIKINI used 503.27-48 for its own versioning, so run it
   * for every file older than 5.4. Only modifier inputs that still use the Value type change. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 0)) {
    for (Object &object : bmain->objects) {
      for (ModifierData &md : object.modifiers) {
        if (md.type == eModifierType_Nodes) {
          version_layer_selection_modifier_inputs(reinterpret_cast<NodesModifierData &>(md));
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 16)) {
    version_image_editor_render_viewer(*bmain);
    version_remove_viewer_images(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 18)) {
    version_wireframe_threshold_to_scene(*bmain);
  }

  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

static void version_float_socket_value_precision(bNodeSocketValueFloat &value)
{
  /* Zero is an invalid value. This makes the versioning idempotent. */
  if (value.step == 0.0f) {
    value.step = 0.1f;
    value.precision = 3;
  }
}

static void version_float_socket_precision(Main &bmain)
{
  FOREACH_NODETREE_BEGIN (&bmain, ntree, id) {
    for (bNode &node : ntree->nodes) {
      for (bNodeSocket &socket : node.inputs) {
        if (socket.type == SOCK_FLOAT && socket.default_value) {
          version_float_socket_value_precision(
              *static_cast<bNodeSocketValueFloat *>(socket.default_value));
        }
      }
      for (bNodeSocket &socket : node.outputs) {
        if (socket.type == SOCK_FLOAT && socket.default_value) {
          version_float_socket_value_precision(
              *static_cast<bNodeSocketValueFloat *>(socket.default_value));
        }
      }
    }
    ntree->tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      if (item.item_type == NodeTreeInterfaceItemType::Socket) {
        if (bNodeTreeInterfaceSocket *socket =
                bke::node_interface::get_item_as<bNodeTreeInterfaceSocket>(&item))
        {
          if (socket->socket_typeinfo().type == SOCK_FLOAT && socket->socket_data) {
            version_float_socket_value_precision(
                *static_cast<bNodeSocketValueFloat *>(socket->socket_data));
          }
        }
      }
      return true;
    });
  }
  FOREACH_NODETREE_END;
}

/**
 * Shader node group inputs with hidden value are evaluated as automatic inputs,
 * now stored as default input type. Hide value is kept for forward compatibility.
 *
 * Default input types stored previously were ignored by shader nodes, so are reset.
 */
static void version_shader_group_hide_value_to_default_input(Main &bmain)
{
  FOREACH_NODETREE_BEGIN (&bmain, ntree, id) {
    if (ntree->type != NTREE_SHADER) {
      continue;
    }
    ntree->tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      bNodeTreeInterfaceSocket *socket =
          bke::node_interface::get_item_as<bNodeTreeInterfaceSocket>(&item);
      if (!socket) {
        return true;
      }
      const bool use_auto = (socket->flag & NODE_INTERFACE_SOCKET_INPUT) &&
                            (socket->flag & NODE_INTERFACE_SOCKET_HIDE_VALUE) &&
                            ELEM(socket->socket_typeinfo().type,
                                 SOCK_FLOAT,
                                 SOCK_INT,
                                 SOCK_BOOLEAN,
                                 SOCK_VECTOR,
                                 SOCK_RGBA);
      socket->default_input = use_auto ? NODE_DEFAULT_INPUT_AUTO : NODE_DEFAULT_INPUT_VALUE;
      return true;
    });
  }
  FOREACH_NODETREE_END;
}

void blo_do_versions_504(FileData * /*fd*/, Library * /*lib*/, Main *bmain)
{
  /* Official 503.28 (5.3 release branch): some old files have node editors without a sidebar
   * region. BIKINI used 503.27-48 for its own versioning, so run it for every file older than
   * 5.4. Adding the region is skipped when it already exists. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 0)) {
    for (bScreen &screen : bmain->screens) {
      for (ScrArea &area : screen.areabase) {
        for (SpaceLink &space : area.spacedata) {
          if (space.spacetype != SPACE_NODE) {
            continue;
          }
          ListBaseT<ARegion> *regionbase = (&space == area.spacedata.first_) ? &area.regionbase :
                                                                               &space.regionbase;
          if (ARegion *new_sidebar = do_versions_add_region_if_not_found(
                  regionbase, RGN_TYPE_UI, "node editor sidebar", RGN_TYPE_HEADER))
          {
            new_sidebar->alignment = RGN_ALIGN_RIGHT;
            new_sidebar->flag |= RGN_FLAG_HIDDEN;
          }
        }
      }
    }
  }

  /* Disable "Set Background Value" input to keep old behavior of Deactivate Voxels node. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 1)) {
    for (bNodeTree &tree : bmain->nodetrees) {
      if (tree.type != NTREE_GEOMETRY) {
        continue;
      }
      for (bNode &node : tree.nodes) {
        if (STREQ(node.idname, "GeometryNodeGridDeactivateVoxels")) {
          if (!bke::node_find_socket(node, SOCK_IN, "Set Background Value"_ustr)) {
            bNodeSocket &input = version_node_add_socket(
                tree, node, SOCK_IN, "NodeSocketBool", "Set Background Value");
            input.default_value_typed<bNodeSocketValueBoolean>()->value = false;
          }
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 2)) {
    for (Mesh &mesh : bmain->meshes) {
      if (mesh.radial_symmetry[0] > 1 || mesh.radial_symmetry[1] > 1 ||
          mesh.radial_symmetry[2] > 1)
      {
        mesh.symmetry |= ME_SYMMETRY_RADIAL;
      }
    }
  }

  /* Tip roundness was added to many brush types in 5.4. Some brushes of these types
   * saved before this change stored a meaningless tip_roundness.*/
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 3)) {
    for (Brush &brush : bmain->brushes) {
      if (!(brush.ob_mode & OB_MODE_SCULPT)) {
        continue;
      }
      if (ELEM(brush.sculpt_brush_type,
               SCULPT_BRUSH_TYPE_BLOB,
               SCULPT_BRUSH_TYPE_CLAY,
               SCULPT_BRUSH_TYPE_CREASE,
               SCULPT_BRUSH_TYPE_DRAW,
               SCULPT_BRUSH_TYPE_DRAW_SHARP,
               SCULPT_BRUSH_TYPE_GRAB,
               SCULPT_BRUSH_TYPE_INFLATE,
               SCULPT_BRUSH_TYPE_LAYER,
               SCULPT_BRUSH_TYPE_NUDGE,
               SCULPT_BRUSH_TYPE_PINCH,
               SCULPT_BRUSH_TYPE_PLANE,
               SCULPT_BRUSH_TYPE_SCENE_PROJECT,
               SCULPT_BRUSH_TYPE_SLIDE_RELAX,
               SCULPT_BRUSH_TYPE_SMOOTH,
               SCULPT_BRUSH_TYPE_THUMB))
      {
        brush.tip_roundness = 1.0f;
        brush.tip_scale_x = 1.0f;
      }
    }
  }

  /* Default initialize proxy options.*/
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 4)) {
    for (Scene &scene : bmain->scenes) {
      scene.r.compositor_proxy_preview_scale = 50;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 7)) {
    version_float_socket_precision(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 8)) {
    for (bScreen &screen : bmain->screens) {
      for (ScrArea &area : screen.areabase) {
        for (SpaceLink &sl : area.spacedata) {
          if (sl.spacetype != SPACE_SEQ) {
            continue;
          }
          ListBaseT<ARegion> *regionbase = (area.spacedata.first() == &sl) ? &area.regionbase :
                                                                             &sl.regionbase;
          if (ARegion *timeline_region = BKE_region_find_in_listbase_by_type(regionbase,
                                                                             RGN_TYPE_WINDOW))
          {
            timeline_region->v2d.align &= ~V2D_ALIGN_NO_NEG_Y;
          }
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 9)) {
    for (Brush &brush : bmain->brushes) {
      if (brush.ob_mode & OB_MODE_TEXTURE_PAINT) {
        BKE_brush_init_mesh_automasking_settings(&brush);
      }
    }
    for (Scene &scene : bmain->scenes) {
      BKE_paint_mesh_automasking_settings_ensure(scene.toolsettings->imapaint.paint);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 10)) {
    for (Object &object : bmain->objects) {
      for (ModifierData &md : object.modifiers) {
        if (md.type == eModifierType_DataTransfer) {
          auto &dtmd = reinterpret_cast<DataTransferModifierData &>(md);
          /* Update when DT_TYPE_VCOL was saved (prior to eae36be372a6).
           * Nowadays, (1 << 16) is DT_TYPE_MPROPCOL_VERT so that can be checked for (but in
           * _isolation_, if this is set together with DT_TYPE_MLOOPCOL_VERT it could mean a user
           * chose to transfer "Colors" in the modifier "Vertex Data" and that should not
           * be overridden). */
          if (((dtmd.data_types & DT_TYPE_MPROPCOL_VERT) != 0) &&
              ((dtmd.data_types & DT_TYPE_MLOOPCOL_VERT) == 0))
          {
            dtmd.data_types |= DT_TYPE_MPROPCOL_LOOP | DT_TYPE_MLOOPCOL_LOOP;
          }
        }
      }
    }
  }

  /* Enable scene strip range for playback by default. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 11)) {
    for (WorkSpace &workspace : bmain->workspaces) {
      workspace.flags |= WORKSPACE_USE_STRIP_SCENE_RANGE_FOR_PLAYBACK;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 12)) {
    for (Brush &brush : bmain->brushes) {
      bke::brush::curves_ensure(brush);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 13)) {
    for (Brush &brush : bmain->brushes) {
      if (!brush.curve_plane_offset) {
        brush.curve_plane_offset = BKE_paint_default_curve();
      }
      if (!brush.curve_area_radius) {
        brush.curve_area_radius = BKE_paint_default_curve();
      }
      if (!brush.curve_flow) {
        brush.curve_flow = brush.paint_flags & BRUSH_PAINT_UNUSED_3 ?
                               BKE_paint_default_curve_inverted() :
                               BKE_paint_default_curve();
      }
      if (!brush.curve_wet_mix) {
        brush.curve_wet_mix = brush.paint_flags & BRUSH_PAINT_UNUSED_4 ?
                                  BKE_paint_default_curve_inverted() :
                                  BKE_paint_default_curve();
      }
      if (!brush.curve_wet_persistence) {
        brush.curve_wet_persistence = brush.paint_flags & BRUSH_PAINT_UNUSED_5 ?
                                          BKE_paint_default_curve_inverted() :
                                          BKE_paint_default_curve();
      }
      if (!brush.curve_density) {
        brush.curve_density = brush.paint_flags & BRUSH_PAINT_UNUSED_6 ?
                                  BKE_paint_default_curve_inverted() :
                                  BKE_paint_default_curve();
      }

      /* Pressure inversion is now handled by the pressure curves. */
      brush.paint_flags &= ~(BRUSH_PAINT_UNUSED_3 | BRUSH_PAINT_UNUSED_4 | BRUSH_PAINT_UNUSED_5 |
                             BRUSH_PAINT_UNUSED_6);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 14)) {
    /* The brush tip angle is now stored on the brush instead of the texture slots. */
    for (Brush &brush : bmain->brushes) {
      brush.tip_settings.flags |= BRUSH_TIP_RAKE;
      if ((brush.mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) ||
          (brush.mask_mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM))
      {
        brush.tip_settings.flags |= BRUSH_TIP_RANDOM_ANGLE;
      }

      if (brush.mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) {
        brush.tip_settings.random_angle = brush.mtex.random_angle_legacy;
      }
      else if (brush.mask_mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) {
        brush.tip_settings.random_angle = brush.mask_mtex.random_angle_legacy;
      }
      else {
        brush.tip_settings.random_angle = 2.0f * float(M_PI);
      }

      float tip_angle = 0.0f;
      if (brush.mtex.brush_map_mode != MTEX_MAP_MODE_STENCIL) {
        tip_angle = brush.mtex.rot_legacy;
      }
      /* Only texture paint used the texture mask slot. */
      if (tip_angle == 0.0f && brush.mask_mtex.brush_map_mode != MTEX_MAP_MODE_STENCIL &&
          brush.ob_mode & OB_MODE_TEXTURE_PAINT)
      {
        tip_angle = brush.mask_mtex.rot_legacy;
      }
      brush.tip_settings.angle = tip_angle;

      if (brush.mtex.brush_map_mode == MTEX_MAP_MODE_STENCIL) {
        brush.mtex.stencil_angle = brush.mtex.rot_legacy;
      }
      if (brush.mask_mtex.brush_map_mode == MTEX_MAP_MODE_STENCIL) {
        brush.mask_mtex.stencil_angle = brush.mask_mtex.rot_legacy;
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 15)) {
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      if (ntree->type != NTREE_GEOMETRY) {
        continue;
      }
      version_node_input_socket_name(ntree, GEO_NODE_FLIP_SOLVER, "Particles", "Fluid");
      version_node_output_socket_name(ntree, GEO_NODE_FLIP_SOLVER, "Particles", "Fluid");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_SOLVER, "Boundary Flow", "Emitters / Sinks");
      version_node_input_socket_name(ntree, GEO_NODE_FLIP_SOLVER, "Volume Force", "Forces");
      version_node_input_socket_name(ntree, GEO_NODE_FLIP_SURFACE, "Particles", "Fluid");
      version_node_output_socket_name(ntree, GEO_NODE_FLIP_SOURCE, "Particles", "Geometry");
      version_node_input_socket_name(ntree, GEO_NODE_FLIP_SOURCE, "Source Geometry", "Geometry");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_SOURCE, "Source Mode", "Mode");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_SOURCE, "Particle Separation", "Particle Spacing");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_SOURCE, "Narrow Band Shell", "Enable Narrow Band");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_BOUNDARY, "Boundary Geometry", "Geometry");
      version_node_output_socket_name(ntree, GEO_NODE_FLIP_BOUNDARY, "Boundary Flow", "Geometry");
      version_node_input_socket_name(ntree, GEO_NODE_FLIP_COLLIDE, "Collider", "Geometry");
      version_node_input_socket_name(
          ntree, GEO_NODE_FLIP_COLLIDE, "Previous Collider", "Previous Geometry");
      version_node_output_socket_name(ntree, GEO_NODE_FLIP_COLLIDE, "Collisions", "Geometry");

      for (bNode &node : ntree->nodes) {
        if (STREQ(node.idname, "GeometryNodeFlipSolver")) {
          const bNodeSocket *container_sock = bke::node_find_socket(
              node, SOCK_IN, "Container"_ustr);
          const bool had_container_link = (container_sock != nullptr) &&
                                          (container_sock->flag & SOCK_IS_LINKED);
          if (!had_container_link) {
            if (bNodeSocket *nb_sock = bke::node_find_socket(
                    node, SOCK_IN, "Enable Narrow Band"_ustr))
            {
              if (nb_sock->default_value != nullptr) {
                nb_sock->default_value_typed<bNodeSocketValueBoolean>()->value = false;
              }
            }
          }
        }
        else if (STREQ(node.idname, "GeometryNodeFlipSource")) {
          const bNodeSocket *container_sock = bke::node_find_socket(
              node, SOCK_IN, "Container"_ustr);
          const bool had_container_link = (container_sock != nullptr) &&
                                          (container_sock->flag & SOCK_IS_LINKED);
          if (!had_container_link) {
            if (bNodeSocket *nb_sock = bke::node_find_socket(
                    node, SOCK_IN, "Enable Narrow Band"_ustr))
            {
              if (nb_sock->default_value != nullptr) {
                nb_sock->default_value_typed<bNodeSocketValueBoolean>()->value = false;
              }
            }
          }
        }
      }
    }
    FOREACH_NODETREE_END;
    FOREACH_NODETREE_BEGIN (bmain, tree, id) {
      for (bNode &node : tree->nodes) {
        for (ListBaseT<bNodeSocket> *sockets : {&node.inputs, &node.outputs}) {
          for (bNodeSocket &socket : *sockets) {
            if (socket.type != SOCK_CLOSURE) {
              continue;
            }
            if (socket.default_value) {
              continue;
            }
            socket.default_value = bke::socket_value_new(SOCK_CLOSURE, PROP_NONE);
          }
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 16)) {
    do_version_flip_modular_504(bmain);
  }

  /* Move Noise / Voronoi Texture Tiling toggle onto the Tiling panel header socket (idempotent).
   * Also remap BIKINI ShaderNodeHLSL from legacy ID 726 (now claimed by OpenPBR BSDF) to 734. */
  FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
    for (bNode &node : ntree->nodes) {
      if (STREQ(node.idname, "ShaderNodeHLSL") && node.type_legacy == 726) {
        node.type_legacy = SH_NODE_HLSL;
      }
      if (STREQ(node.idname, "ShaderNodeTexNoise") && node.storage != nullptr) {
        if (!bke::node_find_socket(node, SOCK_IN, "Tiling"_ustr)) {
          bNodeSocket &input = version_node_add_socket(
              *ntree, node, SOCK_IN, "NodeSocketBool", "Tiling");
          const auto *storage = static_cast<const NodeTexNoise *>(node.storage);
          input.default_value_typed<bNodeSocketValueBoolean>()->value = (storage->tiling != 0);
        }
      }
      else if (STREQ(node.idname, "ShaderNodeTexVoronoi") && node.storage != nullptr) {
        if (!bke::node_find_socket(node, SOCK_IN, "Tiling"_ustr)) {
          bNodeSocket &input = version_node_add_socket(
              *ntree, node, SOCK_IN, "NodeSocketBool", "Tiling");
          const auto *storage = static_cast<const NodeTexVoronoi *>(node.storage);
          input.default_value_typed<bNodeSocketValueBoolean>()->value = (storage->tiling != 0);
        }
      }
    }
  }
  FOREACH_NODETREE_END;

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 18)) {
    version_shader_group_hide_value_to_default_input(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 19)) {
    for (Brush &brush : bmain->brushes) {
      if (brush.ob_mode & OB_MODE_SCULPT && ELEM(brush.sculpt_brush_type,
                                                 SCULPT_BRUSH_TYPE_SMEAR,
                                                 SCULPT_BRUSH_TYPE_DISPLACEMENT_SMEAR))
      {
        if (ELEM(brush.stroke_method, BRUSH_STROKE_ANCHORED, BRUSH_STROKE_DRAG_DOT)) {
          brush.stroke_method = BRUSH_STROKE_SPACE;
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 20)) {
    /* Some Grease Pencil materials from older files can have use_nodes enabled but no node tree.
     * The 5.0 versioning skipped these materials, so create the default shader setup here. */
    for (Material &material : bmain->materials) {
      if (material.gp_style != nullptr && material.nodetree == nullptr) {
        version_material_add_default_shader_nodes(
            *bmain, material, RPT_("Versioning: Missing Grease Pencil Material Node Tree"));
      }
    }
  }

  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

}  // namespace blender
