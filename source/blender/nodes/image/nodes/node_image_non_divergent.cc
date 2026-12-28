/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "RNA_types.hh"
#include "NOD_menu_value.hh"
#include "NOD_image_sim_zone.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_non_divergent_cc {

enum class NonDivergentBoundary : int {
  Open = 0,
  Closed = 1,
  Channel = 2,
};

static const EnumPropertyItem boundary_items[] = {
    {int(NonDivergentBoundary::Open),
     "OPEN",
     0,
     N_("Open"),
     N_("Open domain borders with zero pressure (Dirichlet p=0) allowing outflow")},
    {int(NonDivergentBoundary::Closed),
     "CLOSED",
     0,
     N_("Closed"),
     N_("Closed domain walls with zero normal velocity and Neumann pressure BC")},
    {int(NonDivergentBoundary::Channel),
     "CHANNEL",
     0,
     N_("Channel (Open X)"),
     N_("Wind-tunnel channel: open left/right inflow-outflow (Dirichlet p=0) and closed "
        "top/bottom walls (Neumann)")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Vector>("Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description("2D vector field to project to divergence-free");
  b.add_input<decl::Float>("Target Divergence"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description("Optional target expansion divergence rate in 1/sec (e.g. from Pyro Combustion)");
  b.add_input<decl::Float>("Obstacle Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Optional solid obstacle mask (>0.5 enforces Neumann pressure BC)");
  b.add_input<decl::Vector>("Obstacle Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description("Optional velocity of solid obstacles");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(2)
      .min(1)
      .max(64)
      .structure_type(StructureType::Single)
      .description("Number of geometric Multigrid V-cycles");
  b.add_input<decl::Menu>("Boundary"_ustr)
      .default_value(NonDivergentBoundary::Open)
      .static_items(boundary_items)
      .structure_type(StructureType::Single)
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Domain border boundary condition");

  b.add_output<decl::Vector>("Velocity"_ustr)
      .dimensions(2)
      .structure_type(StructureType::Dynamic)
      .description("Non-divergent projected 2D vector field");
  b.add_output<decl::Float>("Divergence"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Residual divergence after projection");
  b.add_output<decl::Float>("Pressure"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Solved scalar pressure field");
}

using namespace blender::compositor;
namespace sim_zone = blender::nodes::image_sim_zone;

class NonDivergentOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const char *candidates[] = {"Velocity", "Target Divergence", "Obstacle Mask"};
    for (const char *name : candidates) {
      if (this->has_input(name)) {
        const Result &r = this->get_input(UString(name));
        if (r.is_allocated() && !r.is_single_value()) {
          return r.domain();
        }
      }
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out_vel = this->get_result("Velocity"_ustr);
    Result &out_div = this->get_result("Divergence"_ustr);
    Result &out_p = this->get_result("Pressure"_ustr);
    if (!this->is_result_needed("Velocity"_ustr) && !this->is_result_needed("Divergence"_ustr) && !this->is_result_needed("Pressure"_ustr)) {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("Velocity"_ustr)) {
        out_vel.allocate_invalid();
      }
      if (this->is_result_needed("Divergence"_ustr)) {
        out_div.allocate_invalid();
      }
      if (this->is_result_needed("Pressure"_ustr)) {
        out_p.allocate_invalid();
      }
      return;
    }

    const Result &in_vel = this->get_input("Velocity"_ustr);
    const Result *in_target_div = this->has_input("Target Divergence") ?
                                      &this->get_input("Target Divergence"_ustr) :
                                      nullptr;
    const bool has_target_div = in_target_div &&
                                (!in_target_div->is_single_value() ||
                                 in_target_div->get_single_value_default<float>() != 0.0f);
    const Result &in_obs = this->get_input("Obstacle Mask"_ustr);
    const Result *in_ovel = this->has_input("Obstacle Velocity") ?
                                &this->get_input("Obstacle Velocity"_ustr) :
                                nullptr;
    const int vcycles = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 64);
    const int boundary_mode =
        this->has_input("Boundary") ?
            this->get_input("Boundary"_ustr).get_single_value_default<MenuValue>().value :
            int(NonDivergentBoundary::Open);

    if (this->context().use_gpu()) {
      Result proj_vel = this->context().create_result(ResultType::Float2);
      Result *div_ptr = this->is_result_needed("Divergence"_ustr) ? &out_div : nullptr;
      Result *p_ptr = this->is_result_needed("Pressure"_ustr) ? &out_p : nullptr;
      if (sim_zone::project_velocity_multigrid_gpu(this->context(),
                                                   domain,
                                                   in_vel,
                                                   has_target_div ? in_target_div : nullptr,
                                                   &in_obs,
                                                   in_ovel,
                                                   vcycles,
                                                   boundary_mode,
                                                   proj_vel,
                                                   p_ptr,
                                                   div_ptr))
      {
        if (this->is_result_needed("Velocity"_ustr)) {
          out_vel.share_data(proj_vel);
        }
        proj_vel.reset();
        return;
      }
      if (proj_vel.is_allocated()) {
        proj_vel.reset();
      }
    }

    this->execute_cpu(domain, vcycles, boundary_mode, has_target_div ? in_target_div : nullptr);
  }

  void execute_cpu(const Domain &domain,
                   const int vcycles,
                   const int boundary_mode,
                   const Result *in_target_div)
  {
    const Result &in_vel = this->get_input("Velocity"_ustr);
    const Result &in_obs = this->get_input("Obstacle Mask"_ustr);
    const Result *in_ovel = this->has_input("Obstacle Velocity") ?
                                &this->get_input("Obstacle Velocity"_ustr) :
                                nullptr;

    Result proj_vel = this->context().create_result(ResultType::Float2);
    Result &out_vel = this->get_result("Velocity"_ustr);
    Result &out_div = this->get_result("Divergence"_ustr);
    Result &out_p = this->get_result("Pressure"_ustr);
    Result *div_ptr = this->is_result_needed("Divergence"_ustr) ? &out_div : nullptr;
    Result *p_ptr = this->is_result_needed("Pressure"_ustr) ? &out_p : nullptr;

    sim_zone::project_velocity_multigrid_cpu(this->context(),
                                             domain,
                                             in_vel,
                                             in_target_div,
                                             &in_obs,
                                             in_ovel,
                                             vcycles,
                                             boundary_mode,
                                             proj_vel,
                                             p_ptr,
                                             div_ptr);
    auto share_or_upload = [&](Result &dst, Result &src) {
      if (src.is_allocated() && !src.is_single_value() && !src.is_stored_on_gpu() &&
          this->context().use_gpu())
      {
        Result up = src.upload_to_gpu(false);
        dst.share_data(up);
        up.reset();
      }
      else {
        dst.share_data(src);
      }
    };
    auto upload_in_place = [&](Result *r) {
      if (r != nullptr && r->is_allocated() && !r->is_single_value() && !r->is_stored_on_gpu() &&
          this->context().use_gpu())
      {
        Result up = r->upload_to_gpu(false);
        r->reset();
        r->share_data(up);
        up.reset();
      }
    };
    if (this->is_result_needed("Velocity"_ustr)) {
      share_or_upload(out_vel, proj_vel);
    }
    upload_in_place(div_ptr);
    upload_in_place(p_ptr);
    proj_vel.reset();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new NonDivergentOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeNonDivergent"_ustr);
  ntype.ui_name = "Non-Divergent";
  ntype.ui_description =
      "Project a 2D vector field to be divergence-free using a GPU Multigrid V-cycle solver";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_non_divergent_cc
