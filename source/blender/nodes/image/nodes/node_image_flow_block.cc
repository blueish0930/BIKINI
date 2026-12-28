/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_flow_block_cc {

enum class FlowBlockMode : int {
  NoSlip = 0,
  Slip = 1,
};

static const EnumPropertyItem mode_items[] = {
    {int(FlowBlockMode::NoSlip),
     "NO_SLIP",
     0,
     N_("No-Slip"),
     N_("Match obstacle velocity completely on obstacle boundary")},
    {int(FlowBlockMode::Slip),
     "SLIP",
     0,
     N_("Slip"),
     N_("Block flow normal to the obstacle while allowing tangential slip")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Vector>("Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description("2D flow velocity field");
  b.add_output<decl::Vector>("Velocity"_ustr)
      .dimensions(2)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Velocity with obstacle boundary conditions enforced");
  b.add_input<decl::Float>("Collision Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Solid obstacle mask (>0.5 blocks flow)");
  b.add_input<decl::Vector>("Collision Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description("Velocity of moving obstacles");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(FlowBlockMode::NoSlip)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("Wall boundary condition");
}

using namespace blender::compositor;

class FlowBlockOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const char *candidates[] = {"Velocity", "Collision Mask", "Collision Velocity"};
    for (const char *name : candidates) {
      const Result &r = this->get_input(UString(name));
      if (r.is_allocated() && !r.is_single_value()) {
        return r.domain();
      }
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out = this->get_result("Velocity"_ustr);
    if (!this->is_result_needed("Velocity"_ustr)) {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      out.allocate_invalid();
      return;
    }

    const Result &in_vel = this->get_input("Velocity"_ustr);
    const Result &in_col = this->get_input("Collision Mask"_ustr);
    const Result &in_cvel = this->get_input("Collision Velocity"_ustr);
    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_flow_block") != nullptr)
    {
      if (gpu::Shader *shader = this->context().get_shader("compositor_flow_block")) {
        out.allocate_texture(domain);
        GPU_shader_bind(shader);
        GPU_shader_uniform_1i(shader, "boundary_mode", mode);
        gpu::Texture *s_v = in_vel.bind_as_texture_or_single_value(shader, "velocity_tx");
        gpu::Texture *s_c = in_col.bind_as_texture_or_single_value(shader, "collision_tx");
        gpu::Texture *s_cv = in_cvel.bind_as_texture_or_single_value(shader, "collision_vel_tx");
        out.bind_as_image(shader, "velocity_img");
        compute_dispatch_threads_at_least(shader, domain.data_size);
        out.unbind_as_image();
        in_vel.unbind_as_texture_or_single_value(s_v);
        in_col.unbind_as_texture_or_single_value(s_c);
        in_cvel.unbind_as_texture_or_single_value(s_cv);
        GPU_shader_unbind();
        return;
      }
    }

    out.allocate_texture(domain);
    const int2 size = domain.data_size;
    parallel_for(size, [&](const int2 texel) {
      const float mask_c = in_col.load_pixel_extended<float, true>(texel);
      float2 vel = in_vel.load_pixel_extended<float2, true>(texel);
      const float2 cvel = in_cvel.load_pixel_extended<float2, true>(texel);
      const float col = math::clamp(mask_c, 0.0f, 1.0f);
      if (col >= 0.999f) {
        out.store_pixel(texel, cvel);
        return;
      }
      const float mL = in_col.load_pixel_extended<float, true>(
          int2(math::max(texel.x - 1, 0), texel.y));
      const float mR = in_col.load_pixel_extended<float, true>(
          int2(math::min(texel.x + 1, size.x - 1), texel.y));
      const float mB = in_col.load_pixel_extended<float, true>(
          int2(texel.x, math::max(texel.y - 1, 0)));
      const float mT = in_col.load_pixel_extended<float, true>(
          int2(texel.x, math::min(texel.y + 1, size.y - 1)));
      const bool adj_solid = (mL > 0.5f || mR > 0.5f || mB > 0.5f || mT > 0.5f);
      if (mode == int(FlowBlockMode::Slip)) {
        const float2 grad_m(mR - mL, mT - mB);
        const float g_len = math::length(grad_m);
        if ((col > 1e-4f || adj_solid) && g_len > 1e-5f) {
          const float2 nrm = grad_m / g_len;
          const float2 v_rel = vel - cvel;
          const float vn = math::dot(v_rel, nrm);
          const float2 v_slip = cvel + (v_rel - nrm * (col > 1e-4f ? vn : math::max(vn, 0.0f)));
          vel = math::interpolate(v_slip, cvel, col);
        }
        else if (col > 1e-4f) {
          vel = math::interpolate(vel, cvel, col);
        }
      }
      else {
        vel = math::interpolate(vel, cvel, col);
      }
      out.store_pixel(texel, vel);
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FlowBlockOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeFlowBlock"_ustr);
  ntype.ui_name = "Flow Block";
  ntype.ui_description =
      "Apply slip or no-slip obstacle boundary conditions around a collision mask";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_flow_block_cc
