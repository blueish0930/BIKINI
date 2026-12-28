/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_curl_cc {

enum class CurlMode : int {
  ScalarToVector = 0,
  VectorToScalar = 1,
};

static const EnumPropertyItem curl_mode_items[] = {
    {int(CurlMode::ScalarToVector),
     "SCALAR_TO_VECTOR",
     0,
     N_("Scalar to Vector"),
     N_("Compute divergence-free 2D curl (dPsi/dy, -dPsi/dx) from a scalar potential")},
    {int(CurlMode::VectorToScalar),
     "VECTOR_TO_SCALAR",
     0,
     N_("Vector to Scalar"),
     N_("Compute scalar vorticity (dVy/dx - dVx/dy) from a 2D vector field")},
};

static CurlMode curl_mode_from_node(const bNode *node)
{
  if (!node) {
    return CurlMode::ScalarToVector;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode" && s.default_value) {
      return CurlMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return CurlMode::ScalarToVector;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  const CurlMode mode = curl_mode_from_node(b.node_or_null());

  if (mode == CurlMode::ScalarToVector) {
    b.add_output<decl::Vector>("Result"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Divergence-free 2D curl vector (dPsi/dy, -dPsi/dx, 0)");
    b.add_input<decl::Float>("Input"_ustr)
        .default_value(0.0f)
        .hide_value()
        .structure_type(StructureType::Dynamic)
        .description("Scalar potential field Psi");
  }
  else {
    b.add_output<decl::Float>("Result"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Scalar 2D vorticity (dVy/dx - dVx/dy)");
    b.add_input<decl::Vector>("Input"_ustr)
        .default_value({0.0f, 0.0f, 0.0f})
        .hide_value()
        .structure_type(StructureType::Dynamic)
        .description("2D vector field (XY)");
  }

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(CurlMode::ScalarToVector)
      .static_items(curl_mode_items)
      .structure_type(StructureType::Single)
      .description("Curl operator direction");
}

using namespace blender::compositor;

class CurlOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Input"_ustr);
    if (!src.is_single_value() && src.is_allocated()) {
      return src.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    const Result &src = this->get_input("Input"_ustr);
    if (src.is_single_value()) {
      output.allocate_single_value();
      if (output.type() == ResultType::Float) {
        output.set_single_value(0.0f);
      }
      else {
        output.set_single_value(float3(0.0f));
      }
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    Result &output = this->get_result("Result"_ustr);
    const bool scalar_out = (output.type() == ResultType::Float);
    gpu::Shader *shader = this->context().get_shader(scalar_out ? "compositor_curl_scalar" :
                                                                  "compositor_curl");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_1i(shader, "curl_mode", mode);
    GPU_shader_uniform_1f(shader, "scale_val", 1.0f);

    const Result &src = this->get_input("Input"_ustr);
    src.bind_as_texture(shader, "field_tx");

    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    src.unbind_as_texture();
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const Result &src = this->get_input("Input"_ustr);
    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    const bool scalar_in = (src.type() == ResultType::Float);
    const bool scalar_out = (output.type() == ResultType::Float);

    auto load_v = [&](const int2 p) -> float3 {
      if (scalar_in) {
        const float v = src.load_pixel_extended<float>(p);
        return float3(v, 0.0f, 0.0f);
      }
      return src.load_pixel_extended<float3>(p);
    };

    parallel_for(size, [&](const int2 texel) {
      const float3 c_l = load_v(texel + int2(-1, 0));
      const float3 c_r = load_v(texel + int2(1, 0));
      const float3 c_d = load_v(texel + int2(0, -1));
      const float3 c_u = load_v(texel + int2(0, 1));
      if (mode == int(CurlMode::ScalarToVector)) {
        const float dpsi_dx = 0.5f * (c_r.x - c_l.x);
        const float dpsi_dy = 0.5f * (c_u.x - c_d.x);
        if (scalar_out) {
          output.store_pixel(texel, dpsi_dy);
        }
        else {
          output.store_pixel(texel, float3(dpsi_dy, -dpsi_dx, 0.0f));
        }
      }
      else {
        const float dvy_dx = 0.5f * (c_r.y - c_l.y);
        const float dvx_dy = 0.5f * (c_u.x - c_d.x);
        const float vort = dvy_dx - dvx_dy;
        if (scalar_out) {
          output.store_pixel(texel, vort);
        }
        else {
          output.store_pixel(texel, float3(vort, vort, vort));
        }
      }
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new CurlOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeCurl"_ustr);
  ntype.ui_name = "Curl";
  ntype.ui_description = "Compute 2D curl of a scalar potential or vorticity of a 2D vector field";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_curl_cc
