/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process SDF Shape — IQ 2D + 3D catalog, Distance only.
 */

#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "BKE_node.hh"

#include "DNA_node_types.h"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "NOD_sdf_math.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

extern "C" const char datatoc_gpu_shader_material_sdf_shape_glsl_tmp[];
extern "C" const int datatoc_gpu_shader_material_sdf_shape_glsl_tmp_size;

namespace blender::nodes::node_image_sdf_shape_cc {

using namespace blender::nodes::sdf_math;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .min(-10000.0f)
      .max(10000.0f)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Sample position. Unconnected: domain UV → [-1,1]² (Z from this value's Z)");

  auto &radius = b.add_input<decl::Float>("Radius"_ustr)
                     .default_value(0.4f)
                     .min(0.0f)
                     .max(10000.0f)
                     .description("Primary radius / size")
                     .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_SPHERE; });
  auto &size = b.add_input<decl::Vector>("Size"_ustr)
                   .default_value({0.4f, 0.3f, 0.25f})
                   .min(0.0f)
                   .max(10000.0f)
                   .description("Half-extents / 2D size XY")
                   .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_BOX; });
  auto &height = b.add_input<decl::Float>("Height"_ustr)
                     .default_value(0.6f)
                     .min(-10000.0f)
                     .max(10000.0f)
                     .description("Height / half-height / cut depth")
                     .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_CAPSULE; });
  auto &minor = b.add_input<decl::Float>("Minor Radius"_ustr)
                    .default_value(0.12f)
                    .min(0.0f)
                    .max(10000.0f)
                    .description("Torus tube / secondary radius")
                    .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_TORUS; });
  auto &roundness = b.add_input<decl::Float>("Roundness"_ustr)
                        .default_value(0.08f)
                        .min(0.0f)
                        .max(10000.0f)
                        .description("Fillet / frame thickness")
                        .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_ROUND_BOX; });
  auto &top_r = b.add_input<decl::Float>("Top Radius"_ustr)
                    .default_value(0.05f)
                    .min(0.0f)
                    .max(10000.0f)
                    .description("Cone/capsule top radius")
                    .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_CAPPED_CONE; });
  auto &offset = b.add_input<decl::Float>("Offset"_ustr)
                     .default_value(0.0f)
                     .min(-10000.0f)
                     .max(10000.0f)
                     .description("Plane: n·p + Offset, n=(0,1,0)")
                     .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_PLANE; });
  auto &point_a = b.add_input<decl::Vector>("Point A"_ustr)
                      .default_value({-0.5f, 0.0f, 0.0f})
                      .description("Segment / triangle / oriented-box endpoint A")
                      .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_SEGMENT_2D; });
  auto &point_b = b.add_input<decl::Vector>("Point B"_ustr)
                      .default_value({0.5f, 0.0f, 0.0f})
                      .description("Segment / triangle / oriented-box endpoint B")
                      .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_SEGMENT_2D; });
  auto &point_c = b.add_input<decl::Vector>("Point C"_ustr)
                      .default_value({0.0f, 0.5f, 0.0f})
                      .description("Triangle third vertex")
                      .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_TRIANGLE_2D; });
  auto &angle = b.add_input<decl::Float>("Angle"_ustr)
                    .default_value(1.047198f)
                    .min(0.0f)
                    .max(3.141593f)
                    .description("Half-aperture (radians, 0–π). Above π the pie/arc/cone creases")
                    .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_CONE; });
  auto &thickness = b.add_input<decl::Float>("Thickness"_ustr)
                        .default_value(0.1f)
                        .min(0.0f)
                        .max(10000.0f)
                        .description("Arc/ring tube, cross pad, hollow cut")
                        .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_ARC_2D; });
  auto &count = b.add_input<decl::Float>("Count"_ustr)
                    .default_value(5.0f)
                    .min(2.0f)
                    .max(64.0f)
                    .description("Star points n / stairs steps")
                    .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_STAR_2D; });
  auto &factor = b.add_input<decl::Float>("Factor"_ustr)
                     .default_value(3.0f)
                     .min(-10000.0f)
                     .max(10000.0f)
                     .description("Star m / chamfer / skew / death-star d / vesica h")
                     .make_available([](bNode &node) { node.custom1 = NODE_SDF_SHAPE_STAR_2D; });

  b.add_output<decl::Float>("Distance"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Signed distance (outside > 0). Map Range → Viewer");

  /* Always set availability so unused params stay hidden when the node is first added. */
  const SDFShapeType shape = (b.node_or_null() != nullptr) ?
                                 SDFShapeType(b.node_or_null()->custom1) :
                                 SDFShapeType::Sphere;
  radius.available(sdf_uses_radius(shape));
  size.available(sdf_uses_size(shape));
  height.available(sdf_uses_height(shape));
  minor.available(sdf_uses_minor_radius(shape));
  roundness.available(sdf_uses_roundness(shape));
  top_r.available(sdf_uses_top_radius(shape));
  offset.available(sdf_uses_offset(shape));
  point_a.available(sdf_uses_point_a(shape));
  point_b.available(sdf_uses_point_b(shape));
  point_c.available(sdf_uses_point_c(shape));
  angle.available(sdf_uses_angle(shape));
  thickness.available(sdf_uses_thickness(shape));
  count.available(sdf_uses_count(shape));
  factor.available(sdf_uses_factor(shape));
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  ui::Layout &col = layout.column(true);
  col.prop(ptr, "shape_type", UI_ITEM_NONE, IFACE_("Shape"), ICON_NONE);
}

static void set_unlinked_float(bNode *node, const char *name, const float val)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(name));
  if (sock && !sock->is_logically_linked()) {
    sock->default_value_typed<bNodeSocketValueFloat>()->value = val;
  }
}

static void set_unlinked_vec3(bNode *node, const char *name, const float x, const float y, const float z)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(name));
  if (sock && !sock->is_logically_linked()) {
    float *v = sock->default_value_typed<bNodeSocketValueVector>()->value;
    v[0] = x;
    v[1] = y;
    v[2] = z;
  }
}

static void apply_shape_defaults(bNode *node, const SDFShapeType shape)
{
  /* Reset to clean baseline defaults, then tune per-shape so every shape is immediately visible
   * and well-proportioned on the [-1, 1]^2 canvas. */
  set_unlinked_float(node, "Radius", 0.45f);
  set_unlinked_vec3(node, "Size", 0.45f, 0.35f, 0.25f);
  set_unlinked_float(node, "Height", 0.6f);
  set_unlinked_float(node, "Minor Radius", 0.14f);
  set_unlinked_float(node, "Roundness", 0.08f);
  set_unlinked_float(node, "Top Radius", 0.18f);
  set_unlinked_float(node, "Offset", 0.0f);
  set_unlinked_vec3(node, "Point A", -0.45f, -0.25f, 0.0f);
  set_unlinked_vec3(node, "Point B", 0.45f, 0.25f, 0.0f);
  set_unlinked_vec3(node, "Point C", 0.0f, 0.5f, 0.0f);
  set_unlinked_float(node, "Angle", 1.047198f);
  set_unlinked_float(node, "Thickness", 0.1f);
  set_unlinked_float(node, "Count", 5.0f);
  set_unlinked_float(node, "Factor", 0.25f);

  switch (shape) {
    case SDFShapeType::CutSphere:
    case SDFShapeType::CutHollowSphere:
    case SDFShapeType::CutDisk2D:
      set_unlinked_float(node, "Radius", 0.5f);
      set_unlinked_float(node, "Height", 0.15f);
      set_unlinked_float(node, "Thickness", 0.08f);
      break;
    case SDFShapeType::DeathStar:
    case SDFShapeType::Moon2D:
      set_unlinked_float(node, "Radius", 0.5f);
      set_unlinked_float(node, "Minor Radius", 0.4f);
      set_unlinked_float(node, "Factor", 0.3f);
      break;
    case SDFShapeType::ChamferBox2D:
      set_unlinked_vec3(node, "Size", 0.5f, 0.35f, 0.25f);
      set_unlinked_float(node, "Factor", 0.12f);
      break;
    case SDFShapeType::Parallelogram2D:
      set_unlinked_vec3(node, "Size", 0.4f, 0.3f, 0.25f);
      set_unlinked_float(node, "Height", 0.35f);
      set_unlinked_float(node, "Factor", 0.2f);
      break;
    case SDFShapeType::Vesica2D:
      set_unlinked_float(node, "Radius", 0.55f);
      set_unlinked_float(node, "Factor", 0.28f);
      break;
    case SDFShapeType::Star2D:
      set_unlinked_float(node, "Radius", 0.55f);
      set_unlinked_float(node, "Count", 5.0f);
      set_unlinked_float(node, "Factor", 3.0f);
      break;
    case SDFShapeType::Cross2D:
      /* sdCross requires arm half-length >= 2 * arm half-width for exact interior SDF. */
      set_unlinked_vec3(node, "Size", 0.55f, 0.15f, 0.0f);
      set_unlinked_float(node, "Thickness", 0.0f);
      break;
    case SDFShapeType::Stairs2D:
      set_unlinked_vec3(node, "Size", 0.18f, 0.14f, 0.0f);
      set_unlinked_float(node, "Count", 5.0f);
      break;
    case SDFShapeType::RoundedCross2D:
      set_unlinked_float(node, "Height", 0.45f);
      break;
    case SDFShapeType::OrientedBox2D:
      set_unlinked_vec3(node, "Point A", -0.45f, -0.25f, 0.0f);
      set_unlinked_vec3(node, "Point B", 0.45f, 0.25f, 0.0f);
      set_unlinked_float(node, "Thickness", 0.2f);
      break;
    case SDFShapeType::Triangle2D:
      set_unlinked_vec3(node, "Point A", -0.5f, -0.35f, 0.0f);
      set_unlinked_vec3(node, "Point B", 0.5f, -0.35f, 0.0f);
      set_unlinked_vec3(node, "Point C", 0.0f, 0.5f, 0.0f);
      break;
    case SDFShapeType::Horseshoe2D:
      set_unlinked_float(node, "Radius", 0.45f);
      set_unlinked_vec3(node, "Size", 0.25f, 0.3f, 0.0f);
      set_unlinked_float(node, "Thickness", 0.08f);
      break;
    case SDFShapeType::Ring2D:
    case SDFShapeType::Arc2D:
      set_unlinked_float(node, "Radius", 0.5f);
      set_unlinked_float(node, "Thickness", 0.12f);
      break;
    default:
      break;
  }
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = NODE_SDF_SHAPE_SPHERE;
  node->custom2 = NODE_SDF_SHAPE_SPHERE + 1;
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  if (node->custom2 == 0) {
    /* Loaded from an older file: preserve user values, just sync tracker. */
    node->custom2 = node->custom1 + 1;
    return;
  }
  if (node->custom2 != node->custom1 + 1) {
    apply_shape_defaults(node, SDFShapeType(node->custom1));
    node->custom2 = node->custom1 + 1;
  }
}

using namespace blender::compositor;

class SDFShapeOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &vector = this->get_input("Vector"_ustr);
    if (!vector.is_single_value()) {
      return vector.domain();
    }
    return this->context().get_compositing_domain();
  }

  float read_float_sock(const char *name, const float fallback) const
  {
    const bNodeSocket *sock = bke::node_find_socket(this->node(), SOCK_IN, UString(name));
    if (sock == nullptr) {
      return fallback;
    }
    if (sock->is_available()) {
      return this->get_input(UString(name)).get_single_value_default<float>();
    }
    return sock->default_value_typed<bNodeSocketValueFloat>()->value;
  }

  blender::float3 read_vec_sock(const char *name, const blender::float3 &fallback) const
  {
    const bNodeSocket *sock = bke::node_find_socket(this->node(), SOCK_IN, UString(name));
    if (sock == nullptr) {
      return fallback;
    }
    if (sock->is_available()) {
      return this->get_input(UString(name)).get_single_value_default<blender::float3>();
    }
    const float *v = sock->default_value_typed<bNodeSocketValueVector>()->value;
    return blender::float3(v[0], v[1], v[2]);
  }

  SDFShapeParams read_params() const
  {
    SDFShapeParams p;
    p.radius = this->read_float_sock("Radius", 0.4f);
    const blender::float3 size = this->read_vec_sock("Size", blender::float3(0.4f, 0.3f, 0.25f));
    p.size = float3(size.x, size.y, size.z);
    p.height = this->read_float_sock("Height", 0.8f);
    p.minor_radius = this->read_float_sock("Minor Radius", 0.12f);
    p.roundness = this->read_float_sock("Roundness", 0.08f);
    p.top_radius = this->read_float_sock("Top Radius", 0.05f);
    p.offset = this->read_float_sock("Offset", 0.0f);
    const blender::float3 pa = this->read_vec_sock("Point A", blender::float3(-0.5f, 0.0f, 0.0f));
    const blender::float3 pb = this->read_vec_sock("Point B", blender::float3(0.5f, 0.0f, 0.0f));
    const blender::float3 pc = this->read_vec_sock("Point C", blender::float3(0.0f, 0.5f, 0.0f));
    p.point_a = float3(pa.x, pa.y, pa.z);
    p.point_b = float3(pb.x, pb.y, pb.z);
    p.point_c = float3(pc.x, pc.y, pc.z);
    p.angle = this->read_float_sock("Angle", 1.047198f);
    p.thickness = this->read_float_sock("Thickness", 0.1f);
    p.count = this->read_float_sock("Count", 5.0f);
    p.factor = this->read_float_sock("Factor", 3.0f);
    return p;
  }

  bool execute_gpu()
  {
    const Result &vector_in = this->get_input("Vector"_ustr);
    Result &dist_out = this->get_result("Distance"_ustr);

    const SDFShapeParams params = this->read_params();
    const int shape = this->node().custom1;
    const bool vector_is_single = vector_in.is_single_value();
    const blender::float3 vector_single = vector_in.get_single_value_default<blender::float3>();

    const Domain domain = this->compute_domain();
    const int2 size_px = domain.data_size;
    dist_out.allocate_texture(domain);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(dist_out.type(),
                                                                  dist_out.precision());

    const std::string key = "sdf_shape:" + std::to_string(vector_is_single ? 0 : 1) + ":" +
                            std::to_string(int(out_fmt));
    gpu::Shader *shader = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      std::string lib(datatoc_gpu_shader_material_sdf_shape_glsl_tmp,
                      datatoc_gpu_shader_material_sdf_shape_glsl_tmp_size);
      const size_t node_pos = lib.find("void node_sdf_shape(");
      if (node_pos != std::string::npos) {
        lib.resize(node_pos);
      }
      /* Strip #line directives and [[node]] markers if any. */
      std::string clean;
      clean.reserve(lib.size() + 1024);
      clean += "#define float2 vec2\n#define float3 vec3\n#define float4 vec4\n";
      size_t pos = 0;
      while (pos < lib.size()) {
        size_t eol = lib.find('\n', pos);
        if (eol == std::string::npos) {
          eol = lib.size();
        }
        StringRef line(lib.data() + pos, eol - pos);
        if (!line.startswith("#line") && !line.startswith("[[")) {
          clean.append(line.data(), line.size());
          clean.push_back('\n');
        }
        pos = eol + 1;
      }
      clean += "void main()\n{\n"
               "  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);\n"
               "  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }\n";
      if (vector_is_single) {
        clean += "  vec3 p = vec3(((float(texel.x) + 0.5) / float(out_size.x)) * 2.0 - 1.0,\n"
                 "                ((float(texel.y) + 0.5) / float(out_size.y)) * 2.0 - 1.0,\n"
                 "                vec_z);\n";
      }
      else {
        clean += "  vec3 p = texelFetch(vec_tx, texel, 0).xyz;\n";
      }
      clean += "  float d = evaluate_sdf_shape(p, p_params0.x, p_size.xyz, p_params0.y,\n"
               "                               p_params0.z, p_params0.w, p_params1.x, p_params1.y,\n"
               "                               p_pa.xyz, p_pb.xyz, p_pc.xyz, p_params1.z,\n"
               "                               p_params1.w, p_params2.x, p_params2.y, p_params2.z);\n"
               "  imageStore(out_img, texel, vec4(d, d, d, 1.0));\n}\n";

      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "out_size");
      info.push_constant(Type::float4_t, "p_params0");
      info.push_constant(Type::float4_t, "p_params1");
      info.push_constant(Type::float4_t, "p_params2");
      info.push_constant(Type::float4_t, "p_size");
      info.push_constant(Type::float4_t, "p_pa");
      info.push_constant(Type::float4_t, "p_pb");
      info.push_constant(Type::float4_t, "p_pc");
      if (vector_is_single) {
        info.push_constant(Type::float_t, "vec_z");
      }
      else {
        info.sampler(0, ImageType::Float2D, "vec_tx");
      }
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = clean;
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });
    if (!shader) {
      dist_out.reset();
      return false;
    }

    const float4 p0(params.radius, params.height, params.minor_radius, params.roundness);
    const float4 p1(params.top_radius, params.offset, params.angle, params.thickness);
    const float4 p2(params.count, params.factor, float(shape), 0.0f);
    const float4 ps(params.size.x, params.size.y, params.size.z, 0.0f);
    const float4 pa(params.point_a.x, params.point_a.y, params.point_a.z, 0.0f);
    const float4 pb(params.point_b.x, params.point_b.y, params.point_b.z, 0.0f);
    const float4 pc(params.point_c.x, params.point_c.y, params.point_c.z, 0.0f);

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "out_size", size_px);
    GPU_shader_uniform_4fv(shader, "p_params0", p0);
    GPU_shader_uniform_4fv(shader, "p_params1", p1);
    GPU_shader_uniform_4fv(shader, "p_params2", p2);
    GPU_shader_uniform_4fv(shader, "p_size", ps);
    GPU_shader_uniform_4fv(shader, "p_pa", pa);
    GPU_shader_uniform_4fv(shader, "p_pb", pb);
    GPU_shader_uniform_4fv(shader, "p_pc", pc);
    if (vector_is_single) {
      GPU_shader_uniform_1f(shader, "vec_z", vector_single.z);
    }
    else {
      vector_in.bind_as_texture(shader, "vec_tx");
    }
    dist_out.bind_as_image(shader, "out_img");
    compute_dispatch_threads_at_least(shader, size_px);
    dist_out.unbind_as_image();
    if (!vector_is_single) {
      vector_in.unbind_as_texture();
    }
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    if (this->context().use_gpu() && this->execute_gpu()) {
      return;
    }

    const Result &vector_in = this->get_input("Vector"_ustr);
    Result &dist_out = this->get_result("Distance"_ustr);

    const SDFShapeParams params = this->read_params();
    const int shape = this->node().custom1;

    Result vector_cpu_storage = this->context().create_result(ResultType::Float3);
    const Result *vector_cpu = &vector_in;
    const bool need_download = this->context().use_gpu() && !vector_in.is_single_value();
    if (need_download) {
      vector_cpu_storage = vector_in.download_to_cpu();
      vector_cpu = &vector_cpu_storage;
    }

    const Domain domain = this->compute_domain();
    Result dist_cpu = this->context().create_result(ResultType::Float);
    dist_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);

    const int2 size_px = domain.data_size;
    const bool vector_is_single = vector_in.is_single_value();
    const blender::float3 vector_single = vector_in.get_single_value_default<blender::float3>();

    parallel_for(size_px, [&](const int2 texel) {
      blender::float3 p;
      if (vector_is_single) {
        p.x = ((float(texel.x) + 0.5f) / float(size_px.x)) * 2.0f - 1.0f;
        p.y = ((float(texel.y) + 0.5f) / float(size_px.y)) * 2.0f - 1.0f;
        p.z = vector_single.z;
      }
      else {
        p = vector_cpu->load_pixel<blender::float3>(texel);
      }
      dist_cpu.store_pixel(
          texel, sdf_shape_distance(SDFShapeType(shape), to_sdf_float3(p), params));
    });

    if (this->context().use_gpu()) {
      Result dist_gpu = dist_cpu.upload_to_gpu(true);
      dist_out.share_data(dist_gpu);
      dist_gpu.reset();
    }
    else {
      dist_out.share_data(dist_cpu);
    }

    dist_cpu.reset();
    if (need_download) {
      vector_cpu_storage.reset();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SDFShapeOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeSDFShape"_ustr, IMG_NODE_SDF_SHAPE);
  ntype.ui_name = "SDF Shape";
  ntype.ui_description =
      "Inigo Quilez exact 2D/3D signed-distance primitives (Distance only)";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_layout;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_sdf_shape_cc
