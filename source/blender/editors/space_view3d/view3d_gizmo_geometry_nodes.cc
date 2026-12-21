/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spview3d
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <fmt/format.h>

#include "BKE_node_enum.hh"
#include "BLF_api.hh"
#include "ED_screen.hh"
#include "ED_undo.hh"
#include "ED_view3d.hh"
#include "GPU_immediate.hh"
#include "GPU_matrix.hh"
#include "DNA_theme_types.h"
#include "GPU_state.hh"
#include "NOD_inverse_eval_run.hh"
#include "NOD_menu_value.hh"
#include "UI_interface.hh"
#include "UI_interface_layout.hh"
/* Refresh formatted text after setting precision on raw-pointer number buttons. */
#include "../interface/interface_intern.hh"
#include "WM_api.hh"
#include "WM_types.hh"

#include "DNA_modifier_types.h"
#include "DNA_node_types.h"

#include "BKE_compute_context_cache.hh"
#include "BKE_context.hh"
#include "BKE_geometry_nodes_gizmos_transforms.hh"
#include "BKE_geometry_set.hh"
#include "BKE_geometry_set_instances.hh"
#include "BKE_instances.hh"
#include "BKE_main_invariants.hh"
#include "BKE_modifier.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_object.hh"

#include "BLI_math_base_safe.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_rotation_c.hh"

#include "RNA_access.hh"

#include "MOD_nodes.hh"

#include "NOD_eval_log.hh"
#include "NOD_geometry_nodes_gizmos.hh"

#include "UI_resources.hh"

#include "ED_gizmo_library.hh"
#include "ED_node.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "view3d_intern.hh"

namespace blender {

namespace ed::view3d::geometry_nodes_gizmos {
namespace eval_log = nodes::eval_log;
using eval_log::NodeTreeLog;

static bool gizmo_is_interacting(const wmGizmo &gizmo)
{
  return gizmo.interaction_data != nullptr;
}

static ThemeColorID get_gizmo_theme_color_id(const GeometryNodeGizmoColor color_id)
{
  switch (color_id) {
    case GEO_NODE_GIZMO_COLOR_PRIMARY:
      return TH_GIZMO_PRIMARY;
    case GEO_NODE_GIZMO_COLOR_SECONDARY:
      return TH_GIZMO_SECONDARY;
    case GEO_NODE_GIZMO_COLOR_X:
      return TH_AXIS_X;
    case GEO_NODE_GIZMO_COLOR_Y:
      return TH_AXIS_Y;
    case GEO_NODE_GIZMO_COLOR_Z:
      return TH_AXIS_Z;
  }
  return TH_GIZMO_PRIMARY;
}

static ThemeColorID get_axis_theme_color_id(const int axis)
{
  return std::array{TH_AXIS_X, TH_AXIS_Y, TH_AXIS_Z}[axis];
}

static void get_axis_gizmo_colors(const int axis, float *r_color, float *r_color_hi)
{
  const ThemeColorID theme_id = get_axis_theme_color_id(axis);
  ui::theme::get_color_3fv(theme_id, r_color);
  ui::theme::get_color_3fv(theme_id, r_color_hi);
  r_color[3] = 0.6f;
  r_color_hi[3] = 1.0f;
}

static void make_matrix_orthonormal_but_keep_z_axis(float4x4 &m)
{
  /* Without this, the gizmo may be skewed. */
  m.x_axis() = math::normalize(math::cross(m.y_axis(), m.z_axis()));
  m.y_axis() = math::normalize(math::cross(m.z_axis(), m.x_axis()));
  m.z_axis() = math::normalize(m.z_axis());
  BLI_assert(math::is_orthonormal(float3x3(m)));
}

static float4x4 matrix_from_position_and_up_direction(const float3 &position,
                                                      const float3 &direction,
                                                      const math::AxisSigned direction_axis)
{
  BLI_assert(math::is_unit_scale(direction));
  math::Quaternion rotation;
  const float3 base_direction = math::to_vector<float3>(direction_axis);
  rotation_between_vecs_to_quat(&rotation.w, base_direction, direction);
  float4x4 mat = math::from_rotation<float4x4>(rotation);
  mat.location() = position;
  return mat;
}

struct UpdateReport {
  bool missing_socket_logs = false;
  bool invalid_transform = false;
};

using ApplyChangeFn = std::function<void(
    UString socket_identifier, FunctionRef<void(bke::SocketValueVariant &value)> modify_value)>;

struct GizmosUpdateParams {
  const bContext &C;
  /* Transform of the object and geometry that the gizmo belongs to. */
  float4x4 parent_transform;
  const bNode &gizmo_node;
  NodeTreeLog &tree_log;
  UpdateReport &r_report;
  nodes::inverse_eval::ElemVariant elem;

  template<typename T> [[nodiscard]] bool get_input_value(const UString identifier, T &r_value)
  {
    const bNodeSocket &socket = *this->gizmo_node.input_by_identifier(identifier);
    const std::optional<T> value_opt = this->tree_log.find_primitive_socket_value<T>(socket);
    if (!value_opt) {
      return false;
    }
    r_value = *value_opt;
    return true;
  }
};

class NodeGizmos {
 public:
  /**
   * Should be called when the gizmo is modified. It encapsulates the complexity of handling
   * multi-input gizmo sockets and the backpropagation of the change through the node tree. Search
   * for `apply_change =` to find where this is set.
   */
  ApplyChangeFn apply_change;

  virtual ~NodeGizmos() = default;

  /**
   * Called after the initial construction to build the individual gizmos. The gizmos have to be
   * added to the given group.
   */
  virtual void create_gizmos(wmGizmoGroup &gzgroup) = 0;

  /** Update the styling, transforms and target property of the gizmos. */
  virtual void update(GizmosUpdateParams & /*params*/) {}

  /** Get a list of all owned gizmos. */
  virtual Vector<wmGizmo *> get_all_gizmos() = 0;

  void hide_all()
  {
    for (wmGizmo *gizmo : this->get_all_gizmos()) {
      WM_gizmo_set_flag(gizmo, WM_GIZMO_HIDDEN, true);
    }
  }

  void show_all()
  {
    for (wmGizmo *gizmo : this->get_all_gizmos()) {
      WM_gizmo_set_flag(gizmo, WM_GIZMO_HIDDEN, false);
    }
  }

  /** Returns true if any of the gizmos is currently interacted with. */
  bool is_any_interacting()
  {
    bool any_interacting = false;
    for (const wmGizmo *gizmo : this->get_all_gizmos()) {
      any_interacting |= gizmo_is_interacting(*gizmo);
    }
    return any_interacting;
  }
};

class LinearGizmo : public NodeGizmos {
 private:
  wmGizmo *gizmo_ = nullptr;

  struct EditData {
    /** An additional that has to be applied because the gizmo has been scaled. */
    float factor_from_transform = 1.0f;
    float current_value = 0.0f;
  } edit_data_;

 public:
  void create_gizmos(wmGizmoGroup &gzgroup) override
  {
    gizmo_ = WM_gizmo_new("GIZMO_GT_arrow_3d", &gzgroup, nullptr);
  }

  Vector<wmGizmo *> get_all_gizmos() override
  {
    return {gizmo_};
  }

  void update(GizmosUpdateParams &params) override
  {
    const auto &storage = *static_cast<const NodeGeometryLinearGizmo *>(params.gizmo_node.storage);
    const bool is_interacting = gizmo_is_interacting(*gizmo_);

    this->update_style(storage);

    if (is_interacting) {
      return;
    }
    if (!this->update_transform(params)) {
      return;
    }
    this->update_target_property();
  }

  void update_style(const NodeGeometryLinearGizmo &storage)
  {
    /* Make sure the enum values are in sync. */
    static_assert(int(GEO_NODE_LINEAR_GIZMO_DRAW_STYLE_ARROW) == int(ED_GIZMO_ARROW_STYLE_NORMAL));
    static_assert(int(GEO_NODE_LINEAR_GIZMO_DRAW_STYLE_BOX) == int(ED_GIZMO_ARROW_STYLE_BOX));
    static_assert(int(GEO_NODE_LINEAR_GIZMO_DRAW_STYLE_CROSS) == int(ED_GIZMO_ARROW_STYLE_CROSS));
    RNA_enum_set(gizmo_->ptr, "draw_style", storage.draw_style);

    WM_gizmo_set_line_width(gizmo_, 1.0f);

    const float length = (storage.draw_style == GEO_NODE_LINEAR_GIZMO_DRAW_STYLE_BOX) ? 0.8f :
                                                                                        1.0f;
    RNA_float_set(gizmo_->ptr, "length", length);

    const ThemeColorID color_theme_id = get_gizmo_theme_color_id(
        GeometryNodeGizmoColor(storage.color_id));
    ui::theme::get_color_3fv(color_theme_id, gizmo_->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gizmo_->color_hi);
  }

  bool update_transform(GizmosUpdateParams &params)
  {
    float3 position;
    float3 direction;
    if (!params.get_input_value("Position"_ustr, position) ||
        !params.get_input_value("Direction"_ustr, direction))
    {
      params.r_report.missing_socket_logs = true;
      return false;
    }
    direction = math::normalize(direction);
    if (math::is_zero(direction)) {
      params.r_report.invalid_transform = true;
      return false;
    }

    const float4x4 gizmo_base_transform = matrix_from_position_and_up_direction(
        position, direction, math::AxisSigned::Z_POS);

    float4x4 gizmo_transform = params.parent_transform * gizmo_base_transform;
    edit_data_.factor_from_transform = safe_divide(1.0f, math::length(gizmo_transform.z_axis()));
    make_matrix_orthonormal_but_keep_z_axis(gizmo_transform);
    copy_m4_m4(gizmo_->matrix_basis, gizmo_transform.ptr());
    return true;
  }

  void update_target_property()
  {
    /* Always reset to 0 when not interacting. */
    edit_data_.current_value = 0.0f;

    wmGizmoPropertyFnParams fn_params{};
    fn_params.user_data = this;
    fn_params.value_set_fn =
        [](const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, const void *value_ptr) {
          LinearGizmo &self = *static_cast<LinearGizmo *>(gz_prop->custom_func.user_data);
          const float new_gizmo_value = *static_cast<const float *>(value_ptr);
          self.edit_data_.current_value = new_gizmo_value;
          const float offset = new_gizmo_value * self.edit_data_.factor_from_transform;
          self.apply_change("Value"_ustr, [&](bke::SocketValueVariant &value_variant) {
            value_variant.ensure_type<float>() += offset;
          });
        };
    fn_params.value_get_fn =
        [](const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, void *value_ptr) {
          LinearGizmo &self = *static_cast<LinearGizmo *>(gz_prop->custom_func.user_data);
          *static_cast<float *>(value_ptr) = self.edit_data_.current_value;
        };
    WM_gizmo_target_property_def_func(gizmo_, "offset", &fn_params);
  }
};

class DialGizmo : public NodeGizmos {
 private:
  wmGizmo *gizmo_ = nullptr;

  struct EditData {
    bool is_negative_transform = false;
    float current_value = 0.0f;
  } edit_data_;

 public:
  void create_gizmos(wmGizmoGroup &gzgroup) override
  {
    gizmo_ = WM_gizmo_new("GIZMO_GT_dial_3d", &gzgroup, nullptr);
  }

  Vector<wmGizmo *> get_all_gizmos() override
  {
    return {gizmo_};
  }

  void update(GizmosUpdateParams &params) override
  {
    const auto &storage = *static_cast<const NodeGeometryDialGizmo *>(params.gizmo_node.storage);
    const bool is_interacting = gizmo_is_interacting(*gizmo_);

    this->update_style(storage, is_interacting);

    if (is_interacting) {
      return;
    }
    if (!this->update_transform(params)) {
      return;
    }
    this->update_target_property();
  }

  void update_style(const NodeGeometryDialGizmo &storage, const bool is_interacting)
  {
    WM_gizmo_set_flag(gizmo_, WM_GIZMO_DRAW_VALUE, true);
    WM_gizmo_set_line_width(gizmo_, 2.0f);
    RNA_boolean_set(gizmo_->ptr, "wrap_angle", false);

    int draw_options = RNA_enum_get(gizmo_->ptr, "draw_options");
    SET_FLAG_FROM_TEST(draw_options, is_interacting, ED_GIZMO_DIAL_DRAW_FLAG_ANGLE_VALUE);
    RNA_enum_set(gizmo_->ptr, "draw_options", draw_options);

    const ThemeColorID color_theme_id = get_gizmo_theme_color_id(
        GeometryNodeGizmoColor(storage.color_id));
    ui::theme::get_color_3fv(color_theme_id, gizmo_->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gizmo_->color_hi);
  }

  bool update_transform(GizmosUpdateParams &params)
  {
    float3 position;
    float3 up;
    bool screen_space;
    float radius;
    if (!params.get_input_value("Position"_ustr, position) ||
        !params.get_input_value("Up"_ustr, up) ||
        !params.get_input_value("Screen Space"_ustr, screen_space) ||
        !params.get_input_value("Radius"_ustr, radius))
    {
      params.r_report.missing_socket_logs = true;
      return false;
    }
    up = math::normalize(up);

    if (math::is_zero(up) || math::is_zero(radius)) {
      params.r_report.invalid_transform = true;
      return false;
    }

    const float4x4 gizmo_base_transform = matrix_from_position_and_up_direction(
        position, up, math::AxisSigned::Z_NEG);
    float4x4 gizmo_transform = params.parent_transform * gizmo_base_transform;
    edit_data_.is_negative_transform = math::determinant(gizmo_transform) < 0.0f;
    make_matrix_orthonormal_but_keep_z_axis(gizmo_transform);
    copy_m4_m4(gizmo_->matrix_basis, gizmo_transform.ptr());

    WM_gizmo_set_flag(gizmo_, WM_GIZMO_DRAW_NO_SCALE, !screen_space);
    float transform_scale = 1.0f;
    if (!screen_space) {
      /* We can't scale the dial gizmo non-uniformly, so just take the average of the scale in each
       * axis for now. */
      transform_scale = math::average(math::to_scale(params.parent_transform));
    }
    copy_m4_m4(gizmo_->matrix_offset,
               math::from_scale<float4x4>(float3(radius * transform_scale)).ptr());

    return true;
  }

  void update_target_property()
  {
    edit_data_.current_value = 0.0f;

    wmGizmoPropertyFnParams params{};
    params.user_data = this;
    params.value_set_fn =
        [](const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, const void *value_ptr) {
          DialGizmo &self = *static_cast<DialGizmo *>(gz_prop->custom_func.user_data);
          const float new_gizmo_value = *static_cast<const float *>(value_ptr);
          self.edit_data_.current_value = new_gizmo_value;
          float offset = new_gizmo_value;
          if (self.edit_data_.is_negative_transform) {
            offset = -offset;
          }
          self.apply_change("Value"_ustr, [&](bke::SocketValueVariant &value_variant) {
            value_variant.ensure_type<float>() += offset;
          });
        };
    params.value_get_fn = [](const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, void *value_ptr) {
      DialGizmo &self = *static_cast<DialGizmo *>(gz_prop->custom_func.user_data);
      *static_cast<float *>(value_ptr) = self.edit_data_.current_value;
    };
    WM_gizmo_target_property_def_func(gizmo_, "offset", &params);
  }
};

class TransformGizmos : public NodeGizmos {
 private:
  std::array<wmGizmo *, 3> translation_gizmos_ = {};
  std::array<wmGizmo *, 3> rotation_gizmos_ = {};
  std::array<wmGizmo *, 3> scale_gizmos_ = {};

  bool any_translation_visible_ = false;
  bool any_rotation_visible_ = false;
  bool any_scale_visible_ = false;

  int transform_orientation_ = V3D_ORIENT_GLOBAL;

  /**
   * Transformation of the object and potentially crazy-space transforms applied on top of the
   * gizmos.
   */
  float4x4 parent_transform_;

  struct EditData {
    float3 current_translation;
    float3 current_rotation;
    float3 current_scale;
  } edit_data_;

 public:
  void create_gizmos(wmGizmoGroup &gzgroup) override
  {
    /* Translation */
    for (const int axis : IndexRange(3)) {
      translation_gizmos_[axis] = WM_gizmo_new("GIZMO_GT_arrow_3d", &gzgroup, nullptr);
    }

    /* Rotation */
    for (const int axis : IndexRange(3)) {
      rotation_gizmos_[axis] = WM_gizmo_new("GIZMO_GT_dial_3d", &gzgroup, nullptr);
    }

    /* Scale */
    for (const int axis : IndexRange(3)) {
      scale_gizmos_[axis] = WM_gizmo_new("GIZMO_GT_arrow_3d", &gzgroup, nullptr);
    }
  }

  Vector<wmGizmo *> get_all_gizmos() override
  {
    Vector<wmGizmo *> gizmos;
    gizmos.extend(translation_gizmos_);
    gizmos.extend(rotation_gizmos_);
    gizmos.extend(scale_gizmos_);
    return gizmos;
  }

  void update(GizmosUpdateParams &params) override
  {
    const auto &storage = *static_cast<const NodeGeometryTransformGizmo *>(
        params.gizmo_node.storage);

    this->update_visibility(params, storage);
    this->update_translate_style();
    this->update_rotate_style();
    this->update_scale_style();

    float3 position;
    math::Quaternion rotation;
    if (!params.get_input_value("Position"_ustr, position) ||
        !params.get_input_value("Rotation"_ustr, rotation))
    {
      params.r_report.missing_socket_logs = true;
      return;
    }

    float4x4 base_transform_from_socket = math::from_rotation<float4x4>(rotation);
    base_transform_from_socket.location() = position;

    Scene &scene = *CTX_data_scene(&params.C);
    const TransformOrientationSlot &orientation_slot = scene.orientation_slots[0];
    transform_orientation_ = orientation_slot.type;

    parent_transform_ = params.parent_transform;

    this->update_translate_transform_and_target_property(params, base_transform_from_socket);
    this->update_rotate_transform_and_target_property(params, base_transform_from_socket);
    this->update_scale_transform_and_target_property(params, base_transform_from_socket);
  }

  void update_visibility(GizmosUpdateParams &params, const NodeGeometryTransformGizmo &storage)
  {
    any_translation_visible_ = false;
    any_rotation_visible_ = false;
    any_scale_visible_ = false;

    const auto &elem = std::get<nodes::inverse_eval::MatrixElem>(params.elem.elem);

    for (const int axis : IndexRange(3)) {
      const bool translation_used = (storage.flag &
                                     (GEO_NODE_TRANSFORM_GIZMO_USE_TRANSLATION_X << axis)) &&
                                    elem.translation;
      const bool rotation_used = (storage.flag &
                                  (GEO_NODE_TRANSFORM_GIZMO_USE_ROTATION_X << axis)) &&
                                 elem.rotation;
      const bool scale_used = (storage.flag & (GEO_NODE_TRANSFORM_GIZMO_USE_SCALE_X << axis)) &&
                              elem.scale;

      WM_gizmo_set_flag(translation_gizmos_[axis], WM_GIZMO_HIDDEN, !translation_used);
      WM_gizmo_set_flag(rotation_gizmos_[axis], WM_GIZMO_HIDDEN, !rotation_used);
      WM_gizmo_set_flag(scale_gizmos_[axis], WM_GIZMO_HIDDEN, !scale_used);

      any_translation_visible_ |= translation_used;
      any_rotation_visible_ |= rotation_used;
      any_scale_visible_ |= scale_used;
    }
  }

  void update_translate_style()
  {
    for (const int axis : IndexRange(3)) {
      wmGizmo *gizmo = translation_gizmos_[axis];
      get_axis_gizmo_colors(axis, gizmo->color, gizmo->color_hi);
      WM_gizmo_set_line_width(gizmo, 2.0f);

      float start = 0.0f;
      float length = 1.0f;
      if (any_rotation_visible_) {
        start = 1.125;
        length = 0.0f;
      }
      else if (any_scale_visible_) {
        start = 1.0f;
        length = 0.0f;
      }

      unit_m4(gizmo->matrix_offset);
      gizmo->matrix_offset[3][2] = start;
      RNA_float_set(gizmo->ptr, "length", length);
      WM_gizmo_set_flag(gizmo, WM_GIZMO_DRAW_OFFSET_SCALE, true);
    }
  }

  void update_rotate_style()
  {
    for (const int axis : IndexRange(3)) {
      wmGizmo *gizmo = rotation_gizmos_[axis];
      get_axis_gizmo_colors(axis, gizmo->color, gizmo->color_hi);

      const bool is_interacting = gizmo_is_interacting(*gizmo);
      int draw_options = RNA_enum_get(gizmo->ptr, "draw_options");
      /* The clipping currently looks a bit weird without the white circle around the gizmo.
       * However, without clipping it looks also very confusing sometimes. */
      draw_options |= ED_GIZMO_DIAL_DRAW_FLAG_CLIP;
      SET_FLAG_FROM_TEST(draw_options, is_interacting, ED_GIZMO_DIAL_DRAW_FLAG_ANGLE_VALUE);
      RNA_enum_set(gizmo->ptr, "draw_options", draw_options);

      WM_gizmo_set_flag(gizmo, WM_GIZMO_DRAW_VALUE, true);
      WM_gizmo_set_line_width(gizmo, 3.0f);
      RNA_boolean_set(gizmo->ptr, "wrap_angle", false);
    }
  }

  void update_scale_style()
  {
    for (const int axis : IndexRange(3)) {
      wmGizmo *gizmo = scale_gizmos_[axis];
      get_axis_gizmo_colors(axis, gizmo->color, gizmo->color_hi);
      RNA_enum_set(gizmo->ptr, "draw_style", ED_GIZMO_ARROW_STYLE_BOX);

      const float length = (any_translation_visible_ || any_rotation_visible_) ? 0.775f : 1.0f;
      RNA_float_set(gizmo->ptr, "length", length);

      WM_gizmo_set_line_width(gizmo, 2.0f);
    }
  }

  void update_translate_transform_and_target_property(GizmosUpdateParams &params,
                                                      const float4x4 &base_transform_from_socket)
  {
    for (const int axis_i : IndexRange(3)) {
      const math::Axis axis = math::Axis::from_int(axis_i);
      wmGizmo *gizmo = translation_gizmos_[axis_i];
      if (gizmo_is_interacting(*gizmo)) {
        continue;
      }

      const float4x4 gizmo_transform = get_axis_gizmo_matrix_basis(
          axis, base_transform_from_socket, params);
      copy_m4_m4(gizmo->matrix_basis, gizmo_transform.ptr());

      edit_data_.current_translation[axis_i] = 0.0f;

      wmGizmoPropertyFnParams params{};
      params.user_data = this;
      params.value_set_fn = [](const wmGizmo *gz,
                               wmGizmoProperty *gz_prop,
                               const void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.translation_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        const float new_gizmo_value = *static_cast<const float *>(value_ptr);
        self.edit_data_.current_translation[axis_i] = new_gizmo_value;
        float3 translation{};
        translation[axis_i] = new_gizmo_value;
        self.apply_change("Value"_ustr, [&](bke::SocketValueVariant &value_variant) {
          float4x4 &value = value_variant.ensure_type<float4x4>();
          const float3x3 orientation = float3x3(value);
          float3 offset{};
          if (self.transform_orientation_ == V3D_ORIENT_GLOBAL) {
            offset = math::transform_direction(math::invert(self.parent_transform_), translation);
          }
          else {
            const float factor = safe_divide(
                1.0f, math::length((self.parent_transform_.view<3, 3>() * orientation)[axis_i]));
            offset = math::transform_direction(orientation, translation) * factor;
          }
          value.location() += offset;
        });
      };
      params.value_get_fn = [](const wmGizmo *gz, wmGizmoProperty *gz_prop, void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.translation_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        *static_cast<float *>(value_ptr) = self.edit_data_.current_translation[axis_i];
      };
      WM_gizmo_target_property_def_func(gizmo, "offset", &params);
    }
  }

  void update_rotate_transform_and_target_property(GizmosUpdateParams &params,
                                                   const float4x4 &base_transform_from_socket)
  {
    for (const int axis_i : IndexRange(3)) {
      const math::Axis axis = math::Axis::from_int(axis_i);
      wmGizmo *gizmo = rotation_gizmos_[axis_i];
      if (gizmo_is_interacting(*gizmo)) {
        continue;
      }

      const float4x4 gizmo_transform = get_axis_gizmo_matrix_basis(
          axis, base_transform_from_socket, params);
      copy_m4_m4(gizmo->matrix_basis, gizmo_transform.ptr());

      edit_data_.current_rotation[axis_i] = 0.0f;

      wmGizmoPropertyFnParams params{};
      params.user_data = this;
      params.value_set_fn = [](const wmGizmo *gz,
                               wmGizmoProperty *gz_prop,
                               const void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.rotation_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        const math::Axis axis = math::Axis::from_int(axis_i);
        const float new_gizmo_value = *static_cast<const float *>(value_ptr);
        self.edit_data_.current_rotation[axis_i] = new_gizmo_value;
        self.apply_change("Value"_ustr, [&](bke::SocketValueVariant &value_variant) {
          float4x4 &value = value_variant.ensure_type<float4x4>();
          float3 local_rotation_axis;
          if (self.transform_orientation_ == V3D_ORIENT_GLOBAL) {
            local_rotation_axis = math::normalize(math::transform_direction(
                math::invert(float3x3(self.parent_transform_)), math::to_vector<float3>(axis)));
          }
          else {
            local_rotation_axis = math::normalize(float3(value[axis_i]));
          }
          float3x3 rotation_matrix;
          rotation_matrix = math::from_rotation<float3x3>(
              math::AxisAngle(local_rotation_axis, -new_gizmo_value));
          value.view<3, 3>() = rotation_matrix * value.view<3, 3>();
        });
      };
      params.value_get_fn = [](const wmGizmo *gz, wmGizmoProperty *gz_prop, void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.rotation_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        *static_cast<float *>(value_ptr) = self.edit_data_.current_rotation[axis_i];
      };
      WM_gizmo_target_property_def_func(gizmo, "offset", &params);
    }
  }

  void update_scale_transform_and_target_property(GizmosUpdateParams &params,
                                                  const float4x4 &base_transform_from_socket)
  {
    for (const int axis_i : IndexRange(3)) {
      const math::Axis axis = math::Axis::from_int(axis_i);
      wmGizmo *gizmo = scale_gizmos_[axis_i];
      if (gizmo_is_interacting(*gizmo)) {
        continue;
      }

      const float4x4 gizmo_transform = get_axis_gizmo_matrix_basis(
          axis, base_transform_from_socket, params);
      copy_m4_m4(gizmo->matrix_basis, gizmo_transform.ptr());

      edit_data_.current_scale[axis_i] = 0.0f;

      wmGizmoPropertyFnParams params{};
      params.user_data = this;
      params.value_set_fn = [](const wmGizmo *gz,
                               wmGizmoProperty *gz_prop,
                               const void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.scale_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        const math::Axis axis = math::Axis::from_int(axis_i);
        const float new_gizmo_value = *static_cast<const float *>(value_ptr);
        self.edit_data_.current_scale[axis_i] = new_gizmo_value;
        float3 scale{1.0f, 1.0f, 1.0f};
        scale[axis_i] += new_gizmo_value;
        self.apply_change("Value"_ustr, [&](bke::SocketValueVariant &value_variant) {
          float4x4 &value = value_variant.ensure_type<float4x4>();
          float3 local_scale_axis;
          if (self.transform_orientation_ == V3D_ORIENT_GLOBAL) {
            local_scale_axis = math::normalize(math::transform_direction(
                math::invert(float3x3(self.parent_transform_)), math::to_vector<float3>(axis)));
          }
          else {
            local_scale_axis = math::normalize(float3(value[axis_i]));
          }
          const float3x3 rotation_matrix = math::from_rotation<float3x3>(
              math::AxisAngle(local_scale_axis, math::to_vector<float3>(axis)));
          const float3x3 scaled = math::invert(rotation_matrix) *
                                  math::from_scale<float3x3>(scale) * rotation_matrix *
                                  value.view<3, 3>();

          /* Apply only the new column lengths to the original directions to avoid
           * rotation drift when repeatedly applying the scale transform, see #155866. */
          for (int i = 0; i < 3; i++) {
            const float3 col = float3(value[i]);
            const float len_sq = math::length_squared(col);
            if (len_sq > math::square(1e-6f)) {
              const float len = math::sqrt(len_sq);
              value[i] = float4(col * (math::length(float3(scaled[i])) / len), 0.0f);
            }
          }
        });
      };
      params.value_get_fn = [](const wmGizmo *gz, wmGizmoProperty *gz_prop, void *value_ptr) {
        TransformGizmos &self = *static_cast<TransformGizmos *>(gz_prop->custom_func.user_data);
        const int axis_i = Span(self.scale_gizmos_).first_index(const_cast<wmGizmo *>(gz));
        *static_cast<float *>(value_ptr) = self.edit_data_.current_scale[axis_i];
      };
      WM_gizmo_target_property_def_func(gizmo, "offset", &params);
    }
  }

  float4x4 get_axis_gizmo_matrix_basis(const math::Axis axis,
                                       const float4x4 &base_transform_from_socket,
                                       const GizmosUpdateParams &params) const
  {
    float4x4 gizmo_transform;
    const float3 global_location =
        (params.parent_transform * base_transform_from_socket).location();
    const float3 axis_direction = math::to_vector<float3>(axis);
    float3 global_direction{};
    if (transform_orientation_ == V3D_ORIENT_GLOBAL) {
      global_direction = axis_direction;
    }
    else {
      global_direction = math::transform_direction(params.parent_transform.view<3, 3>() *
                                                       base_transform_from_socket.view<3, 3>(),
                                                   axis_direction);
    }
    global_direction = math::normalize(global_direction);
    gizmo_transform.location() = global_location;
    return matrix_from_position_and_up_direction(
        global_location, global_direction, math::AxisSigned::Z_POS);
  }
};

/** Uniquely identifies a gizmo node. */
struct GeoNodesObjectGizmoID {
  const Object *object_orig;
  bke::NodeGizmoID gizmo_id;

  friend bool operator==(const GeoNodesObjectGizmoID &a, const GeoNodesObjectGizmoID &b) = default;

  uint64_t hash() const
  {
    return get_default_hash(this->object_orig, this->gizmo_id);
  }
};

/* Controls are drawn in region coordinates. In 3D mode project from local
 * geometry for display and intersect the mouse ray in the same space for
 * editing. */
class ControlGizmo;
struct ControlWidget {
  wmGizmo gizmo;
  ControlGizmo *owner;
};

class ControlGizmo : public NodeGizmos {
 public:
  wmGizmo *widget = nullptr;
  int kind = 0, type = 0;
  bool screen = true, reset = true, mixed = false;
  std::string label, disabled_reason;
  double value = 0, low = 0, high = 1, step = 0;
  float2 xy = float2(0);
  float3 origin, axis_x, axis_y;
  float size = 0;
  float2 center, end, handle;
  float height = 0, width = 0;
  std::array<float2, 128> rim;
  bool number_mode = false;
  Vector<bke::RuntimeNodeEnumItem> items;
  double previous = 0, raw = 0;
  std::shared_ptr<int> lifetime = std::make_shared<int>(0);

  void create_gizmos(wmGizmoGroup &group) override
  {
    widget = WM_gizmo_new("VIEW3D_GT_geometry_control", &group, nullptr);
    reinterpret_cast<ControlWidget *>(widget)->owner = this;
    widget->flag |= WM_GIZMO_DRAW_MODAL;
  }

  Vector<wmGizmo *> get_all_gizmos() override
  {
    return {widget};
  }

  bool read_values(GizmosUpdateParams &p)
  {
    const bNodeSocket &socket = p.gizmo_node.input_socket(0);
    bool found = false;
    mixed = false;
    items.clear();
    const bke::RuntimeNodeEnumItems *definition = nullptr;
    for (const bNodeLink *link : socket.directly_linked_links()) {
      if (!link->is_used() || link->fromnode->is_dangling_reroute()) {
        continue;
      }
      const bNodeSocket &from = *link->fromsock;
      const auto source = nodes::inverse_eval::get_logged_socket_value(p.tree_log, from);
      if (!source) {
        return false;
      }
      const auto converted =
          nodes::inverse_eval::convert_single_socket_value(from, socket, *source);
      if (!converted) {
        return false;
      }
      double number = 0;
      float2 vector(0);
      switch (type) {
        case SOCK_FLOAT:
          number = converted->copy_as<float>();
          break;
        case SOCK_INT:
          number = converted->copy_as<int>();
          break;
        case SOCK_BOOLEAN:
          number = converted->copy_as<bool>();
          break;
        case SOCK_VECTOR:
          vector = converted->copy_as<float3>().xy();
          break;
        case SOCK_MENU: {
          const auto menu = converted->copy_as<nodes::MenuValue>();
          const auto *data = from.default_value_typed<bNodeSocketValueMenu>();
          if (menu.multi_selection ||
              (data && (data->runtime_flag & bke::NODE_MENU_MULTI_SELECTION)))
          {
            disabled_reason = "Single selection required";
            return false;
          }
          if (!data || data->has_conflict() || !data->enum_items ||
              (definition && definition != data->enum_items))
          {
            disabled_reason = "Missing or conflicting menu";
            return false;
          }
          definition = data->enum_items;
          number = menu.value;
          break;
        }
        default:
          return false;
      }
      if (!std::isfinite(number) || !std::isfinite(vector.x) || !std::isfinite(vector.y)) {
        return false;
      }
      if (found) {
        mixed |= value != number || xy != vector;
      }
      else {
        value = number;
        xy = vector;
        found = true;
      }
    }
    if (definition) {
      items = definition->items;
      if (items.is_empty()) {
        return false;
      }
    }
    return found;
  }

  bool configure(GizmosUpdateParams &p)
  {
    const auto &data = *static_cast<const NodeGeometryControlGizmo *>(p.gizmo_node.storage);
    kind = p.gizmo_node.type_legacy;
    type = data.data_type;
    screen = data.space == 0;
    reset = data.flag & 1;
    const bool slider = kind == GEO_NODE_GIZMO_SLIDER;
    const bool stick = kind == GEO_NODE_GIZMO_JOYSTICK;
    WM_gizmo_set_flag(widget, WM_GIZMO_NEEDS_UNDO, slider || stick || type == SOCK_BOOLEAN);
    ui::theme::get_color_3fv(get_gizmo_theme_color_id(data.color_id), widget->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, widget->color_hi);
    disabled_reason.clear();
    /* Strings have a dedicated bounded log, unlike numeric primitive values. */
    const auto *label_log = dynamic_cast<const eval_log::StringLog *>(
        p.tree_log.find_socket_value_log(*p.gizmo_node.input_by_identifier("Label"_ustr)));
    label = label_log ? std::string(label_log->value) : std::string();
    if ((!read_values(p) && disabled_reason.empty()) ||
        !p.get_input_value(screen ? "Screen Position"_ustr : "Position"_ustr, origin) ||
        !p.get_input_value(screen ? "Pixels"_ustr : "Distance"_ustr, size) || !(size > 0) ||
        !std::isfinite(size))
    {
      return false;
    }
    number_mode = slider && p.gizmo_node.custom1 == 1;
    if (number_mode) {
      low = type == SOCK_INT ? double(INT_MIN) : -double(FLT_MAX);
      high = type == SOCK_INT ? double(INT_MAX) : double(FLT_MAX);
      if (type == SOCK_INT) {
        int increment;
        if (!p.get_input_value("Step"_ustr, increment)) {
          return false;
        }
        step = std::max(1, increment);
      }
      else {
        float increment;
        if (!p.get_input_value("Step"_ustr, increment) || !std::isfinite(increment)) {
          return false;
        }
        step = std::max(0.0f, increment);
      }
    }
    else if (slider) {
      auto range = [&](auto number) {
        auto a = number, b = number, c = number;
        if (!p.get_input_value("Min"_ustr, a) || !p.get_input_value("Max"_ustr, b) ||
            (slider && !p.get_input_value("Step"_ustr, c)))
        {
          return false;
        }
        low = a;
        high = b;
        step = c;
        return std::isfinite(low) && std::isfinite(high) && std::isfinite(step) && step >= 0 &&
               low <= high;
      };
      if (!(type == SOCK_INT ? range(0) : range(0.0f))) {
        return false;
      }
    }
    axis_x = float3(1, 0, 0);
    axis_y = float3(0, 1, 0);
    if (!std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z)) {
      return false;
    }
    if (screen) {
      float angle = 0;
      if (slider && !number_mode && !p.get_input_value("Angle"_ustr, angle)) {
        return false;
      }
      axis_x = float3(std::cos(angle), std::sin(angle), 0);
    }
    else {
      if (slider && !number_mode) {
        if (!p.get_input_value("Direction"_ustr, axis_x)) {
          return false;
        }
        axis_x = math::normalize(axis_x);
      }
      if (stick) {
        math::Quaternion rotation;
        if (!p.get_input_value("Rotation"_ustr, rotation)) {
          return false;
        }
        axis_x = math::transform_point(rotation, axis_x);
        axis_y = math::transform_point(rotation, axis_y);
      }
      if (stick && math::determinant(float3x3(p.parent_transform)) == 0.0f) {
        return false;
      }
      origin = math::transform_point(p.parent_transform, origin);
      axis_x = math::transform_direction(p.parent_transform, axis_x);
      axis_y = math::transform_direction(p.parent_transform, axis_y);
    }
    return true;
  }

  void update(GizmosUpdateParams &p) override
  {
    if (!gizmo_is_interacting(*widget)) {
      p.r_report.invalid_transform = !configure(p);
    }
  }

  std::string caption() const
  {
    std::string text = label.empty() ? "" : label + "  ";
    if (!disabled_reason.empty()) {
      return text + disabled_reason;
    }
    if (mixed) {
      return text + "—";
    }
    if (type == SOCK_VECTOR) {
      return text + fmt::format("({:.2f}, {:.2f})", xy.x, xy.y);
    }
    if (type == SOCK_BOOLEAN) {
      return label.empty() ? "Toggle" : label;
    }
    if (type == SOCK_MENU) {
      for (const auto &item : items) {
        if (item.identifier == value) {
          return text + item.name;
        }
      }
      return text + "?";
    }
    return text + (type == SOCK_INT ? std::to_string(int(value)) : fmt::format("{:.6g}", value));
  }

  bool layout(const ARegion *region)
  {
    const float scale = UI_SCALE_FAC;
    auto point = [&](const float2 uv, float2 &result) {
      if (screen) {
        center = float2(std::clamp(origin.x, 0.0f, 1.0f) * region->winx,
                        std::clamp(origin.y, 0.0f, 1.0f) * region->winy);
        result = center + (axis_x.xy() * uv.x + axis_y.xy() * uv.y) * (scale * size);
      }
      else {
        const float3 world = origin + (axis_x * uv.x + axis_y * uv.y) * size;
        if (ED_view3d_project_float_global(region, world, result, V3D_PROJ_TEST_CLIP_NEAR) !=
            V3D_PROJ_RET_OK)
        {
          return false;
        }
      }
      return std::isfinite(result.x) && std::isfinite(result.y);
    };
    if (!point(float2(0), center) || !point(float2(1, 0), end)) {
      return false;
    }
    const float length = math::distance(end, center);
    if (number_mode) {
      if (!screen) {
        float2 top;
        if (!point(float2(0, 1), top)) {
          return false;
        }
        end = center + float2(std::max(length, math::distance(top, center)), 0);
      }
      return true;
    }
    if (kind == GEO_NODE_GIZMO_SLIDER) {
      const double t = high > low ? std::clamp((value - low) / (high - low), 0.0, 1.0) : 0;
      return length > 2 && point(float2(float(t), 0), handle);
    }
    if (kind == GEO_NODE_GIZMO_TOGGLE) {
      float2 top;
      if (!point(float2(0, 1), top)) {
        return false;
      }
      height = std::max(length, math::distance(top, center));
      if (height < 2) {
        return false;
      }
      height = std::max(height, 20 * scale);
      width = std::max(height * 7.2f, BLF_width(font(), caption()) + height * 1.5f);
      return true;
    }
    for (int i = 0; !screen && i < 128; i++) {
      const float a = i * (2.0f * float(M_PI) / 128);
      if (!point(float2(std::cos(a), std::sin(a)), rim[i])) {
        return false;
      }
    }
    return point(xy / std::max(1.0f, math::length(xy)), handle);
  }

  BLFStyle font() const
  {
    BLFStyle style = BLF_default_style();
    style.size = 13.0f * UI_SCALE_FAC;
    return style;
  }

  bool coordinates(const ARegion *region, const float2 mouse, float2 &uv) const
  {
    if (screen) {
      const float2 d = (mouse - center) / (size * UI_SCALE_FAC);
      uv = float2(math::dot(d, axis_x.xy()), d.y);
    }
    else {
      float3 start, ray;
      ED_view3d_win_to_ray(region, mouse, start, ray);
      const float3 d = start - origin;
      if (kind == GEO_NODE_GIZMO_SLIDER) {
        const float3 side = axis_x - ray * math::dot(axis_x, ray);
        const float denom = math::dot(side, side);
        if (denom <= 1e-8f * math::dot(axis_x, axis_x)) {
          return false;
        }
        uv = float2(math::dot(d, side) / (denom * size), 0);
      }
      else {
        const float3 normal = math::cross(axis_x, axis_y);
        const float denom = math::dot(normal, ray);
        if (std::abs(denom) <= 1e-6f * math::length(normal)) {
          return false;
        }
        const float3 delta = d - ray * (math::dot(normal, d) / denom);
        uv = float2(math::dot(math::cross(delta, axis_y), normal),
                    math::dot(math::cross(axis_x, delta), normal)) /
             (size * math::dot(normal, normal));
      }
    }
    return std::isfinite(uv.x) && std::isfinite(uv.y);
  }

  bool hit(const ARegion *region, const float2 mouse)
  {
    if (!disabled_reason.empty() || !layout(region)) {
      return false;
    }
    const float2 delta = mouse - center;
    if (uses_button()) {
      return false;
    }
    float2 uv;
    if (!coordinates(region, mouse, uv)) {
      return false;
    }
    if (kind == GEO_NODE_GIZMO_JOYSTICK) {
      return math::length(uv) <= 1.0f;
    }
    const float2 track = end - center;
    const float t = std::clamp(math::dot(delta, track) / math::dot(track, track), 0.0f, 1.0f);
    return high > low && math::length(delta - track * t) <= 10 * UI_SCALE_FAC;
  }

  void draw_projected_pad(float4 face, float4 edge, float scale) const
  {
    const GPUBlend old_blend = GPU_blend_get();
    GPU_blend(GPU_BLEND_ALPHA);
    GPUVertFormat *format = immVertexFormat();
    const uint pos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    const uint color = GPU_vertformat_attr_add(format, "color", gpu::VertAttrType::SFLOAT_32_32_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_SMOOTH_COLOR);
    auto vertex = [&](float2 p, float4 c) {
      immAttr4fv(color, c);
      immVertex2fv(pos, p);
    };
    constexpr int count = 128;
    const float4 transparent(edge.x, edge.y, edge.z, 0);
    /* Feather both sides of the projected rim in region pixels. */
    immBegin(GPU_PRIM_TRIS, count * 21);
    for (int i = 0; i < count; i++) {
      const float2 a = rim[i], b = rim[(i + 1) % count];
      const float2 na = math::normalize(a - center), nb = math::normalize(b - center);
      const float stroke = std::min(scale, math::distance(a, center) * 0.25f);
      vertex(center, face);
      vertex(a - na * (stroke + 0.6f), face);
      vertex(b - nb * (stroke + 0.6f), face);
      auto band = [&](float p, float q, float4 x, float4 y) {
        vertex(a + na * p, x); vertex(b + nb * p, x); vertex(a + na * q, y);
        vertex(b + nb * p, x); vertex(b + nb * q, y); vertex(a + na * q, y);
      };
      band(-stroke - 0.6f, -stroke, face, edge);
      band(-stroke, 0, edge, edge);
      band(0, 1, edge, transparent);
    }
    immEnd();
    immUnbindProgram();
    GPU_blend(old_blend);
  }

  bool uses_button() const
  {
    return kind == GEO_NODE_GIZMO_TOGGLE || number_mode;
  }

  /* Keep raw button pointers valid until the last UI block or delayed event is freed. */
  struct ButtonData {
    float real = 0;
    int integer = 0;
    std::weak_ptr<int> alive;
    ControlGizmo *owner = nullptr;
    ApplyChangeFn original;
    double start = 0;
    bool restore_mixed = false;
  };
  std::shared_ptr<ButtonData> buffer = std::make_shared<ButtonData>();

  void draw_button(const bContext *C)
  {
    const bool slider = kind == GEO_NODE_GIZMO_SLIDER;
    const float scale = UI_SCALE_FAC;
    const int h = slider ? int(UI_UNIT_Y) : int(std::clamp(height, 18 * scale, 36 * scale));
    const int w = int(std::clamp(slider ? math::distance(center, end) : width,
                                  72.0f * scale, 16000.0f));
    const int x = int(std::round(center.x)) - (slider || screen ? 0 : w / 2);
    const int y = int(std::round(center.y)) - h / 2;
    ARegion *region = CTX_wm_region(C);
    if (x + w < 0 || x >= region->winx || y + h < 0 || y >= region->winy) {
      return;
    }
    auto data = buffer;
    data->owner = this;
    data->alive = lifetime;
    if (!data->original) {
      data->real = float(value);
      data->integer = type == SOCK_FLOAT ? 0 : int(value);
    }
    ui::Block *block = ui::block_begin(C, region,
        fmt::format("GNControl_{}_{}_{}", fmt::ptr(this), type, number_mode),
        ui::EmbossType::Emboss);
    ui::Button *but;
    if (type == SOCK_MENU) {
      but = ui::uiDefMenuBut(block, [](bContext *, ui::Layout *layout, void *arg) {
        auto &state = *static_cast<ButtonData *>(arg);
        if (!state.alive.expired()) {
          state.owner->menu_items(*layout);
        }
      }, data.get(), caption(), x, y, w, h, "");
      ui::button_type_set_menu_from_pulldown(but);
      ui::button_func_set(but, [data](bContext &) {});
      ui::button_flag_disable(but, ui::BUT_UNDO);
    }
    else {
      if (type == SOCK_BOOLEAN) {
        but = ui::uiDefButV(block, ui::ButtonType::Toggle,
                            label.empty() ? (value ? "On" : "Off") : label,
                            x, y, w, h, &data->integer, 0, 1, "");
      }
      else {
        const auto style = ui::ButtonType::Num;
        const std::string name = label.empty() ? "" : label + ":";
        auto add = [&](auto *ptr) {
          return ui::uiDefButV(block, style, name, x, y, w, h, ptr, float(low), float(high), "");
        };
        but = type == SOCK_FLOAT ? add(&data->real) : add(&data->integer);
        const float increment = type == SOCK_FLOAT ?
            (step > 0 ? float(step / UI_PRECISION_FLOAT_SCALE) : 1.0f) : float(std::max(1.0, step));
        ui::button_number_step_size_set(but, increment);
        ui::button_number_precision_set(but, 3);
        ui::button_update(but);

        ui::BlockInteraction_CallbackData interaction{};
        interaction.arg1 = data.get();
        interaction.begin_fn = [](bContext *, const ui::BlockInteraction_Params *, void *arg) -> void * {
          auto &state = *static_cast<ButtonData *>(arg);
          if (state.alive.expired()) {
            return nullptr;
          }
          state.original = state.owner->apply_change;
          state.start = state.owner->value;
          state.restore_mixed = state.owner->mixed;
          return MEM_new<std::shared_ptr<ButtonData>>(__func__, state.owner->buffer);
        };
        interaction.update_fn = [](bContext *, const ui::BlockInteraction_Params *, void *, void *) {};
        interaction.end_fn = [](bContext *, const ui::BlockInteraction_Params *, void *, void *user) {
          if (user) {
            auto *held = static_cast<std::shared_ptr<ButtonData> *>(user);
            (*held)->original = {};
            MEM_delete(held);
          }
        };
        ui::block_interaction_set(block, &interaction);
      }
      ui::button_flag_enable(but, ui::BUT_UNDO);
      ui::button_func_set(but, [data, socket_type = type](bContext &) {
        if (data->alive.expired() || data->owner->type != socket_type) {
          return;
        }
        auto &self = *data->owner;
        const double input = socket_type == SOCK_FLOAT ? double(data->real) : double(data->integer);
        if (!std::isfinite(input)) {
          return;
        }
        if (data->original && input == data->start && data->restore_mixed) {
          data->original("Value"_ustr, [](bke::SocketValueVariant &) {});
          return;
        }
        self.value = input;
        self.commit();
      });
    }
    if (mixed) {
      ui::button_flag_enable(but, ui::BUT_INDETERMINATE);
    }
    if (!disabled_reason.empty()) {
      ui::button_disable(but, nullptr);
    }
    ui::block_end(C, block);
    ui::block_draw(C, block);
  }

  void draw_track(const ARegion *region) const
  {
    const float scale = UI_SCALE_FAC;
    const float2 delta = end - center;
    const float length = math::length(delta);
    const float2 direction = delta / length;
    const float2 normal(direction.y, -direction.x);
    const bool active = widget->state & (WM_GIZMO_STATE_HIGHLIGHT | WM_GIZMO_STATE_MODAL);
    const auto &colors = ui::theme::theme_get()->tui.wcol_numslider;
    auto rgba = [](const unsigned char c[4], float a) {
      return float4(c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, a);
    };
    const float4 text = rgba(colors.text, 1);
    const float4 accent = rgba(colors.item, 1);
    const int budget = std::clamp(int(std::min(1000.0f, length / (6 * scale))), 2, 100);
    const double span = high - low;
    const double unit = type == SOCK_INT ? std::max(step, 1.0) : step;
    /* Choose legible 1/2/5 intervals, always aligned with legal step values. */
    const double base = unit > 0 ? unit : 1.0;
    const double ideal = span > 0 ? span / (base * budget) : 1.0;
    const double power = std::pow(10.0, std::floor(std::log10(ideal)));
    const double fraction = ideal / power;
    const double multiple = (fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10) * power;
    const double stride = base * (unit > 0 ? std::max(1.0, std::round(multiple)) : multiple);
    const int ticks = int(std::min(100.0, std::ceil(span / stride - 1e-6)));
    auto point = [&](double t) {
      if (screen) {
        return center + delta * float(t);
      }
      /* Perspective changes spacing along the axis. */
      float2 projected;
      const float3 world = origin + axis_x * (size * float(t));
      if (ED_view3d_project_float_global(region, world, projected, V3D_PROJ_TEST_CLIP_NEAR) ==
          V3D_PROJ_RET_OK) {
        return projected;
      }
      return center + delta * float(t);
    };
    const GPUBlend old_blend = GPU_blend_get();
    GPU_blend(GPU_BLEND_ALPHA);
    const uint pos = GPU_vertformat_attr_add(immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
    float viewport[4];
    GPU_viewport_size_get_f(viewport);
    immUniform2fv("viewportSize", &viewport[2]);
    immUniform1i("lineSmooth", 1);
    auto line = [&](float2 a, float2 b) {
      immVertex3f(pos, a.x, a.y, 0);
      immVertex3f(pos, b.x, b.y, 0);
    };
    immUniform1f("lineWidth", 1.15f * scale);
    immUniformColor4fv(rgba(colors.text, 0.78f));
    immBegin(GPU_PRIM_LINES, 2);
    line(center, end);
    immEnd();
    immUniform1f("lineWidth", std::max(1.0f, 0.85f * scale));
    immUniformColor4fv(rgba(colors.text, 0.68f));
    immBegin(GPU_PRIM_LINES, (ticks + 1) * 2);
    for (int i = 0; i <= ticks; i++) {
      const float2 p = i == ticks ? end : point(i * stride / span);
      const float h = (i == ticks || i % 5 == 0) ? 6.0f : 3.0f;
      line(p, p + normal * (scale * h));
    }
    immEnd();
    immUnbindProgram();
    GPU_blend(old_blend);

    GPU_matrix_push();
    GPU_matrix_translate_2fv(handle);
    GPU_matrix_rotate_2d(RAD2DEGF(std::atan2(delta.y, delta.x)));
    const rctf thumb = {-3.0f * scale, 3.0f * scale, -7.5f * scale, 7.5f * scale};
    ui::draw_roundbox_4fv_ex(&thumb, active ? accent : text, nullptr, 1.0f,
                             rgba(colors.outline, 1), 1.0f, 1.8f * scale);
    GPU_matrix_pop();

    const std::string number = mixed ? "—" : type == SOCK_INT ? std::to_string(int(value)) :
                                                               fmt::format("{:.6g}", value);
    const BLFStyle style = font();
    BLFDrawParams params;
    params.color = text;
    params.shadow = FontShadowType::Outline;
    params.shadow_color = float4(0, 0, 0, 0.45f);
    const float y = std::max(center.y, end.y) + 11 * scale;
    const float x = std::min(center.x, end.x);
    const float right = std::max(center.x, end.x) - BLF_width(style, number);
    if (right > x + BLF_width(style, label) + 6 * scale) {
      params.position = float3(x, y, 0);
      BLF_draw(style, params, label);
      params.position = float3(right, y, 0);
      BLF_draw(style, params, number);
    }
    else {
      params.position = float3(x, y, 0);
      BLF_draw(style, params, caption());
    }
  }

  void draw(const bContext *C)
  {
    if (!layout(CTX_wm_region(C))) {
      return;
    }
    if (uses_button()) {
      draw_button(C);
      return;
    }
    const float s = UI_SCALE_FAC;
    ui::draw_roundbox_corner_set(ui::CNR_ALL);
    const auto &theme = ui::theme::theme_get()->tui;
    auto rgba = [](const unsigned char color[4], float alpha) {
      return float4(color[0] / 255.0f, color[1] / 255.0f, color[2] / 255.0f, alpha);
    };
    const auto &colors = theme.wcol_numslider;
    float2 text;
    std::string title;
    if (kind == GEO_NODE_GIZMO_SLIDER) {
      draw_track(CTX_wm_region(C));
      return;
    }
    else {
      const bool active = widget->state & (WM_GIZMO_STATE_HIGHLIGHT | WM_GIZMO_STATE_MODAL);
      const float radius = math::distance(center, end);
      const float knob = std::clamp(radius * 0.37f, 6 * s, 40 * s);
      const float4 tint(widget->color[0], widget->color[1], widget->color[2], 1);
      const float4 light = rgba(colors.text, 1);
      auto disk = [](float2 p, float r, float4 fill, float4 border, float stroke) {
        const rctf rect = {p.x - r, p.x + r, p.y - r, p.y + r};
        ui::draw_roundbox_4fv_ex(&rect, fill, nullptr, 1, border, stroke, r - stroke);
      };
      const float4 face = rgba(theme.wcol_menu_back.inner, 0.52f);
      const float4 edge = rgba(colors.text, active ? 0.55f : 0.29f);
      if (screen) {
        disk(center, radius, face, edge, 1.2f * s);
      }
      else {
        draw_projected_pad(face, edge, s);
      }
      const float4 thumb = math::interpolate(light, tint, active ? 0.45f : 0.12f);
      disk(handle - float2(0, s), knob + s, float4(0,0,0,0.18f), float4(0,0,0,0), s);
      disk(handle, knob, thumb, rgba(colors.text, 0.95f), s);
      title = label;
      text = float2(center.x - BLF_width(font(), title) * 0.5f, center.y + radius + 6 * s);
    }
    if (!title.empty()) {
      BLFDrawParams params;
      params.position = float3(text.x, text.y, 0);
      params.color = rgba(colors.text, 1);
      BLF_draw(font(), params, title);
    }
  }

  void commit()
  {
    mixed = false;
    apply_change("Value"_ustr, [&](bke::SocketValueVariant &target) {
      switch (type) {
        case SOCK_FLOAT:
          target.ensure_type<float>() = float(value);
          break;
        case SOCK_INT:
          target.ensure_type<int>() = int(value);
          break;
        case SOCK_BOOLEAN:
          target.ensure_type<bool>() = bool(value);
          break;
        case SOCK_MENU:
          target.ensure_type<nodes::MenuValue>() = nodes::MenuValue(int(value));
          break;
        case SOCK_VECTOR:
          target.ensure_type<float3>() = float3(xy.x, xy.y, 0);
          break;
      }
    });
  }

  void move(const ARegion *region, float2 mouse, bool initial, bool precision)
  {
    float2 uv;
    if (!coordinates(region, mouse, uv)) {
      return;
    }
    if (kind == GEO_NODE_GIZMO_JOYSTICK) {
      xy = uv / std::max(1.0f, math::length(uv));
    }
    else {
      if (initial) {
        raw = precision || math::distance(mouse, handle) <= 8 * UI_SCALE_FAC
                  ? (value - low) / (high - low)
                  : uv.x;
      }
      else {
        raw += (uv.x - previous) * (precision ? 0.1 : 1.0);
      }
      previous = uv.x;
      raw = std::clamp(raw, 0.0, 1.0);
      value = low + raw * (high - low);
      if (step > 0 && raw < 1.0) {
        value = low + std::round((value - low) / step) * step;
      }
      if (type == SOCK_INT) {
        value = std::round(value);
      }
      value = std::clamp(value, low, high);
    }
    commit();
  }

  /* Popups outlive the tweak. Never use a stored evaluation log or a captured
   * node pointer after the user has made a choice. */
  std::function<bool(bContext &, int)> select_item;

  void menu_items(ui::Layout &layout)
  {
    const std::weak_ptr<int> alive = lifetime;
    for (const auto &item : items) {
      layout.button(item.name, !mixed && value == item.identifier ? ICON_CHECKMARK : ICON_NONE,
                    [alive, choose = select_item, id = item.identifier](bContext &ctx) {
                      if (!alive.expired() && choose(ctx, id)) {
                        ED_undo_push(&ctx, "Select Gizmo Value");
                      }
                    });
    }
  }
};

static ControlGizmo &control(wmGizmo *gz)
{
  return *reinterpret_cast<ControlWidget *>(gz)->owner;
}

static void control_type(wmGizmoType *gzt)
{
  gzt->idname = "VIEW3D_GT_geometry_control";
  gzt->struct_size = sizeof(ControlWidget);
  gzt->draw = [](const bContext *C, wmGizmo *gz) { control(gz).draw(C); };
  gzt->test_select = [](bContext *C, wmGizmo *gz, const int mval[2]) {
    return control(gz).hit(CTX_wm_region(C), float2(mval[0], mval[1])) ? 0 : -1;
  };
  gzt->invoke = [](bContext *C, wmGizmo *gz, const wmEvent *event) -> wmOperatorStatus {
    auto &self = control(gz);
    const float2 mouse(event->mval[0], event->mval[1]);
    if (!self.apply_change || !self.hit(CTX_wm_region(C), mouse)) {
      return OPERATOR_CANCELLED;
    }
    gz->interaction_data = MEM_new<int>(__func__, 0);
    if (self.kind != GEO_NODE_GIZMO_TOGGLE) {
      self.move(CTX_wm_region(C), mouse, true, event->modifier & KM_SHIFT);
    }
    return OPERATOR_RUNNING_MODAL;
  };
  gzt->modal = [](bContext *C, wmGizmo *gz, const wmEvent *event,
                  eWM_GizmoFlagTweak flags) -> wmOperatorStatus {
    auto &self = control(gz);
    if (event->type == WINDEACTIVATE) {
      return self.kind == GEO_NODE_GIZMO_JOYSTICK && self.reset ? OPERATOR_FINISHED
                                                                : OPERATOR_CANCELLED;
    }
    if (event->type == MOUSEMOVE && self.kind != GEO_NODE_GIZMO_TOGGLE) {
      self.move(CTX_wm_region(C), float2(event->mval[0], event->mval[1]), false,
                flags & WM_GIZMO_TWEAK_PRECISE);
      ED_region_tag_redraw(CTX_wm_region(C));
    }
    return OPERATOR_RUNNING_MODAL;
  };
  gzt->exit = [](bContext *, wmGizmo *gz, const bool cancel) {
    auto &self = control(gz);
    if (cancel) {
      if (self.kind != GEO_NODE_GIZMO_TOGGLE) {
        /* The original log is pinned during the drag. Passing through each
         * original socket value also restores heterogeneous multi-inputs. */
        self.apply_change("Value"_ustr, [](bke::SocketValueVariant &) {});
      }
    }
    else if (self.kind == GEO_NODE_GIZMO_JOYSTICK && self.reset) {
      self.xy = float2(0);
      self.commit();
    }
  };
}

static bool select_control_item(bContext &C, const GeoNodesObjectGizmoID &id, int type, int item)
{
  bool applied = false;
  bke::ComputeContextCache cache;
  nodes::gizmos::foreach_active_gizmo(
      C, cache,
      [&](const Object &object, const NodesModifierData &modifier, const ComputeContext &context,
          const bNode &node, const bNodeSocket &socket) {
        if (applied || &object != id.object_orig || node.identifier != id.gizmo_id.node_id ||
            !(context.hash() == id.gizmo_id.compute_context_hash) ||
            node.type_legacy != GEO_NODE_GIZMO_TOGGLE || socket.type != type ||
            !modifier.runtime->eval_log)
        {
          return;
        }
        auto log = modifier.runtime->eval_log;
        auto &tree = log->get_tree_log(context.hash());
        tree.ensure_socket_values();
        UpdateReport report;
        GizmosUpdateParams params{
            C,      float4x4::identity(),
            node,   tree,
            report, nodes::gizmos::get_editable_gizmo_elem(context, node, socket)};
        ControlGizmo current;
        current.type = SOCK_MENU;
        if (type != SOCK_MENU || !current.read_values(params) ||
            !std::any_of(current.items.begin(), current.items.end(),
                         [&](const auto &entry) { return entry.identifier == item; })) {
          return;
        }
        nodes::gizmos::apply_gizmo_change(
            C, const_cast<Object &>(object), const_cast<NodesModifierData &>(modifier), *log,
            context, socket, [&](bke::SocketValueVariant &target) {
              target.ensure_type<nodes::MenuValue>() = nodes::MenuValue(item);
            });
        applied = true;
      });
  if (applied) {
    BKE_main_ensure_invariants(*CTX_data_main(&C));
    WM_main_add_notifier(NC_GEOM | ND_DATA, nullptr);
  }
  return applied;
}

struct GeometryNodesGizmoGroup {
  /* Gizmos for all active gizmo nodes. */
  Map<GeoNodesObjectGizmoID, std::unique_ptr<NodeGizmos>> gizmos_by_node;
};

static std::unique_ptr<NodeGizmos> create_gizmo_node_gizmos(const bNode &gizmo_node)
{
  switch (gizmo_node.type_legacy) {
    case GEO_NODE_GIZMO_SLIDER:
    case GEO_NODE_GIZMO_TOGGLE:
    case GEO_NODE_GIZMO_JOYSTICK:
      return std::make_unique<ControlGizmo>();
    case GEO_NODE_GIZMO_LINEAR:
      return std::make_unique<LinearGizmo>();
    case GEO_NODE_GIZMO_DIAL:
      return std::make_unique<DialGizmo>();
    case GEO_NODE_GIZMO_TRANSFORM:
      return std::make_unique<TransformGizmos>();
  }
  return {};
}

/** Finds the gizmo transform stored directly in the geometry, ignoring the instances. */
static const float4x4 *find_direct_gizmo_transform(const bke::GeometrySet &geometry,
                                                   const bke::NodeGizmoID &gizmo_id)
{
  if (const auto *edit_data_component = geometry.get_component<bke::GeometryComponentEditData>()) {
    if (edit_data_component->gizmo_edit_hints_) {
      if (const float4x4 *m = edit_data_component->gizmo_edit_hints_->gizmo_transforms.lookup_ptr(
              gizmo_id))
      {
        return m;
      }
    }
  }
  return nullptr;
}

/**
 * True, if the geometry contains a transform for the given gizmo. Also checks if all instances.
 */
static bool has_nested_gizmo_transform(const bke::GeometrySet &geometry,
                                       const bke::NodeGizmoID &gizmo_id)
{
  if (find_direct_gizmo_transform(geometry, gizmo_id)) {
    return true;
  }
  if (!geometry.has_instances()) {
    return false;
  }
  const bke::Instances *instances = geometry.get_instances();
  for (const bke::InstanceReference &reference : instances->references()) {
    if (reference.type() != bke::InstanceReference::Type::GeometrySet) {
      continue;
    }
    const bke::GeometrySet &reference_geometry = reference.geometry_set();
    if (has_nested_gizmo_transform(reference_geometry, gizmo_id)) {
      return true;
    }
  }
  return false;
}

static std::optional<float4x4> find_gizmo_geometry_transform_recursive(
    const bke::GeometrySet &geometry, const bke::NodeGizmoID &gizmo_id, const float4x4 &transform)
{
  if (const float4x4 *m = find_direct_gizmo_transform(geometry, gizmo_id)) {
    return transform * *m;
  }
  if (!geometry.has_instances()) {
    return std::nullopt;
  }
  const bke::Instances *instances = geometry.get_instances();
  const Span<bke::InstanceReference> references = instances->references();
  const Span<int> handles = instances->reference_handles();
  const Span<float4x4> transforms = instances->transforms();
  for (const int reference_i : references.index_range()) {
    const bke::InstanceReference &reference = references[reference_i];
    if (reference.type() != bke::InstanceReference::Type::GeometrySet) {
      continue;
    }
    const bke::GeometrySet &reference_geometry = reference.geometry_set();
    if (has_nested_gizmo_transform(reference_geometry, gizmo_id)) {
      const int index = handles.first_index_try(reference_i);
      if (index >= 0) {
        const float4x4 sub_transform = transform * transforms[index];
        if (const std::optional<float4x4> m = find_gizmo_geometry_transform_recursive(
                reference_geometry, gizmo_id, sub_transform))
        {
          return m;
        }
      }
    }
  }
  return std::nullopt;
}

/**
 * Find the geometry that the gizmo should be drawn for. This is generally either the final
 * evaluated geometry or the viewer geometry.
 */
static bke::GeometrySet find_geometry_for_gizmo(const Object &object_eval,
                                                const NodesModifierData &nmd_orig,
                                                const View3D &v3d)
{
  if (v3d.flag2 & V3D_SHOW_VIEWER) {
    const ViewerPath &viewer_path = v3d.viewer_path;
    if (const eval_log::ViewerNodeLog *viewer_log =
            nmd_orig.runtime->eval_log->find_viewer_node_log_for_path(viewer_path))
    {
      if (const bke::GeometrySet *viewer_geometry = viewer_log->main_geometry()) {
        return *viewer_geometry;
      }
    }
  }
  return bke::object_get_evaluated_geometry_set(object_eval);
}

/**
 * Tries to find a transformation of the gizmo in the given geometry.
 */
static std::optional<float4x4> find_gizmo_geometry_transform(const bke::GeometrySet &geometry,
                                                             const bke::NodeGizmoID &gizmo_id)
{
  const float4x4 identity = float4x4::identity();
  return find_gizmo_geometry_transform_recursive(geometry, gizmo_id, identity);
}

static bool WIDGETGROUP_geometry_nodes_poll(const bContext *C, wmGizmoGroupType * /*gzgt*/)
{
  ScrArea *area = CTX_wm_area(C);
  View3D *v3d = area->spacedata.first_as<View3D>();
  if (v3d->gizmo_flag & (V3D_GIZMO_HIDE | V3D_GIZMO_HIDE_MODIFIER)) {
    return false;
  }
  return true;
}

static void WIDGETGROUP_geometry_nodes_setup(const bContext * /*C*/, wmGizmoGroup *gzgroup)
{
  GeometryNodesGizmoGroup *gzgroup_data = MEM_new<GeometryNodesGizmoGroup>(__func__);
  gzgroup->customdata = gzgroup_data;
  gzgroup->customdata_free = [](void *data) {
    auto *gzgroup_data = static_cast<GeometryNodesGizmoGroup *>(data);
    MEM_delete(gzgroup_data);
  };
}

static void WIDGETGROUP_geometry_nodes_refresh(const bContext *C, wmGizmoGroup *gzgroup)
{
  auto &gzgroup_data = *static_cast<GeometryNodesGizmoGroup *>(gzgroup->customdata);

  View3D *v3d = CTX_wm_view3d(C);
  if (!v3d) {
    return;
  }

  const wmWindowManager *wm = CTX_wm_manager(C);
  if (wm == nullptr) {
    return;
  }
  Depsgraph *depsgraph = CTX_data_depsgraph_pointer(C);

  /* A new map containing the active gizmos is build. This is less error prone than trying to
   * update the old map in place. */
  Map<GeoNodesObjectGizmoID, std::unique_ptr<NodeGizmos>> new_gizmos_by_node;

  /* This needs to stay around for a bit longer because the compute contexts are required when
   * applying the gizmo changes. */
  auto compute_context_cache = std::make_shared<bke::ComputeContextCache>();

  nodes::gizmos::foreach_active_gizmo(
      *C,
      *compute_context_cache,
      [&](const Object &object_orig,
          const NodesModifierData &nmd_orig,
          const ComputeContext &compute_context,
          const bNode &gizmo_node,
          const bNodeSocket &gizmo_socket) {
        const bool control_node = ELEM(gizmo_node.type_legacy,
                                       GEO_NODE_GIZMO_SLIDER,
                                       GEO_NODE_GIZMO_TOGGLE,
                                       GEO_NODE_GIZMO_JOYSTICK);
        if (control_node == bool(gzgroup->type->flag & WM_GIZMOGROUPTYPE_3D)) {
          return;
        }
        const GeoNodesObjectGizmoID gizmo_id = {&object_orig,
                                                {compute_context.hash(), gizmo_node.identifier}};
        if (new_gizmos_by_node.contains(gizmo_id)) {
          /* Already handled. */
          return;
        }
        if (!nmd_orig.runtime->eval_log) {
          /* Can't create gizmos without any logged data. */
          return;
        }
        Object *object_eval = DEG_get_evaluated(depsgraph, const_cast<Object *>(&object_orig));
        if (!object_eval) {
          return;
        }

        const bke::GeometrySet geometry = find_geometry_for_gizmo(*object_eval, nmd_orig, *v3d);

        /* Figure out which parts of the gizmo are editable. */
        const nodes::inverse_eval::ElemVariant elem = nodes::gizmos::get_editable_gizmo_elem(
            compute_context, gizmo_node, gizmo_socket);

        bNodeTree &ntree = *nmd_orig.node_group;
        ntree.ensure_topology_cache();

        NodeGizmos *node_gizmos = nullptr;
        if (std::optional<std::unique_ptr<NodeGizmos>> old_gizmos =
                gzgroup_data.gizmos_by_node.pop_try(gizmo_id))
        {
          /* Gizmos for this node existed already, reuse them. */
          node_gizmos = old_gizmos->get();
          new_gizmos_by_node.add(gizmo_id, std::move(*old_gizmos));
        }
        else {
          /* There are no gizmos for this node yet, create new ones. */
          std::unique_ptr<NodeGizmos> new_node_gizmos = create_gizmo_node_gizmos(gizmo_node);
          new_node_gizmos->create_gizmos(*gzgroup);
          /* Enable undo for all geometry nodes gizmos. */
          for (wmGizmo *gizmo : new_node_gizmos->get_all_gizmos()) {
            gizmo->flag |= WM_GIZMO_NEEDS_UNDO;
          }
          node_gizmos = new_node_gizmos.get();
          new_gizmos_by_node.add(gizmo_id, std::move(new_node_gizmos));
        }

        /* Initially show all gizmos. They may be hidden as part of the update again. */
        node_gizmos->show_all();

        NodeTreeLog &tree_log = nmd_orig.runtime->eval_log->get_tree_log(compute_context.hash());
        tree_log.ensure_socket_values();
        tree_log.ensure_evaluated_gizmo_nodes();

        const std::optional<float4x4> crazy_space_geometry_transform =
            find_gizmo_geometry_transform(geometry, gizmo_id.gizmo_id);

        const bool missing_logged_data = !tree_log.evaluated_gizmo_nodes.contains(
            gizmo_node.identifier);
        if (missing_logged_data) {
          /* Rerun modifier to make sure that values are logged. */
          DEG_id_tag_update_for_side_effect_request(
              depsgraph, const_cast<ID *>(&object_orig.id), ID_RECALC_GEOMETRY);
          WM_main_add_notifier(NC_GEOM | ND_DATA, nullptr);
          node_gizmos->hide_all();
          return;
        }
        const bool missing_used_transform = gizmo_node.output_socket(0).is_logically_linked() &&
                                            !crazy_space_geometry_transform.has_value();
        if (missing_used_transform) {
          node_gizmos->hide_all();
          return;
        }

        const float4x4 object_to_world{object_eval->object_to_world()};
        const float4x4 geometry_transform = crazy_space_geometry_transform.value_or(
            float4x4::identity());

        UpdateReport report;
        GizmosUpdateParams update_params{
            *C, object_to_world * geometry_transform, gizmo_node, tree_log, report, elem};
        node_gizmos->update(update_params);

        bool any_interacting = node_gizmos->is_any_interacting();

        if (!any_interacting) {
          if (report.missing_socket_logs || report.invalid_transform) {
            /* Avoid showing gizmos which are in the wrong place. */
            node_gizmos->hide_all();
            return;
          }
          if (gizmo_node.type_legacy == GEO_NODE_GIZMO_TOGGLE) {
            auto &button = static_cast<ControlGizmo &>(*node_gizmos);
            button.select_item = [gizmo_id, type = button.type](bContext &ctx, const int item) {
              return select_control_item(ctx, gizmo_id, type, item);
            };
          }
          /* Update the callback to apply gizmo changes based on the new context. */
          node_gizmos->apply_change =
              [C = C,
               compute_context_cache,
               compute_context = &compute_context,
               gizmo_node_tree = &gizmo_node.owner_tree(),
               gizmo_node = &gizmo_node,
               object_orig = &object_orig,
               nmd = &nmd_orig,
               eval_log = nmd_orig.runtime->eval_log](
                  const UString socket_identifier,
                  const FunctionRef<void(bke::SocketValueVariant &)> modify_value) {
                gizmo_node_tree->ensure_topology_cache();
                const bNodeSocket &socket = *gizmo_node->input_by_identifier(socket_identifier);

                nodes::gizmos::apply_gizmo_change(*const_cast<bContext *>(C),
                                                  const_cast<Object &>(*object_orig),
                                                  const_cast<NodesModifierData &>(*nmd),
                                                  *eval_log,
                                                  *compute_context,
                                                  socket,
                                                  modify_value);

                Main *main = CTX_data_main(C);
                BKE_main_ensure_invariants(*main);
                WM_main_add_notifier(NC_GEOM | ND_DATA, nullptr);
              };
        }
      });

  /* Hide all except the interacting gizmo. */
  bool any_gizmo_interactive = false;
  for (const std::unique_ptr<NodeGizmos> &node_gizmos : new_gizmos_by_node.values()) {
    any_gizmo_interactive |= node_gizmos->is_any_interacting();
  }
  if (any_gizmo_interactive && (gzgroup->type->flag & WM_GIZMOGROUPTYPE_3D)) {
    for (std::unique_ptr<NodeGizmos> &node_gizmos : new_gizmos_by_node.values()) {
      for (wmGizmo *gizmo : node_gizmos->get_all_gizmos()) {
        if (!gizmo_is_interacting(*gizmo)) {
          WM_gizmo_set_flag(gizmo, WM_GIZMO_HIDDEN, true);
        }
      }
    }
  }

  /* Remove gizmos that are not used anymore. */
  for (std::unique_ptr<NodeGizmos> &node_gizmos : gzgroup_data.gizmos_by_node.values()) {
    const Vector<wmGizmo *> gizmos = node_gizmos->get_all_gizmos();
    for (wmGizmo *gizmo : gizmos) {
      WM_gizmo_unlink(&gzgroup->gizmos, gzgroup->parent_gzmap, gizmo, const_cast<bContext *>(C));
    }
  }

  gzgroup_data.gizmos_by_node = std::move(new_gizmos_by_node);
}

static void WIDGETGROUP_geometry_nodes_draw_prepare(const bContext * /*C*/,
                                                    wmGizmoGroup * /*gzgroup*/)
{
}

}  // namespace ed::view3d::geometry_nodes_gizmos

void VIEW3D_GGT_geometry_nodes(wmGizmoGroupType *gzgt)
{
  using namespace blender::ed::view3d::geometry_nodes_gizmos;

  gzgt->name = "Geometry Nodes Widgets";
  gzgt->idname = "VIEW3D_GGT_geometry_nodes";

  gzgt->flag |= (WM_GIZMOGROUPTYPE_PERSISTENT | WM_GIZMOGROUPTYPE_3D |
                 WM_GIZMOGROUPTYPE_DRAW_MODAL_ALL);

  gzgt->poll = WIDGETGROUP_geometry_nodes_poll;
  gzgt->setup = WIDGETGROUP_geometry_nodes_setup;
  gzgt->setup_keymap = WM_gizmogroup_setup_keymap_generic_maybe_drag;
  gzgt->refresh = WIDGETGROUP_geometry_nodes_refresh;
  gzgt->draw_prepare = WIDGETGROUP_geometry_nodes_draw_prepare;
}

void VIEW3D_GT_geometry_control(wmGizmoType *gzt)
{
  ed::view3d::geometry_nodes_gizmos::control_type(gzt);
}

void VIEW3D_GGT_geometry_controls(wmGizmoGroupType *gzgt)
{
  VIEW3D_GGT_geometry_nodes(gzgt);
  gzgt->name = "Geometry Nodes Controls";
  gzgt->idname = "VIEW3D_GGT_geometry_controls";
  gzgt->flag = WM_GIZMOGROUPTYPE_PERSISTENT | WM_GIZMOGROUPTYPE_DRAW_MODAL_ALL;
  gzgt->setup_keymap = WM_gizmogroup_setup_keymap_generic;
}

}  // namespace blender
