/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <memory>
#include <string>

#include "BLI_index_mask.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "FN_field.hh"
#include "FN_user_data.hh"

#include "NOD_expression_complete.hh"

struct ColorBand;
struct CurveMapping;

namespace blender::bke {
struct GeometrySet;
}

namespace blender::nodes::vex {

struct Program;

/** Online function reference, opened by the Docs button of the wrangle nodes. */
inline constexpr const char *docs_url = "https://blueish0930.github.io/BIKINI/vex-functions.html";

enum class Domain : int8_t {
  Point = 0,
  Edge = 1,
  Face = 2,
  Corner = 3,
  Instance = 4,
  Curve = 5,
  Bone = 6,
};

struct Diagnostic {
  int offset = 0;
  int length = 1;
  bool is_error = true;
  std::string message;
};

struct CompileOutput {
  std::shared_ptr<Program> program;
  std::string error;
  std::string warning;
  Vector<Diagnostic> diags;
};

CompileOutput compile(StringRef source);
CompileOutput compile_shader_material(StringRef source);

enum class Type : uint8_t;

/**
 * A name the script can use without declaring it, with its type: an input or output socket
 * of the node, used like a variable (`Output = Image * 2.0`), or a value the node provides,
 * read and written with `@` (`@ix`, `@P`).
 */
struct PredeclaredName {
  std::string name;
  Type type;
  /** Written `@name`. Otherwise a variable that the code does not declare. */
  bool at = false;
  /** A writable Image Wrangle output that can be named by setpixel(). */
  bool output = false;
};

/**
 * Compile the code of an Image Wrangle, to GLSL like #compile_shader_material.
 *
 * There is no geometry. `@name` is one of the \a names that are written with `@`, with its
 * type unless a matching prefix is written. A name without `@` is a variable: one of the other
 * \a names, or one the code declares. Anything else is an error, never an attribute.
 */
CompileOutput compile_image_wrangle(StringRef source, Span<PredeclaredName> names);

struct ExecOutput {
  bool ok = true;
  std::string error;
  std::string warning;
};

struct ChField {
  std::string name;
  fn::GField field;

  ChField(std::string name, fn::GField field) : name(std::move(name)), field(std::move(field)) {}
};

/**
 * Values of a list channel (`array(chi("name"))`), already converted to the element type of the
 * array the script receives: booleans are integers, colors are RGB vectors and rotations are
 * matrices.
 */
struct ChList {
  enum class Kind : int8_t { Int, Float, Vector, String, Matrix };
  std::string name;
  Kind kind = Kind::Int;
  Vector<int> ints;
  Vector<float> floats;
  Vector<float3> vectors;
  Vector<std::string> strings;
  Vector<float4x4> matrices;
};

/**
 * A color ramp (`chramp("name", pos)`) or curve (`chcurve("name", value)`) channel. The curve
 * tables have to be initialized already, they are read from many threads.
 */
struct ChRamp {
  std::string name;
  const ColorBand *color_ramp = nullptr;
  const CurveMapping *curve = nullptr;
};

/**
 * Run the program on \a geometry.
 * Extra geometry inputs are addressed as `point(1, ...)`, `point(2, ...)`.
 * Channel parameters (`chf("name")`, …) are looked up in \a parms, list channels in \a lists,
 * ramps and curves in \a ramps.
 */
ExecOutput execute(const Program &program,
                   bke::GeometrySet &geometry,
                   Span<const bke::GeometrySet *> extra_geometry,
                   Domain domain,
                   const fn::Field<bool> &selection,
                   Span<ChField> parms = {},
                   Span<ChList> lists = {},
                   Span<ChRamp> ramps = {},
                   const fn::UserData *cancel_data = nullptr);

/** Evaluate a script once with no geometry (for tests). Optional `return` value as int/float/string. */
struct PureEvalOutput {
  bool ok = true;
  std::string error;
  bool has_return = false;
  int return_int = 0;
  float return_float = 0.0f;
  float3 return_vec = float3(0.0f);
  std::string return_string;
};

PureEvalOutput execute_pure(const Program &program);

enum class WrangleMode : uint8_t {
  Geometry = 0,
  Shader = 1,
  Image = 2,
};

/** Max bytes per completion / call-help row (must match ButtonTextBox::CODE_SUGGEST_LINE). */
inline constexpr int WRANGLE_SUGGEST_LINE_MAX = 256;

void gather_completions(Vector<std::string> &r_owned_names,
                        Vector<expression::CompletionItem> &r_items,
                        WrangleMode mode);

void gather_completions(Vector<std::string> &r_owned_names,
                        Vector<expression::CompletionItem> &r_items,
                        bool shader_material = false);

/** Comma-separated param types for a builtin, e.g. `"geo,int"` or `"geo,int,out,out"`. */
StringRef function_param_types(StringRef name);

/**
 * Fill call-help rows for \a fn_name in \a mode. Signature rows pack
 * `signature \x1f param_types`; explanation rows have no `\x1f`.
 */
int gather_call_help(StringRef fn_name,
                     WrangleMode mode,
                     char (*out)[WRANGLE_SUGGEST_LINE_MAX],
                     int max_num);

/**
 * Unified suggestion callback for Geometry, Shader, and Image Wrangle code editors.
 * Completion rows pack `display \x1f param_types \x1f category \x1f insert_text`.
 * Call-help rows pack `signature \x1f param_types` (row 0 / overloads) and plain explanation lines.
 */
void suggest_code(StringRef code,
                  int cursor,
                  WrangleMode mode,
                  char (*out)[WRANGLE_SUGGEST_LINE_MAX],
                  int *r_num,
                  int max_num);

/** Tab-autocomplete the token at the end of \a expression. Returns true if modified. */
bool autocomplete_code(StringRef expression, WrangleMode mode, std::string &r_result);

}  // namespace blender::nodes::vex
