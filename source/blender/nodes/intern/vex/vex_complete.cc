/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "NOD_vex.hh"

#include <algorithm>
#include <cstring>

#include "BLI_utildefines.hh"
#include "BLT_translation.hh"

namespace blender::nodes::vex {

StringRef function_param_types(const StringRef name)
{
  static const struct {
    const char *name;
    const char *types;
  } table[] = {
      {"sin", "num"},
      {"cos", "num"},
      {"tan", "num"},
      {"asin", "num"},
      {"acos", "num"},
      {"atan", "num"},
      {"atan2", "float,float"},
      {"abs", "num"},
      {"floor", "num"},
      {"ceil", "num"},
      {"round", "num"},
      {"trunc", "num"},
      {"sqrt", "num"},
      {"exp", "num"},
      {"log", "num"},
      {"pow", "float,float"},
      {"min", "num,num"},
      {"max", "num,num"},
      {"clamp", "num,num,num"},
      {"radians", "float"},
      {"degrees", "float"},
      {"sign", "num"},
      {"fract", "num"},
      {"frac", "num"},
      {"ddx", "num"},
      {"ddy", "num"},
      {"fwidth", "num"},
      {"dFdx", "num"},
      {"dFdy", "num"},
      {"mix", "num,num,float"},
      {"lerp", "num,num,float"},
      {"map", "num,num,num,num,num"},
      {"smooth", "num"},
      {"smoothstep", "num,num,num"},
      {"noise", "vec,float,float,float,float,float,enum,enum"},
      {"voronoi", "vec,float,float,float,float,float,float,enum,enum,enum,float"},
      {"hash", "value"},
      {"rand", "seed,seed"},
      {"float", "num"},
      {"int", "num"},
      {"bool", "num"},
      {"length", "vec"},
      {"distance", "vec,vec"},
      {"dot", "vec,vec"},
      {"cross", "vec,vec"},
      {"normalize", "vec"},
      {"reflect", "vec,vec"},
      {"refract", "vec,vec,float"},
      {"vector2", "num,num"},
      {"vec2", "num,num"},
      {"vec3", "num,num,num,num"},
      {"vector", "num,num,num,num"},
      {"vector4", "num,num,num,num"},
      {"vec4", "num,num,num,num"},
      {"set", "num,num,num,num"},
      {"color", "num,float,float,float"},
      {"matrix2", "value"},
      {"mat2", "value"},
      {"matrix3", "value"},
      {"mat3", "value"},
      {"matrix", "value"},
      {"mat4", "value"},
      {"matrix4", "value"},
      {"rotation", "value"},
      {"quaternion", "value"},
      {"quat", "value"},
      {"rotate", "value,value,vec"},
      {"to_euler", "value"},
      {"npoints", "geo"},
      {"nedges", "geo"},
      {"nfaces", "geo"},
      {"ncorners", "geo"},
      {"nbones", "geo"},
      {"geoself", ""},
      {"geo", ""},
      {"findbone", "geo,str"},
      {"bonelocal", "geo,int"},
      {"bonelength", "geo,int"},
      {"boneparent", "geo,int"},
      {"chf", "str"},
      {"chi", "str"},
      {"chv", "str"},
      {"chb", "str"},
      {"chc", "str"},
      {"ch2", "str"},
      {"ch3", "str"},
      {"ch4", "str"},
      {"chm", "str"},
      {"chq", "str"},
      {"chr", "str"},
      {"chu", "str"},
      {"chs", "str"},
      {"cht", "str"},
      {"chramp", "str,float"},
      {"chcurve", "str,num,float"},
      {"hsvtorgb", "num,float,float"},
      {"rgbtohsv", "num,float,float"},
      {"qrotate", "quat,vec"},
      {"qmultiply", "quat,quat"},
      {"qinvert", "quat"},
      {"slerp", "quat,quat,float"},
      {"dihedral", "vec,vec"},
      {"eulertoquaternion", "vec,enum"},
      {"quaterniontoeuler", "quat,enum"},
      {"qconvert", "quat"},
      {"qdistance", "quat,quat"},
      {"lookat", "vec,vec,vec"},
      {"valuetostring", "num,int,int"},
      {"format", "str"},
      {"array", "value"},
      {"stringarray", ""},
      {"len", "arr"},
      {"append", "arr,value"},
      {"insert", "arr,int,value"},
      {"removeindex", "arr,int"},
      {"removevalue", "arr,value"},
      {"sort", "arr"},
      {"sortorder", "arr,num"},
      {"sortbyorder", "arr,arr"},
      {"reverse", "arr"},
      {"sum", "arr"},
      {"unique", "arr"},
      {"find", "arr,value"},
      {"union", "arr,arr"},
      {"subtract", "arr,arr"},
      {"intersect", "arr,arr"},
      {"slice", "arr,int,int,int"},
      {"invert", "mat"},
      {"transpose", "mat"},
      {"determinant", "mat"},
      {"det", "mat"},
      {"transform_point", "vec,mat"},
      {"svd", "mat,out,out,out"},
      {"svddecomp", "mat,out,out,out"},
      {"pd", "mat,out,out"},
      {"polardecomp", "mat,out,out"},
      {"polar_decomp", "mat,out,out"},
      {"eigen", "mat,out,out"},
      {"eigendecomp", "mat,out,out"},
      {"eigen_decomp", "mat,out,out"},
      {"transform_direction", "vec,mat"},
      {"project_point", "vec,mat"},
      {"translation", "mat"},
      {"scale", "mat"},
      {"pointneighbours", "geo,int"},
      {"point_neighbours", "geo,int"},
      {"pointneighbors", "geo,int"},
      {"point_neighbors", "geo,int"},
      {"neighbours", "geo,int"},
      {"neighbors", "geo,int"},
      {"pointedges", "geo,int"},
      {"pointfaces", "geo,int"},
      {"pointcorners", "geo,int"},
      {"edgepoints", "geo,int"},
      {"edgefaces", "geo,int"},
      {"edgecorners", "geo,int"},
      {"facepoints", "geo,int"},
      {"faceedges", "geo,int"},
      {"faceneighbours", "geo,int"},
      {"facecorners", "geo,int"},
      {"cornerpoint", "geo,int"},
      {"corneredges", "geo,int"},
      {"offsetcorner", "geo,int,int"},
      {"facesedge", "geo,int,int"},
      {"equivalentcorner", "geo,int,int"},
      {"prevedge", "geo,int"},
      {"nextedge", "geo,int"},
      {"cornerface", "geo,int"},
      {"cornerorder", "geo,int"},
      {"pointcurve", "geo,int,out int,out int"},
      {"curvepoints", "geo,int"},
      {"nearestpoints", "geo,num,enum"},
      {"valuetoindex", "geo,enum,str,value"},
      {"point", "geo,str,int"},
      {"edge", "geo,str,int"},
      {"face", "geo,str,int"},
      {"corner", "geo,str,int"},
      {"curve", "geo,str,int"},
      {"instance", "geo,str,int"},
      {"bone", "geo,str,int"},
      {"addpoint", "geo,num"},
      {"addprim", "geo,enum,arr,bool"},
      {"add_prim", "geo,enum,arr,bool"},
      {"setattribute", "geo,enum,int,str,num,enum"},
      {"raycast", "geo,vec,vec,float,out int,out vec,out vec,out float"},
      {"raycastall", "geo,vec,vec,float,out arr,out arr,out arr,out arr"},
      {"raycast_all", "geo,vec,vec,float,out arr,out arr,out arr,out arr"},
      {"rayishit", "ray"},
      {"rayhitpos", "ray"},
      {"rayhitnormal", "ray"},
      {"rayhitdist", "ray"},
      {"bboxmin", "geo"},
      {"bboxmax", "geo"},
      {"boundingbox", "out vec,out vec"},
      {"geometry_proximity", "geo,enum,vec,out vec,out float"},
      {"sample_nearest_surface", "geo,str,vec"},
      {"delete_geometry", "geo,enum,int,enum"},
      {"ident", ""},
      {"combine_transform", "vec,quat,vec"},
      {"invert_rotation", "quat"},
      {"rotate_rotation", "quat,quat"},
      {"accumulate", "num"},
      {"field_average", "value"},
      {"field_min", "value"},
      {"field_max", "value"},
      {"field_minmax", "value"},
      {"pixel", "image,int,int"},
      {"buffer", "image,float,float,enum"},
      {"setpixel", "output,int,int,value,enum"},
      {"image_width", "image"},
      {"image_height", "image"},
      {nullptr, nullptr},
  };
  for (int i = 0; table[i].name; i++) {
    if (name == table[i].name) {
      return table[i].types;
    }
  }
  return {};
}

void gather_completions(Vector<std::string> &r_owned_names,
                        Vector<expression::CompletionItem> &r_items,
                        const WrangleMode mode)
{
  r_owned_names.clear();
  r_items.clear();

  using C = expression::CompletionCategory;
  using K = expression::CompletionKind;

  const bool is_geo = (mode == WrangleMode::Geometry);
  const bool is_shader = (mode == WrangleMode::Shader);
  const bool is_image = (mode == WrangleMode::Image);

  /* Store index into r_owned_names so vector growth never invalidates StringRef. */
  Vector<int> usage_owned_idx;

  auto add = [&](const char *name,
                 const char *category_label,
                 const C category,
                 const K kind,
                 const char *insert,
                 const char *sig,
                 const char *desc,
                 const bool parens) {
    if (desc != nullptr && desc[0] != '\0') {
      std::string formatted = sig;
      formatted += " — ";
      formatted += IFACE_(desc);
      usage_owned_idx.append(int(r_owned_names.size()));
      r_owned_names.append(std::move(formatted));
      r_items.append(expression::CompletionItem{
          name, category_label, category, kind, insert, "", parens});
    }
    else {
      usage_owned_idx.append(-1);
      r_items.append(expression::CompletionItem{
          name, category_label, category, kind, insert, sig, parens});
    }
  };

  /* ---- Keywords & Literals ---- */
  add("if", "Keyword", C::Variable, K::Keyword, "if", "if (cond) { }", "Conditional branch", false);
  add("else", "Keyword", C::Variable, K::Keyword, "else", "else { }", "Fallback branch after if", false);
  add("for", "Keyword", C::Variable, K::Keyword, "for", "for (int i = 0; i < n; i++)", "Counted loop", false);
  add("foreach",
      "Keyword",
      C::Variable,
      K::Keyword,
      "foreach (int pt; pts) { }",
      "foreach (int pt; pts) { }",
      "Loop over array items",
      false);
  add("while", "Keyword", C::Variable, K::Keyword, "while", "while (cond) { }", "Loop while condition is true", false);
  add("break", "Keyword", C::Variable, K::Keyword, "break", "break;", "Exit current loop", false);
  add("continue", "Keyword", C::Variable, K::Keyword, "continue", "continue;", "Skip to next loop iteration", false);
  add("return", "Keyword", C::Variable, K::Keyword, "return", "return;", "Return from function or stop script", false);
  add("function", "Keyword", C::Variable, K::Keyword, "function", "function float fn(float x) { }", "Define helper function", false);
  add("void", "Keyword", C::Variable, K::Keyword, "void", "void fn(...) { }", "No-return function type", false);
  add("true", "Keyword", C::Variable, K::Keyword, "true", "true", "Boolean true (1)", false);
  add("false", "Keyword", C::Variable, K::Keyword, "false", "false", "Boolean false (0)", false);
  add("int", "Keyword", C::Variable, K::Keyword, "int", "int x = 0;", "Integer type", false);
  add("float", "Keyword", C::Variable, K::Keyword, "float", "float x = 0.0;", "Float type", false);
  add("bool", "Keyword", C::Variable, K::Keyword, "bool", "bool x = true;", "Boolean type", false);
  add("boolean", "Keyword", C::Variable, K::Keyword, "boolean", "boolean x = true;", "Alias of bool", false);
  add("vector", "Keyword", C::Vector, K::Keyword, "vector", "vector v = {0, 0, 0};", "3D vector type", false);
  add("vector2", "Keyword", C::Vector, K::Keyword, "vector2", "vector2 u = {0, 0};", "2D vector type", false);
  add("vector4", "Keyword", C::Vector, K::Keyword, "vector4", "vector4 q = {0, 0, 0, 0};", "4D vector type", false);
  add("color", "Keyword", C::Color, K::Keyword, "color", "color c = {1, 0, 0};", "RGBA color type", false);
  add("matrix", "Keyword", C::Matrix, K::Keyword, "matrix", "matrix m = ident();", "4x4 matrix type", false);
  add("matrix2", "Keyword", C::Matrix, K::Keyword, "matrix2", "matrix2 m = ident();", "2x2 matrix type", false);
  add("matrix3", "Keyword", C::Matrix, K::Keyword, "matrix3", "matrix3 m = ident();", "3x3 matrix type", false);
  add("rotation", "Keyword", C::Rotation, K::Keyword, "rotation", "rotation r = {0, 0, 0, 1};", "Quaternion rotation type", false);
  add("quaternion", "Keyword", C::Rotation, K::Keyword, "quaternion", "quaternion q = {0, 0, 0, 1};", "Alias of rotation", false);
  add("quat", "Keyword", C::Rotation, K::Keyword, "quat", "quat q = {0, 0, 0, 1};", "Short alias of rotation", false);
  if (is_geo) {
    add("string", "Keyword", C::Variable, K::Keyword, "string", "string s = \"name\";", "Text string type", false);
    add("ray", "Keyword", C::Variable, K::Keyword, "ray", "ray r = raycast(...);", "Raycast result type", false);
  }

  /* ---- Constants & Built-in Attributes ---- */
  add("PI", "Constant", C::Float, K::Variable, "PI", "PI", "3.14159265 float constant", false);

  if (is_image) {
    add("ix", "Image", C::Variable, K::Variable, "@ix", "@ix", "Current pixel X index (0..resx-1)", false);
    add("iy", "Image", C::Variable, K::Variable, "@iy", "@iy", "Current pixel Y index (0..resy-1)", false);
    add("X", "Image", C::Float, K::Variable, "@X", "@X", "Normalized X coordinate (0..1)", false);
    add("Y", "Image", C::Float, K::Variable, "@Y", "@Y", "Normalized Y coordinate (0..1)", false);
    add("resx", "Image", C::Variable, K::Variable, "@resx", "@resx", "Output image width in pixels", false);
    add("resy", "Image", C::Variable, K::Variable, "@resy", "@resy", "Output image height in pixels", false);
    add("xres", "Image", C::Variable, K::Variable, "@xres", "@xres", "Alias of @resx (image width)", false);
    add("yres", "Image", C::Variable, K::Variable, "@yres", "@yres", "Alias of @resy (image height)", false);
    add("uv", "Image", C::Vector, K::Variable, "@uv", "@uv", "Normalized pixel UV {X, Y, 0}", false);
    add("P", "Image", C::Vector, K::Variable, "@P", "@P", "Pixel center position {ix+0.5, iy+0.5, 0}", false);
    add("Output", "Image", C::Color, K::Variable, "Output", "Output", "Default output socket value", false);
  }
  else if (is_shader) {
    add("P", "Attribute", C::Vector, K::Variable, "v@P", "v@P", "Shading point position", false);
    add("N", "Attribute", C::Vector, K::Variable, "v@N", "v@N", "Shading surface normal", false);
    add("Output", "Attribute", C::Color, K::Variable, "Output", "Output", "Default output socket value", false);
    add("f@", "Attribute", C::Float, K::Variable, "f@", "f@name", "Float field socket", false);
    add("i@", "Attribute", C::Variable, K::Variable, "i@", "i@name", "Int field socket", false);
    add("b@", "Attribute", C::Variable, K::Variable, "b@", "b@name", "Bool field socket", false);
    add("u@", "Attribute", C::Vector, K::Variable, "u@", "u@name", "Vector2 field socket", false);
    add("v@", "Attribute", C::Vector, K::Variable, "v@", "v@name", "Vector3 field socket", false);
    add("q@", "Attribute", C::Vector, K::Variable, "q@", "q@name", "Vector4 field socket", false);
    add("c@", "Attribute", C::Color, K::Variable, "c@", "c@name", "Color field socket", false);
    add("r@", "Attribute", C::Rotation, K::Variable, "r@", "r@name", "Rotation field socket", false);
    add("4@", "Attribute", C::Matrix, K::Variable, "4@", "4@name", "4x4 matrix field socket", false);
    add("m@", "Attribute", C::Matrix, K::Variable, "m@", "m@name", "4x4 matrix field socket", false);
  }
  else {
    add("P", "Attribute", C::Vector, K::Variable, "v@P", "v@P", "Element position (vector)", false);
    add("N", "Attribute", C::Vector, K::Variable, "v@N", "v@N", "Attribute N, or geometry normal if absent", false);
    add("ptnum", "Attribute", C::Variable, K::Variable, "@ptnum", "@ptnum", "Current point index", false);
    add("edgenum", "Attribute", C::Variable, K::Variable, "@edgenum", "@edgenum", "Current edge index", false);
    add("facenum", "Attribute", C::Variable, K::Variable, "@facenum", "@facenum", "Current face index", false);
    add("primnum", "Attribute", C::Variable, K::Variable, "@primnum", "@primnum", "Alias of @facenum (face index)", false);
    add("cornernum", "Attribute", C::Variable, K::Variable, "@cornernum", "@cornernum", "Current face-corner index", false);
    add("vtxnum", "Attribute", C::Variable, K::Variable, "@vtxnum", "@vtxnum", "Alias of @cornernum (corner index)", false);
    add("curvenum", "Attribute", C::Variable, K::Variable, "@curvenum", "@curvenum", "Current curve index", false);
    add("bonenum", "Geometry", C::Variable, K::Variable, "@bonenum", "@bonenum", "Current bone index", false);
    add("index", "Attribute", C::Variable, K::Variable, "i@index", "i@index", "Current run-over element index", false);
    add("elemnum", "Attribute", C::Variable, K::Variable, "@elemnum", "@elemnum", "Alias of i@index (element index)", false);
    add("numpt", "Geometry", C::Variable, K::Variable, "@numpt", "@numpt", "Total elements in current domain", false);
    add("numelem", "Geometry", C::Variable, K::Variable, "@numelem", "@numelem", "Total elements in current domain", false);
    add("numbones", "Geometry", C::Variable, K::Variable, "numbones", "numbones", "Total number of bones", false);
    add("id", "Attribute", C::Variable, K::Variable, "i@id", "i@id", "Integer id attribute", false);
    add("geo", "Geometry", C::Variable, K::Variable, "geo", "geo", "Current geometry index (always 0)", false);
    add("geoself", "Geometry", C::Variable, K::Variable, "geoself", "geoself()", "Current geometry index (always 0)", true);
    add("f@", "Attribute", C::Float, K::Variable, "f@", "f@name", "Float attribute", false);
    add("i@", "Attribute", C::Variable, K::Variable, "i@", "i@name", "Int attribute", false);
    add("b@", "Attribute", C::Variable, K::Variable, "b@", "b@name", "Bool attribute", false);
    add("u@", "Attribute", C::Vector, K::Variable, "u@", "u@name", "Vector2 attribute", false);
    add("v@", "Attribute", C::Vector, K::Variable, "v@", "v@name", "Vector3 attribute", false);
    add("q@", "Attribute", C::Vector, K::Variable, "q@", "q@name", "Vector4 attribute", false);
    add("c@", "Attribute", C::Color, K::Variable, "c@", "c@name", "Color attribute", false);
    add("r@", "Attribute", C::Rotation, K::Variable, "r@", "r@name", "Rotation attribute", false);
    add("2@", "Attribute", C::Matrix, K::Variable, "2@", "2@name", "2x2 matrix attribute (wrangle-only)", false);
    add("3@", "Attribute", C::Matrix, K::Variable, "3@", "3@name", "3x3 matrix attribute (wrangle-only)", false);
    add("4@", "Attribute", C::Matrix, K::Variable, "4@", "4@name", "4x4 matrix attribute", false);
    add("m@", "Attribute", C::Matrix, K::Variable, "m@", "m@name", "4x4 matrix attribute", false);
    add("s@", "Attribute", C::Variable, K::Variable, "s@", "s@name", "String attribute", false);
    add("i[]@", "Attribute", C::Variable, K::Variable, "i[]@", "i[]@name", "Int array attribute", false);
    add("f[]@", "Attribute", C::Float, K::Variable, "f[]@", "f[]@name", "Float array attribute", false);
    add("v[]@", "Attribute", C::Vector, K::Variable, "v[]@", "v[]@name", "Vector3 array attribute", false);
    add("s[]@", "Attribute", C::Variable, K::Variable, "s[]@", "s[]@name", "String array attribute", false);
    add("c[]@", "Attribute", C::Color, K::Variable, "c[]@", "c[]@name", "Color array attribute", false);
    add("r[]@", "Attribute", C::Rotation, K::Variable, "r[]@", "r[]@name", "Rotation array attribute", false);
  }

  /* ---- Image Wrangle Functions ---- */
  if (is_image) {
    add("pixel", "Image", C::Float, K::Function, "pixel", "pixel(input, x, y)", "Read integer texel (no filtering)", true);
    add("buffer", "Image", C::Float, K::Function, "buffer", "buffer(input, x, y, [mode])", "Bilinear sample at float pixel coords", true);
    add("setpixel", "Image", C::Float, K::Function, "setpixel", "setpixel(output, x, y, val, [mode])", "Write/scatter to an output pixel", true);
    add("image_width", "Image", C::Variable, K::Function, "image_width", "image_width(input)", "Input image width in pixels", true);
    add("image_height", "Image", C::Variable, K::Function, "image_height", "image_height(input)", "Input image height in pixels", true);
  }

  /* ---- Float & Math ---- */
  add("sin", "Float", C::Float, K::Function, "sin", "sin(x)", "Sine (x in radians)", true);
  add("cos", "Float", C::Float, K::Function, "cos", "cos(x)", "Cosine (x in radians)", true);
  add("tan", "Float", C::Float, K::Function, "tan", "tan(x)", "Tangent (x in radians)", true);
  add("asin", "Float", C::Float, K::Function, "asin", "asin(x)", "Arc sine -> radians", true);
  add("acos", "Float", C::Float, K::Function, "acos", "acos(x)", "Arc cosine -> radians", true);
  add("atan", "Float", C::Float, K::Function, "atan", "atan(x)", "Arc tangent -> radians", true);
  add("atan2", "Float", C::Float, K::Function, "atan2", "atan2(y, x)", "Signed angle of (x, y) in radians", true);
  add("abs", "Float", C::Float, K::Function, "abs", "abs(x)", "Absolute value", true);
  add("floor", "Float", C::Float, K::Function, "floor", "floor(x)", "Round down to integer", true);
  add("ceil", "Float", C::Float, K::Function, "ceil", "ceil(x)", "Round up to integer", true);
  add("round", "Float", C::Float, K::Function, "round", "round(x)", "Round to nearest integer", true);
  add("trunc", "Float", C::Float, K::Function, "trunc", "trunc(x)", "Drop fractional part toward 0", true);
  add("sqrt", "Float", C::Float, K::Function, "sqrt", "sqrt(x)", "Square root", true);
  add("exp", "Float", C::Float, K::Function, "exp", "exp(x)", "Natural exponential e^x", true);
  add("log", "Float", C::Float, K::Function, "log", "log(x)", "Natural logarithm ln(x)", true);
  add("pow", "Float", C::Float, K::Function, "pow", "pow(x, y)", "Raise x to power y", true);
  add("min", "Float", C::Float, K::Function, "min", "min(a, b) / min(arr)", "Smaller value or array minimum", true);
  add("max", "Float", C::Float, K::Function, "max", "max(a, b) / max(arr)", "Larger value or array maximum", true);
  add("clamp", "Float", C::Float, K::Function, "clamp", "clamp(x, lo, hi)", "Restrict x to [lo, hi]", true);
  add("radians", "Float", C::Float, K::Function, "radians", "radians(deg)", "Convert degrees to radians", true);
  add("degrees", "Float", C::Float, K::Function, "degrees", "degrees(rad)", "Convert radians to degrees", true);
  add("sign", "Float", C::Float, K::Function, "sign", "sign(x)", "Sign: -1, 0, or +1", true);
  add("fract", "Float", C::Float, K::Function, "fract", "fract(x)", "Fractional part x - floor(x)", true);
  add("frac", "Float", C::Float, K::Function, "frac", "frac(x)", "Alias of fract(x)", true);
  add("mix", "Float", C::Float, K::Function, "mix", "mix(a, b, t)", "Linear blend from a to b by t", true);
  add("lerp", "Float", C::Float, K::Function, "lerp", "lerp(a, b, t)", "Alias of mix(a, b, t)", true);
  add("map", "Float", C::Float, K::Function, "map", "map(val, in_min, in_max, out_min, out_max)", "Remap value between ranges", true);
  add("smooth", "Float", C::Float, K::Function, "smooth", "smooth(val) / smooth(min, max, val)", "Smooth Hermite 0..1 curve", true);
  add("smoothstep", "Float", C::Float, K::Function, "smoothstep", "smoothstep(min, max, val)", "Smooth 0..1 transition from min to max", true);
  add("noise", "Float", C::Float, K::Function, "noise", "noise(P, [scale, detail, ...])", "Procedural Perlin/fractal noise", true);
  if (is_geo) {
    add("voronoi", "Float", C::Float, K::Function, "voronoi", "voronoi(P, [scale, ..., feature, metric])", "Voronoi cellular distance", true);
  }
  add("hash", "Float", C::Float, K::Function, "hash", "hash(seed, [seed2])", "Deterministic hash from value", true);
  add("rand", "Float", C::Float, K::Function, "rand", "rand([seed], [seed2])", "Random 0..1 float (or vector)", true);
  add("float", "Float", C::Float, K::Function, "float", "float(x)", "Convert to float", true);
  add("int", "Float", C::Float, K::Function, "int", "int(x)", "Convert to int", true);
  add("bool", "Float", C::Float, K::Function, "bool", "bool(x)", "Convert to bool", true);

  if (is_shader) {
    add("ddx", "Float", C::Float, K::Function, "ddx", "ddx(x)", "Screen-space X derivative (EEVEE)", true);
    add("ddy", "Float", C::Float, K::Function, "ddy", "ddy(x)", "Screen-space Y derivative (EEVEE)", true);
    add("fwidth", "Float", C::Float, K::Function, "fwidth", "fwidth(x)", "abs(ddx(x)) + abs(ddy(x)) (EEVEE)", true);
    add("dFdx", "Float", C::Float, K::Function, "dFdx", "dFdx(x)", "GLSL alias of ddx(x)", true);
    add("dFdy", "Float", C::Float, K::Function, "dFdy", "dFdy(x)", "GLSL alias of ddy(x)", true);
  }

  /* ---- Vector & Color ---- */
  add("length", "Vector", C::Vector, K::Function, "length", "length(v)", "Vector length (or array count)", true);
  add("distance", "Vector", C::Vector, K::Function, "distance", "distance(a, b)", "Euclidean distance between a and b", true);
  add("dot", "Vector", C::Vector, K::Function, "dot", "dot(a, b)", "Dot product of two vectors", true);
  add("cross", "Vector", C::Vector, K::Function, "cross", "cross(a, b)", "Cross product (2D->float, 3D->vector)", true);
  add("normalize", "Vector", C::Vector, K::Function, "normalize", "normalize(v)", "Unit-length vector in same direction", true);
  add("reflect", "Vector", C::Vector, K::Function, "reflect", "reflect(I, N)", "Reflect incident vector I across normal N", true);
  add("refract", "Vector", C::Vector, K::Function, "refract", "refract(I, N, eta)", "Refract vector I across normal N (IOR ratio eta)", true);
  add("vector2", "Vector", C::Vector, K::Function, "vector2", "vector2(x, y)", "Construct 2D vector", true);
  add("vec2", "Vector", C::Vector, K::Function, "vec2", "vec2(x, y)", "Alias of vector2", true);
  add("vector", "Vector", C::Vector, K::Function, "vector", "vector(x, y, z)", "Construct 3D vector", true);
  add("vec3", "Vector", C::Vector, K::Function, "vec3", "vec3(x, y, z)", "Alias of vector", true);
  add("vector4", "Vector", C::Vector, K::Function, "vector4", "vector4(x, y, z, w)", "Construct 4D vector", true);
  add("vec4", "Vector", C::Vector, K::Function, "vec4", "vec4(x, y, z, w)", "Alias of vector4", true);
  add("set", "Vector", C::Vector, K::Function, "set", "set(x, y, z)", "Pack scalars/vectors into vector2/3/4", true);
  add("color", "Color", C::Color, K::Function, "color", "color(r, g, b, [a])", "Construct RGBA color", true);
  add("hsvtorgb", "Color", C::Color, K::Function, "hsvtorgb", "hsvtorgb(h, s, v)", "Convert HSV (0..1) to RGB", true);
  add("rgbtohsv", "Color", C::Color, K::Function, "rgbtohsv", "rgbtohsv(r, g, b)", "Convert RGB (0..1) to HSV", true);

  /* ---- Members / Swizzles ---- */
  add("x", "Member", C::Member, K::Member, "x", ".x", "1st vector component (float)", false);
  add("y", "Member", C::Member, K::Member, "y", ".y", "2nd vector component (float)", false);
  add("z", "Member", C::Member, K::Member, "z", ".z", "3rd vector component (float)", false);
  add("w", "Member", C::Member, K::Member, "w", ".w", "4th vector component (float)", false);
  add("r", "Member", C::Member, K::Member, "r", ".r", "Red color channel (float)", false);
  add("g", "Member", C::Member, K::Member, "g", ".g", "Green color channel (float)", false);
  add("b", "Member", C::Member, K::Member, "b", ".b", "Blue color channel (float)", false);
  add("a", "Member", C::Member, K::Member, "a", ".a", "Alpha color channel (float)", false);
  add("xy", "Member", C::Member, K::Member, "xy", ".xy", "Swizzle -> vector2", false);
  add("xz", "Member", C::Member, K::Member, "xz", ".xz", "Swizzle -> vector2", false);
  add("yz", "Member", C::Member, K::Member, "yz", ".yz", "Swizzle -> vector2", false);
  add("zx", "Member", C::Member, K::Member, "zx", ".zx", "Swizzle -> vector2", false);
  add("xyz", "Member", C::Member, K::Member, "xyz", ".xyz", "Swizzle -> vector", false);
  add("zxy", "Member", C::Member, K::Member, "zxy", ".zxy", "Swizzle -> vector", false);
  add("rgb", "Member", C::Member, K::Member, "rgb", ".rgb", "RGB channels -> vector", false);
  add("rgba", "Member", C::Member, K::Member, "rgba", ".rgba", "RGBA channels -> vector4", false);

  /* ---- Matrix & Rotation ---- */
  add("matrix", "Matrix", C::Matrix, K::Function, "matrix", "matrix(...)", "Construct 4x4 matrix (col-major)", true);
  add("mat4", "Matrix", C::Matrix, K::Function, "mat4", "mat4(...)", "Alias of matrix (4x4)", true);
  add("matrix4", "Matrix", C::Matrix, K::Function, "matrix4", "matrix4(...)", "Alias of matrix (4x4)", true);
  add("matrix2", "Matrix", C::Matrix, K::Function, "matrix2", "matrix2(...)", "Construct 2x2 matrix", true);
  add("mat2", "Matrix", C::Matrix, K::Function, "mat2", "mat2(...)", "Alias of matrix2", true);
  add("matrix3", "Matrix", C::Matrix, K::Function, "matrix3", "matrix3(...)", "Construct 3x3 matrix", true);
  add("mat3", "Matrix", C::Matrix, K::Function, "mat3", "mat3(...)", "Alias of matrix3", true);
  add("ident", "Matrix", C::Matrix, K::Function, "ident", "ident()", "Identity matrix", true);
  add("invert", "Matrix", C::Matrix, K::Function, "invert", "invert(m)", "Inverse matrix (or rotation on CPU)", true);
  add("transpose", "Matrix", C::Matrix, K::Function, "transpose", "transpose(m)", "Transpose rows and columns", true);
  add("determinant", "Matrix", C::Matrix, K::Function, "determinant", "determinant(m)", "Matrix determinant", true);
  add("det", "Matrix", C::Matrix, K::Function, "det", "det(m)", "Alias of determinant(m)", true);
  add("transform_point", "Matrix", C::Matrix, K::Function, "transform_point", "transform_point(v, m)", "Transform 3D position by 4x4 matrix", true);
  add("transform_direction", "Matrix", C::Matrix, K::Function, "transform_direction", "transform_direction(v, m)", "Transform direction (ignores translation)", true);
  add("project_point", "Matrix", C::Matrix, K::Function, "project_point", "project_point(v, m)", "Transform position with perspective divide", true);
  add("rotation", "Rotation", C::Rotation, K::Function, "rotation", "rotation(x, y, z, w)", "Construct quaternion rotation", true);
  add("quaternion", "Rotation", C::Rotation, K::Function, "quaternion", "quaternion(angle, axis)", "Construct quaternion rotation", true);
  add("quat", "Rotation", C::Rotation, K::Function, "quat", "quat(angle, axis)", "Alias of quaternion", true);

  if (is_geo) {
    add("combine_transform", "Matrix", C::Matrix, K::Function, "combine_transform", "combine_transform(t, r, [s])", "Build 4x4 matrix from loc, rot, scale", true);
    add("translation", "Matrix", C::Matrix, K::Function, "translation", "translation(m)", "Extract translation vector from 4x4 matrix", true);
    add("scale", "Matrix", C::Matrix, K::Function, "scale", "scale(m)", "Extract scale vector from 4x4 matrix", true);
    add("svd", "Matrix", C::Matrix, K::Function, "svd", "svd(m, U, s, V)", "Singular value decomposition m = U*diag(s)*V^T", true);
    add("svddecomp", "Matrix", C::Matrix, K::Function, "svddecomp", "svddecomp(m, U, s, V)", "Alias of svd", true);
    add("pd", "Matrix", C::Matrix, K::Function, "pd", "pd(m, R, S)", "Polar decomposition m = R*S", true);
    add("polardecomp", "Matrix", C::Matrix, K::Function, "polardecomp", "polardecomp(m, R, S)", "Alias of pd", true);
    add("polar_decomp", "Matrix", C::Matrix, K::Function, "polar_decomp", "polar_decomp(m, R, S)", "Alias of pd", true);
    add("eigen", "Matrix", C::Matrix, K::Function, "eigen", "eigen(m, evals, evecs)", "Symmetric eigendecomposition", true);
    add("eigendecomp", "Matrix", C::Matrix, K::Function, "eigendecomp", "eigendecomp(m, evals, evecs)", "Alias of eigen", true);
    add("eigen_decomp", "Matrix", C::Matrix, K::Function, "eigen_decomp", "eigen_decomp(m, evals, evecs)", "Alias of eigen", true);

    add("invert_rotation", "Rotation", C::Rotation, K::Function, "invert_rotation", "invert_rotation(q)", "Inverse quaternion rotation", true);
    add("qinvert", "Rotation", C::Rotation, K::Function, "qinvert", "qinvert(q)", "Inverse quaternion rotation", true);
    add("rotate_rotation", "Rotation", C::Rotation, K::Function, "rotate_rotation", "rotate_rotation(a, b)", "Combine two rotations (a then b)", true);
    add("qmultiply", "Rotation", C::Rotation, K::Function, "qmultiply", "qmultiply(a, b)", "Multiply two quaternions", true);
    add("rotate", "Rotation", C::Rotation, K::Function, "rotate", "rotate(x, angle, axis)", "Rotate vector/matrix/quat around axis", true);
    add("qrotate", "Rotation", C::Rotation, K::Function, "qrotate", "qrotate(q, v)", "Rotate vector v by quaternion q", true);
    add("slerp", "Rotation", C::Rotation, K::Function, "slerp", "slerp(a, b, t)", "Spherical linear interpolation of rotations", true);
    add("dihedral", "Rotation", C::Rotation, K::Function, "dihedral", "dihedral(from, to)", "Shortest rotation aligning from -> to", true);
    add("eulertoquaternion", "Rotation", C::Rotation, K::Function, "eulertoquaternion", "eulertoquaternion(rad, order)", "Euler angles (radians) -> quaternion", true);
    add("quaterniontoeuler", "Rotation", C::Rotation, K::Function, "quaterniontoeuler", "quaterniontoeuler(q, order)", "Quaternion -> Euler angles (radians)", true);
    add("qconvert", "Rotation", C::Rotation, K::Function, "qconvert", "qconvert(q)", "Convert quaternion to 3x3 matrix", true);
    add("qdistance", "Rotation", C::Rotation, K::Function, "qdistance", "qdistance(a, b)", "Angle between two rotations (radians)", true);
    add("to_euler", "Rotation", C::Rotation, K::Function, "to_euler", "to_euler(m)", "Convert matrix to XYZ Euler radians", true);
    add("lookat", "Rotation", C::Rotation, K::Function, "lookat", "lookat(from, to, [up])", "Build 3x3 look-at orientation matrix", true);
  }

  /* ---- Channels ---- */
  if (is_geo || is_shader) {
    add("chf", "Channel", C::Float, K::Function, "chf", "chf(\"name\")", "Create/read Float input parameter", true);
    add("chi", "Channel", C::Variable, K::Function, "chi", "chi(\"name\")", "Create/read Int input parameter", true);
    add("chv", "Channel", C::Vector, K::Function, "chv", "chv(\"name\")", "Create/read Vector3 input parameter", true);
    add("chb", "Channel", C::Variable, K::Function, "chb", "chb(\"name\")", "Create/read Bool input parameter", true);
    add("chc", "Channel", C::Color, K::Function, "chc", "chc(\"name\")", "Create/read Color input parameter", true);
    add("chm", "Channel", C::Matrix, K::Function, "chm", "chm(\"name\")", "Create/read 4x4 Matrix input parameter", true);
    add("chr", "Channel", C::Rotation, K::Function, "chr", "chr(\"name\")", "Create/read Rotation input parameter", true);
  }
  if (is_geo) {
    add("chu", "Channel", C::Vector, K::Function, "chu", "chu(\"name\")", "Create/read Vector2 input parameter", true);
    add("chq", "Channel", C::Vector, K::Function, "chq", "chq(\"name\")", "Create/read Vector4 input parameter", true);
    add("ch2", "Channel", C::Matrix, K::Function, "ch2", "ch2(\"name\")", "Create/read 2x2 Matrix parameter", true);
    add("ch3", "Channel", C::Matrix, K::Function, "ch3", "ch3(\"name\")", "Create/read 3x3 Matrix parameter", true);
    add("ch4", "Channel", C::Matrix, K::Function, "ch4", "ch4(\"name\")", "Create/read 4x4 Matrix parameter", true);
    add("chs", "Channel", C::Variable, K::Function, "chs", "chs(\"name\")", "Create/read String input parameter", true);
    add("cht", "Channel", C::Variable, K::Function, "cht", "cht(\"code\")", "Inline code snippet from String socket", true);
    add("chramp", "Channel", C::Color, K::Function, "chramp", "chramp(\"name\", pos)", "Sample Color Ramp input at pos (0..1)", true);
    add("chcurve", "Channel", C::Float, K::Function, "chcurve", "chcurve(\"name\", val, [factor])", "Evaluate Curve input on float/vec/color", true);
    add("valuetostring", "String", C::Variable, K::Function, "valuetostring", "valuetostring(val, before, [after])", "Format number with zero-padding", true);
    add("format", "String", C::Variable, K::Function, "format", "format(fmt, ...)", "Format values into string ({:.2f} / %d)", true);
  }

  /* ---- Arrays ---- */
  add("array", "Array", C::Variable, K::Function, "array", "array(a, b, ...)", "Create/join array (or list channel)", true);
  if (is_geo) {
    add("stringarray", "Array", C::Variable, K::Function, "stringarray", "stringarray()", "Create empty string[] array", true);
  }
  add("len", "Array", C::Variable, K::Function, "len", "len(arr)", "Number of elements in array", true);
  add("append", "Array", C::Variable, K::Function, "append", "append(arr, item, ...)", "Append item(s) to array in place", true);
  add("insert", "Array", C::Variable, K::Function, "insert", "insert(arr, idx, item)", "Insert item at index in place", true);
  add("removeindex", "Array", C::Variable, K::Function, "removeindex", "removeindex(arr, idx)", "Remove item at index in place", true);
  add("removevalue", "Array", C::Variable, K::Function, "removevalue", "removevalue(arr, val)", "Remove first matching value in place", true);
  add("sort", "Array", C::Variable, K::Function, "sort", "sort(arr)", "Sort array ascending in place", true);
  if (is_geo) {
    add("sortorder", "Array", C::Variable, K::Function, "sortorder", "sortorder(arr, [sign])", "Indices that sort arr (1 asc, -1 desc)", true);
    add("sortbyorder", "Array", C::Variable, K::Function, "sortbyorder", "sortbyorder(arr, order)", "Reorder array using index array", true);
  }
  add("reverse", "Array", C::Variable, K::Function, "reverse", "reverse(arr)", "Return reversed copy of array", true);
  add("sum", "Array", C::Variable, K::Function, "sum", "sum(arr)", "Sum of all array elements", true);
  add("unique", "Array", C::Variable, K::Function, "unique", "unique(arr)", "Return copy with duplicates removed", true);
  add("find", "Array", C::Variable, K::Function, "find", "find(arr, val)", "Find index (int) or all indices (int[])", true);
  add("union", "Array", C::Variable, K::Function, "union", "union(a, b)", "Unique items in a or b", true);
  add("subtract", "Array", C::Variable, K::Function, "subtract", "subtract(a, b)", "Unique items in a but not b", true);
  add("intersect", "Array", C::Variable, K::Function, "intersect", "intersect(a, b)", "Unique items in both a and b", true);
  add("slice", "Array", C::Variable, K::Function, "slice", "slice(arr, start, [end], [step])", "Sub-array slice (supports negative indices)", true);

  /* ---- Geometry, Bones, Topology, Spatial & Fields (Geometry Wrangle only) ---- */
  if (is_geo) {
    add("npoints", "Geometry", C::Variable, K::Function, "npoints", "npoints([geo])", "Total point count", true);
    add("nedges", "Geometry", C::Variable, K::Function, "nedges", "nedges([geo])", "Total edge count", true);
    add("nfaces", "Geometry", C::Variable, K::Function, "nfaces", "nfaces([geo])", "Total face count", true);
    add("ncorners", "Geometry", C::Variable, K::Function, "ncorners", "ncorners([geo])", "Total face-corner count", true);
    add("nbones", "Geometry", C::Variable, K::Function, "nbones", "nbones([geo])", "Total bone count", true);

    add("point", "Geometry", C::Variable, K::Function, "point", "point(geo, \"attr\", idx)", "Read attribute from a point", true);
    add("edge", "Geometry", C::Variable, K::Function, "edge", "edge(geo, \"attr\", idx)", "Read attribute from an edge", true);
    add("face", "Geometry", C::Variable, K::Function, "face", "face(geo, \"attr\", idx)", "Read attribute from a face", true);
    add("corner", "Geometry", C::Variable, K::Function, "corner", "corner(geo, \"attr\", idx)", "Read attribute from a face corner", true);
    add("curve", "Geometry", C::Variable, K::Function, "curve", "curve(geo, \"attr\", idx)", "Read attribute from a curve", true);
    add("instance", "Geometry", C::Variable, K::Function, "instance", "instance(geo, \"attr\", idx)", "Read attribute from an instance", true);
    add("bone", "Geometry", C::Variable, K::Function, "bone", "bone(geo, \"attr\", idx)", "Read attribute/transform from a bone", true);
    add("findbone", "Geometry", C::Variable, K::Function, "findbone", "findbone(geo, \"name\")", "Find bone index by name (-1 if missing)", true);
    add("bonelocal", "Geometry", C::Matrix, K::Function, "bonelocal", "bonelocal(geo, idx)", "Parent-local pose delta matrix from rest", true);
    add("bonelength", "Geometry", C::Float, K::Function, "bonelength", "bonelength(geo, idx)", "Read bone posed length", true);
    add("boneparent", "Geometry", C::Variable, K::Function, "boneparent", "boneparent(geo, idx)", "Read parent bone index (-1 if root)", true);

    add("addpoint", "Geometry", C::Variable, K::Function, "addpoint", "addpoint(0, pos)", "Add new point and return its index", true);
    add("addprim", "Geometry", C::Variable, K::Function, "addprim", "addprim(0, type, pts, [close])", "Create edge, face, or curve from points", true);
    add("add_prim", "Geometry", C::Variable, K::Function, "add_prim", "add_prim(0, type, pts, [close])", "Alias of addprim", true);
    add("setattribute", "Geometry", C::Variable, K::Function, "setattribute", "setattribute(0, domain, idx, \"name\", val, [mode])", "Write attribute on any element", true);
    add("delete_geometry", "Geometry", C::Variable, K::Function, "delete_geometry", "delete_geometry(0, domain, idx, [mode])", "Mark element for deletion", true);

    add("pointneighbours", "Topology", C::Variable, K::Function, "pointneighbours", "pointneighbours(geo, pt)", "Connected neighbor point indices -> int[]", true);
    add("point_neighbours", "Topology", C::Variable, K::Function, "point_neighbours", "point_neighbours(geo, pt)", "Alias of pointneighbours", true);
    add("pointneighbors", "Topology", C::Variable, K::Function, "pointneighbors", "pointneighbors(geo, pt)", "Alias of pointneighbours", true);
    add("point_neighbors", "Topology", C::Variable, K::Function, "point_neighbors", "point_neighbors(geo, pt)", "Alias of pointneighbours", true);
    add("neighbours", "Topology", C::Variable, K::Function, "neighbours", "neighbours(geo, pt)", "Alias of pointneighbours", true);
    add("neighbors", "Topology", C::Variable, K::Function, "neighbors", "neighbors(geo, pt)", "Alias of pointneighbours", true);
    add("pointedges", "Topology", C::Variable, K::Function, "pointedges", "pointedges(geo, pt)", "Edges connected to point -> int[]", true);
    add("pointfaces", "Topology", C::Variable, K::Function, "pointfaces", "pointfaces(geo, pt)", "Faces sharing point -> int[]", true);
    add("pointcorners", "Topology", C::Variable, K::Function, "pointcorners", "pointcorners(geo, pt)", "Face corners at point -> int[]", true);
    add("edgepoints", "Topology", C::Variable, K::Function, "edgepoints", "edgepoints(geo, edge)", "Two endpoint indices of edge -> int[]", true);
    add("edgefaces", "Topology", C::Variable, K::Function, "edgefaces", "edgefaces(geo, edge)", "Faces sharing edge -> int[]", true);
    add("edgecorners", "Topology", C::Variable, K::Function, "edgecorners", "edgecorners(geo, edge)", "Face corners using edge -> int[]", true);
    add("facepoints", "Topology", C::Variable, K::Function, "facepoints", "facepoints(geo, face)", "Ordered point indices of face -> int[]", true);
    add("faceedges", "Topology", C::Variable, K::Function, "faceedges", "faceedges(geo, face)", "Ordered edge indices of face -> int[]", true);
    add("faceneighbours", "Topology", C::Variable, K::Function, "faceneighbours", "faceneighbours(geo, face)", "Edge-adjacent face indices -> int[]", true);
    add("facecorners", "Topology", C::Variable, K::Function, "facecorners", "facecorners(geo, face)", "Ordered corner indices of face -> int[]", true);
    add("cornerface", "Topology", C::Variable, K::Function, "cornerface", "cornerface(geo, corner)", "Face index containing corner -> int", true);
    add("cornerorder", "Topology", C::Variable, K::Function, "cornerorder", "cornerorder(geo, corner)", "Position of corner within its face -> int", true);
    add("cornerpoint", "Topology", C::Variable, K::Function, "cornerpoint", "cornerpoint(geo, corner)", "Point index of corner -> int", true);
    add("corneredges", "Topology", C::Variable, K::Function, "corneredges", "corneredges(geo, corner)", "Prev and next edges at corner -> int[]", true);
    add("facesedge", "Topology", C::Variable, K::Function, "facesedge", "facesedge(geo, face0, face1)", "Shared edge between two faces (-1 if none)", true);
    add("equivalentcorner", "Topology", C::Variable, K::Function, "equivalentcorner", "equivalentcorner(geo, edge, corner)", "Opposite corner across shared edge", true);
    add("prevedge", "Topology", C::Variable, K::Function, "prevedge", "prevedge(geo, corner)", "Previous edge along face from corner", true);
    add("nextedge", "Topology", C::Variable, K::Function, "nextedge", "nextedge(geo, corner)", "Next edge along face from corner", true);
    add("offsetcorner", "Topology", C::Variable, K::Function, "offsetcorner", "offsetcorner(geo, corner, [offset])", "Step N corners around same face", true);
    add("pointcurve", "Topology", C::Variable, K::Function, "pointcurve", "pointcurve(geo, pt, [curve_i, order])", "Curve index and point order on curve", true);
    add("curvepoints", "Topology", C::Variable, K::Function, "curvepoints", "curvepoints(geo, curve)", "Ordered point indices of curve -> int[]", true);
    add("nearestpoints", "Topology", C::Variable, K::Function, "nearestpoints", "nearestpoints(geo, k_or_r, mode, [pos])", "Find nearest point indices by count/radius", true);
    add("valuetoindex", "Topology", C::Variable, K::Function, "valuetoindex", "valuetoindex(geo, domain, \"attr\", val)", "Element indices where attribute == val", true);

    add("raycast", "Geometry", C::Variable, K::Function, "raycast", "raycast(geo, origin, dir, len, [hit, pos, n, dist])", "Cast ray and hit closest surface", true);
    add("raycastall", "Geometry", C::Variable, K::Function, "raycastall", "raycastall(geo, origin, dir, len)", "Cast ray and collect all hits -> ray[]", true);
    add("raycast_all", "Geometry", C::Variable, K::Function, "raycast_all", "raycast_all(geo, origin, dir, len)", "Alias of raycastall", true);
    add("rayishit", "Geometry", C::Variable, K::Function, "rayishit", "rayishit(r)", "1 if ray hit surface, 0 otherwise", true);
    add("rayhitpos", "Geometry", C::Vector, K::Function, "rayhitpos", "rayhitpos(r)", "Hit position of ray -> vector", true);
    add("rayhitnormal", "Geometry", C::Vector, K::Function, "rayhitnormal", "rayhitnormal(r)", "Surface normal at ray hit -> vector", true);
    add("rayhitdist", "Geometry", C::Float, K::Function, "rayhitdist", "rayhitdist(r)", "Distance to ray hit -> float", true);
    add("bboxmin", "Geometry", C::Vector, K::Function, "bboxmin", "bboxmin([geo])", "Bounding box minimum corner -> vector", true);
    add("bboxmax", "Geometry", C::Vector, K::Function, "bboxmax", "bboxmax([geo])", "Bounding box maximum corner -> vector", true);
    add("boundingbox", "Geometry", C::Vector, K::Function, "boundingbox", "boundingbox([geo], [min, max])", "Bounding box min & max corners", true);
    add("geometry_proximity", "Geometry", C::Float, K::Function, "geometry_proximity", "geometry_proximity(geo, domain, pos, [hit_p, dist])", "Closest point & distance to geometry", true);
    add("sample_nearest_surface", "Geometry", C::Variable, K::Function, "sample_nearest_surface", "sample_nearest_surface(geo, \"attr\", pos)", "Sample attribute on nearest surface", true);

    add("accumulate", "Field", C::Float, K::Function, "accumulate", "accumulate(val, [group])", "Running prefix sum across elements", true);
    add("field_average", "Field", C::Float, K::Function, "field_average", "field_average(\"attr\")", "Mean value of attribute across domain", true);
    add("field_min", "Field", C::Float, K::Function, "field_min", "field_min(\"attr\")", "Minimum value of attribute across domain", true);
    add("field_max", "Field", C::Float, K::Function, "field_max", "field_max(\"attr\")", "Maximum value of attribute across domain", true);
    add("field_minmax", "Field", C::Vector, K::Function, "field_minmax", "field_minmax(\"attr\")", "Min and max lengths {min, max, 0}", true);
  }

  /* Bind owned usage strings now that r_owned_names will no longer reallocate. */
  for (const int64_t i : r_items.index_range()) {
    const int idx = usage_owned_idx[i];
    if (idx >= 0) {
      r_items[i].usage = r_owned_names[idx];
    }
  }
}

void gather_completions(Vector<std::string> &r_owned_names,
                        Vector<expression::CompletionItem> &r_items,
                        const bool shader_material)
{
  gather_completions(
      r_owned_names, r_items, shader_material ? WrangleMode::Shader : WrangleMode::Geometry);
}

/* -------------------------------------------------------------------- */
/** \name Call-help documentation (shown inside `fn(...)`)
 * \{ */

int gather_call_help(const StringRef fn,
                     const WrangleMode mode,
                     char (*out)[WRANGLE_SUGGEST_LINE_MAX],
                     const int max_num)
{
  if (out == nullptr || max_num <= 0 || fn.is_empty()) {
    return 0;
  }

  int n = 0;
  auto row_raw = [&](const StringRef s) {
    if (n >= max_num) {
      return;
    }
    s.copy_utf8_truncated(out[n]);
    n++;
  };
  auto sig = [&](const char *signature, const char *types_csv) {
    if (n >= max_num) {
      return;
    }
    std::string packed(signature);
    if (types_csv != nullptr && types_csv[0] != '\0') {
      packed.push_back('\x1f');
      packed += types_csv;
    }
    StringRef(packed).copy_utf8_truncated(out[n]);
    n++;
  };
  auto info = [&](const char *text) { row_raw(IFACE_(text)); };
  auto ex = [&](const char *example) { row_raw(example); };

  const bool is_geo = (mode == WrangleMode::Geometry);
  const bool is_shader = (mode == WrangleMode::Shader);
  const bool is_image = (mode == WrangleMode::Image);

  /* ---- Image Wrangle builtins ---- */
  if (is_image) {
    if (fn == "pixel") {
      sig("pixel(input, x, y) -> color/float/vec", "image,int,int");
      info("  Read one exact texel with no filtering (out-of-bounds clamps to edge).");
      info("  input: Field socket name (unquoted or \"name\")");
      info("  x, y: integer pixel coordinates (0..@resx-1, 0..@resy-1)");
      ex("  e.g. Output = pixel(Image, @ix + 1, @iy);");
      return n;
    }
    if (fn == "buffer") {
      sig("buffer(input, x, y, [mode]) -> color/float/vec", "image,float,float,enum");
      info("  Bilinearly sample an input image at floating-point pixel coordinates.");
      info("  input: Field socket name   x, y: float pixel coordinates");
      info("  mode: \"clamp\" (default) or \"repeat\" (wrap across edges)");
      ex("  e.g. Output = buffer(Image, @ix + 0.5, @iy + 0.5, \"repeat\");");
      return n;
    }
    if (fn == "setpixel") {
      sig("setpixel(output, x, y, value, [mode]) -> int", "output,int,int,value,enum");
      info("  Scatter/write a value to an arbitrary pixel of an Output socket (returns 1 if in-bounds).");
      info("  output: Output socket name   x, y: integer target pixel");
      info("  value: value matching output type");
      info("  mode: \"set\" (default), \"sum\" (accumulate), \"min\", or \"max\"");
      ex("  e.g. setpixel(Output, @resx - 1 - @ix, @iy, @Image, \"set\");");
      return n;
    }
    if (fn == "image_width" || fn == "image_height") {
      sig(fn == "image_width" ? "image_width(input) -> int" : "image_height(input) -> int",
          "image");
      info(fn == "image_width" ? "  Width of the connected input image in pixels." :
                                 "  Height of the connected input image in pixels.");
      info("  input: Field socket name (unquoted or \"name\")");
      return n;
    }
  }

  /* ---- Shader derivatives ---- */
  if (is_shader && ELEM(fn, "ddx", "ddy", "fwidth", "dFdx", "dFdy")) {
    if (fn == "ddx" || fn == "dFdx") {
      sig("ddx(x) -> float/vec", "num");
      info("  Screen-space horizontal rate of change per pixel (EEVEE only).");
    }
    else if (fn == "ddy" || fn == "dFdy") {
      sig("ddy(x) -> float/vec", "num");
      info("  Screen-space vertical rate of change per pixel (EEVEE only).");
    }
    else {
      sig("fwidth(x) -> float/vec", "num");
      info("  Filter width abs(ddx(x)) + abs(ddy(x)), useful for anti-aliasing (EEVEE only).");
    }
    info("  x: float or vector expression varying across the surface");
    return n;
  }

  /* ---- Math, Trig & Interpolation ---- */
  if (ELEM(fn, "sin", "cos", "tan")) {
    sig(fn == "sin" ? "sin(x) -> float/vec" :
        fn == "cos" ? "cos(x) -> float/vec" :
                      "tan(x) -> float/vec",
        "num");
    info("  Trigonometric function (component-wise on vectors).");
    info("  x: angle in RADIANS (use radians(deg) to convert degrees)");
    return n;
  }
  if (ELEM(fn, "asin", "acos", "atan")) {
    sig(fn == "asin" ? "asin(x) -> float/vec" :
        fn == "acos" ? "acos(x) -> float/vec" :
                       "atan(x) -> float/vec",
        "num");
    info("  Inverse trigonometric function; returns angle in RADIANS.");
    if (fn != "atan") {
      info("  x: value in [-1, 1] (values outside are clamped)");
    }
    else {
      info("  x: tangent ratio (for full 360-degree angle use atan2(y, x))");
    }
    return n;
  }
  if (fn == "atan2") {
    sig("atan2(y, x) -> float/vec", "float,float");
    info("  Signed angle in RADIANS (-PI..PI) from +X axis to point (x, y).");
    info("  y: vertical component (note: y comes FIRST!)   x: horizontal component");
    return n;
  }
  if (ELEM(fn, "radians", "degrees")) {
    sig(fn == "radians" ? "radians(deg) -> float/vec" : "degrees(rad) -> float/vec", "num");
    info(fn == "radians" ? "  Convert angle from degrees to radians (deg * PI / 180)." :
                           "  Convert angle from radians to degrees (rad * 180 / PI).");
    return n;
  }
  if (ELEM(fn, "abs", "floor", "ceil", "round", "trunc", "sign", "fract", "frac")) {
    if (fn == "abs") {
      sig("abs(x) -> int/float/vec", "num");
      info("  Absolute (non-negative) value; works on int, float, or vector.");
    }
    else if (fn == "floor") {
      sig("floor(x) -> float/vec", "num");
      info("  Largest integer <= x (e.g. floor(1.9)=1, floor(-1.2)=-2).");
    }
    else if (fn == "ceil") {
      sig("ceil(x) -> float/vec", "num");
      info("  Smallest integer >= x (e.g. ceil(1.1)=2, ceil(-1.9)=-1).");
    }
    else if (fn == "round") {
      sig("round(x) -> float/vec", "num");
      info("  Round x to the nearest integer (component-wise on vectors).");
    }
    else if (fn == "trunc") {
      sig("trunc(x) -> float/vec", "num");
      info("  Remove decimal part toward zero (e.g. trunc(-1.9)=-1).");
    }
    else if (fn == "sign") {
      sig("sign(x) -> float/vec", "num");
      info("  Returns -1 when x < 0, 0 when x == 0, and +1 when x > 0.");
    }
    else {
      sig("fract(x) -> float/vec", "num");
      info("  Fractional part x - floor(x), always in [0, 1). Alias: frac(x).");
    }
    return n;
  }
  if (ELEM(fn, "sqrt", "exp", "log")) {
    if (fn == "sqrt") {
      sig("sqrt(x) -> float/vec", "num");
      info("  Square root of x (x >= 0; negative values return 0).");
    }
    else if (fn == "exp") {
      sig("exp(x) -> float/vec", "num");
      info("  Natural exponential e^x.");
    }
    else {
      sig("log(x) -> float/vec", "num");
      info("  Natural logarithm ln(x) for x > 0.");
    }
    return n;
  }
  if (fn == "pow") {
    sig("pow(x, y) -> float/vec", "num,num");
    info("  Raises base x to exponent y (x^y).");
    info("  x: base value   y: exponent (float or matching vector)");
    return n;
  }
  if (fn == "min" || fn == "max") {
    sig(fn == "min" ? "min(a, b) -> int/float/vec" : "max(a, b) -> int/float/vec", "num,num");
    sig(fn == "min" ? "min(arr) -> element" : "max(arr) -> element", "arr");
    info(fn == "min" ? "  Returns the smaller of a and b (component-wise for vectors), or smallest item of arr." :
                       "  Returns the larger of a and b (component-wise for vectors), or largest item of arr.");
    info("  arr: int[], float[], vector[], or string[] (empty array returns 0 / \"\")");
    return n;
  }
  if (fn == "clamp") {
    sig("clamp(x, [lo], [hi]) -> float/vec", "num,num,num");
    info("  Restricts x to the range [lo, hi] (component-wise for vectors).");
    info("  lo: minimum bound (default 0.0)   hi: maximum bound (default 1.0)");
    if (!is_geo) {
      info("  Note: pass all 3 arguments (x, lo, hi) in Shader/Image Wrangle.");
    }
    return n;
  }
  if (fn == "mix" || fn == "lerp") {
    sig("mix(a, b, t) -> float/vec", "num,num,float");
    info("  Linear interpolation: a * (1 - t) + b * t. Alias: lerp(a, b, t).");
    info("  a: start value (t=0)   b: end value (t=1)   t: blend factor (typically 0..1)");
    return n;
  }
  if (fn == "map") {
    sig("map(value, from_min, from_max, to_min, to_max) -> float/vec", "num,num,num,num,num");
    info("  Linearly remaps value from [from_min, from_max] into [to_min, to_max] (unclamped).");
    info("  value: float or vector (ranges can be float or matching vector)");
    ex("  e.g. f@w = clamp(map(v@P.z, 0.0, 2.0, 0.0, 1.0), 0.0, 1.0);");
    return n;
  }
  if (fn == "smooth" || fn == "smoothstep") {
    if (fn == "smooth") {
      sig("smooth(value) -> float/vec", "num");
    }
    sig("smoothstep(edge0, edge1, value) -> float/vec", "num,num,num");
    info("  Smooth S-curve transition from 0 to 1 (clamped outside [edge0, edge1]).");
    info("  1-arg smooth(value): uses [0, 1].  3-arg: edge0=start, edge1=end, value=input.");
    return n;
  }
  if (fn == "noise") {
    sig("noise(P, [scale], [detail], [roughness], [lacunarity], [distortion], [dim], [type]) -> float",
        "vec,float,float,float,float,float,enum,enum");
    if (!is_geo) {
      info("  Note: Shader/Image GPU mode uses fast white-noise hash on P (extra args ignored).");
    }
    info("  P: sample coordinate (1 arg = raw Perlin; 2+ args = fractal noise)");
    info("  scale: frequency (def 5)  detail: octaves (def 2)  roughness: 0..1 (def 0.5)");
    info("  lacunarity: octave scale (def 2)  distortion: domain warp (def 0)");
    info("  dim: 1..4 or \"1d\"..\"4d\" (def 3)  type: \"fbm\"|\"multifractal\"|\"hybrid\"|\"ridged\"|\"hetero\"");
    ex("  e.g. float n = noise(v@P, 3.0, 4.0, 0.5, 2.0, 0.0, 3, \"fbm\");");
    return n;
  }
  if (is_geo && fn == "voronoi") {
    sig("voronoi(P, [scale], [detail], [rough], [lacun], [smooth], [rand], [feature], [metric], [dim], [distort]) -> float",
        "vec,float,float,float,float,float,float,enum,enum,enum,float");
    info("  Procedural Voronoi cellular texture distance (Geometry Wrangle CPU).");
    info("  scale(5), detail(0), rough(0.5), lacun(2), smooth(1), rand(1), distort(0)");
    info("  feature: \"f1\"(0)|\"f2\"(1)|\"smooth_f1\"(2)|\"edge\"(3)|\"radius\"(4)");
    info("  metric: \"euclidean\"(0)|\"manhattan\"(1)|\"chebychev\"(2)|\"minkowski\"(3)   dim: 1..4");
    ex("  e.g. f@cell = voronoi(v@P, 4.0, 0, 0.5, 2, 1, 1, \"edge\", \"euclidean\", 3);");
    return n;
  }
  if (fn == "hash") {
    sig("hash(seed, [seed2]) -> float", "value,value");
    info("  Deterministic hash value from an int, float, vector, or string seed.");
    info("  seed, seed2: any scalar, vector, or string (seed2 is optional)");
    return n;
  }
  if (fn == "rand") {
    sig("rand([seed], [seed2]) -> float/vec", "seed,seed");
    info("  Pseudo-random value in [0, 1). Assign to a vector to get 3 random components.");
    info("  seed: optional int/float/vector/string (omitted uses current element index)");
    ex("  e.g. float r = rand(@ptnum, 42);   vector rv = rand(@ptnum);");
    return n;
  }
  if (ELEM(fn, "float", "int", "bool")) {
    sig(fn == "float" ? "float(x) -> float" :
        fn == "int"   ? "int(x) -> int" :
                        "bool(x) -> bool",
        "num");
    info("  Explicit type cast from another numeric value (0 args returns 0/false).");
    return n;
  }

  /* ---- Vector & Color ---- */
  if (fn == "length") {
    sig("length(v) -> float", "vec");
    sig("length(arr) -> int", "arr");
    info("  Magnitude of a vector (sqrt(x^2+y^2+z^2)), or element count if passed an array.");
    return n;
  }
  if (fn == "distance") {
    sig("distance(a, b) -> float", "vec,vec");
    info("  Euclidean distance between two points/vectors: length(a - b).");
    return n;
  }
  if (fn == "dot") {
    sig("dot(a, b) -> float", "vec,vec");
    info("  Dot product (a.x*b.x + a.y*b.y + a.z*b.z). For unit vectors, equals cos(angle).");
    return n;
  }
  if (fn == "cross") {
    sig("cross(a, b) -> vector/float", "vec,vec");
    info("  3D vectors -> perpendicular vector (right-hand rule). 2D vector2 -> signed area float.");
    return n;
  }
  if (fn == "normalize") {
    sig("normalize(v) -> vector", "vec");
    info("  Scales v to unit length 1 (returns {0,0,0} if v has zero length).");
    return n;
  }
  if (fn == "reflect") {
    sig("reflect(I, N) -> vector", "vec,vec");
    info("  Reflects incoming ray/direction I across unit surface normal N.");
    info("  I: incident direction (pointing toward surface)   N: unit surface normal");
    return n;
  }
  if (fn == "refract") {
    sig("refract(I, N, eta) -> vector", "vec,vec,float");
    info("  Refracts unit incident direction I across unit normal N (returns 0 on total internal reflection).");
    info("  I: unit incident dir   N: unit normal   eta: IOR ratio n1 / n2 (e.g. air->glass = 1.0/1.5)");
    return n;
  }
  if (ELEM(fn, "vector2", "vec2")) {
    sig("vector2(x, y) -> vector2", "num,num");
    info("  Constructs a 2D vector (1 scalar repeats into both components). Alias: vec2.");
    return n;
  }
  if (ELEM(fn, "vector", "vec3")) {
    sig("vector(x, y, z) -> vector", "num,num,num");
    info("  Constructs a 3D vector (1 scalar repeats into x, y, z). Alias: vec3.");
    return n;
  }
  if (ELEM(fn, "vector4", "vec4")) {
    sig("vector4(x, y, z, w) -> vector4", "num,num,num,num");
    info("  Constructs a 4D vector (1 scalar repeats into x, y, z, w). Alias: vec4.");
    return n;
  }
  if (fn == "set") {
    sig("set(x, y, [z], [w]) -> vector2/vector/vector4", "num,num,num,num");
    info("  Packs 2, 3, or 4 components (or combines a vector2 + z) into a vector.");
    ex("  e.g. vector v = set(1, 2, 3);   vector4 q = set(v, 1.0);");
    return n;
  }
  if (fn == "color") {
    sig("color(r, g, b, [a]) -> color", "float,float,float,float");
    info("  Constructs an RGBA color (alpha defaults to 1.0; also accepts a single vector).");
    return n;
  }
  if (fn == "hsvtorgb" || fn == "rgbtohsv") {
    sig("hsvtorgb(h, s, v) -> vector/color", "float,float,float");
    sig("rgbtohsv(r, g, b) -> vector/color", "float,float,float");
    info("  Converts between HSV and RGB (or pass a single 3D vector/color).");
    info("  All components are in 0..1; hue wraps around 0..1.");
    return n;
  }

  /* ---- Matrix & Rotation ---- */
  if (ELEM(fn, "matrix", "mat4", "matrix4")) {
    sig("matrix(c0, c1, c2, c3) -> matrix", "vec,vec,vec,vec");
    info("  Constructs a 4x4 matrix from: 0 args (identity), 1 scalar/vec (diagonal),");
    info("  matrix2/matrix3, 4 column vectors, or 16 floats (column-major).");
    ex("  e.g. matrix m = {c0x,c0y,c0z,c0w, c1x,...};");
    return n;
  }
  if (ELEM(fn, "matrix2", "mat2")) {
    sig("matrix2(c0, c1) -> matrix2", "vec,vec");
    info("  Constructs a 2x2 matrix from: 0 args (identity), 1 scalar/matrix, 2 cols, or 4 floats.");
    return n;
  }
  if (ELEM(fn, "matrix3", "mat3")) {
    sig("matrix3(c0, c1, c2) -> matrix3", "vec,vec,vec");
    info("  Constructs a 3x3 matrix from: 0 args (identity), 1 scalar/matrix, 3 cols, or 9 floats.");
    return n;
  }
  if (fn == "ident") {
    sig("ident() -> matrix/matrix2/matrix3", "");
    info("  Returns an identity matrix matching the target variable type (default 4x4).");
    return n;
  }
  if (fn == "invert") {
    sig("invert(m) -> matrix/rotation", "mat");
    info("  Returns the inverse of a 2x2, 3x3, or 4x4 matrix (or inverse rotation on CPU).");
    return n;
  }
  if (fn == "transpose") {
    sig("transpose(m) -> matrix", "mat");
    info("  Swaps rows and columns of a 2x2, 3x3, or 4x4 matrix.");
    return n;
  }
  if (fn == "determinant" || fn == "det") {
    sig("determinant(m) -> float", "mat");
    info("  Determinant (signed volume scale) of a 2x2, 3x3, or 4x4 matrix. Alias: det(m).");
    return n;
  }
  if (fn == "transform_point") {
    sig("transform_point(v, m) -> vector", "vec,mat");
    info("  Transforms a 3D point position v by 4x4 matrix m (applies rotation, scale, and translation).");
    return n;
  }
  if (fn == "transform_direction") {
    sig("transform_direction(v, m) -> vector", "vec,mat");
    info("  Transforms a 3D direction vector v by 4x4 matrix m (ignores translation).");
    return n;
  }
  if (fn == "project_point") {
    sig("project_point(v, m) -> vector", "vec,mat");
    info("  Transforms point v by 4x4 matrix m and divides by homogeneous w (perspective projection).");
    return n;
  }
  if (is_geo && fn == "combine_transform") {
    sig("combine_transform(translation, rotation, [scale]) -> matrix", "vec,quat,vec");
    info("  Builds a 4x4 TRS transform matrix (scale -> rotate -> translate).");
    info("  translation: position offset   rotation: quaternion or XYZ Euler radians");
    info("  scale: scale vector (default {1, 1, 1})");
    return n;
  }
  if (is_geo && (fn == "translation" || fn == "scale")) {
    sig(fn == "translation" ? "translation(m) -> vector" : "scale(m) -> vector", "mat");
    info(fn == "translation" ? "  Extracts the translation vector (column 3) from a 4x4 matrix." :
                               "  Extracts the per-axis scale vector from a 4x4 matrix.");
    return n;
  }
  if (is_geo && (fn == "svd" || fn == "svddecomp")) {
    sig("svd(m, U, s, V) -> int", "mat,out mat,out vec,out mat");
    info("  Singular value decomposition: m = U * diag(s) * V^T (2x2, 3x3, or 4x4).");
    info("  U, V: out matrices (same size as m)   s: out vector of singular values");
    ex("  e.g. matrix3 U, V; vector s; svd(m, U, s, V);");
    return n;
  }
  if (is_geo && ELEM(fn, "pd", "polardecomp", "polar_decomp")) {
    sig("pd(m, R, S) -> int", "mat,out mat,out mat");
    info("  Polar decomposition: m = R * S (R = pure rotation, S = symmetric stretch).");
    info("  R, S: out matrices matching m's size (4x4 decomposes upper 3x3 and keeps translation on R)");
    ex("  e.g. matrix3 R, S; pd(m, R, S);");
    return n;
  }
  if (is_geo && ELEM(fn, "eigen", "eigendecomp", "eigen_decomp")) {
    sig("eigen(m, evals, evecs) -> int", "mat,out vec,out mat");
    info("  Symmetric eigendecomposition of (m + m^T)/2 (2x2, 3x3, or 4x4).");
    info("  evals: out vector (ascending eigenvalues)   evecs: out matrix (column i matches evals[i])");
    return n;
  }
  if (ELEM(fn, "quaternion", "rotation", "quat")) {
    sig("quaternion(x, y, z, w) -> rotation", "float,float,float,float");
    if (is_geo) {
      sig("quaternion(angle, axis) -> rotation", "float,vec");
      info("  Also accepts quaternion(matrix) or quaternion(euler_xyz).");
      info("  angle: rotation angle in RADIANS   axis: rotation axis vector");
    }
    else {
      info("  Constructs a quaternion rotation from components (x, y, z, w).");
    }
    return n;
  }
  if (is_geo && ELEM(fn, "invert_rotation", "qinvert")) {
    sig("qinvert(q) -> rotation", "quat");
    info("  Returns the inverse (opposite) quaternion rotation. Alias: invert_rotation(q).");
    return n;
  }
  if (is_geo && ELEM(fn, "rotate_rotation", "qmultiply")) {
    sig("qmultiply(a, b) -> rotation", "quat,quat");
    info("  Composes two quaternion rotations (applies b, then a). Alias: rotate_rotation(a, b).");
    return n;
  }
  if (is_geo && fn == "qrotate") {
    sig("qrotate(q, v) -> vector", "quat,vec");
    info("  Rotates 3D vector v by quaternion q (also accepts (v, q)).");
    return n;
  }
  if (is_geo && fn == "rotate") {
    sig("rotate(x, angle, axis) -> vector/matrix/rotation", "value,float,vec");
    sig("rotate(a, b) -> rotation", "quat,quat");
    info("  3-arg: rotates vector, matrix, matrix3, or rotation x around axis by angle (RADIANS).");
    info("  2-arg: combines two rotations a and b.");
    return n;
  }
  if (is_geo && fn == "slerp") {
    sig("slerp(a, b, t) -> rotation", "quat,quat,float");
    info("  Spherical linear interpolation between rotations a (t=0) and b (t=1).");
    return n;
  }
  if (is_geo && fn == "dihedral") {
    sig("dihedral(from, to) -> rotation", "vec,vec");
    info("  Shortest quaternion rotation that aligns direction 'from' onto 'to'.");
    return n;
  }
  if (is_geo && (fn == "eulertoquaternion" || fn == "quaterniontoeuler")) {
    sig("eulertoquaternion(radians, order) -> rotation", "vec,enum");
    sig("quaterniontoeuler(q, order) -> vector", "quat,enum");
    info("  Converts between Euler angles (in RADIANS) and quaternion rotation.");
    info("  order: 0 \"xyz\", 1 \"xzy\", 2 \"yxz\", 3 \"yzx\", 4 \"zxy\", 5 \"zyx\"");
    return n;
  }
  if (is_geo && fn == "qconvert") {
    sig("qconvert(q) -> matrix3", "quat");
    info("  Converts a quaternion rotation to an equivalent 3x3 rotation matrix.");
    return n;
  }
  if (is_geo && fn == "qdistance") {
    sig("qdistance(a, b) -> float", "quat,quat");
    info("  Angular difference in RADIANS between two quaternion rotations.");
    return n;
  }
  if (is_geo && fn == "to_euler") {
    sig("to_euler(m) -> vector", "mat");
    info("  Converts a rotation matrix to XYZ Euler angles in RADIANS.");
    return n;
  }
  if (is_geo && fn == "lookat") {
    sig("lookat(from, to, [up]) -> matrix3", "vec,vec,vec");
    info("  Builds a 3x3 orientation matrix whose -Z axis points from 'from' toward 'to'.");
    info("  up: world up direction for +Y alignment (default {0, 0, 1})");
    return n;
  }

  /* ---- Channels & Strings ---- */
  if (!is_image &&
      ELEM(fn, "chf", "chi", "chv", "chb", "chc", "chm", "chr", "chu", "chq", "ch2", "ch3", "ch4", "chs"))
  {
    if (fn == "chf") sig("chf(\"name\") -> float", "str");
    else if (fn == "chi") sig("chi(\"name\") -> int", "str");
    else if (fn == "chv") sig("chv(\"name\") -> vector", "str");
    else if (fn == "chb") sig("chb(\"name\") -> bool", "str");
    else if (fn == "chc") sig("chc(\"name\") -> color", "str");
    else if (fn == "chm" || fn == "ch4") sig("chm(\"name\") -> matrix", "str");
    else if (fn == "chr") sig("chr(\"name\") -> rotation", "str");
    else if (fn == "chu") sig("chu(\"name\") -> vector2", "str");
    else if (fn == "chq") sig("chq(\"name\") -> vector4", "str");
    else if (fn == "ch2") sig("ch2(\"name\") -> matrix2", "str");
    else if (fn == "ch3") sig("ch3(\"name\") -> matrix3", "str");
    else sig("chs(\"name\") -> string", "str");
    info("  Reads a node parameter socket; click Compile to auto-create the socket in Constant.");
    info("  \"name\": string literal naming the socket (e.g. chf(\"strength\"))");
    return n;
  }
  if (is_geo && fn == "cht") {
    sig("cht(\"name\")", "str");
    info("  Pastes VEX code from a String input socket before compilation (code macro).");
    return n;
  }
  if (is_geo && fn == "chramp") {
    sig("chramp(\"name\", position) -> color/float", "str,float");
    info("  Samples a Color Ramp parameter (Compile creates the ramp in the Constant panel).");
    info("  \"name\": ramp socket name   position: lookup position in 0..1");
    ex("  e.g. color c = chramp(\"grad\", f@t);   float f = chramp(\"falloff\", f@t);");
    return n;
  }
  if (is_geo && fn == "chcurve") {
    sig("chcurve(\"name\", value, [factor]) -> float/vec/color", "str,num,float");
    info("  Evaluates a Curve Mapping parameter (float, vector, or color curve matching value).");
    info("  \"name\": curve socket name   value: input value   factor: blend 0..1 (optional, def 1)");
    return n;
  }
  if (is_geo && fn == "valuetostring") {
    sig("valuetostring(val, before, [after]) -> string", "num,int,int");
    info("  Formats an int or float with zero-padding (extra integer digits are kept, not cut).");
    info("  before: min digits before decimal   after: decimal places (float only)");
    ex("  e.g. valuetostring(5, 3) -> \"005\"   valuetostring(3.14, 2, 2) -> \"03.14\"");
    return n;
  }
  if (is_geo && fn == "format") {
    sig("format(fmt, ...) -> string", "str,value");
    info("  Formats values into a string using Python {} / {:.2f} / {:04d} or printf %s %d %.2f.");
    ex("  e.g. s@label = format(\"pt_{:04d}_{:.2f}\", @ptnum, f@h);");
    return n;
  }

  /* ---- Arrays ---- */
  if (fn == "array") {
    sig("array(a, b, ...) -> T[]", "value,value");
    info("  Creates an array from values and/or joins existing arrays into one.");
    if (is_geo) {
      info("  Passing a channel like array(chi(\"ids\")) creates a List input socket.");
    }
    return n;
  }
  if (is_geo && fn == "stringarray") {
    sig("stringarray() -> string[]", "");
    info("  Creates an empty string array.");
    return n;
  }
  if (fn == "len") {
    sig("len(arr) -> int", "arr");
    info("  Returns the number of elements currently in arr.");
    return n;
  }
  if (fn == "append") {
    sig("append(arr, item, ...) -> T[]", "arr,value");
    info("  Appends one or more items (or another array's elements) to the end of arr in place.");
    return n;
  }
  if (fn == "insert") {
    sig("insert(arr, index, item) -> T[]", "arr,int,value");
    info("  Inserts item at position index (0-based) into arr in place.");
    return n;
  }
  if (fn == "removeindex") {
    sig("removeindex(arr, index) -> T[]", "arr,int");
    info("  Removes the element at 0-based index from arr in place.");
    return n;
  }
  if (fn == "removevalue") {
    sig("removevalue(arr, value) -> T[]", "arr,value");
    info("  Removes the first element equal to value from arr in place.");
    return n;
  }
  if (fn == "sort") {
    sig("sort(arr) -> T[]", "arr");
    info("  Sorts an int[], float[], or vector[] array in ascending order in place.");
    return n;
  }
  if (is_geo && fn == "sortorder") {
    sig("sortorder(arr, [sign]) -> int[]", "arr,num");
    info("  Returns index order that would sort arr (arr itself is not modified).");
    info("  sign: 1 = ascending (default), -1 = descending (stable on equal items)");
    ex("  e.g. int ord[] = sortorder(f[]@w, -1);  sortbyorder(names, ord);");
    return n;
  }
  if (is_geo && fn == "sortbyorder") {
    sig("sortbyorder(arr, order) -> T[]", "arr,arr");
    info("  Reorders arr in place so arr[i] becomes old arr[order[i]] (invalid indices skipped).");
    info("  order: int[] index list, typically returned by sortorder()");
    return n;
  }
  if (fn == "reverse") {
    sig("reverse(arr) -> T[]", "arr");
    info("  Returns a new array with items in reverse order (does not modify arr in place).");
    ex("  e.g. arr = reverse(arr);");
    return n;
  }
  if (fn == "sum") {
    sig("sum(arr) -> element", "arr");
    info("  Returns the sum of all elements in an int[], float[], or vector[] array.");
    return n;
  }
  if (fn == "unique") {
    sig("unique(arr) -> T[]", "arr");
    info("  Returns a new array with duplicates removed, preserving first-seen order.");
    return n;
  }
  if (fn == "find") {
    sig("find(arr, value) -> int / int[]", "arr,value");
    info("  Assign to int for first matching index (-1 if none), or int[] for all matching indices.");
    ex("  e.g. int i = find(pts, 5);   int all[] = find(pts, 5);");
    return n;
  }
  if (ELEM(fn, "union", "subtract", "intersect")) {
    sig(fn == "union"     ? "union(a, b) -> T[]" :
        fn == "subtract"  ? "subtract(a, b) -> T[]" :
                            "intersect(a, b) -> T[]",
        "arr,arr");
    info(fn == "union"    ? "  Returns unique items present in either a or b (inputs unchanged)." :
         fn == "subtract" ? "  Returns unique items in a that are not in b (inputs unchanged)." :
                            "  Returns unique items present in both a and b (inputs unchanged).");
    return n;
  }
  if (fn == "slice") {
    sig("slice(arr, start, [end], [step]) -> T[]", "arr,int,int,int");
    info("  Returns a sub-array from start up to (not including) end, stepping by step.");
    info("  Negative indices count from the end; negative step walks backwards.");
    ex("  e.g. int last3[] = slice(arr, -3);   int rev[] = slice(arr, -1, -len(arr)-1, -1);");
    return n;
  }

  /* ---- Geometry, Bones, Topology, Spatial & Fields (Geometry Wrangle only) ---- */
  if (!is_geo) {
    return 0;
  }

  if (fn == "geoself" || fn == "geo") {
    sig("geoself() -> int", "");
    info("  Returns 0 (the current geometry input index).");
    return n;
  }
  if (ELEM(fn, "npoints", "nedges", "nfaces", "ncorners", "nbones")) {
    sig(fn == "npoints"  ? "npoints([geo]) -> int" :
        fn == "nedges"   ? "nedges([geo]) -> int" :
        fn == "nfaces"   ? "nfaces([geo]) -> int" :
        fn == "ncorners" ? "ncorners([geo]) -> int" :
                           "nbones([geo]) -> int",
        "geo");
    info("  Returns the total element count on geometry input geo (default 0 = current geometry).");
    return n;
  }
  if (ELEM(fn, "point", "edge", "face", "corner", "curve", "instance", "bone")) {
    if (fn == "bone") {
      sig("bone(geo, name, index) -> value", "geo,str,int");
      info("  Reads an attribute from a bone (geo defaults to 0, index defaults to current).");
      info("  name: \"world_transform\"|\"rest_transform\" (mat), \"name\" (str), \"parent_index\" (int), or custom");
      return n;
    }
    sig(fn == "point"    ? "point(geo, name, index) -> value" :
        fn == "edge"     ? "edge(geo, name, index) -> value" :
        fn == "face"     ? "face(geo, name, index) -> value" :
        fn == "corner"   ? "corner(geo, name, index) -> value" :
        fn == "curve"    ? "curve(geo, name, index) -> value" :
                           "instance(geo, name, index) -> value",
        "geo,str,int");
    info("  Reads an attribute value from another element or extra geometry input.");
    info("  geo: input index (0 = current, 1+ = extra Geo inputs; optional)");
    info("  name: attribute name string (e.g. \"P\", \"N\", \"id\")   index: element index");
    ex("  e.g. vector p1 = point(1, \"P\", @ptnum);");
    return n;
  }
  if (fn == "findbone") {
    sig("findbone(geo, name) -> int", "geo,str");
    info("  Looks up a bone's index by name (returns -1 if not found).");
    info("  geo: geometry input index (optional, default 0)   name: bone name string");
    ex("  e.g. int head = findbone(0, \"Head\");");
    return n;
  }
  if (ELEM(fn, "bonelocal", "bonelength", "boneparent")) {
    if (fn == "bonelocal") {
      sig("bonelocal([geo], [index]) -> matrix", "geo,int");
      info("  Returns a bone's parent-local pose delta matrix relative to its rest pose.");
    }
    else if (fn == "bonelength") {
      sig("bonelength([geo], [index]) -> float", "geo,int");
      info("  Returns the bone's posed length from head to tail.");
    }
    else {
      sig("boneparent([geo], [index]) -> int", "geo,int");
      info("  Returns the parent bone index, or -1 for a root bone.");
    }
    info("  geo: input index (default 0)   index: bone index (default @bonenum)");
    return n;
  }
  if (fn == "addpoint") {
    sig("addpoint(geo, pos) -> int", "geo,vec");
    sig("addpoint(geo, copy_pt) -> int", "geo,int");
    info("  Creates a new point on current geometry and returns its new point index.");
    info("  geo: always 0 (current geometry; optional)");
    info("  pos: vector 3D position   OR   copy_pt: existing point index to copy position from");
    ex("  e.g. int pt = addpoint(0, v@P + {0, 0, 1});");
    return n;
  }
  if (fn == "addprim" || fn == "add_prim") {
    sig("addprim(geo, type, pts, [close]) -> int", "geo,enum,arr,bool");
    info("  Creates an edge polyline, polygon face, or curve from an array of point indices.");
    info("  geo: always 0 (current geometry; optional)");
    info("  type: \"edge\"(0), \"face\"(1), or \"curve\"(2)");
    info("  pts: int[] of point indices   close: true connects last->first (ignored for face)");
    ex("  e.g. addprim(0, \"face\", array(p0, p1, p2));");
    return n;
  }
  if (fn == "setattribute") {
    sig("setattribute(geo, domain, index, name, value, [behavior]) -> int", "geo,enum,int,str,value,enum");
    info("  Writes a value to an attribute on any element of the current geometry.");
    info("  geo: always 0 (optional)   domain: \"point\"|\"edge\"|\"face\"|\"corner\"|\"curve\"|\"instance\"|\"bone\"");
    info("  index: target element index   name: attribute name   value: value to write");
    info("  behavior: \"set\"(0, default)|\"add\"(1)|\"min\"(2)|\"max\"(3)");
    ex("  e.g. setattribute(0, \"point\", pt, \"weight\", 1.0, \"add\");");
    return n;
  }
  if (fn == "delete_geometry") {
    sig("delete_geometry([geo], [domain], [index], [behavior]) -> int", "geo,enum,int,enum");
    info("  Marks an element on the current geometry for deletion (all args optional).");
    info("  geo: always 0   domain: \"point\"(0)|\"edge\"(1)|\"face\"(2) (default current domain)");
    info("  index: element index (default current element; auto-maps if domain differs)");
    info("  behavior: \"all\"(0, default)|\"edge_face\"(1)|\"only_face\"(2)");
    ex("  e.g. if (v@P.z < 0) delete_geometry(0, \"point\", @ptnum, \"all\");");
    return n;
  }
  if (ELEM(fn,
           "pointneighbours",
           "point_neighbours",
           "pointneighbors",
           "point_neighbors",
           "neighbours",
           "neighbors"))
  {
    sig("pointneighbours([geo], [pt]) -> int[]", "geo,int");
    info("  Returns array of point indices connected to pt by an edge.");
    info("  geo: input index (default 0)   pt: point index (default current element)");
    return n;
  }
  if (ELEM(fn,
           "pointedges",
           "pointfaces",
           "pointcorners",
           "edgepoints",
           "edgefaces",
           "edgecorners",
           "facepoints",
           "faceedges",
           "faceneighbours",
           "facecorners",
           "corneredges",
           "curvepoints"))
  {
    std::string s = std::string(fn) + "([geo], [index]) -> int[]";
    sig(s.c_str(), "geo,int");
    if (fn == "pointedges") info("  Edges connected to a point.");
    else if (fn == "pointfaces") info("  Faces that include a point.");
    else if (fn == "pointcorners") info("  Face corners attached to a point.");
    else if (fn == "edgepoints") info("  The two endpoint indices of an edge.");
    else if (fn == "edgefaces") info("  Faces adjacent to an edge.");
    else if (fn == "edgecorners") info("  Face corners along an edge.");
    else if (fn == "facepoints") info("  Ordered point indices around a face.");
    else if (fn == "faceedges") info("  Ordered edge indices around a face.");
    else if (fn == "faceneighbours") info("  Adjacent faces sharing an edge with this face.");
    else if (fn == "facecorners") info("  Ordered face-corner indices around a face.");
    else if (fn == "corneredges") info("  The previous and next edges at a face corner.");
    else info("  Ordered point indices belonging to a curve.");
    info("  geo: input index (default 0)   index: element index (default current element)");
    return n;
  }
  if (ELEM(fn, "cornerface", "cornerorder", "cornerpoint", "prevedge", "nextedge")) {
    std::string s = std::string(fn) + "([geo], [corner]) -> int";
    sig(s.c_str(), "geo,int");
    if (fn == "cornerface") info("  Returns the face index that owns this corner.");
    else if (fn == "cornerorder") info("  Returns the 0-based winding index of corner inside its face.");
    else if (fn == "cornerpoint") info("  Returns the point index referenced by this corner.");
    else if (fn == "prevedge") info("  Returns the previous edge index along the face before corner.");
    else info("  Returns the next edge index along the face starting at corner.");
    info("  geo: input index (default 0)   corner: face-corner index (default @cornernum)");
    return n;
  }
  if (fn == "offsetcorner") {
    sig("offsetcorner([geo], [corner], [offset]) -> int", "geo,int,int");
    info("  Walks offset steps around the same face (wraps around; negative walks backwards).");
    info("  geo: input index (def 0)   corner: start corner   offset: steps (default 1)");
    return n;
  }
  if (fn == "facesedge") {
    sig("facesedge([geo], face0, face1) -> int", "geo,int,int");
    info("  Returns the shared edge index between face0 and face1, or -1 if they do not share an edge.");
    info("  geo: input index (optional, default 0)");
    return n;
  }
  if (fn == "equivalentcorner") {
    sig("equivalentcorner([geo], edge, [corner]) -> int", "geo,int,int");
    info("  Finds the opposite face corner across a shared edge (returns -1 on boundary edges).");
    info("  geo: input index (def 0)   edge: shared edge index   corner: reference corner");
    return n;
  }
  if (fn == "pointcurve") {
    sig("pointcurve([geo], [pt]) -> int[]", "geo,int");
    sig("pointcurve(geo, pt, curveindex, orderincurve) -> int[]", "geo,int,out int,out int");
    info("  Finds which curve a point belongs to and its 0-based order along that curve.");
    info("  2-arg: returns {curveindex, orderincurve}.  4-arg: also writes both out int variables.");
    return n;
  }
  if (fn == "nearestpoints") {
    sig("nearestpoints(geo, k_or_r, mode, [sample_pos]) -> int[]", "geo,num,enum,vec");
    sig("nearestpoints(geo, radius, max_k, \"rk\", [sample_pos]) -> int[]", "geo,float,int,enum,vec");
    info("  Finds nearest point indices on geometry input geo (optional group attr after geo).");
    info("  mode: \"k\"(0) = k nearest,  \"r\"(1) = all within radius,  \"rk\"(2) = up to max_k within radius");
    info("  sample_pos: 3D search center (default current v@P)");
    info("  With group: nearestpoints(geo, \"group_attr\", r, \"r\", [pos]) (bool/int attr > 0)");
    ex("  e.g. int pts[] = nearestpoints(1, 0.5, \"r\", v@P);");
    return n;
  }
  if (fn == "valuetoindex") {
    sig("valuetoindex([geo], domain, name, value) -> int[]", "geo,enum,str,value");
    info("  Returns sorted indices of all elements whose attribute 'name' equals 'value'.");
    info("  geo: input index (default 0)   domain: \"point\"|\"edge\"|\"face\"|\"corner\"|\"curve\"|\"instance\" (0..5)");
    info("  name: attribute name   value: int, float, vector, color, rotation, or string to match");
    ex("  e.g. int same[] = valuetoindex(0, \"point\", \"class\", i@class);");
    return n;
  }
  if (fn == "raycast") {
    sig("raycast(geo, origin, dir, length) -> ray", "geo,vec,vec,float");
    sig("raycast(geo, origin, dir, length, is_hit, hit_pos, hit_n, hit_dist) -> ray",
        "geo,vec,vec,float,out int,out vec,out vec,out float");
    info("  Casts a ray against geometry input geo and returns the closest hit.");
    info("  geo: target mesh input (0, 1, ...)   origin: start point   dir: ray direction   length: max dist");
    info("  Optional out vars: is_hit (int), hit_pos (vector), hit_n (vector), hit_dist (float)");
    ex("  e.g. ray r = raycast(1, v@P, {0,0,-1}, 10.0); if (rayishit(r)) v@P = rayhitpos(r);");
    return n;
  }
  if (fn == "raycastall" || fn == "raycast_all") {
    sig("raycastall(geo, origin, dir, length) -> ray[]", "geo,vec,vec,float");
    sig("raycastall(geo, origin, dir, length, is_hit, hit_pos, hit_n, hit_dist) -> ray[]",
        "geo,vec,vec,float,out arr,out arr,out arr,out arr");
    info("  Casts a ray and returns ALL surface hits sorted nearest-first as ray[].");
    info("  Read each ray item with rayishit(r), rayhitpos(r), rayhitnormal(r), rayhitdist(r).");
    info("  Optional out arrays: int[] is_hit, vector[] hit_pos, vector[] hit_n, float[] hit_dist");
    return n;
  }
  if (ELEM(fn, "rayishit", "rayhitpos", "rayhitnormal", "rayhitdist")) {
    sig(fn == "rayishit"     ? "rayishit([r]) -> int" :
        fn == "rayhitpos"    ? "rayhitpos([r]) -> vector" :
        fn == "rayhitnormal" ? "rayhitnormal([r]) -> vector" :
                               "rayhitdist([r]) -> float",
        "ray");
    info(fn == "rayishit"     ? "  Returns 1 if ray r hit a surface, 0 if it missed." :
         fn == "rayhitpos"    ? "  Returns the 3D hit position of ray r." :
         fn == "rayhitnormal" ? "  Returns the surface normal at the hit point of ray r." :
                                "  Returns the distance from ray origin to the hit point.");
    info("  r: ray returned by raycast() or item from raycastall() (omitted uses last raycast)");
    return n;
  }
  if (fn == "bboxmin" || fn == "bboxmax") {
    sig(fn == "bboxmin" ? "bboxmin([geo]) -> vector" : "bboxmax([geo]) -> vector", "geo");
    info(fn == "bboxmin" ? "  Returns the minimum XYZ corner of the geometry's bounding box." :
                           "  Returns the maximum XYZ corner of the geometry's bounding box.");
    info("  geo: input index (optional, default 0)");
    return n;
  }
  if (fn == "boundingbox") {
    sig("boundingbox([geo], min_out, max_out) -> vector[]", "geo,out vec,out vec");
    info("  Writes the bounding box minimum and maximum corners into min_out and max_out.");
    info("  geo: input index (optional, default 0)   min_out, max_out: out vector variables");
    ex("  e.g. vector lo, hi; boundingbox(0, lo, hi);");
    return n;
  }
  if (fn == "geometry_proximity") {
    sig("geometry_proximity(geo, domain, sample_pos, [hit_pos], [dist]) -> float",
        "geo,enum,vec,out vec,out float");
    info("  Finds the closest position and distance on geometry input geo (returns distance).");
    info("  domain: \"point\"(0)|\"edge\"(1)|\"face\"(2)   sample_pos: query point (def v@P)");
    info("  hit_pos: optional out vector (closest point)   dist: optional out float (distance)");
    ex("  e.g. vector p; float d; geometry_proximity(1, \"face\", v@P, p, d);");
    return n;
  }
  if (fn == "sample_nearest_surface") {
    sig("sample_nearest_surface(geo, attr_or_type, sample_pos) -> value", "geo,str,vec");
    info("  Samples an attribute at the closest surface point on mesh input geo and returns it.");
    info("  geo: mesh input index (0, 1, ...)   sample_pos: query 3D position (def v@P)");
    info("  attr_or_type: attribute name (e.g. \"P\", \"N\", \"color\") or type (\"position\"|\"float\"|\"int\"|\"color\")");
    ex("  e.g. vector surf_n = sample_nearest_surface(1, \"N\", v@P);");
    return n;
  }
  if (fn == "accumulate") {
    sig("accumulate(value, [group]) -> float/vec", "num,int");
    info("  Running prefix sum (trailing) of value across elements, optionally partitioned by group.");
    info("  value: float, int, or vector   group: optional int group ID (default 0)");
    return n;
  }
  if (ELEM(fn, "field_average", "field_min", "field_max", "field_minmax")) {
    sig(fn == "field_average" ? "field_average(\"attr\") -> float/vec" :
        fn == "field_min"     ? "field_min(\"attr\") -> float/vec" :
        fn == "field_max"     ? "field_max(\"attr\") -> float/vec" :
                                "field_minmax(\"attr\") -> vector",
        "str");
    info(fn == "field_average" ? "  Mean value of attribute \"attr\" across all elements of the domain." :
         fn == "field_min"     ? "  Minimum value of attribute \"attr\" across all elements." :
         fn == "field_max"     ? "  Maximum value of attribute \"attr\" across all elements." :
                                 "  Returns {min_len, max_len, 0} of attribute \"attr\" across all elements.");
    return n;
  }
  if (fn == "foreach") {
    sig("foreach (int pt; pts) { }", "");
    sig("foreach (int i; int pt; pts) { }", "");
    info("  Loops over each element of an array (optional first variable receives the 0-based index).");
    return n;
  }

  /* Fallback: signature from completion table so `fn(` is never empty. */
  Vector<std::string> owned;
  Vector<expression::CompletionItem> items;
  gather_completions(owned, items, mode);
  for (const expression::CompletionItem &item : items) {
    if (item.kind != expression::CompletionKind::Function || item.name != fn) {
      continue;
    }
    const StringRef types = function_param_types(item.name);
    const StringRef line = item.usage.is_empty() ? item.name : item.usage;
    const int64_t dash = line.find(" \xe2\x80\x94 ");
    if (dash != StringRef::not_found) {
      sig(std::string(line.substr(0, dash)).c_str(),
          types.is_empty() ? nullptr : std::string(types).c_str());
      std::string desc = "  ";
      desc += line.drop_prefix(dash + 5);
      row_raw(desc);
    }
    else {
      sig(std::string(line).c_str(), types.is_empty() ? nullptr : std::string(types).c_str());
    }
    return n;
  }
  return 0;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Unified completion matching, ranking & Tab-autocomplete
 * \{ */

namespace {

bool is_ident_char(const char c)
{
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

char to_lower_ascii(const char c)
{
  return (c >= 'A' && c <= 'Z') ? char(c + 32) : c;
}

bool starts_with_ci(const StringRef text, const StringRef prefix)
{
  if (text.size() < prefix.size()) {
    return false;
  }
  for (const int64_t i : prefix.index_range()) {
    if (to_lower_ascii(text[i]) != to_lower_ascii(prefix[i])) {
      return false;
    }
  }
  return true;
}

bool equals_ci(const StringRef a, const StringRef b)
{
  return a.size() == b.size() && starts_with_ci(a, b);
}

bool contains_ci(const StringRef text, const StringRef needle)
{
  if (needle.is_empty() || text.size() < needle.size()) {
    return false;
  }
  const int64_t limit = text.size() - needle.size();
  for (int64_t i = 0; i <= limit; i++) {
    if (starts_with_ci(text.substr(i, needle.size()), needle)) {
      return true;
    }
  }
  return false;
}

/** Strip leading `@` or type-prefix like `v@` / `f[]@` to get the bare attribute name. */
StringRef strip_attr_prefix(const StringRef s)
{
  const int64_t at = s.find('@');
  if (at == StringRef::not_found) {
    return s;
  }
  return s.drop_prefix(at + 1);
}

/**
 * Returns match rank (0 = exact, 1 = prefix, 2 = substring, -1 = no match).
 * Substring matching is enabled for tokens of length >= 2 when \a allow_substring is true.
 */
int item_match_rank(const expression::CompletionItem &item,
                    const StringRef token,
                    const bool is_member,
                    const bool show_all,
                    const bool allow_substring)
{
  if (item.kind == expression::CompletionKind::Header) {
    return -1;
  }
  if (is_member) {
    if (item.kind != expression::CompletionKind::Member) {
      return -1;
    }
    if (token.is_empty()) {
      return 1;
    }
    if (equals_ci(item.name, token)) {
      return 0;
    }
    if (starts_with_ci(item.name, token)) {
      return 1;
    }
    return -1;
  }
  if (item.kind == expression::CompletionKind::Member) {
    return -1;
  }
  if (show_all && token.is_empty()) {
    return 1;
  }
  if (token.is_empty()) {
    return -1;
  }

  const StringRef ins = item.insert_text.is_empty() ? item.name : item.insert_text;
  const StringRef name = item.name;
  const bool token_has_at = token.find('@') != StringRef::not_found;

  if (equals_ci(ins, token) || equals_ci(name, token)) {
    return 0;
  }
  if (starts_with_ci(ins, token) || starts_with_ci(name, token)) {
    return 1;
  }
  /* Typing `@pt` should match `@ptnum`, `v@P`, `i@index` when stripping the leading `@`. */
  if (token_has_at) {
    const int64_t ins_at = ins.find('@');
    if (ins_at != StringRef::not_found) {
      if (token.startswith("@") && starts_with_ci(ins.drop_prefix(ins_at), token)) {
        return 1;
      }
      const StringRef bare_token = strip_attr_prefix(token);
      if (!bare_token.is_empty() && starts_with_ci(strip_attr_prefix(ins), bare_token)) {
        return 1;
      }
    }
    return -1;
  }
  if (allow_substring && token.size() >= 2 &&
      (contains_ci(name, token) || contains_ci(ins, token)))
  {
    return 2;
  }
  return -1;
}

/** Find token bounds right before \a cursor (supporting `v@P`, `@ptnum`, `f[]@name`). */
void find_token_before_cursor(const StringRef code,
                              const int cursor,
                              int &r_start,
                              bool &r_is_member)
{
  r_is_member = false;
  int start = cursor;
  while (start > 0) {
    const char c = code[start - 1];
    if (is_ident_char(c) || c == '@') {
      start--;
    }
    else if (c == ']' && start >= 2 && code[start - 2] == '[' &&
             cursor > start && code[start] == '@')
    {
      /* Attribute array prefix like `f[]@`. */
      start -= 2;
    }
    else {
      if (c == '.') {
        r_is_member = true;
      }
      break;
    }
  }
  r_start = start;
}

/** If \a cursor is inside an unclosed `fn(...)`, return the enclosing function name. */
StringRef find_enclosing_call(const StringRef code, const int cursor)
{
  int depth = 0;
  int i = cursor;
  while (i > 0) {
    const char c = code[i - 1];
    if (c == '"' || c == '\'') {
      const char q = c;
      i--;
      while (i > 0 && code[i - 1] != q) {
        if (code[i - 1] == '\\' && i > 1) {
          i--;
        }
        i--;
      }
      if (i > 0) {
        i--;
      }
      continue;
    }
    if (c == '\n' || c == ';') {
      break;
    }
    if (c == ')') {
      depth++;
    }
    else if (c == '(') {
      if (depth == 0) {
        int p = i - 1;
        while (p > 0 && ELEM(code[p - 1], ' ', '\t')) {
          p--;
        }
        const int ident_end = p;
        while (p > 0 && is_ident_char(code[p - 1])) {
          p--;
        }
        if (ident_end > p) {
          return code.substr(p, ident_end - p);
        }
        break;
      }
      depth--;
    }
    i--;
  }
  return {};
}

struct RankedMatch {
  const expression::CompletionItem *item = nullptr;
  int rank = 0;
};

void collect_ranked_matches(const StringRef token,
                            const bool is_member,
                            const bool show_all,
                            const bool allow_substring,
                            const WrangleMode mode,
                            Vector<std::string> &r_owned,
                            Vector<expression::CompletionItem> &r_all,
                            Vector<RankedMatch> &r_matches)
{
  r_owned.clear();
  r_all.clear();
  r_matches.clear();
  gather_completions(r_owned, r_all, mode);
  for (const expression::CompletionItem &item : r_all) {
    const int rank = item_match_rank(item, token, is_member, show_all, allow_substring);
    if (rank >= 0) {
      r_matches.append({&item, rank});
    }
  }
  if (!token.is_empty()) {
    auto key = [](const expression::CompletionItem *item) {
      return item->name.is_empty() ? item->insert_text : item->name;
    };
    std::stable_sort(
        r_matches.begin(),
        r_matches.end(),
        [&](const RankedMatch &a, const RankedMatch &b) {
          if (a.rank != b.rank) {
            return a.rank < b.rank;
          }
          const StringRef ka = key(a.item);
          const StringRef kb = key(b.item);
          if (ka.size() != kb.size()) {
            return ka.size() < kb.size();
          }
          return ka < kb;
        });
  }
}

std::string completion_insert_string(const expression::CompletionItem &item)
{
  std::string ins = std::string(item.insert_text.is_empty() ? item.name : item.insert_text);
  if (item.insert_call_parens && (ins.empty() || ins.back() != '(')) {
    ins.push_back('(');
  }
  return ins;
}

}  // namespace

void suggest_code(const StringRef code,
                  int cursor,
                  const WrangleMode mode,
                  char (*out)[WRANGLE_SUGGEST_LINE_MAX],
                  int *r_num,
                  const int max_num)
{
  *r_num = 0;
  if (out == nullptr || max_num <= 0) {
    return;
  }
  const bool show_all = cursor < 0;
  const int len = int(code.size());
  cursor = std::clamp(show_all ? len : cursor, 0, len);

  int token_start = cursor;
  bool is_member = false;
  find_token_before_cursor(code, cursor, token_start, is_member);
  const StringRef token = code.substr(token_start, std::max(cursor - token_start, 0));
  const StringRef enclosing_fn = is_member ? StringRef() : find_enclosing_call(code, cursor);

  /* Inside `fn(...)`: show nested completions only when explicitly requested (Ctrl+Space),
   * completing a `.member` or `@attribute`, or typing a >=2-char prefix matching a builtin.
   * Otherwise show the enclosing function's parameter help! */
  const bool want_nested_completion =
      !enclosing_fn.is_empty() &&
      (show_all || is_member || token.find('@') != StringRef::not_found || token.size() >= 2);

  if (!enclosing_fn.is_empty()) {
    if (want_nested_completion) {
      Vector<std::string> owned;
      Vector<expression::CompletionItem> all_items;
      Vector<RankedMatch> matches;
      /* Inside a call, only prefix-match (not fuzzy substring) so local variable names stay on
       * call-help unless the user clearly types a builtin prefix. */
      collect_ranked_matches(
          token, is_member, show_all, false, mode, owned, all_items, matches);
      if (!matches.is_empty()) {
        int n = 0;
        for (const RankedMatch &rm : matches) {
          if (n >= max_num) {
            break;
          }
          const expression::CompletionItem *item = rm.item;
          const StringRef shown = item->usage.is_empty() ?
                                      (item->insert_text.is_empty() ? item->name :
                                                                      item->insert_text) :
                                      item->usage;
          std::string packed = std::string(shown);
          packed.push_back('\x1f');
          if (item->kind == expression::CompletionKind::Function) {
            packed += function_param_types(item->name);
          }
          packed.push_back('\x1f');
          packed += item->category_label;
          packed.push_back('\x1f');
          packed += completion_insert_string(*item);
          bool dup = false;
          for (int i = 0; i < n; i++) {
            if (StringRef(packed) == StringRef(out[i])) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            StringRef(packed).copy_utf8_truncated(out[n]);
            n++;
          }
        }
        *r_num = n;
        return;
      }
    }

    const int help_n = gather_call_help(enclosing_fn, mode, out, max_num);
    if (help_n > 0) {
      *r_num = help_n;
      return;
    }
  }

  /* Outside a call (or enclosing call had no help): show matching completions. */
  if (token.is_empty() && !is_member && !show_all) {
    return;
  }

  Vector<std::string> owned;
  Vector<expression::CompletionItem> all_items;
  Vector<RankedMatch> matches;
  collect_ranked_matches(token, is_member, show_all, true, mode, owned, all_items, matches);

  int n = 0;
  for (const RankedMatch &rm : matches) {
    if (n >= max_num) {
      break;
    }
    const expression::CompletionItem *item = rm.item;
    const StringRef shown = item->usage.is_empty() ?
                                (item->insert_text.is_empty() ? item->name : item->insert_text) :
                                item->usage;
    /* Pack 4 fields: `display \x1f param_types \x1f category \x1f exact_insert_text`. */
    std::string packed = std::string(shown);
    packed.push_back('\x1f');
    if (item->kind == expression::CompletionKind::Function) {
      packed += function_param_types(item->name);
    }
    packed.push_back('\x1f');
    packed += item->category_label;
    packed.push_back('\x1f');
    packed += completion_insert_string(*item);
    bool dup = false;
    for (int i = 0; i < n; i++) {
      if (StringRef(packed) == StringRef(out[i])) {
        dup = true;
        break;
      }
    }
    if (dup) {
      continue;
    }
    StringRef(packed).copy_utf8_truncated(out[n]);
    n++;
  }
  *r_num = n;
}

bool autocomplete_code(const StringRef expression, const WrangleMode mode, std::string &r_result)
{
  int end = int(expression.size());
  while (end > 0 && ELEM(expression[end - 1], ' ', '\t', '\r')) {
    end--;
  }
  int token_start = end;
  bool is_member = false;
  find_token_before_cursor(expression, end, token_start, is_member);
  const int token_len = end - token_start;
  if (token_len <= 0) {
    return false;
  }
  const StringRef token = expression.substr(token_start, token_len);
  Vector<std::string> owned;
  Vector<expression::CompletionItem> all_items;
  Vector<RankedMatch> matches;
  collect_ranked_matches(token, is_member, false, true, mode, owned, all_items, matches);
  if (matches.is_empty()) {
    return false;
  }
  Vector<const expression::CompletionItem *> unique;
  for (const RankedMatch &rm : matches) {
    bool seen = false;
    for (const expression::CompletionItem *u : unique) {
      if (u->insert_text == rm.item->insert_text &&
          u->insert_call_parens == rm.item->insert_call_parens)
      {
        seen = true;
        break;
      }
    }
    if (!seen) {
      unique.append(rm.item);
    }
  }
  if (unique.size() == 1) {
    r_result = expression::apply_completion(expression,
                                            token_start,
                                            token_len,
                                            unique[0]->insert_text,
                                            unique[0]->insert_call_parens);
    return true;
  }
  /* Compute longest common prefix across prefix matches; if none extends token, accept top match. */
  StringRef lcp = unique[0]->insert_text;
  for (const expression::CompletionItem *item : unique.as_span().drop_front(1)) {
    const StringRef t = item->insert_text;
    int64_t k = 0;
    while (k < lcp.size() && k < t.size() && lcp[k] == t[k]) {
      k++;
    }
    lcp = lcp.substr(0, k);
  }
  if (lcp.size() <= token.size() || !starts_with_ci(lcp, token)) {
    r_result = expression::apply_completion(expression,
                                            token_start,
                                            token_len,
                                            unique[0]->insert_text,
                                            unique[0]->insert_call_parens);
    return true;
  }
  r_result = expression::apply_completion(expression, token_start, token_len, lcp, false);
  return true;
}

}  // namespace blender::nodes::vex
