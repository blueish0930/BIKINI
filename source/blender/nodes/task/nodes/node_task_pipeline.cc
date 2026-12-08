/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_production_util.hh"
namespace blender::nodes::task_production {
static void declare_SceneViewLayer(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem operation_items[] = {
      {0, "SWITCH_SCENE", 0, "SWITCH_SCENE",
       "Make another scene current for the following task nodes."},
      {1, "SET_VIEW_LAYER", 0, "SET_VIEW_LAYER",
       "Select the active view layer in the current scene."},
      {2, "SET_CAMERA", 0, "SET_CAMERA",
       "Change the current scene's render camera."},
      {3, "SET_WORLD", 0, "SET_WORLD",
       "Assign or unlink the current scene's world."},
      {4, "COLLECTION_LAYER_VISIBILITY", 0, "COLLECTION_LAYER_VISIBILITY",
       "Change collection visibility settings for the chosen view layer."},
      {5, "SET_RENDER_PASSES", 0, "SET_RENDER_PASSES",
       "Set which render passes the view layer produces."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  searchable_string(b, "Scene Name"_ustr, "Name of the scene to make current.");
  b.add_input<decl::Bool>("Create If Missing"_ustr)
      .default_value(false)
      .description(
          "Create a scene with this name when no matching scene exists.");
  searchable_string(b, "View Layer Name"_ustr,
                    "View layer to activate or configure. Leave empty for the "
                    "current layer.");
  b.add_input<decl::Object>("Camera"_ustr)
      .optional_label()
      .description("Camera used for rendering the current scene.");
  searchable_string(b, "World Name"_ustr,
                    "Name of the world datablock. Leave empty to unlink the "
                    "current world.");
  b.add_input<decl::Collection>("Collection"_ustr)
      .optional_label()
      .description("Collection affected by the selected operation.");
  b.add_input<decl::Bool>("Exclude"_ustr)
      .default_value(false)
      .description("Exclude the collection from this view layer.");
  b.add_input<decl::Bool>("Holdout"_ustr)
      .default_value(false)
      .description("Use the collection as a holdout mask in this view layer.");
  b.add_input<decl::Bool>("Indirect Only"_ustr)
      .default_value(false)
      .description("Render only the collection's indirect contribution.");
  b.add_input<decl::Bool>("Z"_ustr).default_value(false).description(
      "Include camera depth in the render passes.");
  b.add_input<decl::Bool>("Mist"_ustr)
      .default_value(false)
      .description("Include mist depth in the render passes.");
  b.add_input<decl::Bool>("Normal"_ustr)
      .default_value(false)
      .description("Include surface normals in the render passes.");
  b.add_input<decl::Bool>("AO"_ustr).default_value(false).description(
      "Include ambient occlusion in the render passes.");
  b.add_input<decl::Bool>("Cryptomatte Object"_ustr)
      .default_value(false)
      .description(
          "Include a Cryptomatte pass for selecting objects in compositing.");
  b.add_input<decl::Bool>("Cryptomatte Material"_ustr)
      .default_value(false)
      .description(
          "Include a Cryptomatte pass for selecting materials in compositing.");
  b.add_input<decl::Bool>("Denoising Data"_ustr)
      .default_value(false)
      .description(
          "Include Cycles auxiliary passes for compositing denoising.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_SceneViewLayer() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSceneViewLayer"_ustr);
  type.ui_name = "Scene & View Layer";
  type.ui_description = "Switch scenes and view layers or configure cameras, "
                        "visibility, and render passes.";
  type.nclass = NODE_CLASS_INPUT;
  type.declare = declare_SceneViewLayer;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SceneViewLayer)
static void declare_ManageAsset(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem target_type_items[] = {
      {0, "OBJECT", 0, "OBJECT", "Use object-level data."},
      {1, "COLLECTION", 0, "COLLECTION",
       "Use the supplied collection as the asset target."},
      {2, "MATERIAL", 0, "MATERIAL",
       "Use the supplied material as the asset target."},
      {3, "ACTION", 0, "ACTION", "Use the named action as the asset target."},
      {4, "DATABLOCK", 0, "DATABLOCK",
       "Choose from all local datablocks eligible as assets."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Target Type", target_type_items,
       "Choose an object list, a specific asset type, or any eligible local "
       "datablock.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  b.add_input<decl::Collection>("Collection"_ustr)
      .optional_label()
      .description("Collection affected by the selected operation.");
  b.add_input<decl::Material>("Material"_ustr)
      .optional_label()
      .description("Material datablock to use as the asset target.");
  searchable_string(b, "Target Name"_ustr,
                    "Name of the action to use as the asset target.");
  searchable_string(b, "Asset Datablock"_ustr,
                    "Search for an eligible local datablock or enter its type "
                    "and name, such as NODETREE:My Group.");
  static const EnumPropertyItem operation_items[] = {
      {0, "MARK_ASSET", 0, "MARK_ASSET",
       "Mark the target datablock as an asset."},
      {1, "CLEAR_ASSET", 0, "CLEAR_ASSET",
       "Remove the target's asset status and metadata."},
      {2, "SET_METADATA", 0, "SET_METADATA",
       "Update the asset metadata. Empty fields are preserved by default."},
      {3, "GENERATE_PREVIEW", 0, "GENERATE_PREVIEW",
       "Generate a preview for the asset."},
      {4, "LOAD_PREVIEW", 0, "LOAD_PREVIEW",
       "Use an image on disk as the asset preview."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  b.add_input<decl::String>("Preview Image Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Path to an image file to load as the asset preview.");
  b.add_input<decl::String>("Author"_ustr)
      .optional_label()
      .description("Author name stored in the asset metadata.");
  b.add_input<decl::String>("Description"_ustr)
      .optional_label()
      .description("Description shown in the Asset Browser.");
  b.add_input<decl::String>("Tags"_ustr)
      .optional_label()
      .description("Asset tags separated by commas.");
  b.add_input<decl::String>("Catalog UUID"_ustr)
      .optional_label()
      .description("UUID of the asset catalog. Leave empty to keep the existing catalog.");
  b.add_input<decl::Bool>("Clear Empty Fields"_ustr)
      .default_value(false)
      .description("Clear existing metadata for fields left empty; otherwise "
                   "keep their values.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_ManageAsset() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeManageAsset"_ustr);
  type.ui_name = "Manage Asset";
  type.ui_description =
      "Mark local datablocks as assets and edit their metadata or previews.";
  type.nclass = NODE_CLASS_ATTRIBUTE;
  type.declare = declare_ManageAsset;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ManageAsset)
static void declare_ManageImage(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem operation_items[] = {
      {0, "RELOAD", 0, "RELOAD", "Read the source image from disk again."},
      {1, "PACK", 0, "PACK", "Embed the baked disk cache in the blend file"},
      {2, "UNPACK", 0, "UNPACK", "Write the embedded cache back to disk"},
      {3, "RESIZE", 0, "RESIZE", "Change the image's pixel dimensions."},
      {4, "CONVERT_FORMAT", 0, "CONVERT_FORMAT",
       "Write the image in a different file format."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  static const EnumPropertyItem scope_items[] = {
      {0, "SINGLE_IMAGE", 0, "SINGLE_IMAGE",
       "Process just the supplied image."},
      {1, "ALL_IMAGES", 0, "ALL_IMAGES",
       "Process all eligible image datablocks."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Scope", scope_items,
       "Process a single image or all eligible images in the file.");
  b.add_input<decl::Image>("Image"_ustr)
      .optional_label()
      .description("Image datablock to process in Single Image mode.");
  b.add_input<decl::Int>("Width"_ustr)
      .min(1)
      .default_value(1024)
      .description("New image width in pixels.");
  b.add_input<decl::Int>("Height"_ustr)
      .min(1)
      .default_value(1024)
      .description("New image height in pixels.");
  directory_input(b, "Output Directory"_ustr,
                  "Folder for the converted image files.");
  static const EnumPropertyItem file_format_items[] = {
      {0, "PNG", 0, "PNG", "Write a losslessly compressed PNG image."},
      {1, "OPEN_EXR", 0, "OPEN_EXR",
       "Write a high dynamic range OpenEXR image."},
      {2, "JPEG", 0, "JPEG", "Write a compressed JPEG image."},
      {3, "WEBP", 0, "WEBP", "Write a WebP image."},
      {4, "TIFF", 0, "TIFF", "Write a TIFF image."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "File Format", file_format_items,
       "Format used to write the converted images.");
  b.add_input<decl::Bool>("Relink Image"_ustr)
      .default_value(false)
      .description("Point the image datablock to the newly converted file.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::Int>("Processed Count"_ustr)
      .description("Number of images processed in All Images mode.");
}
static void register_ManageImage() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeManageImage"_ustr);
  type.ui_name = "Manage Image";
  type.ui_description = "Reload, pack, resize, or convert a single image or "
                        "all images in the file.";
  type.nclass = NODE_CLASS_TEXTURE;
  type.declare = declare_ManageImage;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ManageImage)
static void declare_RunCompositor(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem operation_items[] = {
      {0, "RENDER_COMPOSITE", 0, "RENDER_COMPOSITE",
       "Render the scene using the enabled effects in stack order."},
      {1, "ENABLE_DISABLE", 0, "ENABLE_DISABLE",
       "Toggle the scene compositor for rendering."},
      {2, "ADD_EFFECT", 0, "ADD_EFFECT",
       "Append a compositor node group as a new effect."},
      {3, "CONFIGURE_EFFECT", 0, "CONFIGURE_EFFECT",
       "Update an existing effect's node group and enable flags."},
      {4, "REMOVE_EFFECT", 0, "REMOVE_EFFECT",
       "Remove an effect from the scene stack."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  b.add_input<decl::Bool>("Enable Compositing"_ustr, "Use Nodes"_ustr)
      .default_value(true)
      .description("Enable the scene's compositor stack for rendering.");
  searchable_string(b, "Effect Name"_ustr,
                    "Scene effect to edit or remove. Leave empty to use the "
                    "active effect when editing.");
  searchable_string(
      b, "Compositor Group"_ustr,
      "Compositor node group assigned to the effect in the stack.");
  b.add_input<decl::Bool>("Enable for Render"_ustr)
      .default_value(true)
      .description("Include this effect when rendering the scene.");
  b.add_input<decl::Bool>("Enable for Preview"_ustr)
      .default_value(true)
      .description("Include this effect in the compositor preview.");
  b.add_input<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Path used to write the output file or sequence.");
  b.add_input<decl::Bool>("Write Still"_ustr)
      .default_value(true)
      .description("Save the rendered image to disk in single-frame mode.");
  b.add_input<decl::Bool>("Animation"_ustr)
      .default_value(false)
      .description("Render the scene's frame range when enabled.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::String>("Output Path"_ustr)
      .description("Path used to write the output file or sequence.");
}
static void register_RunCompositor() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeRunCompositor"_ustr);
  type.ui_name = "Run Compositor";
  type.ui_description = "Edit the scene compositor effect stack or render "
                        "through its enabled effects.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_RunCompositor;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_RunCompositor)
static void declare_EncodeVideo(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  directory_input(b, "Image Directory"_ustr,
                  "Folder containing the input image sequence.");
  b.add_input<decl::String>("File Pattern"_ustr)
      .default_value("*.png")
      .optional_label()
      .description("Wildcard filter for sequence files, such as *.png.");
  b.add_input<decl::String>("Audio File"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Optional audio file to add to the video.");
  b.add_input<decl::String>("Output Path"_ustr)
      .default_value("//output/final.mp4")
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Path used to write the output file or sequence.");
  b.add_input<decl::Float>("FPS"_ustr)
      .min(0.001f)
      .max(240.0f)
      .default_value(24)
      .description("Frames played per second.");
  static const EnumPropertyItem container_items[] = {
      {0, "MPEG4", 0, "MPEG4",
       "Write an MPEG-4 container, usually using the .mp4 extension."},
      {1, "QUICKTIME", 0, "QUICKTIME",
       "Write a QuickTime container, usually using the .mov extension."},
      {2, "MKV", 0, "MKV",
       "Write a Matroska container, usually using the .mkv extension."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Container", container_items,
       "File container used for the exported video.");
  static const EnumPropertyItem codec_items[] = {
      {0, "H264", 0, "H264", "Encode video with H.264."},
      {1, "PRORES", 0, "PRORES",
       "Encode video with ProRes in a QuickTime container."},
      {2, "WEBM", 0, "WEBM", "Encode VP9 video in a Matroska container."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Codec", codec_items,
       "Video encoder. Choose a supported container and codec combination.");
  static const EnumPropertyItem quality_items[] = {
      {0, "HIGH", 0, "HIGH", "Use high encoding quality."},
      {1, "MEDIUM", 0, "MEDIUM", "Balance encoding quality and file size."},
      {2, "PERC_LOSSLESS", 0, "PERC_LOSSLESS",
       "Use compression intended to appear visually lossless."},
      {3, "LOSSLESS", 0, "LOSSLESS", "Use lossless encoding where supported."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Quality", quality_items,
       "Compression quality used by the selected video encoder.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::String>("Output Path"_ustr)
      .description("Path used to write the output file or sequence.");
  b.add_output<decl::Int>("Frame Count"_ustr)
      .description("Number of images encoded into the output video.");
}
static void register_EncodeVideo() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeEncodeVideo"_ustr);
  type.ui_name = "Encode Video";
  type.ui_description =
      "Encode an image sequence and optional audio into a video file.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_EncodeVideo;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_EncodeVideo)
} // namespace blender::nodes::task_production
