/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_production_util.hh"
namespace blender {
bool task_production_update_visibility(bNode &node) {
  auto mode = [&](const char *name) {
    bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, UString(name));
    return s ? s->default_value_typed<bNodeSocketValueMenu>()->value : 0;
  };
  auto flag = [&](const char *name) {
    bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, UString(name));
    return s && s->default_value_typed<bNodeSocketValueBoolean>()->value;
  };
  auto show = [&](const char *name, bool visible) {
    if (bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, UString(name))) {
      if (visible)
        s->flag &= ~SOCK_UNAVAIL;
      else
        s->flag |= SOCK_UNAVAIL;
    }
  };
  auto show_output = [&](const char *name, bool visible) {
    if (bNodeSocket *socket = bke::node_find_socket(node, SOCK_OUT, UString(name))) {
      SET_FLAG_FROM_TEST(socket->flag, !visible, SOCK_UNAVAIL);
    }
  };
  if (STREQ(node.idname, "TaskNodeEditShaderNodes")) {
    show("Material", mode("Target Type") == 0);
    show("World Name", mode("Target Type") == 1);
    show("Node Name", ELEM(mode("Operation"), 0, 1, 2, 3));
    show("Node Type", ELEM(mode("Operation"), 0, 1, 2));
    show("Socket Name", mode("Operation") == 0);
    show("Value Type", mode("Operation") == 0);
    show("Float", mode("Operation") == 0 && mode("Value Type") == 0);
    show("Int", mode("Operation") == 0 && mode("Value Type") == 1);
    show("Bool", mode("Operation") == 0 && mode("Value Type") == 2);
    show("Vector", mode("Operation") == 0 && mode("Value Type") == 3);
    show("Color", mode("Operation") == 0 && mode("Value Type") == 4);
    show("String", mode("Operation") == 0 && mode("Value Type") == 5);
    show("Image", mode("Operation") == 1);
    show("Image Path", mode("Operation") == 1);
    show("Color Space", mode("Operation") == 1);
    show("From Node", ELEM(mode("Operation"), 4, 5));
    show("From Socket", ELEM(mode("Operation"), 4, 5));
    show("To Node", ELEM(mode("Operation"), 4, 5));
    show("To Socket", ELEM(mode("Operation"), 4, 5));
    show("Location", mode("Operation") == 2);
    show_output("Node Name", mode("Operation") == 2);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeSetupWorld")) {
    show("HDRI Path", mode("Mode") == 0);
    show("Rotation Z", mode("Mode") == 0);
    show("Sun Elevation", mode("Mode") == 1);
    show("Sun Rotation", mode("Mode") == 1);
    show("Air Density", mode("Mode") == 1);
    show("Dust Density", mode("Mode") == 1);
    show("Color", mode("Mode") == 2);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeSetupLight")) {
    show("Light Type", mode("Operation") == 0);
    show("Energy", mode("Operation") == 0);
    show("Use Color Temperature", mode("Operation") == 0);
    show("Color", mode("Operation") == 0);
    show("Temperature (K)", mode("Operation") == 0);
    show("Radius / Size", mode("Operation") == 0);
    show("Area Shape", mode("Operation") == 0);
    show("Spot Angle", mode("Operation") == 0);
    show("Spot Blend", mode("Operation") == 0);
    show("Cast Shadows", mode("Operation") == 0);
    show("Target Collection", ELEM(mode("Operation"), 1, 2));
    show("Target Objects", ELEM(mode("Operation"), 1, 2));
    show("Link State", ELEM(mode("Operation"), 1, 2));
    return true;
  }
  if (STREQ(node.idname, "TaskNodeSetupCamera")) {
    show("Projection", mode("Operation") == 0);
    show("Focal Length (mm)", mode("Operation") == 0 && mode("Projection") == 0);
    show("Ortho Scale", mode("Operation") == 0 && mode("Projection") == 1);
    show("Sensor Width", mode("Operation") == 0);
    show("Clip Start", mode("Operation") == 0);
    show("Clip End", mode("Operation") == 0);
    show("Shift X", mode("Operation") == 0);
    show("Shift Y", mode("Operation") == 0);
    show("Set Active Camera", mode("Operation") == 0);
    show("Use DOF", mode("Operation") == 1);
    show("Focus Object", mode("Operation") == 1);
    show("Focus Distance", mode("Operation") == 1);
    show("F-Stop", mode("Operation") == 1);
    show("Target Objects", mode("Operation") == 2);
    show("Azimuth", mode("Operation") == 2);
    show("Elevation", mode("Operation") == 2);
    show("Padding", mode("Operation") == 2);
    show_output("Focus Distance", mode("Operation") == 2);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeManageLibrary")) {
    show("Blend File", ELEM(mode("Operation"), 0, 1));
    show("Data Type", ELEM(mode("Operation"), 0, 1));
    show("Name Pattern", ELEM(mode("Operation"), 0, 1));
    show("Link to Scene", ELEM(mode("Operation"), 0, 1) && ELEM(mode("Data Type"), 1, 0));
    show("Target Collection", ELEM(mode("Operation"), 0, 1) && ELEM(mode("Data Type"), 1, 0));
    show("Objects", ELEM(mode("Operation"), 2, 3));
    show("Collection", ELEM(mode("Operation"), 2, 3));
    show("Library Name", ELEM(mode("Operation"), 4, 5));
    show("New Blend Path", mode("Operation") == 5);
    show_output("Imported Objects", ELEM(mode("Operation"), 0, 1));
    return true;
  }
  if (STREQ(node.idname, "TaskNodeSetupRigidBody")) {
    show("Objects", ELEM(mode("Operation"), 0, 1));
    show("Body Type", mode("Operation") == 0);
    show("Collision Shape", mode("Operation") == 0);
    show("Mass", mode("Operation") == 0);
    show("Friction", mode("Operation") == 0);
    show("Bounciness", mode("Operation") == 0);
    show("Collision Margin", mode("Operation") == 0);
    show("Dynamic", mode("Operation") == 0);
    show("Animated", mode("Operation") == 0);
    show("Substeps Per Frame", mode("Operation") == 2);
    show("Solver Iterations", mode("Operation") == 2);
    show("Time Scale", mode("Operation") == 2);
    show("Gravity", mode("Operation") == 2);
    show("Constraint Object", mode("Operation") == 3);
    show("Constraint Type", mode("Operation") == 3);
    show("Object 1", mode("Operation") == 3);
    show("Object 2", mode("Operation") == 3);
    show("Breakable", mode("Operation") == 3);
    show("Breaking Threshold", mode("Operation") == 3);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeSetupForceField")) {
    show("Field Type", mode("Operation") == 0);
    show("Strength", mode("Operation") == 0);
    show("Flow", mode("Operation") == 0);
    show("Noise Amount", mode("Operation") == 0);
    show("Size", mode("Operation") == 0);
    show("Falloff Power", mode("Operation") == 0);
    show("Use Max Distance", mode("Operation") == 0);
    show("Max Distance", mode("Operation") == 0);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeManageDrivers")) {
    show("Data Path", ELEM(mode("Operation"), 0, 1));
    show("Index", ELEM(mode("Operation"), 0, 1));
    show("Expression", mode("Operation") == 0);
    show("Variable Name", mode("Operation") == 0);
    show("Variable Type", mode("Operation") == 0);
    show("Target Object", mode("Operation") == 0);
    show("Target Bone", mode("Operation") == 0 && ELEM(mode("Variable Type"), 1, 2, 3));
    show("Target Path", mode("Operation") == 0 && mode("Variable Type") == 0);
    show("Second Target", mode("Operation") == 0 && ELEM(mode("Variable Type"), 2, 3));
    show("Second Bone", mode("Operation") == 0 && ELEM(mode("Variable Type"), 2, 3));
    show("Transform Type", mode("Operation") == 0 && mode("Variable Type") == 1);
    show("Transform Space", mode("Operation") == 0 && mode("Variable Type") == 1);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeCustomProperties")) {
    show("Objects", ELEM(mode("Target Type"), 0, 1));
    show("Bone Name", mode("Target Type") == 1);
    show("Collection", mode("Target Type") == 2);
    show("Material", mode("Target Type") == 3);
    show("Scene Name", mode("Target Type") == 4);
    show("Value Type", mode("Operation") == 0);
    show("Float", mode("Operation") == 0 && mode("Value Type") == 0);
    show("Int", mode("Operation") == 0 && mode("Value Type") == 1);
    show("Bool", mode("Operation") == 0 && mode("Value Type") == 2);
    show("String", mode("Operation") == 0 && mode("Value Type") == 3);
    show("Vector", mode("Operation") == 0 && mode("Value Type") == 4);
    show("Color", mode("Operation") == 0 && mode("Value Type") == 5);
    show("Configure UI", mode("Operation") == 0);
    show("Min", mode("Operation") == 0 && flag("Configure UI"));
    show("Max", mode("Operation") == 0 && flag("Configure UI"));
    show("Description", mode("Operation") == 0 && flag("Configure UI"));
    show("Subtype", mode("Operation") == 0 && flag("Configure UI"));
    return true;
  }
  if (STREQ(node.idname, "TaskNodeMeshDataLayers")) {
    show("New Name", mode("Operation") == 2);
    show("Domain", mode("Operation") == 0 && ELEM(mode("Layer Type"), 2, 1));
    show("Data Type", mode("Operation") == 0 && mode("Layer Type") == 2);
    show("Fill Color", mode("Operation") == 5 && mode("Layer Type") == 1);
    show("Fill Weight", mode("Operation") == 5 && mode("Layer Type") == 3);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeColorRenderSetup")) {
    show("Display Device", mode("Operation") == 0);
    show("View Transform", mode("Operation") == 0);
    show("Look", mode("Operation") == 0);
    show("Exposure", mode("Operation") == 0);
    show("Gamma", mode("Operation") == 0);
    show("Engine", mode("Operation") == 1);
    show("Device", mode("Operation") == 1 && mode("Engine") == 0);
    show("Samples", mode("Operation") == 1);
    show("Use Denoise", mode("Operation") == 1);
    show("Transparent Film", mode("Operation") == 1);
    show("View Layer Name", ELEM(mode("Operation"), 2, 3, 4, 5));
    show("Name", ELEM(mode("Operation"), 2, 3, 4, 5));
    show("AOV Type", mode("Operation") == 2);
    show("Objects", mode("Operation") == 5);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeVSESequencer")) {
    show("Strip Name", ELEM(mode("Operation"), 0, 1, 2, 3, 4, 5));
    show("Channel", ELEM(mode("Operation"), 0, 1, 2, 3, 4, 5, 6));
    show("Start Frame", ELEM(mode("Operation"), 0, 1, 2, 3, 4, 5));
    show("Duration", ELEM(mode("Operation"), 3, 4, 5));
    show("File Path", ELEM(mode("Operation"), 0, 2));
    show("Image Directory", mode("Operation") == 1);
    show("File Pattern", mode("Operation") == 1);
    show("Text", mode("Operation") == 3);
    show("Font Size", mode("Operation") == 3);
    show("Text Color", mode("Operation") == 3);
    show("Location X", mode("Operation") == 3);
    show("Location Y", mode("Operation") == 3);
    show("Strip Color", mode("Operation") == 4);
    show("Volume", mode("Operation") == 2);
    show("From Strip", mode("Operation") == 5);
    show("To Strip", mode("Operation") == 5);
    show("Output Path", mode("Operation") == 8);
    show_output("End Frame", ELEM(mode("Operation"), 0, 1, 2, 3, 4, 5));
    return true;
  }
  if (STREQ(node.idname, "TaskNodeGreasePencil")) {
    show("Name", mode("Operation") == 0);
    show("Collection", mode("Operation") == 0);
    show("GP Object", ELEM(mode("Operation"), 1, 2));
    show("Source Type", mode("Operation") == 1);
    show("Source Collection", mode("Operation") == 1 && mode("Source Type") == 1);
    show("Source Object", mode("Operation") == 1 && mode("Source Type") == 2);
    show("Layer Name", ELEM(mode("Operation"), 1, 2));
    show("Material", mode("Operation") == 1);
    show("Thickness", mode("Operation") == 1);
    show("Crease Threshold", mode("Operation") == 1);
    show("Use Contour", mode("Operation") == 1);
    show("Use Crease", mode("Operation") == 1);
    show("Use Intersection", mode("Operation") == 1);
    show("Layer Action", mode("Operation") == 2);
    show("Opacity", mode("Operation") == 2 && ELEM(mode("Layer Action"), 0, 2));
    show("Hide", mode("Operation") == 2 && ELEM(mode("Layer Action"), 0, 2));
    show("Lock", mode("Operation") == 2 && ELEM(mode("Layer Action"), 0, 2));
    show_output("GP Object", mode("Operation") == 0);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeEditFCurves")) {
    show("Before Mode", mode("Operation") == 0);
    show("After Mode", mode("Operation") == 0);
    show("Noise Scale", mode("Operation") == 1);
    show("Noise Strength", mode("Operation") == 1);
    show("Noise Phase", mode("Operation") == 1);
    show("Blend Type", mode("Operation") == 1);
    show("Frame Offset", mode("Operation") == 3);
    show("Time Scale", mode("Operation") == 4);
    show("Pivot Frame", mode("Operation") == 4);
    show("Interpolation", mode("Operation") == 5);
    show("Frame Start", mode("Operation") == 6);
    show("Frame End", mode("Operation") == 6);
    show("Frame Step", mode("Operation") == 6);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeEditArmature")) {
    show("Head", ELEM(mode("Operation"), 0, 1));
    show("Tail", ELEM(mode("Operation"), 0, 1));
    show("Roll", ELEM(mode("Operation"), 0, 1));
    show("Parent Bone", ELEM(mode("Operation"), 0, 1));
    show("Use Connect", ELEM(mode("Operation"), 0, 1));
    show("Use Deform", ELEM(mode("Operation"), 0, 1));
    show("Direction", mode("Operation") == 3);
    show("Roll Type", mode("Operation") == 4);
    return true;
  }
  if (STREQ(node.idname, "TaskNodeViewportDisplay")) {
    show("Object Color", flag("Set Object Color"));
    return true;
  }
  if (STREQ(node.idname, "TaskNodeBakeGeometryNodes")) {
    show("Node Name", mode("Bake Target") == 1);
    show("Override Frame Range", mode("Operation") == 0);
    show("Bake Storage", mode("Operation") == 0);
    const int storage = mode("Bake Storage");
    show("Bake Directory", mode("Operation") == 0 && storage != 2);
    show("Frame Start", flag("Override Frame Range") && mode("Operation") == 0);
    show("Frame End", flag("Override Frame Range") && mode("Operation") == 0);
    return true;
  } else if (STREQ(node.idname, "TaskNodeBakePhysics")) {
    show("Physics Type", mode("Operation") < 2);
    show("Objects", mode("Operation") < 2 && mode("Physics Type") != 6);
    show("Fluid Stage", mode("Operation") < 2 && mode("Physics Type") == 3);
    const bool baking = mode("Operation") == 0 || mode("Operation") == 2;
    show("Bake Directory", baking);
    show("Override Frame Range", baking);
    show("Frame Start", baking && flag("Override Frame Range"));
    show("Frame End", baking && flag("Override Frame Range"));
    return true;
  } else if (STREQ(node.idname, "TaskNodeBakeAnimation")) {
    return true;
  } else if (STREQ(node.idname, "TaskNodeSetTimeline")) {
    show("Frame", flag("Set Frame"));
    show("Subframe", flag("Set Frame"));
    show("Frame Start", flag("Set Frame Range"));
    show("Frame End", flag("Set Frame Range"));
    show("Frame Step", flag("Set Frame Range"));
    show("FPS", flag("Set FPS"));
    return true;
  } else if (STREQ(node.idname, "TaskNodeKeyframe")) {
    show("Target", mode("Operation") != 2);
    show("Data Path", mode("Operation") != 2 && mode("Target") == 4);
    show("Index", mode("Operation") != 2 && mode("Target") == 4);
    show("Frame", mode("Operation") != 2);
    show("Interpolation", mode("Operation") == 0);
    return true;
  } else if (STREQ(node.idname, "TaskNodeActionNLA")) {
    show("Action Name", mode("Operation") == 0 || mode("Operation") == 2);
    show("Track Name", mode("Operation") == 3 || mode("Operation") == 5);
    show("Mute", mode("Operation") == 5);
    return true;
  } else if (STREQ(node.idname, "TaskNodeShapeKeys")) {
    show("Key Name", mode("Operation") < 4);
    show("Value", mode("Operation") == 0);
    show("Keyframe", mode("Operation") == 0);
    const bNodeSocket *keyframe = bke::node_find_socket(node, SOCK_IN, "Keyframe"_ustr);
    show("Frame", mode("Operation") == 0 && (flag("Keyframe") || (keyframe && keyframe->link)));
    return true;
  } else if (STREQ(node.idname, "TaskNodeModifyConstraints")) {
    show("Bone Name", mode("Owner") == 1);
    show("Constraint Name", mode("Operation") != 4);
    show("Settings", mode("Operation") < 2);
    show("Influence", mode("Operation") < 2);
    show("Enabled", mode("Operation") < 2);
    return true;
  } else if (STREQ(node.idname, "TaskNodeArmaturePose")) {
    show("Bone Pattern", mode("Operation") == 0);
    show("Reset Location", mode("Operation") == 0);
    show("Reset Rotation", mode("Operation") == 0);
    show("Reset Scale", mode("Operation") == 0);
    return true;
  } else if (STREQ(node.idname, "TaskNodeBindWeight")) {
    show("Armature", mode("Operation") == 0);
    show("Bind Mode", mode("Operation") == 0);
    show("Source Object", mode("Operation") == 1);
    show("Mapping", mode("Operation") == 1);
    show("Threshold", mode("Operation") == 3);
    show("Limit", mode("Operation") == 4);
    return true;
  } else if (STREQ(node.idname, "TaskNodeSceneViewLayer")) {
    show("Scene Name", mode("Operation") == 0);
    show("Create If Missing", mode("Operation") == 0);
    show("View Layer Name", mode("Operation") == 1 || mode("Operation") == 4 ||
                                mode("Operation") == 5);
    show("Camera", mode("Operation") == 2);
    show("World Name", mode("Operation") == 3);
    show("Collection", mode("Operation") == 4);
    show("Exclude", mode("Operation") == 4);
    show("Holdout", mode("Operation") == 4);
    show("Indirect Only", mode("Operation") == 4);
    show("Z", mode("Operation") == 5);
    show("Mist", mode("Operation") == 5);
    show("Normal", mode("Operation") == 5);
    show("AO", mode("Operation") == 5);
    show("Cryptomatte Object", mode("Operation") == 5);
    show("Cryptomatte Material", mode("Operation") == 5);
    show("Denoising Data", mode("Operation") == 5);
    return true;
  } else if (STREQ(node.idname, "TaskNodeManageAsset")) {
    show("Objects", mode("Target Type") == 0);
    show("Collection", mode("Target Type") == 1);
    show("Material", mode("Target Type") == 2);
    show("Target Name", mode("Target Type") == 3);
    show("Asset Datablock", mode("Target Type") == 4);
    show("Preview Image Path", mode("Operation") == 4);
    show("Author", mode("Operation") == 0 || mode("Operation") == 2);
    show("Clear Empty Fields", mode("Operation") == 0 || mode("Operation") == 2);
    show("Description", mode("Operation") == 0 || mode("Operation") == 2);
    show("Tags", mode("Operation") == 0 || mode("Operation") == 2);
    show("Catalog UUID", mode("Operation") == 0 || mode("Operation") == 2);
    return true;
  } else if (STREQ(node.idname, "TaskNodeManageImage")) {
    show("Image", mode("Scope") == 0);
    if (bNodeSocket *count = bke::node_find_socket(node, SOCK_OUT, "Processed Count"_ustr)) {
      SET_FLAG_FROM_TEST(count->flag, mode("Scope") == 0, SOCK_UNAVAIL);
    }
    show("Width", mode("Operation") == 3);
    show("Height", mode("Operation") == 3);
    show("Output Directory", mode("Operation") == 4);
    show("File Format", mode("Operation") == 4);
    show("Relink Image", mode("Operation") == 4);
    return true;
  } else if (STREQ(node.idname, "TaskNodeRunCompositor")) {
    const int operation = mode("Operation");
    show("Use Nodes", operation < 2);
    show("Effect Name", operation >= 2);
    show("Compositor Group", operation == 2 || operation == 3);
    show("Enable for Render", operation == 2 || operation == 3);
    show("Enable for Preview", operation == 2 || operation == 3);
    if (bNodeSocket *output = bke::node_find_socket(node, SOCK_OUT, "Output Path"_ustr)) {
      SET_FLAG_FROM_TEST(output->flag, operation != 0, SOCK_UNAVAIL);
    }
    show("Output Path", mode("Operation") == 0);
    show("Write Still", mode("Operation") == 0);
    show("Animation", mode("Operation") == 0);
    return true;
  } else if (STREQ(node.idname, "TaskNodeEncodeVideo")) {
    return true;
  }
  return false;
}
} // namespace blender
