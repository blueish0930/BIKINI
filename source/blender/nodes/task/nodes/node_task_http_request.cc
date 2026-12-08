/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_http_request_cc {

static const EnumPropertyItem method_items[] = {
    {0, "GET", 0, "GET", "Perform an HTTP GET request"},
    {1, "POST", 0, "POST", "Perform an HTTP POST request with optional body"},
    {2, "PUT", 0, "PUT", "Perform an HTTP PUT request with optional body"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem body_mode_items[] = {
    {0, "NONE", 0, "NONE", "Send request without a body payload"},
    {1, "TEXT", 0, "TEXT", "Send raw UTF-8 text from Body Text"},
    {2, "BUNDLE", 0, "BUNDLE", "Serialize Body Bundle as JSON payload"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Method"_ustr)
      .static_items(method_items)
      .default_value(MenuValue(0))
      .description("HTTP request verb (GET, POST, or PUT)");
  b.add_input<decl::String>("URL"_ustr)
      .default_value("http://127.0.0.1:8000/status")
      .description("Target HTTP or HTTPS endpoint URL");
  b.add_input<decl::Bundle>("Headers"_ustr)
      .description("Optional Bundle of HTTP header names and values");
  b.add_input<decl::Menu>("Body Mode"_ustr)
      .static_items(body_mode_items)
      .default_value(MenuValue(2))
      .description("Payload encoding for POST and PUT requests");
  b.add_input<decl::String>("Body Text"_ustr)
      .default_value("")
      .description("Raw UTF-8 request body sent when Body Mode is Text");
  b.add_input<decl::Bundle>("Body Bundle"_ustr)
      .description("Bundle serialized as JSON when Body Mode is Bundle");
  b.add_input<decl::Float>("Timeout"_ustr)
      .default_value(30.0f)
      .min(0.1f)
      .description("Maximum wait time in seconds before aborting the request");
  b.add_input<decl::Bool>("Fail On Error Status"_ustr)
      .default_value(true)
      .description("Raise a task error when the server returns an HTTP 4xx or 5xx status");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Int>("Status Code"_ustr)
      .description("HTTP status code returned by the server");
  b.add_output<decl::String>("Response Text"_ustr)
      .description("Raw UTF-8 decoded response body");
  b.add_output<decl::Bundle>("Response Bundle"_ustr)
      .description("Parsed JSON response body as a Bundle (empty if response is not JSON)");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeHttpRequest"_ustr);
  ntype.ui_name = "HTTP Request";
  ntype.ui_description = "Send an HTTP GET, POST, or PUT request and parse text or JSON responses";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_http_request_cc
