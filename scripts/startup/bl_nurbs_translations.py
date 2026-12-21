# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Simplified Chinese (zh_HANS / zh_CN) translations for all Bikini-NURBS Geometry Nodes,
menus, socket labels, menu options, and tooltips."""

import bpy

_ZH_MAP = {
    # ---- Menus & Submenus ----
    "NURBS": "NURBS 参数曲面",
    "Curves": "曲线",
    "Create Surface": "创建曲面",
    "Sweep & Loft": "扫掠与放样",
    "Patch & Pipe": "补面与管网",
    "Edit & Continuity": "编辑与连续性",
    "Parameterization": "参数化与节点",
    "Continuity": "A 级连续性",
    "Trim & Intersect": "裁剪与求交",
    "Trim & Split": "裁剪与拆分",
    "Intersect & Extract": "求交与提取",
    "B-Rep & Solid": "B-Rep 与实体",
    "Topology & Boolean": "拓扑与布尔",
    "Fillet & Shell": "倒角与抽壳",
    "Morph": "变形与展平",
    "Analyze": "曲面分析",
    "Convert & CAD I/O": "转换与 CAD 读写",

    # ---- 84 Node Titles (with NURBS prefix) ----
    "NURBS Interpolate Curve": "NURBS 插值曲线",
    "NURBS Conic Curve": "NURBS 圆锥曲线",
    "NURBS Connect Curves": "NURBS 桥接曲线",
    "NURBS Match Curve": "NURBS 对齐曲线",
    "NURBS Curve Degree": "NURBS 曲线升降阶",
    "NURBS Edit Curve Knots": "NURBS 编辑曲线节点",
    "NURBS Rebuild Curve": "NURBS 重建曲线",
    "NURBS Fair Curve": "NURBS 光顺曲线",
    "NURBS Offset Curve": "NURBS 偏移曲线",
    "NURBS Extend Curve": "NURBS 延长曲线",
    "NURBS Subcurve": "NURBS 提取子曲线",

    "NURBS Grid Surface": "NURBS 网格曲面",
    "NURBS Surface Plane": "NURBS 平面",
    "NURBS Surface Sphere": "NURBS 球面",
    "NURBS Surface Cylinder": "NURBS 圆柱面",
    "NURBS Surface Cone": "NURBS 圆锥面",
    "NURBS Surface Torus": "NURBS 圆环面",
    "NURBS Surface Box": "NURBS 实体盒",

    "NURBS Surface Extrude": "NURBS 挤出曲面",
    "NURBS Surface Revolve": "NURBS 旋转曲面",
    "NURBS Surface Loft": "NURBS 放样曲面",
    "NURBS Sweep 1 Rail": "NURBS 单轨扫掠",
    "NURBS Sweep 2 Rails": "NURBS 双轨扫掠",
    "NURBS Curve Network Surface": "NURBS 曲线网曲面",
    "NURBS Patch Surface": "NURBS 薄板补面",
    "NURBS Planar Surface": "NURBS 平面成面",
    "NURBS Surface Pipe": "NURBS 圆管曲面",
    "NURBS MultiPipe": "NURBS 多分支管网",
    "NURBS Blend Surface": "NURBS 混合曲面",

    "NURBS Rebuild Surface": "NURBS 重建曲面",
    "NURBS Surface Degree": "NURBS 曲面升降阶",
    "NURBS Edit Surface Knots": "NURBS 编辑曲面节点",
    "NURBS Reparameterize Surface": "NURBS 重参数化曲面",
    "NURBS Flip Surface UV": "NURBS 翻转曲面 UV",
    "NURBS Surface Seam": "NURBS 曲面接缝",
    "NURBS Fair Surface": "NURBS 光顺曲面",
    "NURBS Extend Surface": "NURBS 延长曲面",
    "NURBS Subsurface": "NURBS 提取子曲面",

    "NURBS Match Surface": "NURBS 对齐曲面",
    "NURBS Bridge Surfaces": "NURBS 桥接曲面",
    "NURBS Merge Surfaces": "NURBS 合并曲面",
    "NURBS Connect Surfaces": "NURBS 连接转角曲面",
    "NURBS Offset Surface": "NURBS 偏移曲面",

    "NURBS Surface Intersection": "NURBS 曲面求交",
    "NURBS Curve-Surface Intersection": "NURBS 线面求交",
    "NURBS Surface Raycast": "NURBS 曲面射线投射",
    "NURBS Project Curve": "NURBS 投影曲线",
    "NURBS Pull Curve": "NURBS 吸附曲线",
    "NURBS Surface Contour": "NURBS 等高线切片",
    "NURBS Surface Silhouette": "NURBS 轮廓/分型线",
    "NURBS Geodesic Curve": "NURBS 测地线",
    "NURBS Surface UV Curves": "NURBS 曲面 UV 曲线",

    "NURBS Trim Surface": "NURBS 裁剪曲面",
    "NURBS Split Surface": "NURBS 拆分曲面",
    "NURBS Split Surface by Isocurve": "NURBS 按等参线拆分",
    "NURBS Untrim Surface": "NURBS 取消裁剪",
    "NURBS Shrink Trimmed Surface": "NURBS 收缩裁剪曲面",

    "NURBS Join B-Rep": "NURBS 缝合 B-Rep",
    "NURBS Cap B-Rep Holes": "NURBS 封闭平面孔",
    "NURBS Unify B-Rep Normals": "NURBS 统一法向",
    "NURBS B-Rep Boolean": "NURBS B-Rep 布尔",
    "NURBS Fillet Surface": "NURBS 曲面圆角",
    "NURBS Chamfer Surface": "NURBS 曲面斜角",
    "NURBS Fillet B-Rep Edges": "NURBS B-Rep 边圆角",
    "NURBS Chamfer B-Rep Edges": "NURBS B-Rep 边斜角",
    "NURBS Shell B-Rep": "NURBS B-Rep 抽壳",

    "NURBS Flow Along Surface": "NURBS 沿曲面流动",
    "NURBS Flow Along Curve": "NURBS 沿曲线流动",
    "NURBS Surface Cage Deform": "NURBS 晶格体变形",
    "NURBS Unroll Surface": "NURBS 展开可展曲面",

    "NURBS Evaluate Surface": "NURBS 采样曲面导数",
    "NURBS Surface Curvature": "NURBS 曲面曲率",
    "NURBS Surface Closest Point": "NURBS 曲面最近点",
    "NURBS Surface Info": "NURBS 曲面信息",
    "NURBS Surface Continuity": "NURBS 连续性检测",
    "NURBS Surface Mass Properties": "NURBS 面积与体积属性",
    "NURBS Point in B-Rep": "NURBS 点在实体内判定",
    "NURBS Surface Analysis": "NURBS 斑马纹/曲率分析",

    "NURBS Surface to Mesh": "NURBS 曲面转网格",
    "NURBS Mesh to Surface": "NURBS 网格拟合曲面",
    "NURBS SubD to Surface": "NURBS 细分转曲面",
    "NURBS Surface to Curves": "NURBS 曲面转曲线",
    "NURBS Import CAD": "NURBS 导入 CAD (STEP/IGES)",
    "NURBS Export CAD": "NURBS 导出 CAD (STEP/IGES)",

    # ---- Common Socket Names & Menu Options ----
    "Parameterization": "参数化方式",
    "Centripetal": "向心参数化",
    "Chord": "弦长参数化",
    "Uniform": "均匀参数化",
    "Conic Arc (3 Pts)": "三点圆锥弧",
    "Parabola": "抛物线",
    "Hyperbola": "双曲线",
    "Rho": "饱满度 (Rho)",
    "Bulge A": "张力 A",
    "Bulge B": "张力 B",
    "End A": "末端 A",
    "End B": "末端 B",
    "Target End": "目标末端",
    "Average": "双向居中",
    "On Surface": "贴附曲面",
    "Start Length": "起点延长",
    "End Length": "终点延长",
    "Node Radius": "节点半径",
    "Strut Size": "管身比例",
    "Network": "边/曲线网络",
    "Blend Surfaces": "双曲面混合",
    "Curve Ribbon": "曲线丝带",
    "Cutter Type": "切割体类型",
    "Cutter Surface": "切割曲面",
    "Keep Inside": "保留内部",
    "Keep Positive Side": "保留正向侧",
    "Keep Outer Loop": "保留外边界",
    "Projection Direction": "投影方向",
    "Align Seams": "对齐接缝",
    "Maintain Height": "保持高度",
    "Frame Mode": "标架模式",
    "Freeform (Bishop)": "自由标架 (Bishop)",
    "Roadlike Z": "道路式 Z 朝上",
    "Frenet": "Frenet 标架",
    "Straight Sections": "直纹截面",
    "Developable": "可展曲面",
    "Spans U": "U 向段数",
    "Spans V": "V 向段数",
    "Count X": "X 向点数",
    "Count Y": "Y 向点数",
    "Count Z": "Z 向点数",
    "Stiffness": "刚度",
    "Auto Trim": "自动裁剪",
    "Lock Boundary": "锁定边界阶次",
    "Preserve Other End": "固定另一端",
    "Trim Originals": "裁剪原曲面",
    "Open Faces": "开口面",
    "Thickness": "壁厚",
    "Is Closed Solid": "是否封闭实体",
    "Is Inside Trim": "是否在裁剪区内",
    "Gaussian (K)": "高斯曲率 (K)",
    "Mean (H)": "平均曲率 (H)",
    "Principal K1": "主曲率 K1",
    "Principal K2": "主曲率 K2",
    "Max Gap (G0)": "最大间隙 (G0)",
    "Max Angle Deg (G1)": "最大法向夹角 (G1)",
    "Max Curvature Diff (G2)": "最大曲率差 (G2)",
    "Centroid": "质心",
    "Inertia Diagonal": "主转动惯量",
    "Zebra Stripes": "斑马纹",
    "Environment Map": "环境反射图",
    "Gaussian Curvature": "高斯曲率图",
    "Mean Curvature": "平均曲率图",
    "Draft Angle": "拔模角",
    "Adaptive CAD": "自适应 CAD 细分",
    "Uniform UV Grid": "均匀 UV 网格",
    "Quad Dominant": "四边面主导",
    "Chord Tolerance": "弦高容差",
    "Angle Tolerance": "角度容差",
    "Mark Sharp Edges": "标记锐边",
    "Isocurves": "等参线",
    "Control Grid": "控制点网格",
    "Borders": "边界线",
    "Extract 2D UV": "提取 2D UV 曲线",
    "Apply 2D to Surface": "将 2D 曲线贴回曲面",
    "Custom Domain": "自定义参数域",
    "Arc Length": "按弧长归一化",
    "Write File": "写入文件",
    "Max Deviation": "最大偏差",
    "Periodic U": "U 向周期闭合",
    "Periodic V": "V 向周期闭合",
    "U Shift": "U 接缝偏移",
    "V Shift": "V 接缝偏移",
    "Normal Scale": "法向缩放",
    "Rigid": "刚体保持",
    "Base Surface": "基准曲面",
    "Target Surface": "目标曲面",
    "Base Curve": "基准曲线",
    "Target Curve": "目标曲线",
    "Cage Points": "晶格控制点",
    "Flat Surface": "展平曲面",

    # ---- Node Tooltips (zh_HANS) ----
    "Globally interpolate points with a smooth NURBS curve passing through every point":
        "通过全局线性方程求解，生成严格穿过每一个输入点的光滑 NURBS 曲线",
    "Create an exact rational circle, ellipse, parabola, hyperbola, or 3-point conic arc":
        "创建数学零误差的有理圆、椭圆、抛物线、双曲线或三点圆锥弧",
    "Create a G0-G3 continuous bridge curve connecting two curve endpoints":
        "在两条断开曲线的端点之间创建 G0～G3 连续的光滑桥接曲线",
    "Adjust a curve endpoint to match another curve with G0-G3 continuity":
        "微调曲线末端控制点，使其与目标曲线达到 G0～G3 连续对齐",
    "Elevate (exact shape-preserving) or reduce NURBS curve degree":
        "精确升阶（100% 保持原形状不变）或降阶 NURBS 曲线次数",
    "Insert (Boehm exact) or remove (Tiller) NURBS curve knots":
        "在指定参数处 Boehm 精确局部插入节点（不改形）或在容差内移除冗余节点",
    "Rebuild a curve with uniform control point count and order without shrinkage":
        "按指定点数与阶次重建曲线并反算控制点，保持原形不缩水",
    "4th-order biharmonic curvature fairing preserving endpoints and tangents":
        "四阶双调和曲率光顺，消除曲率抖动同时锁死首尾端点与切线",
    "Offset a curve in a reference plane or geodesically along a target NURBS surface":
        "在参考平面内等距偏移曲线，或紧贴目标 NURBS 曲面进行测地偏移",
    "Extend a curve linearly, smoothly (G2), or by osculating arc":
        "按切向直线、G2 曲率平滑弯曲或密切圆弧无缝延长曲线",
    "Extract an exact NURBS subcurve over [Start, End] via Boehm splitting":
        "通过 Boehm 精确劈分截取 [Start, End] 区间子曲线（零形状漂移）",
    "Create a smooth tubular NURBS network with flared multi-branch junctions from an edge network or curves":
        "仿 Rhino MultiPipe：从边网络或相交曲线骨架生成带平滑多分支节头过渡的有机管网",
    "Non-destructively trim a NURBS surface using curves or an intersecting cutter surface":
        "使用投影曲线或切割曲面对 NURBS 曲面进行无损 UV 裁剪（保留底层完整曲面）",
    "Split a NURBS surface into separate trimmed faces using curves or a cutter surface":
        "使用投影曲线或切割曲面将 NURBS 曲面拆分为多个独立裁剪面",
    "Exact B-Rep solid and surface boolean operations (Union, Difference, Intersection, Split)":
        "精确 B-Rep 实体/曲面布尔运算（并集、差集、交集、拆分）",
    "Watertight adaptive CAD or uniform UV tessellation from NURBS surfaces to Mesh":
        "将 NURBS 曲面按自适应曲率容差或均匀 UV 转换为带精确解析法向的网格",
    "Import exact NURBS surfaces directly from STEP AP214/AP242 or IGES files":
        "直接读取工业标准 STEP (AP214/AP242) 或 IGES 解析曲面文件",
    "Export exact NURBS surfaces to STEP AP214 or IGES Type 128 files":
        "将 NURBS 曲面直接导出为工业标准 STEP AP214 或 IGES Type 128 文件",
}


def _build_dict():
    d = {}
    for k, v in _ZH_MAP.items():
        d[("*", k)] = v
        d[("Operator", k)] = v
        d[("NodeTree", k)] = v
    return d


_TRANSLATIONS_DICT = {
    "zh_HANS": _build_dict(),
    "zh_CN": _build_dict(),
}


def register():
    try:
        bpy.app.translations.register(__name__, _TRANSLATIONS_DICT)
    except ValueError:
        bpy.app.translations.unregister(__name__)
        bpy.app.translations.register(__name__, _TRANSLATIONS_DICT)


def unregister():
    try:
        bpy.app.translations.unregister(__name__)
    except Exception:
        pass
