# BIKINI

# [DOCUMENTATION](https://blueish0930.github.io/BIKINI/) ｜ [文档](https://blueish0930.github.io/BIKINI/)

BIKINI is a Blender branch for people who build things with nodes. It tracks Blender's daily builds
and adds a texture editor, a task editor, and a much wider set of geometry nodes — including a
complete armature toolset. Feature notes, node documentation and the VEX Wrangle reference live on the documentation
site; this repository is the source you can compile.

- Source repository: <https://github.com/blueish0930/BIKINI>
- Source tree layout, third-party libraries to fetch and build steps: [BUILDING.txt](BUILDING.txt)
- Third-party license notes: [COPYING.md](COPYING.md)
- Upstream Blender build handbook: <https://developer.blender.org/docs/handbook/building_blender/>

## What BIKINI adds

**A texture editor that runs on the GPU.** The GPU Texture Editor is a node editor for images.
You build a texture as a graph — paint, SDF shapes, fractals, gradients, fluid, geometry
rasterisation, baking, FFT — and the graph is evaluated on the GPU, so a large map such as an 8K
set stays interactive while you change it in the editor.

**A task editor.** The Task Editor is a node graph that executes rather than evaluates: it creates
and converts objects, reads and writes properties, runs geometry and image node trees, calls
operators, Python and shell commands, renders, and batches work with ForEach and Wedge loops.
The scheduler pauses, resumes and logs every step, so a pipeline is something you can inspect
instead of a script you have to trace.

**Geometry nodes that reach further.** Much of the node set is aimed at effects that normally mean
writing code: GPU-accelerated declarative dynamics (FLIP fluid, Pyro 3D sparse smoke/fire, Box & Jolt
rigid bodies redesigned around the Cloth-Solver declarative bundle architecture), 80 NURBS & B-Rep
modeling nodes (curves, surfaces, Class-A continuity, trimming, booleans, fillet/shell, STEP/IGES CAD I/O),
remeshing, parametrisation, geodesics, point-cloud reconstruction, optimal transport, sparse linear
solvers, SDF and fractal primitives, and 3 interactive 3D Viewport Gizmo Controls (Slider, Toggle, Joystick).
Armatures are geometry too: 66 bone and rigging nodes cover constraints, capture, deformation, MotionClip
and rigging helpers. That is what makes a paper's algorithm practical to rebuild as a graph. Bijective UV
mapping, heat geodesics, RBF interpolation or quad remeshing are graph work here, not a plugin project.

**The maths is already there.** Vectors, matrices, quaternions, sparse matrices, linear solvers,
expressions and VEX Wrangle are exposed as nodes and as a language, so the primitives a technique
needs are in place before you start. Less time rebuilding the same helper, more time on the part
that is actually new.

**Editing that keeps up with large graphs.** A thumbnail navigator shows the whole tree and takes
you wherever you click, node groups can call themselves, groups can be copied between editors,
links can be drawn with angles and the canvas shows coordinates. Small things, but they are what
keeps a graph of hundreds of nodes readable instead of intimidating.

## Download

Ready-to-run builds are published on the Releases page. Open the latest **Daily Build** release
(<https://github.com/blueish0930/BIKINI/releases>) and download `Release.zip` — that archive is
the compiled BIKINI itself, with the third-party libraries and submodules it needs already packed
inside. Extract it to a local folder, keep the directory layout intact, and start `blender.exe`.

The other assets in the same release:

| Asset | Contents |
| --- | --- |
| `Release.zip` | The BIKINI build: `blender.exe`, the `5.4/` runtime data, and the prebuilt third-party libraries (including `lib/windows_x64` and `extern/luxcore`). Nothing else has to be downloaded or compiled. |
| `BIKINI.Demo.Files.zip` | The demo files — the scenes used by the documentation and by the node / VEX Wrangle examples. Extract it anywhere and open the `.blend` files from inside BIKINI. |
| Build dependencies | Separate [Build Dependencies release](https://github.com/blueish0930/BIKINI/releases/tag/build-dependencies-v4.0.1): the helper that fetches the libraries needed to compile the source tree. Only needed for a local build, not for running `Release.zip`. |

Building BIKINI from this repository is described in [BUILDING.txt](BUILDING.txt).

---

# 中文

BIKINI 是给用节点干活的人准备的 Blender 分支。它跟着 Blender 的每日构建走，在上面加了纹理编辑器、
任务编辑器，以及范围大得多的几何节点——其中包括完整的骨骼工具。功能笔记、节点文档和 VEX Wrangle 参考都在
文档站上；这个仓库是可以编译的源码。

- 文档：<https://blueish0930.github.io/BIKINI/>
- 源码仓库：<https://github.com/blueish0930/BIKINI>
- 源码目录结构、需要自行获取的第三方库与构建步骤：[BUILDING.txt](BUILDING.txt)
- 第三方许可说明：[COPYING.md](COPYING.md)
- 上游 Blender 构建手册：<https://developer.blender.org/docs/handbook/building_blender/>

## BIKINI 加了什么

**跑在 GPU 上的纹理编辑器。** GPU 纹理编辑器是一个针对图像的节点编辑器。纹理用图来搭——绘制、
SDF 形状、分形、渐变、流体、几何栅格化、烘焙、FFT——整张图在 GPU 上求值，所以 8K 这样的贴图集
在编辑器里改参数时依然保持交互。

**任务编辑器。** 任务编辑器的节点图是显式执行的：创建与转换物体、读写属性、运行几何与图像节点树、
调用操作符、Python 和命令行、渲染，并用 ForEach 与 Wedge 批量处理。调度器可以暂停、继续并记录
每一步，管线变成能看懂的东西，而不是要追着读的脚本。

**更进一步的几何节点。** 节点集里有很大一部分是冲着那些平时只能写代码的效果去的：按 Cloth Solver
声明式架构重设计并采用 CUDA GPU 加速的动力学系统（FLIP 流体、Pyro 3D 稀疏火焰烟雾、Box 与 Jolt 刚体）、
80 个 NURBS 参数化曲面与 B-Rep 实体建模节点（曲线、曲面、A 级连续性、裁剪、布尔、倒角/抽壳、STEP/IGES CAD 读写）、
重网格、参数化、测地距离、点云重建、最优传输、稀疏线性求解、SDF 与分形图元，以及 3 个交互式 3D 视口操控柄
（Slider、Toggle、Joystick）。骨架也是几何：66 个骨骼与绑定节点覆盖约束、捕捉、变形、MotionClip 与绑定工具。
正因为这些，把论文里的算法复现成一张图才变得可行——双射 UV、热测地、RBF 插值、四边重网格，在这里都是搭图的工作，
而不是一个插件项目。

**数学工具已经摆在手边。** 向量、矩阵、四元数、稀疏矩阵、线性求解器、表达式和 VEX Wrangle 都开放
成了节点和一门语言，一项技术需要的底层原语在动手之前就已经在了。少花时间重复造轮子，多花时间在
真正新的那部分。

**跟得上大图的编辑体验。** 缩略图导航能看到整棵树，点哪里就跳到哪里；节点组可以调用它自己；节点组
能在不同编辑器之间复制；连线可以走斜角；画布上带坐标。都是小事，但正是这些小事让几百个节点的图
看得懂，而不是望而生畏。

## 下载

可直接运行的版本发布在 Releases 页面。打开最新的 **Daily Build** 发布页
（<https://github.com/blueish0930/BIKINI/releases/tag/daily-build>），下载 `Release.zip`——这个压缩包就是编译好的
BIKINI 本体，它所需的第三方库和子模块已经一并打包在里面。解压到本地目录，保持目录结构完整，运行
`blender.exe` 即可。

同一个发布页里的其他文件：

| 文件 | 内容 |
| --- | --- |
| `Release.zip` | BIKINI 本体：`blender.exe`、`5.4/` 运行数据，以及预编译的第三方库（含 `lib/windows_x64` 与 `extern/luxcore`）。不需要再下载或编译任何东西。 |
| `BIKINI.Demo.Files.zip` | 演示文件，也就是文档、节点与 VEX Wrangle 示例所用的场景。解压到任意位置，用 BIKINI 打开其中的 `.blend` 文件。 |
| 编译依赖 | 单独的 [Build Dependencies release](https://github.com/blueish0930/BIKINI/releases/tag/build-dependencies-v4.0.1)：自行编译源码时用来拉取依赖库的助手。只有本地构建需要，运行 `Release.zip` 时用不到。 |

从本仓库自行编译的步骤见 [BUILDING.txt](BUILDING.txt)。
