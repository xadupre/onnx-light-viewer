<p align="center">
  <img src="media/logo.png" width="96" alt="ONNX Light Viewer logo">
</p>

# ONNX Light Viewer

[![Uses ONNX](media/onnx-badge.png)](https://onnx.ai/)
[![CI](https://github.com/xadupre/onnx-light-viewer/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/xadupre/onnx-light-viewer/actions/workflows/tests.yml)

ONNX Light Viewer explores ONNX models in VS Code, powered by native
[onnx-light](https://github.com/xadupre/onnx-light) which speeds up the loading
of onnx files (skips weights, parallelize loading / saving).

## Main features

- **Open:** Browse ONNX, ORT, pipeline and runtime package files, public Hugging
  Face and Foundry Local models, and bundled backend test graphs.
- **Explore:** Search, zoom and navigate graphs, subgraphs and functions; inspect
  operators, tensor shapes, weights and operator documentation.
- **Analyze:** Infer shapes, inspect tensor statistics and metadata, and estimate
  memory use without running the model.
- **Edit:** Optimize, rewrite and compare models; save model or package copies,
  including external weights or encrypted ONNX files.
- **Run:** Execute the current model or a pipeline stage with onnx-light. Inspect or save the actual input and output tensors.
- **Convert:** Export models with mbext, Mobius or Olive, and
  quantize ONNX models with Olive.

Inspection does not execute the model or modify the source file. Some actions
require a trusted workspace and optional Python exporter packages or model
assets; the viewer does not install those packages. See the
[feature guide](docs/features.rst) for details and limitations.

<img src="docs/_static/viewer-snapshot.png" width="75%" alt="ONNX Light Viewer showing a graph with symbolic shapes and the Reshape inspector open below Op in the vertical sidebar">

## Quick start for a dev

Requires Node.js 22+, npm, VS Code 1.96+ with `code` on `PATH`, CMake 3.24+,
a C++20 compiler, and OpenSSL development packages.
By default, the viewer uses the prebuilt onnx-light and onnx-light-cpu C++
releases pinned in `CMakeLists.txt`. To use local SDKs instead
(`--local`), keep `../onnx-light` and `../onnx-light-cpu` alongside this
checkout, and build and install onnx-light's C++ package into its checkout first
(`../onnx-light/lib/cmake/onnx_light` must exist).
Build onnx-light-cpu with `ONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON` using the matching
onnx-light SDK. The viewer looks for the prebuilt CPU libraries in
`../onnx-light-cpu/build/temp` by default.

From a Bash terminal in this checkout:

```sh
./start.sh
```

`start.sh` uses the pinned SDK releases, installs npm dependencies when needed,
builds the extension, and opens a
new VS Code development window with the small Relu model already displayed.
Choose **Open ONNX model**, then **Local file** to load your own file or
**Hugging Face** to enter a repository ID, repository URL or ONNX file URL and
download and cache the selected file. After editing the application, close the
development window and run `./start.sh` again.
Run `./start.sh --local` to link the prebuilt local SDKs instead; it fails if
either checkout is missing.

To use matching prebuilt C++ GitHub releases instead, replace `VERSION` with a
released version and run `./start.sh --version VERSION`. Both releases must
provide an archive with a SHA256 digest for your platform, and the CPU archive
must include its onnx-light integration target and headers. Neither SDK is
compiled in this mode.

To package and install this checkout into VS Code, run `./install.sh --local`.
It reuses the prebuilt SDKs. Without `--local`, `./install.sh` builds the
viewer against the SDK versions pinned in `CMakeLists.txt`.

For a guided first inspection, including a Python snippet that creates a small
ONNX model with symbolic shapes and a weight initializer, see
[getting started](docs/getting_started.rst). Python is optional, not a viewer
dependency.

## Embed a graph in a web page

The [standalone TypeScript package](packages/graph-viewer) renders decoded graph
JSON without VS Code or native dependencies. Its [HTML example](examples/graph-viewer.html)
uses the same SVG scene and layout engine as the extension.

## Reusable ONNX badge

Applications using ONNX can copy [the PNG badge](media/onnx-badge.png) into their
repository and add it to their README. PNG images are supported by VSIX packaging:

```markdown
[![Uses ONNX](media/onnx-badge.png)](https://onnx.ai/)
```

The PNG is rendered from [the SVG badge](media/onnx-badge.svg). The SVG is
self-contained and includes a miniature of the
[ONNX logo](https://github.com/onnx/onnx/blob/main/docs/docsgen/source/_static/ONNX-Logo.svg)
(copyright ONNX Project Contributors, Apache-2.0). Keep the attribution embedded
in the SVG when reusing it. The badge indicates ONNX usage, not official
certification or endorsement.

Licensed under [Apache-2.0](LICENSE).
