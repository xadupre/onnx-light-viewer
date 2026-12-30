Development
===========

Manual launch
-------------

The simplest development loop is :doc:`start.sh <getting_started>`.
To launch manually instead:

.. code-block:: bash

   npm ci
   npm run compile

Open the repository in VS Code and press **F5** to launch the Extension
Development Host. Run **ONNX Light Viewer: Open Graph** in that window's
Command Palette to open the one-node demo.

``npm run compile`` bundles the Markdown renderer and its licenses into
``media/vendor/``, then builds the native binding and TypeScript.
TypeScript 7 uses the Node.js ambient types explicitly enabled in ``tsconfig.json``.
``npm run watch`` watches TypeScript only; compile the native binding first,
and rebuild it with ``npm run build:native`` after editing C++.

``start.sh --local`` and ``install.sh --local`` link the sibling SDKs without compiling
them. They require the locally installed ``../onnx-light`` C++ package and
``../onnx-light-cpu`` built with ``ONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON`` against
the matching SDK. The CPU build directory defaults to
``../onnx-light-cpu/build/temp``; set the
``ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR`` CMake cache variable to override it.
Shared SDK libraries are copied into ``dist/native/`` so the packaged extension
does not depend on sibling paths at runtime. ``--local`` never downloads SDK releases.

``start.sh --version VERSION`` uses matching prebuilt C++ archives from the two
GitHub releases, without compiling either SDK. The archives must have SHA256
values in the GitHub release metadata. The CPU archive must export
``onnx_light_cpu::lib_onnx_light_cpu_kernels`` and its registration headers.
The same selection can be used for a manual build with
``ONNX_LIGHT_VIEWER_SDK_VERSION=VERSION npm run compile``.

``./start.sh`` without options, ``./install.sh`` without ``--local``, and
``npm run compile`` without an SDK selection use the versions pinned in
``CMakeLists.txt`` for CI and release builds: the prebuilt onnx-light and
onnx-light-cpu C++ releases. Their archive digests are pinned in
``cmake/onnx-light-release.cmake``, avoiding a GitHub API request for these
versions. Update the digests from both releases when changing the default SDK.
The binding must match the extension host's OS and architecture, including Linux
for Remote WSL.

Tests and formatting
--------------------

Run from the repository root:

.. code-block:: bash

   python3 -m pip install -r test/requirements.txt
   npm test
   npm run format:check
   clang-format --dry-run --Werror native/*.cc native/*.h

Export tests use the real Hugging Face client against a local HTTP fixture.
They do not download public models or require installed exporters.

The **Tests** GitHub Actions workflow builds the binding, runs the tests and
checks JavaScript/C++ formatting on pull requests and pushes to ``main``.
Its ``main-sdks`` job also builds ``main`` of onnx-light and onnx-light-cpu on
Linux and links the viewer against them with ``ONNX_LIGHT_VIEWER_USE_LOCAL_SDK=1``.
The separate weekly documentation workflow and nightly coverage workflow build
Sphinx with warnings treated as errors.
Test results appear in the PR's **Checks** tab; scheduled runs appear in the
repository's **Actions** tab.

Nightly coverage
----------------

The **Nightly coverage** workflow runs daily at 03:00 UTC on the default branch
and can also be started manually from the **Actions** tab.

It runs the Node tests with source-mapped TypeScript coverage and an instrumented
C++ binding, then uploads the TypeScript, C++ and Python reports as a
``coverage-reports`` artifact on the workflow run.
C++ coverage includes the binding sources in ``native/``, not the prebuilt
onnx-light libraries.
Python coverage executes both model generators and the Sphinx build. Coverage
tools and the matching onnx-light Python wheel are installed only in this workflow;
normal extension builds and tests do not require them.

Releases
--------

Push a new tag to build binaries and create a GitHub release automatically, with
generated release notes. The **Release** workflow runs for all tag names and also
when a release is published through GitHub.

The workflow builds and tests the native binding on Linux, macOS and Windows
(x64 and ARM64), then attaches a platform-specific ``.vsix`` extension package
for each target. Each package includes the compiled extension, native binding
and third-party licenses. All builds must succeed before assets are published.
Rerunning the workflow replaces existing assets with the same filenames.

Download the package matching the extension host's OS and architecture (Linux
for Remote WSL), then use **Extensions: Install from VSIX...** in VS Code.
GitHub also includes the tagged source code as ZIP and tar.gz archives.
The workflow does not publish to the VS Code Marketplace.

Test models
-----------

``test/models/relu.onnx`` contains one Relu operator with float32 input/output
tensors of shape ``[1, 3]`` (IR 9, opset 13). It can also be opened in the viewer.
The same model is bundled as ``media/relu.onnx`` for the command's demo.
Other small models cover custom operators, dense/sparse initializers, optional
ports, an empty operator list and intentionally invalid metadata.
Shape tests also cover symbolic dimensions, scalar and unknown ranks, and
inference through Add, Reshape, Transpose and Cast with a raw-data constant.

To regenerate them with the Python ``onnx-light`` package available:

.. code-block:: bash

   python3 test/models/generate_models.py

The bundled transformer example is generated separately with
``python3 examples/generate_tiny_llm.py``. Its ONNX
file is exercised directly by the native and extension tests. Initializer
metadata tests also use external-file references whose payload files are
intentionally absent, and more than eight connected initializers.

Python is not required to run the extension tests.

Building this documentation
---------------------------

With Python 3.13 or later, run from the repository root:

.. code-block:: bash

   python3 -m pip install -r docs/requirements.txt
   python3 -m sphinx -n -W --keep-going -b html docs build/docs/html

Open ``build/docs/html/index.html`` in a browser. Generated HTML is ignored by
Git. Documentation dependencies are separate from the extension's dependencies.

The documentation uses PyData Sphinx Theme, like onnx-light, with a light/dark
theme switcher in the navigation bar. By default, it follows the system theme.

Refreshing screenshots
^^^^^^^^^^^^^^^^^^^^^^

After changing visible controls, launch the current viewer with ``./start.sh``
and recapture the affected feature in ``docs/_static/``. Keep the existing image
filename so the overview and linked guides both receive the update.
Use bundled examples or test models, and real execution results for result
panels; do not draw replacement controls over an older screenshot.
Check the matching alt text and caption against the captured state, then build
the documentation with the warning-as-error command above. Inspect the rendered
page for readable labels, clipped controls and obsolete navigation.

Source layout
-------------

See :doc:`design` for the component responsibilities, native ownership rules,
graph contracts and webview message protocol.

* ``src/extension.ts``: VS Code integration and model opening.
* ``src/graph.ts``: the typed native entry point.
* ``native/``: native entry points, model ownership, I/O, snapshots and algorithms.
* ``packages/graph-viewer/``: the shared graph contract, layout and SVG renderer.
* ``media/viewer.js`` and ``media/viewer.css``: VS Code graph interactions and styling.
* ``media/logo.svg``: extension logo.
