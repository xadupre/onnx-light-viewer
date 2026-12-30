# Changelogs

Notable changes to ONNX Light Viewer, newest first.

0.4.2 (unreleased)
------------------

- Bump the extension version to 0.4.2.
- Use onnx-light 0.3.0 and onnx-light-cpu 0.3.0 by default.
- Add `@xadupre/onnx-graph-viewer`, a standalone TypeScript library (ESM and UMD) that lays out and renders decoded graph JSON as SVG; the extension now uses it for graph layout and rendering ([#31](https://github.com/xadupre/onnx-light-viewer/issues/31)).

0.4.1 (2026-12-08)
------------------

- Use the prebuilt onnx-light 0.2.13 and onnx-light-cpu 0.2.13 C++ releases by default; neither SDK is compiled ([#21](https://github.com/xadupre/onnx-light-viewer/pull/21)).
- Avoid overlapping tensor labels in dense graphs ([#16](https://github.com/xadupre/onnx-light-viewer/pull/16)).
- Make rewriting steps easier to read and compare with side-by-side graphs ([#12](https://github.com/xadupre/onnx-light-viewer/pull/12)).
- Show repeated-layer and partition group outlines on the graph ([#15](https://github.com/xadupre/onnx-light-viewer/pull/15)).
- Give layer, repeated-layer and partition group outlines distinct colors and spacing so all can be shown together ([#22](https://github.com/xadupre/onnx-light-viewer/pull/22)).

0.4.0 (2026-12-07)
------------------

- Add **Only annotate nodes** to **Rewritings → Global Rewriting** to outline `RepeatedLayer` and `PartitionGroup` regions without extracting local functions.
- Use the prebuilt onnx-light 0.2.12 and onnx-light-cpu 0.2.12 C++ releases by default; neither SDK is compiled.
- Restore release packaging by aligning VS Code type definitions with the minimum supported version and preventing independent Dependabot updates.
- Launch with `start.sh --version VERSION` to use matching prebuilt GitHub C++ SDK releases without compiling either SDK.
- Open truncated operator attribute values in full from the **Op** panel, with a copy button.
- `start.sh` builds against the pinned SDK releases by default, like `install.sh`; `start.sh --local` links the sibling SDKs.
- Outline `layers.<n>` blocks from `pkg.onnxscript.name_scopes` with a dashed line; clicking an outline highlights its nodes, at any zoom level.
- Run opens tensor-based model inference directly. Text generation has been removed; Run uses onnx-light without ONNX Runtime or ONNX Runtime GenAI.

0.3.0 (2026-11-16)
------------------

- Align default-domain opsets and IR versions before model comparison, without changing either source model ([#388](https://github.com/xadupre/onnx-light-viewer/pull/388)).
- Use onnx-light 0.2.8 and onnx-light-cpu 0.2.8 ([#395](https://github.com/xadupre/onnx-light-viewer/pull/395)).
- Download and open Foundry Local CPU, GPU and NPU model variants directly from **Open**, with persistent caching and execution-memory filtering against available RAM and known NVIDIA VRAM; no Foundry SDK or CLI is required ([#385](https://github.com/xadupre/onnx-light-viewer/pull/385)).
- Add an install script for the latest platform-matching VS Code extension package and a cleanup script for local worktrees and branches ([#384](https://github.com/xadupre/onnx-light-viewer/pull/384)).
- Show model IR versions and domain-qualified opsets in **Op**. Add **Rewritings → Change versions** to convert the default-domain ONNX opset and/or IR version using Python ONNX, with fields prefilled from the current model. Changed results clear native rewriting and undo history ([#379](https://github.com/xadupre/onnx-light-viewer/pull/379), [#378](https://github.com/xadupre/onnx-light-viewer/pull/378)).
- Restore macOS release packages for Intel and Apple Silicon ([#376](https://github.com/xadupre/onnx-light-viewer/pull/376)).
- Separate actions visually in the **Rewritings** panel ([#374](https://github.com/xadupre/onnx-light-viewer/pull/374)).
- Compare the current model, including unsaved edits, with another model from **Rewritings → Compare**. Inspect before/after rewriting steps, node moves, functions and opset declarations without modifying either model ([#369](https://github.com/xadupre/onnx-light-viewer/pull/369)).
- Fix release packaging by pinning VS Code type definitions to the minimum supported VS Code version ([#366](https://github.com/xadupre/onnx-light-viewer/pull/366)).
- Show original affected and replacement node and initializer counts in applied and pending rewriting steps, including initializer-only cleanup, while highlighting surviving results ([#359](https://github.com/xadupre/onnx-light-viewer/pull/359)).
- Use onnx-light 0.2.7 and onnx-light-cpu 0.2.7, and regenerate quantized inspection examples with supported INT4 and INT8 formats ([#358](https://github.com/xadupre/onnx-light-viewer/pull/358)).
- Route short skip connections inside the graph where possible, and show arrowheads in large-graph overviews ([#357](https://github.com/xadupre/onnx-light-viewer/pull/357)).
- Move the **Patterns** tab between **Tensors** and **Run** ([#354](https://github.com/xadupre/onnx-light-viewer/pull/354)).
- Highlight compute-heavy and custom-domain operators, including in zoomed-out views, with a collapsible color legend ([#352](https://github.com/xadupre/onnx-light-viewer/pull/352)).
- Add **Global Rewriting** actions for IdentityRemoval, RepeatedLayer and PartitionGroup, with undo, replay and save support ([#348](https://github.com/xadupre/onnx-light-viewer/pull/348)).
- Edit rewritings one step at a time, append matches, and create or update saved plans. Preserve the selected rewriting across **Unfuse**, **Fuse** and **Optimize** ([#347](https://github.com/xadupre/onnx-light-viewer/pull/347), [#344](https://github.com/xadupre/onnx-light-viewer/pull/344)).
- Sort columns and navigate sections in global optimization reports ([#346](https://github.com/xadupre/onnx-light-viewer/pull/346)).
- Simplify **Save** to one format-aware output path and a VS Code file or folder chooser ([#343](https://github.com/xadupre/onnx-light-viewer/pull/343)).
- Select saved rewriting alternatives beside the graph name, with **None** as the default original graph, and inspect their steps and expandable before/after operator details in **Rewritings** ([#338](https://github.com/xadupre/onnx-light-viewer/pull/338)).

0.2.4 (2026-11-06)
------------------

- Put the graph name, node/initializer counts and pending rewritings on one line. Add a graph-name menu for switching between functions and subgraphs, remove Navigation/Application headings, and keep version details in Status ([#336](https://github.com/xadupre/onnx-light-viewer/pull/336)).
- Preserve the configured Python interpreter in source-PYTHONPATH integration tests ([#328](https://github.com/xadupre/onnx-light-viewer/pull/328)).
- Add this changelog to the repository and documentation ([#335](https://github.com/xadupre/onnx-light-viewer/pull/335)).
- Update Node.js/VS Code development types and the documentation theme ([#331](https://github.com/xadupre/onnx-light-viewer/pull/331), [#332](https://github.com/xadupre/onnx-light-viewer/pull/332), [#333](https://github.com/xadupre/onnx-light-viewer/pull/333)).
- Load/save ORT FlatBuffer models and ZIP/ZIP64 `.ortpackage` archives or package directories. Infer the Open format automatically, offer separate file/folder pickers, and disable inapplicable Save choices. Preserve manifests, variants, shared assets, GenAI configuration/tokenizers and compiled EPContext assets; resolve shared GenAI filenames without modifying the original package. Package semantics remain viewer-owned; contained model parsing/serialization uses onnx-light ([#329](https://github.com/xadupre/onnx-light-viewer/pull/329)).

0.2.3 (2026-11-04)
------------------

- First public release of the ONNX graph viewer for VS Code, powered by native onnx-light.
