Implemented features
====================

The viewer inspects ONNX graphs locally with onnx-light. Models are not uploaded.
Explicit Convert and Run actions execute installed tooling;
inspection does not save or modify the source file.

Available in the viewer
-----------------------

This overview describes the default branch, not every capability of the
underlying onnx-light libraries. Start with the worked example in
:doc:`getting_started`; the linked guides explain each control in detail.

Tabs share one compact row, without Navigation/Application headings.
The graph name, node/initializer counts and pending-rewriting counter share a
single header row. Versions are shown in **Status**, not above the graph.
Model actions remain in the sidebar;
application tabs are available without loading a model.
See :doc:`features/navigation`.

.. figure:: _static/feature-themes.png
   :alt: Single-row viewer tabs above the graph name, rewriting selector and node and initializer counts.
   :width: 100%

   Keep the graph header compact without removing controls or Status details.

Click the current graph-name button to choose functions, child subgraphs or
pipeline models. The menu also links to parents and remembered sibling
subgraphs, without adding another header row.

.. figure:: _static/feature-graph-switcher.png
   :alt: Current graph-name button with a menu of subgraphs from a real ONNX model.
   :width: 100%

   Jump directly between graph scopes.

Opening models
^^^^^^^^^^^^^^

Open local ``.onnx``, ``.ort`` and ``.pipe-onnx`` files, bundled demos or public
Hugging Face and Foundry Local models with persistent caching.
See :doc:`features/opening_models`. Hugging Face downloads only the selected ONNX
file, without authentication or automatic external weight downloads.
Buttons below **Model path** offer the VS Code file picker and an in-app folder
dialog for paths outside the workspace.

.. figure:: _static/feature-opening.png
   :alt: Open panel with compact buttons below Model path for in-app browsing and the VS Code file picker.
   :width: 100%

   Choose how to fill Model path without loading a model.

Select a remembered local path in **Open** to inspect its package metadata
without loading weights or running inference. Open existing ``.pipe-onnx``
files directly to inspect their stages. Inspection does not reorder history;
only a successful open does.

Foundry Local models
^^^^^^^^^^^^^^^^^^^^

**Open → Foundry Local** browses Microsoft's public catalogue directly over
HTTPS: no Foundry SDK, CLI or service is required. Choose CPU, GPU or NPU, filter
the variants, then **Download and open**. The complete package, including
external weights and supporting assets, is cached locally.

Variants whose estimated execution memory exceeds local RAM or known NVIDIA
VRAM are hidden. Unknown estimates or GPU capacities remain visible but
unverified. This is a capacity filter, not a guarantee of compatible hardware
or sufficient runtime headroom; opening inspects the model without running it.
See :ref:`foundry-local-models`.

.. figure:: _static/feature-foundry-local.png
   :alt: Foundry Local Open panel with GPU variants, local RAM and NVIDIA VRAM limits, hidden and unchecked variant counts, execution-memory estimates and Download and open.
   :width: 650px

   Select a variant after checking its estimated memory; capacities and counts
   depend on the machine and current catalogue.

ORT models and packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**A model format is not a package container.** ``.ort`` contains one ORT
FlatBuffer model. **Open** automatically identifies the expected format from
the filename: ONNX protobuf, ORT FlatBuffer, pipeline, encrypted model or package.
ZIP archives (``.ortpackage`` or ``.zip``) and directories are supported,
including packages with ``manifest.json``, external components, variants and
shared assets.
Folders are identified as packages without a format selector.
**Inspect package** lists member models; a package with several models may
require choosing one. The viewer does not
select hardware-compatible variants or apply manifest session/provider options.
Native runtimes consume the extracted directory, not the ZIP itself.
Package manifests, variants and shared-asset resolution belong to the viewer;
onnx-light reads and writes the contained models. ORT is a serialization and
package format here; the viewer does not depend on ONNX Runtime.

.. figure:: _static/feature-package-open.png
   :alt: Open package ZIP controls showing an example .ortpackage and its inspected default/model.ort member.
   :width: 280px

   Inspect an archive and choose its model without replacing the current graph.

**Save → What to save** chooses a generic, GenAI or compiled EPContext package.
Choose **ZIP archive (.ortpackage)** or **Directory** independently of the
model serialization: ONNX protobuf, ORT FlatBuffer, or a pipeline.
One output field adapts to a file or a new directory. **Browse...** chooses its
name and location; **Save copy** writes it. There is no separate destination
directory or unlabeled file listing. The arrow inside the output field chooses
a recent destination without restricting what you can type.
New archives contain a version-1 manifest; existing manifests and other assets
are preserved, with references updated when the selected model changes format.
GenAI and compiled packages require existing configuration/provider assets;
Save does not generate tokenizers or compile providers.

.. figure:: _static/feature-package-save.png
   :alt: Save controls selecting a generic .ortpackage ZIP containing an ORT FlatBuffer model, with encryption and weight reuse unavailable.
   :width: 280px

   Select the archive container and model serialization separately.

ZIP reading/writing is streamed and supports ZIP64. Extraction checks member
paths, file types and checksums; links, escaping weight paths and encrypted ZIPs
fail explicitly. Extracted assets remain available for recovery and running
actions until the panel closes. Save requires a new destination and leaves
the original archive unchanged.
Backend catalog
^^^^^^^^^^^^^^^

Search bundled onnx-light cases and inspect their model graphs.
See :doc:`features/backend_tests`; this opens graphs, not a test runner.

.. figure:: _static/feature-backend.png
   :alt: Backend test catalog filtered to Attention cases.
   :width: 100%

   Find a bundled case by name.

Converting models
^^^^^^^^^^^^^^^^^

Run installed mbext, Mobius or Olive exporters with visible commands,
live output, cancellation and a saved reproduction script; open their output.
See :doc:`features/exporting_models`. Requires Python and a trusted workspace;
exporter packages and checkpoints are not installed automatically.

.. figure:: _static/feature-conversion.png
   :alt: Convert panel with exporter, model source, output directory and precision controls.
   :width: 100%

   Configure an exporter before launching conversion.

Olive export, quantization and recipes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Export a Hugging Face model ID or local checkpoint to ONNX with Olive, optimize
an ONNX model, or select a model-specific recipe. Configure precision, CPU/CUDA
target and advanced export parameters. Local-only ONNX quantization remains a
separate workflow.
The recipe catalogue is cached by Git commit, retains version-pinned entries and
shows their required Olive version. See :doc:`features/exporting_models`.

.. figure:: _static/feature-olive.png
   :alt: Olive checkpoint export with model ID, target, precision and advanced parameters.
   :width: 100%

   Export checkpoints without preparing an ONNX file first.

.. figure:: _static/feature-olive-recipes.png
   :alt: Olive recipe controls showing the pinned Git commit and Olive requirements.
   :width: 100%

   Model-specific recipes retain their own source and parameters.

Navigation
^^^^^^^^^^

Zoom, pan, area zoom, readable-size views, multi-selection, dragging and sidebar
node/operator search with live suggestions. See :doc:`features/navigation`.
Moving a node changes only its display position.

Connections attach left-to-right in each node's input and output order.
Repeated inputs have separate entry points; empty outputs keep their slot as
a short, unlabeled line below the rectangle.

.. figure:: _static/feature-node-ports.png
   :alt: Split with three output slots, an empty middle output stub, and connections to two ordered Add inputs.
   :width: 100%

   Tensor slots determine connection points, even when connections cross.

Carried-result names are longer, with complete hover information. Nearby edge
labels stagger when space permits.

.. figure:: _static/feature-edge-labels.png
   :alt: Longer carried-result names with staggered labels around repeated input ports.
   :width: 480px

   Read edge labels without lining them all up on the same horizontal line.

Models exported with onnxscript name scopes can outline each ``layers.<n>``
block with a dashed line; clicking it highlights the block's nodes. See
:doc:`features/navigation`.

.. figure:: _static/feature-navigation.png
   :alt: Selected Reshape node at readable zoom with graph navigation controls.
   :width: 100%

   Inspect a selected node at readable size.

Running a model
^^^^^^^^^^^^^^^

Open **Run** and choose a pipeline stage when needed. Execution uses the
native onnx-light engine and the current model, including unsaved graph edits.

Every symbolic or unnamed dynamic dimension needs an explicit non-negative size.
For each input, choose **Random**, **TensorProto file (.pb)** or **Tensor text**.
Integer values are parsed natively without JavaScript rounding. **Run model**
displays execution time and actual input/output type, shape and values for
small tensors. Set onnx-light's **Logging verbosity** above zero to see SDK
stdout, stderr and execution events. The viewer does not execute a Python
inference fallback.

**Keep session loaded between runs** reuses the native model session; inputs are
read or regenerated on each execution. The status distinguishes a new session
from a reused one. Unloading, changing model/stage/settings, cancellation or an
error releases retained state. With the option off (the default), sessions are
released after each run.

**Statistics** opens SDK summaries without running the model again.
**Save statistics…** exports JSON; **Save tensor…** exports the complete inline
TensorProto, including values omitted from the preview. A new run or model
change invalidates prior run tensors.

.. figure:: _static/feature-run-tensors.png
   :alt: Run results showing actual inputs and outputs with Statistics and Save tensor controls.
   :width: 100%

   Inspect or save each executed input and output.

.. figure:: _static/feature-run-statistics.png
   :alt: Statistics for an executed output tensor with a Save statistics button.
   :width: 100%

   Save the SDK statistics as JSON.

.. figure:: _static/feature-run-model.png
   :alt: Run window with onnx-light logging, a dynamic dimension and SDK-generated random input.
   :width: 100%

   Execute a model with an explicit dynamic dimension and a random input.

Inspection
^^^^^^^^^^

Inspect the model's IR version, domain-qualified opsets, types, symbolic shapes,
attributes/schema defaults, dense/sparse/encoded initializer metadata,
opaque/structured types, bounded previews and Markdown operator documentation.
See :doc:`features/inspection`. External or omitted payloads are not read for
previews; this is not a full tensor-data browser.

.. figure:: _static/feature-inspection.png
   :alt: Selected Reshape node with its tensor details open below Op in the vertical sidebar.
   :width: 100%

   **Op** unfolds the selected node's details directly below the button.

Tensor statistics
^^^^^^^^^^^^^^^^^

Open the statistics icon on a node, beside an inspector tensor, or in **Tensors**.
Use **Previous tensor** / **Next tensor** without closing the dialog.
From **Tensors**, navigation follows the filtered list across pages; from the
inspector, it follows the current scope's stored tensors.
Browse mean, median, extrema, quartiles, shape/dtype, a histogram and a square
color map. Low-bit numeric tensors and SDK-supported encoded quantized weights
are supported. See :doc:`features/inspection`.

.. figure:: _static/feature-tensor-statistics.png
   :alt: Tensor statistics dialog showing quantized weight statistics, histogram and square color map.
   :width: 100%

   Statistics describe stored values, without executing the graph.

.. figure:: _static/feature-initializer-navigation.png
   :alt: Tensor values dialog opened on weight.right, with Previous tensor and Next tensor buttons and position 2 of 3.
   :width: 100%

   Browse neighboring initializers without closing the dialog.

Stored tensor distributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **Tensors** tab groups stored weights and constants by type and shape,
showing tensor counts, elements and theoretical logical bytes. Dense, sparse
and encoded values stay separate; unknown sizes remain explicit.
No payload reads, decoding or execution are needed for these totals.
See :doc:`features/inspection`.

.. figure:: _static/feature-tensor-distributions.png
   :alt: Stored tensor distributions grouped by type and shape in the Tensors tab.
   :width: 100%

   Compare logical sizes independently of tensor-list filters.

Subgraphs and functions
^^^^^^^^^^^^^^^^^^^^^^^

Browse graph/list attributes, captured inputs, model-local function definitions
and nested graphs with breadcrumbs. See :doc:`features/subgraphs`.
Function bodies are definitions, not specialized executions of the selected call.

.. figure:: _static/feature-functions.png
   :alt: Local Transform function body with breadcrumbs back to the containing model.
   :width: 100%

   Navigate into a model-local function definition.

PipelineProto
^^^^^^^^^^^^^

Navigate stages and generation-settings previews, run per-stage inference and
fusion, and save whole containers with embedded or external weights.
See :doc:`features/opening_models`. The viewer does not assemble pipelines or
run a generation loop; pipeline encryption is unavailable.

.. figure:: _static/feature-pipeline.png
   :alt: Pipeline overview showing embedding, prefill and decode model stages.
   :width: 100%

   Inspect the models contained in a pipeline.

Shape/type inference
^^^^^^^^^^^^^^^^^^^^

Open **Symbolic** and choose **Refresh shapes** for visible update counts and refreshed labels without
resetting the camera or selection. See :doc:`features/inspection`.
In-memory only; unsupported operators may fail.

.. figure:: _static/feature-inference.png
   :alt: Graph after Refresh shapes with inferred tensor labels and a visible update count.
   :width: 100%

   Refresh inferred shapes without modifying the source file.

Symbolic dimension names and equalities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open **Symbolic → Make dimensions equivalent** to list distinct symbolic dimension
labels, including nested graphs, functions and pipeline stages. Select a dimension,
then its destination, or drag it to the right of the equals sign on the line of
the name to keep. Choose **Apply replacements** to update the names throughout
the model, including in dimension expressions.
Only declare an equality you know is valid for your model.

Choose **Shorten dimension names** to remove a common namespace prefix, such as
``component.model.``. Both actions edit the model, preserve the edit through
**Unfuse**, and require **Save** to keep the changed labels on disk.
No weight payloads are read during renaming.
See :doc:`features/inspection`.

.. figure:: _static/feature-symbolic.png
   :alt: Symbolic panel with Make dimensions equivalent expanded, dimension names and equality drop targets.
   :width: 442px

   List symbolic dimensions and choose which name to keep when declaring an equality.

Static metadata
^^^^^^^^^^^^^^^

Inspect constants, tags, lifetimes, last reads, releasable/unused outputs and
stored model/graph/node/tensor metadata. See :doc:`features/metadata`.
This is static analysis, not measured runtime memory usage.

.. figure:: _static/feature-metadata.png
   :alt: Data panel displaying native tensor tags and lifetime information for a selected node.
   :width: 100%

   Inspect native metadata alongside operator details.

Statistics
^^^^^^^^^^

Open **Statistics** to refresh complete-model counts, operator/type distributions
and referenced file sizes, independently of nested navigation.

.. figure:: _static/feature-statistics.png
   :alt: Statistics tab with model counts, file size and operator distribution.
   :width: 100%

   Review the complete model rather than just the displayed subgraph.

Memory profiling
^^^^^^^^^^^^^^^^

Set dynamic dimensions and view the estimated CPU memory curve with paginated
per-node allocation/scratch events. Zoom for more operator labels and hover for
numerical and symbolic allocation details. See :doc:`features/memory_profiling`.
Native estimation, not model execution or measured RAM/GPU usage.

Estimate again with different dimensions to overlay configurations on shared
scales. Select a configuration for inspection, or remove it from the comparison.

.. figure:: _static/feature-memory-comparison.png
   :alt: Two dimension configurations overlaid on the Memory chart, with a selectable legend showing their peaks.
   :width: 100%

   Compare estimated memory for different input dimensions on the same plot.

The matching Model graph shows reported in-place reuse as background port links.

.. figure:: _static/feature-inplace-links.png
   :alt: Reshape operator showing its in-place input-to-output reuse line behind the text.
   :width: 240px

   Trace in-place reuse inside an operator after estimating memory.

.. figure:: _static/feature-memory.png
   :alt: Memory tab with zoom controls, CPU peak curve, and numerical and symbolic tensor allocation inspection.
   :width: 100%

   Estimate memory for concrete input dimensions without executing the model.

Compare models
^^^^^^^^^^^^^^

In **Rewritings**, open **Compare** and choose a target model to inspect the
onnx-light rewriting diff from the entire current model, including unsaved edits. Expand a step to
see its before/after nodes and attribute previews; initializer positions refer
to the graph immediately before that step. Node moves and function and opset
declarations are listed separately. Neither model is changed.

.. figure:: _static/feature-model-comparison.png
   :alt: Compare models panel showing initializer and operator rewriting differences between two ONNX models.
   :width: 100%

   Inspect the native source-to-target rewriting plan.

Before comparing, the model with the older default-domain opset is converted
to the newer version when both models declare one, and their IR versions are
aligned to the higher version. Conversion can fail if it is unsupported.
The SDK requires compatible interfaces and other existing opset imports, and
may reject other unsupported changes. Pipeline containers are not supported.
An empty plan is not a byte-for-byte equality check: some metadata is outside
the SDK comparison. Comparison restores omitted inline weights and may read
external weights, so time and memory can grow with model size. External weights
require local model paths; payloads are not sent to the webview.

Changing model versions
^^^^^^^^^^^^^^^^^^^^^^^

Open **Rewritings → Change versions** to upgrade or downgrade the current
model's default-domain ONNX opset and/or ``ir_version``. Both fields start with
the current model's values. Enter positive integers; leave either field blank
to retain its current value. **Apply versions** uses
``onnx_light.onnx.version_converter.convert_version`` for opset conversion,
then sets ``ir_version`` and checks the result with onnx-light. It does not
convert custom-domain opsets or change the onnx-light library.

Requires a trusted workspace and ``onnx-light`` installed in **Application**'s
configured Python interpreter. Conversion includes unsaved edits and reapplies
pending rewritings first. A changed result cannot be undone and clears native
version-dependent rewritings and history; save a copy to keep it. A no-op keeps
native history. Unsupported converters, invalid versions, and unrecognized
protobuf extensions fail without replacing the current model. Pipelines are
not supported.

.. figure:: _static/feature-change-versions.png
   :alt: Rewritings with optional target opset and ir_version fields and the warning about clearing native undo history.
   :width: 100%

   Change model versions without changing the source file.

Native optimization
^^^^^^^^^^^^^^^^^^^^

The **Optimize** panel uses the native onnx-light optimizer. Select individual
patterns, whole **Priority** groups or **Select all**, then click **Run global
optimization**. Set membership and priorities come from onnx-light; by default,
only SDK-default patterns are selected and ``RepeatedLayer`` remains opt-in.

Optimization edits the current in-memory model, including unsaved edits. Native
changes can be undone with **Unfuse last** or **Back to original model**. Save a
copy to keep the result. See :doc:`features/fusion_patterns`.

Pattern groups
^^^^^^^^^^^^^^

Combine **Default**, ``L1``, ``L2``, ``Layer``, ``onnx-light-cpu`` or **All** in **Rewritings**
or **Optimize**, even when their members overlap, then refine individual patterns.
Rewritings selects only graph-applicable members; Optimize starts with **Default**
and leaves the opt-in ``RepeatedLayer`` unchecked. **All** includes it.
See :doc:`features/fusion_patterns`.
Choosing groups alone does not transform or save the model.

.. figure:: _static/feature-pattern-groups.png
   :alt: Optimize group tiles combining Default, Layer and onnx-light-cpu patterns.
   :width: 100%

   Named pattern sets are separate from optimization priorities.

Native fusion matching
^^^^^^^^^^^^^^^^^^^^^^

In **Rewritings**, select patterns and click **Append New** to apply the first
match. Inspect applied steps and their **Before / after this operation** details.
See :doc:`features/fusion_patterns`.

.. figure:: _static/feature-fusion-patterns.png
   :alt: Rewritings panel showing native pattern selection and an Append New action.
   :width: 442px

   Select native patterns and append a match to the current model.

Model partitioning
^^^^^^^^^^^^^^^^^^

Open **Rewritings → Global Rewriting**, choose ``RepeatedLayer`` or
``PartitionGroup`` under **Operation**, then click **Apply**. The SDK replaces
matched regions with model-local function calls. Click a node's **Function**
link to inspect its body.

Check **Only annotate nodes** before applying to keep the original operators
and see how they are grouped. The viewer uses the node metadata to draw
group outlines instead of replacing the regions with local function calls.

.. figure:: _static/feature-model-partition.png
   :alt: Qwen3-0.6B partitioned with RepeatedLayer, showing Layer_MatMul_0 function calls and the applied rewriting steps.
   :width: 100%

   RepeatedLayer partitions a Qwen3-0.6B model exported with Mobius.

**Unfuse Last** undoes the operation; **Save** keeps a copy of the result.
Partitioning changes the in-memory graph, not the source file, and does not
export separate model files. See :doc:`features/fusion_patterns`.

Patterns from node selections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Select connected operators, right-click the selection and choose
**Create / edit FunctionPattern...** to create a ``FunctionPattern`` in a popup.
Inspect and copy its function text. Match and fuse occurrences across the model, undo with
**Unfuse**, or opt into the new **Selection patterns** optimization bucket.
Edit the match and replacement functions in SDK textparser syntax, then
**Apply edits**. The **Patterns** page lists created templates across models:
edit them there, **Save patterns...** to a portable library file, and
**Restore patterns...** in another viewer session. Restoration merges definitions
and asks before replacing existing ones; invalid files leave the library unchanged.
The popup also lists existing ONNX functions under **Patterns / model functions**:
edit **Function body**, then **Apply edits** to update every call and **Save**
to persist the change. See :doc:`features/fusion_patterns`.

.. figure:: _static/feature-selection-pattern.png
   :alt: Create FunctionPattern with editable textparser match and replacement functions and copy controls.
   :width: 100%

   Turn selected operators into a reusable local-function fusion.

.. figure:: _static/feature-model-function-edit.png
   :alt: Existing ONNX function selected in the popup with editable Function body and Apply edits.
   :width: 100%

   Edit a function already present in a saved ONNX model.

.. figure:: _static/feature-pattern-library.png
   :alt: Patterns page with a reusable pattern selected, editable match and replacement functions, and Save patterns and Restore patterns buttons.
   :width: 100%

   Edit reusable templates and save or restore a shared pattern library.

Unfuse (undo native edits)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose a saved rewriting in the dropdown between the graph name and node counts.
**None** is the default and displays the original graph. Selecting a name applies
that alternative and opens its ordered steps in **Rewritings**; selecting
**None** again restores the original graph without a pending replay.
Switching alternatives replaces current native fusion edits, not the source file.

.. figure:: _static/feature-rewriting-selector.png
   :alt: Header rewriting selector showing a saved scenario, with applied and pending steps and Unfuse actions in Rewritings.
   :width: 100%

   Select a named rewriting from the header; inspect and undo it in one panel.

Open **Rewritings** to undo native edits without changing the source file.
**Unfuse Last** reverses one complete operation: an appended match, a global
optimization, a global pass or an applied rewriting operation. Repeat to go
back further; **Optimize → Back to original model** undoes all available
native operations, including those on other pipeline stages.
Click a step to highlight its surviving result nodes. These controls are
disabled when no undo history remains.
See :ref:`unfuse` for history and saved rewriting-plan details.

Optimization results count original impacted nodes, not surviving result nodes.
Expand **Before / after this operation** to inspect the edit, including deleted
operators and initializer-only changes. Pattern buttons highlight current
surviving results separately.

.. figure:: _static/feature-fusion-impact.png
   :alt: An applied TransposeTranspose rewriting with two impacted nodes, one replacement and expanded before/after operator details.
   :width: 100%

   Inspect original impact without confusing it with surviving graph nodes.

The native **Optimize** panel also offers **Unfuse last** and
**Back to original model** (undo all). Saving does not persist the session's
undo stack.

.. figure:: _static/feature-optimizer-history.png
   :alt: Native Optimize panel with matched patterns, highlighted result nodes, Unfuse last and Back to original model.
   :width: 100%

   Undo one native operation or all available native edits from Optimize.

Settings by category
^^^^^^^^^^^^^^^^^^^^

Open **Settings → App** to configure download and Python paths, sidebar width
and visible viewer panels, or reset viewer preferences. Open **Settings →
History** to inspect cache locations and remove or clear Open, Save and
conversion suggestions; clearing history never deletes files. **Settings →
Engine** contains the native onnx-light Run logging controls.

.. figure:: _static/feature-settings-app.png
   :alt: Settings App tab with application paths and viewer preferences.
   :width: 100%

   Configure application paths and viewer preferences in App.

.. figure:: _static/feature-settings-history.png
   :alt: Settings History tab with cache locations and Open, Save and conversion histories.
   :width: 100%

   Manage remembered suggestions separately in History.

Diagnostics and help
^^^^^^^^^^^^^^^^^^^^

View action history, progress/errors, native-library status, recovery after caught
exceptions, keyboard/mouse controls and ONNX repository links.
See :doc:`features/action_logs`, :doc:`features/navigation` and :doc:`links`.

.. figure:: _static/feature-help.png
   :alt: Controls tab listing the viewer's mouse gestures and keyboard shortcuts.
   :width: 100%

   Find the navigation and selection controls.

Limits
------

Capabilities in onnx-light or onnx-light-cpu do not automatically
imply a corresponding viewer control. For example, pipeline encryption is
unavailable, package variants are not automatically selected for hardware,
and static memory estimates are not measured runtime memory. The sections above
and their linked guides state the prerequisites and limits for each action.

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   features/opening_models
   features/exporting_models
   features/navigation
   features/inspection
   features/subgraphs
   features/metadata
   features/memory_profiling
   features/fusion_patterns
   features/backend_tests
   features/action_logs
