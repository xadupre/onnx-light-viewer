Fusion patterns
===============

**Rewritings** in the right sidebar opens the native onnx-light pattern
matcher on the main graph.
The list keeps patterns whose anchor operator occurs in that graph, plus patterns
without an anchor restriction. Manual matching does not run model inference.
Return to the main graph's breadcrumb to enable this control.
Select one or more native patterns in the sidebar and click **Append New**.
The viewer matches them against the current graph and applies the first match,
if any. Repeat to append another match. This edits the in-memory model; use
**Save** to keep a copy. The ordered steps appear above the pattern list.
Click a step to highlight its surviving nodes and inspect its before/after details.

**Select pattern groups** shows clickable rectangular tiles: click to select
or deselect a group. Selected tiles have a highlighted border and bold text.
It combines the selected groups without duplicating
overlapping members. **Default** contains the SDK-default patterns, excluding
``RepeatedLayer``; **All** includes opt-in patterns too.
The other sets, ``L1``, ``L2`` and ``Layer``, come from onnx-light.
The ``onnx-light-cpu`` group gathers the bundled CPU library's patterns.
Select its tile in **Rewritings** or **Optimize** to enable them.
CPU shape inference and memory metadata functions are registered at startup,
independently of pattern selection, so memory profiling needs no group enabled.
In **Rewritings**, only members with compatible anchors in the current graph are
selected; global passes are not part of these sets.
Unchecking a group keeps members covered by another checked group.
Individual checkboxes remain editable; a manual selection is shown as a single
group only if it exactly matches that group. Choosing groups does not run
matching or change the model.

**Unfuse Last** undoes the last operation; **Refuse Next** reapplies a pending
step. **Optimize → Back to original model** undoes all available native
operations. The native optimizer can instead apply multiple patterns in one run.

.. figure:: ../_static/feature-fusion-patterns.png
   :alt: Rewritings panel showing native pattern selection and an Append New action.
   :width: 442px

   Select patterns and append a match to the current model.

Create a pattern from selected nodes
----------------------------------------

The selection context menu's **Create / edit FunctionPattern...** opens a popup
for creating a reusable native pattern without changing the graph.

1. Select connected operators with Ctrl/Cmd-click, or a selection rectangle.
2. Right-click a selected operator and choose **Create / edit FunctionPattern...**.
   Enter a unique **Function name** and click **Create pattern**.
3. Inspect **Text representation (textparser)**: the **Match pattern** and
   **Replacement** fields use the SDK textparser's function syntax. Edit either
   function, then click **Apply edits**. Invalid text leaves the saved definition
   unchanged and keeps your edits available to correct.
4. Use each editor's top-right copy icon to copy its function text.
5. Close the popup, open **Rewritings**, select the pattern and click **Append New**
   to apply a match. Repeat for further occurrences. Each becomes a call to a
   shared local function. **Unfuse Last** reverses the last operation.

Boundary inputs, including weights, become function arguments; values used
outside the selection remain function outputs. The SDK checks whether the
selected function body is supported and performs matching and rewriting.
Matching preserves literal attributes and imported opset versions.

.. note::

   In SDK 0.2.3, textparser can change Constant tensors from raw-data to typed-data
   storage. After applying such text, SDK matching may no longer recognize the
   original raw-data Constant. This SDK limitation is not normalized by the viewer.
   Restoring a library into another model also uses textparser.
   Tracked upstream in `xadupre/onnx-light#5735 <https://github.com/xadupre/onnx-light/issues/5735>`_.

Created patterns are opt-in: **Optimize → Selection patterns** is a separate
bucket and named group. Enable individual patterns or the group before running
global optimization. Pattern definitions are shared across models in the viewer session;
saving the fused model retains its local function, not the viewer's pattern catalog.

.. figure:: ../_static/feature-selection-pattern.png
   :alt: Selected operators with editable textparser match and replacement functions, Apply edits and copy buttons.
   :width: 100%

   Edit both functions in textparser syntax, apply the definition, or copy it for reuse.

Save, restore and edit reusable patterns
----------------------------------------

Open the **Patterns** application tab to find all created or restored templates.
Choose a pattern, edit **Match pattern** or **Replacement**, then **Apply edits**.
**Revert edits** reloads the applied definition. Invalid SDK text leaves the library
unchanged and keeps the draft available to correct.

**Save patterns...** writes the whole applied library to a versioned
``*.patterns.json`` file. Apply or revert drafts before saving.
**Restore patterns...** reads such a file, including when no model is loaded.
It merges patterns into the current library and asks before replacing different
definitions with the same name or discarding a draft. Cancelling or importing an
invalid file leaves applied definitions unchanged.

Templates become available in **Rewritings** and **Optimize** across loaded models and
pipeline stages. Changes invalidate obsolete matching previews. Library files are
the only persistence across viewer sessions; restarting requires restoration.
They contain native function text, not generated Python, registered SDK patterns
or model functions.

Editing a reusable template changes future matching and replacement, not function
calls already saved or fused into a model. Use the existing model-function editor
below and the model's **Save** for those changes.

.. figure:: ../_static/feature-pattern-library.png
   :alt: Patterns application page showing an editable reusable pattern and file-based Save patterns and Restore patterns controls.
   :width: 100%

   Reuse editable templates across models through a portable pattern library.

Update an existing ONNX function
--------------------------------

The same popup lists functions already in the file under
**Patterns / model functions**, including after reopening a saved model.
Select a function and edit **Function body**. Keep its name, domain, overload
and input/output/attribute interface unchanged.
**Apply edits** replaces that function's body for every call in the in-memory
model; it does not run fusion matching. **Save** persists the change.
Invalid text leaves the model unchanged and remains available to correct.
Existing fusion undo history and saved rewriting declarations retain the edited
function body. Session-local match/replacement patterns remain separately editable.

.. figure:: ../_static/feature-model-function-edit.png
   :alt: FunctionPattern popup listing an existing ONNX function, its editable Function body and Apply edits.
   :width: 100%

   Update a saved ONNX function directly, then save the model.

Iterative optimization and global passes
----------------------------------------

**Optimize** has its own sidebar panel, separate from **Rewritings**.
It uses the onnx-light optimizer on the current in-memory model, including
unsaved edits. The full catalog includes patterns whose operators are not
present yet. Select individual patterns, whole **Priority** groups, or
**Select all**, then click **Run global optimization**.
Set membership and priorities come directly from onnx-light, not inferred
categories. Initially, only SDK-default patterns are checked:
``RepeatedLayer`` is opt-in. Choose ``Layer``, **All**, **Select all** or its
individual checkbox to enable it.

The native optimizer can apply multiple patterns in one run through repeated,
priority-ordered matching, evaluation of constant replacements and unused-code
cleanup. A replacement can enable another pattern in a later iteration.
Cleanup is governed by the SDK. The viewer does not add ``Canonicalize`` passes
before or after optimization.

.. figure:: ../_static/feature-pattern-groups.png
   :alt: Optimize panel showing Default, Layer and onnx-light-cpu tiles selected together.
   :width: 100%

   Combine named sets, then refine individual patterns before running optimization.

.. note::

   SDK 0.2.3 can fail to replay optimizer rewritings with
   ``GraphBuilder: multiple definitions``. This was reproduced directly in C++
   and is tracked in `xadupre/onnx-light#5756 <https://github.com/xadupre/onnx-light/issues/5756>`_.
   The viewer does not restore extra canonicalization to mask that SDK defect.

After each run, click **Show optimization report** to open a wide dialog outside
the sidebar. Its tables show iteration and rewrite counters, elapsed and phase
timings in milliseconds, per-pattern attempts and accepted matches, rejection reasons with
occurrence counts and native source locations, and nested-graph statistics.
Use the table of contents to jump to a section. Click any column header to sort
ascending; click it again to sort descending. Counts and timings sort numerically.
Source locations link to the corresponding release file and line on GitHub.
The dialog opens only when requested; **Close** or Escape returns to the graph.
The report is also available after a no-op run and when reopening Optimize.
Counters include nested graphs; phase timings marked **root** exclude them.
Subgraph rows include their descendants and must not be summed.
**Full native operation elapsed** is independently measured with a monotonic
clock, from native worker construction until its result is ready. It includes
preparation, worker queueing, optimization and SDK finalization.
**Total native phase time** covers only the instrumented optimizer phases.
Neither includes graph transfer or rendering; these are not end-to-end UI timings.
Reports belong to the current in-memory snapshot or pipeline stage.
Unfuse restores the preceding snapshot's report; applying another rewrite
clears it. Reports are not saved into ONNX files.

.. figure:: ../_static/optimization-passes.svg
   :alt: Optimize runs selected patterns, while Global Transformations applies a selected global operation. Both change the in-memory model and can be undone.
   :width: 800px

   Global optimization and individual rewriting operations are separate actions.

In **Global Transformations**, choose ``IdentityRemoval``,
``RepeatedLayer`` or ``PartitionGroup`` and click **Apply**.
For ``RepeatedLayer`` and ``PartitionGroup``, check **Only annotate nodes** to
show the detected groups as outlines without extracting local functions.
Annotate with both patterns, in either order, to keep both sets of tags.
Annotations can be undone and saved with rewritings just like partitions.
An initializer-only change can have no root operators to highlight.

Each native optimization or applied pass is one **Unfuse** operation.
Optimize offers **Unfuse last** and **Back to original model**. Undo one
complete operation at a time, or restore the native baseline by undoing all
available native operations, including other pipeline stages.
Optimize stays open so you can select patterns and optimize again.
Applied patterns are listed in the optimization results and in **Unfuse**;
the count describes the nodes impacted **before that operation**, not its current
surviving descendants. Initializer removals and additions are reported separately.
Expand **Before / after this operation** for a compact list of operators and
separately labeled initializer changes. Expand an operator to see its inputs and
outputs. Choose **Compare graphs** to see the recorded operators and their
connections side by side, with named added initializers marked separately.
Positions are zero-based within the scope before or after that step, not in the
current model. The preview shows only the recorded changes, not the entire graph.
Click the pattern button to highlight only surviving result nodes. Folding a node
entirely into an initializer leaves no operator to select, but its impact remains
inspectable. Later fusions do not change the recorded before/after details.
Optimize's **Matched patterns** list follows the active history for the current
model or pipeline stage, including after reopening Optimize or a no-change run.

.. figure:: ../_static/feature-optimizer-history.png
   :alt: Optimize showing native matched patterns, highlighted result nodes and controls to undo the last operation or restore the original model.
   :width: 100%

   Inspect matches and unfuse without leaving Optimize.

.. figure:: ../_static/feature-fusion-impact.png
   :alt: Optimization history showing two impacted Transpose nodes and one Identity replacement, with lazy before and after details expanded.
   :width: 100%

   Impact counts describe the original edit; highlighting follows surviving nodes.

Precise cleanup counts require minimal cleanup edits from onnx-light.
`The SDK cleanup fix <https://github.com/xadupre/onnx-light/issues/5813>`_
and its viewer integration must both be available; the viewer does not reconstruct
or filter oversized SDK edits.

**Save → Include fusion rewritings** works for these operations too:
unchecked saves the optimized graph; checked saves the original and its
replayable plan, including any initializer-preparation functions.
Pipeline stages are optimized independently. Existing local function bodies
are preserved; transformations apply to model graphs and nested graph attributes.

Open :download:`optimization.onnx <../../examples/optimization.onnx>` to try
iterative fusion on an eight-node model, including
an unused ``Relu`` branch.
The ``MatMulAdd`` replacement enables ``GemmTranspose``, which has no anchor
in the original graph. Regenerate the example with
``node examples/generate_optimization.cjs``; no Python dependency is required.

Saved rewriting scenarios
-------------------------

The **Rewriting** dropdown between the graph name and node counts starts at
**None**: opening a model never applies its saved ``RewritingProto`` variants.
Choose a name to display that complete rewriting and open its ordered patterns
in **Rewritings**. Choose **None** to restore the
original graph without queued rewritings. Switching alternatives replaces
current native fusion edits; it never changes the source file.

Use **Unfuse Last** to undo an operation and **Refuse Next** to reapply a
pending step. **Optimize → Apply pending rewritings** reapplies the pending
operations together. Selecting **None** restores the original without pending
rewritings.
In a pipeline, choose a stage to access its scenarios; selecting an alternative
restores the original container before applying that stage's saved rewriting.
Click a step to highlight its relevant nodes.
Applied steps select their surviving result nodes; later steps become
inspectable when their preceding steps have been applied.

Open :download:`rewriting-scenarios.onnx <../../examples/rewriting-scenarios.onnx>`
for a ready-to-use model containing the ``onnx-light-viewer.fusions`` scenario
with two successive ``TransposeTranspose`` steps. No manual fusion or save is
needed before trying the scenario controls. To regenerate it after compiling
the extension, run ``node examples/generate_rewritings.cjs`` with Node.js 22.

.. figure:: ../_static/rewriting-scenarios.svg
   :alt: Selecting a named rewriting applies it; Unfuse Last and Refuse Next move between applied and pending operations. None restores the original.
   :width: 800px

   The header selects an alternative; undo and reapply pending operations in Rewritings.

Scenarios are alternatives against the original graph, not successive variants.
The header restores the original graph before switching scenarios. Appending a
new match discards pending rewritings.
Each step is replayed from the original graph with its complete preceding prefix,
so intermediate node reordering cannot change the meaning of stored indices.
Structural edits, such as ``Finalize fusion node order``, appear as steps too.
Subgraph edits display their stored scope path; their history entries do not
select nodes in the main graph.

.. _unfuse:

Unfuse and rewriting plans
----------------------------

**Rewritings** offers **Unfuse Last**; **Optimize** also offers
**Back to original model**.
Unfuse last restores the model before the last fusion or scenario operation:
one step reverses all candidates, optimization iterations or global-pass edits
applied together. The choices remain open so
you can repeat Unfuse last to undo earlier operations, including operations on
different pipeline stages. Back to original model reverses every remaining
native operation at once.
Below the buttons, each applied match is listed separately, even when several
matches use the same pattern. The list distinguishes applied and pending steps
for the current pipeline stage. Click a step to select its relevant nodes.
After further fusions, selection follows the
surviving replacement nodes rather than stale node positions. Patterns with no
remaining nodes cannot be selected.
Undo returns to the current model's root graph and clears cached metadata.
Opening another file starts a new history; previewing and saving do not add steps.
Native recovery preserves the history.

.. figure:: ../_static/fusion-undo.svg
   :alt: Successive Fuse operations can be undone in reverse order; saving chooses a fused graph or the original graph with a concatenated rewriting plan.
   :width: 800px

   Undo history is session-local. Rewriting plans are optional saved variants.

In **Save**, **Include fusion rewritings** selects the saved representation:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Choice
     - Saved content
   * - Unchecked (default)
     - Current fused graph, without ``RewritingProto`` variants.
   * - Checked
     - Original graph plus one named ``onnx-light-viewer.fusions`` plan,
       concatenating the remaining Fuse operations in application order.
       Existing named variants are retained without overwriting their names.

The checked form follows onnx-light's canonical-model/variant contract:
reopening it displays the original graph; choose the saved scenario in the header
to replay it. It does not persist the viewer's Undo stack.
For pipelines, each modified stage stores its own original graph and ordered
plan. The choice also applies to encrypted saves and external-weight storage.

For example, two inverse transposes can be replaced with an identity:

.. code-block:: text

   Before: x -> Transpose(perm=[1,0]) -> Transpose(perm=[1,0]) -> y
   After:  x ---------------------> Identity -----------------> y

Save and weights
----------------

Use **Save** to write a different model file. The original model and its source
weight files are protected from overwriting.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Choice
     - Result
   * - Embedded weights
     - A self-contained plain or password-encrypted model.
   * - External weights
     - A plain model and fresh weight files; choose their maximum size.
   * - Reuse unchanged external files
     - A plain model referencing the original external weights; only new or
       modified payloads need saving. Save beside the source model so relative
       paths, offsets and lengths remain valid.

The default chunk size is **5120 MiB (5 GiB)**. A tensor cannot span chunks;
small tensors may stay embedded. Weights originally embedded in the source
cannot be reused as external files and are saved normally. Reused external
files must remain available and unchanged: the viewer checks their content when
saving. To move the result elsewhere, choose embedded weights or a full external
copy instead. Separate encrypted external files are not supported upstream.

Fusion materializes the model's weights in native memory before matching, unlike
ordinary lightweight inspection. Large models therefore require enough memory
for their tensor payloads and the pattern's intermediate data.
