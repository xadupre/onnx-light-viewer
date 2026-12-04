Links
=====

Related projects and optional export tools. The viewer's **ONNX** tab links to
projects and exporters; listing a project does not make it a viewer dependency.
Optional exporters run in the configured Python environment, and their
dependencies are managed separately from the viewer.

onnx-light projects
-------------------

.. figure:: _static/onnx-light-projects.svg
   :alt: onnx-light decodes models for the viewer; onnx-light-cpu provides CPU
         kernels and onnx-light-kernel-images provides ImageDecoder kernels.
   :width: 100%

   The viewer uses onnx-light; CPU and image kernels are separate add-ons.

* `onnx-light-viewer <https://github.com/xadupre/onnx-light-viewer>`_: this VS Code
  extension for inspecting, running and transforming ONNX graphs locally.
  **Specialized for:** VS Code model inspection with ``onnx-light``.
  :doc:`Documentation <index>`.
* `onnx-light <https://github.com/xadupre/onnx-light>`_: ONNX without protobuf,
  used by this viewer to decode models locally.
  **Specialized for:** ONNX model I/O and graph analysis with ``onnx-light``.
  `Documentation <https://sdpython.github.io/doc/onnx-light/dev/index.html>`__.
* `onnx-light-cpu <https://github.com/xadupre/onnx-light-cpu>`_: optimized CPU
  kernels for onnx-light.
  **Specialized for:** ``onnx-light`` CPU execution.
  `Documentation <https://xadupre.github.io/docs/onnx-light-cpu/>`__.
* `onnx-light-kernel-images <https://github.com/xadupre/onnx-light-kernel-images>`_:
  ImageDecoder kernel extension for onnx-light.
  **Specialized for:** image decoding with ``onnx-light``.
  `Documentation <https://xadupre.github.io/docs/onnx-light-kernel-images/>`__.

ONNX model format
-----------------

* `onnx <https://github.com/onnx/onnx>`_: the open standard for machine learning
  model interoperability.
  **Specialized for:** framework-independent model interchange.
  `Documentation <https://onnx.ai/onnx/>`__.

Exporters
----------

Use **Convert** to run an installed mbext, Mobius or Olive exporter, or
open a model exported separately. See :doc:`features/exporting_models`.
Supported models, operators and targets vary by tool.

.. figure:: _static/onnx-exporters.svg
   :alt: External exporters write an ONNX model and optional external weight
         files. ONNX Light Viewer opens the resulting model for inspection.
   :width: 100%

   Conversion runs in a separate Python process; opening the resulting model does
   not execute its graph.

* `Olive <https://github.com/microsoft/Olive>`_:
  model optimization and quantization with ``olive-ai``.
  **Specialized for:** local ONNX INT4 quantization in the viewer.
  `Documentation <https://microsoft.github.io/Olive/>`__.
* `Olive recipes <https://github.com/microsoft/olive-recipes>`_:
  model-specific export and optimization workflows, distinct from Olive's
  quantization command. The viewer caches the catalogue by Git commit and shows
  recipe-specific Olive version requirements.
  **Specialized for:** model-specific ``olive-ai`` workflows.
  `Recipe documentation <https://github.com/microsoft/olive-recipes#readme>`__.
* `Mobius <https://github.com/onnxruntime/mobius>`_:
  builds ONNX graphs with ONNX Script and pretrained weights rather than
  tracing a PyTorch model.
  **Specialized for:** Hugging Face Transformers and Diffusers model export.
  `Documentation <https://onnxruntime.github.io/mobius/>`__.
* `mbext <https://github.com/xadupre/mbext>`_:
  a rewrite using ``onnx-light`` for faster ONNX model construction and export.
  **Specialized for:** Hugging Face Transformers model export with ``onnx-light``.
  `Documentation <https://xadupre.github.io/docs/mbext/index.html>`__.
* `yet-another-onnx-builder
  <https://github.com/xadupre/yet-another-onnx-builder>`_:
  uses ``onnx-light`` for ONNX graph construction, optimization and shape
  inference, with the ``yobx.to_onnx`` conversion API.
  **Specialized for:** PyTorch, TensorFlow/Keras/LiteRT, scikit-learn,
  scikit-survival, category_encoders, imbalanced-learn, statsmodels, XGBoost and
  LightGBM, plus NumPy function tracing, using ``yobx`` and ``onnx-light``.
  SQL queries, pandas/Polars-style DataFrame transformations and JAX support
  are in progress.
  `Documentation
  <https://xadupre.github.io/docs/yet-another-onnx-builder/index.html>`__.
* `sklearn-onnx <https://github.com/onnx/sklearn-onnx>`_:
  converts supported estimators and pipelines through ``skl2onnx``.
  **Specialized for:** scikit-learn models and pipelines.
  `Documentation <https://onnx.ai/sklearn-onnx/>`__.
* `tensorflow-onnx <https://github.com/onnx/tensorflow-onnx>`_:
  converts models through ``tf2onnx``; TensorFlow.js support is experimental.
  **Specialized for:** TensorFlow, Keras, TFLite and TensorFlow.js.
  `Documentation
  <https://github.com/onnx/tensorflow-onnx/blob/main/README.md>`__.
* `onnxmltools <https://github.com/onnx/onnxmltools>`_:
  converts models from multiple machine-learning toolkits, including
  boosted-tree libraries.
  **Specialized for:** XGBoost, LightGBM, CatBoost, Core ML and other ML toolkits.
  `Documentation <https://onnx.ai/onnxmltools/>`__.

The **Convert** panel supports mbext, Mobius and Olive. Other project links do
not imply built-in export integration.
