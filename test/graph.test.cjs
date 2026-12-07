const assert = require("node:assert/strict");
const { execFileSync, spawnSync } = require("node:child_process");
const { createCipheriv, createDecipheriv, pbkdf2Sync } = require("node:crypto");
const {
  readFileSync,
  mkdtempSync,
  openSync,
  writeSync,
  ftruncateSync,
  closeSync,
  rmSync,
  writeFileSync,
  renameSync,
  symlinkSync,
  linkSync,
} = require("node:fs");
const { tmpdir } = require("node:os");
const path = require("node:path");
const { test } = require("node:test");
const { withCommaLocale } = require("../build/native/Release/test_locale.node");
const {
  layoutTensors,
  rewritingPlans,
  captureRewritingPlans,
  traceRewritings,
  snapshotDepth,
  equalFunctionDeclarations,
} = require("../build/native/Release/test_model_storage.node");
const {
  decodeGraph,
  demoGraph,
  loadModel,
  loadModelFile,
  diffModels,
  listBackendTests,
  loadBackendTest,
  isEncryptedModel,
  onnxLightVersion,
  updateModelFunctionHistory,
} = require("../dist/graph");
const { PipelineModel } = require("../dist/pipeline");
const { PatternLibrary } = require("../dist/patternLibrary");
const { skipSdkReplay } = require("./helpers/sdk-replay.cjs");
const sdkReplaySkip = skipSdkReplay(onnxLightVersion);
const python = process.platform === "win32" ? "python" : "python3";

function modelBytes(name) {
  return readFileSync(path.join(__dirname, "models", name));
}

function memoryTestModel(
  dimensions,
  {
    nodes,
    initializers = [],
    outputType = 1,
    outputDimensions = dimensions,
    opset = 18,
    irVersion = 9,
    extraOpsets = [],
  } = {},
) {
  const tensor = (type, shape) =>
    bytesField(
      1,
      Buffer.concat([
        varintField(1, type),
        bytesField(
          2,
          Buffer.concat(
            shape.map((dimension) =>
              bytesField(
                1,
                dimension === null
                  ? Buffer.alloc(0)
                  : typeof dimension === "string"
                    ? bytesField(2, dimension)
                    : varintField(1, dimension),
              ),
            ),
          ),
        ),
      ]),
    );
  const port = (name, type, shape) =>
    Buffer.concat([bytesField(1, name), bytesField(2, tensor(type, shape))]);
  return loadModel(
    Buffer.concat([
      varintField(1, irVersion),
      bytesField(8, varintField(2, opset)),
      ...extraOpsets.map(([domain, version]) =>
        bytesField(
          8,
          Buffer.concat([bytesField(1, domain), varintField(2, version)]),
        ),
      ),
      bytesField(
        7,
        Buffer.concat([
          ...(
            nodes ?? [
              Buffer.concat([
                bytesField(1, "x"),
                bytesField(2, "y"),
                bytesField(4, "Relu"),
              ]),
            ]
          ).map((node) => bytesField(1, node)),
          bytesField(2, "Memory edge cases"),
          ...initializers.map((tensor) => bytesField(5, tensor)),
          bytesField(11, port("x", 1, dimensions)),
          bytesField(12, port("y", outputType, outputDimensions)),
        ]),
      ),
    ]),
    "memory.onnx",
  );
}

test("graph snapshots expose stored name scopes without metadata analysis", async () => {
  const nameScopes = "['', 'model', 'model.layers.0', 'model.layers.0.mlp']";
  const scopedNode = Buffer.concat([
    bytesField(1, "x"),
    bytesField(2, "y"),
    bytesField(4, "Relu"),
    bytesField(
      9,
      Buffer.concat([
        bytesField(1, "pkg.onnxscript.name_scopes"),
        bytesField(2, nameScopes),
      ]),
    ),
  ]);
  const model = memoryTestModel([2], { nodes: [scopedNode] });
  assert.equal(model.graph().nodes[0].nameScopes, nameScopes);
  assert.equal(memoryTestModel([2]).graph().nodes[0].nameScopes, undefined);
  assert.equal(
    loadModel(await model.serialize(), "scoped.onnx").graph().nodes[0]
      .nameScopes,
    nameScopes,
  );
});

test("graph snapshots preserve SDK group tags and overlapping memberships", async () => {
  const repeatedLayer = "family=0;occurrence=0|family=1;occurrence=2";
  const partitionGroup =
    "group=0;transfer_bytes=18446744073709551615|group=1;transfer_bytes=unknown";
  const taggedNode = Buffer.concat([
    bytesField(1, "x"),
    bytesField(2, "y"),
    bytesField(4, "Relu"),
    ...[
      ["onnx_light.repeated_layer", repeatedLayer],
      ["onnx_light.partition_group", partitionGroup],
    ].map(([key, value]) =>
      bytesField(9, Buffer.concat([bytesField(1, key), bytesField(2, value)])),
    ),
  ]);
  const model = memoryTestModel([2], { nodes: [taggedNode] });
  for (const snapshot of [
    model.graph(),
    loadModel(await model.serialize(), "tagged.onnx").graph(),
  ]) {
    assert.equal(snapshot.nodes[0].repeatedLayer, repeatedLayer);
    assert.equal(snapshot.nodes[0].partitionGroup, partitionGroup);
  }
  const untagged = memoryTestModel([2]).graph().nodes[0];
  assert.equal(untagged.repeatedLayer, undefined);
  assert.equal(untagged.partitionGroup, undefined);
});

test("RepeatedLayer tag-only optimization preserves the original operators", async () => {
  const node = (opType, inputs, output) =>
    Buffer.concat([
      ...inputs.map((input) => bytesField(1, input)),
      bytesField(2, output),
      bytesField(4, opType),
    ]);
  const source = memoryTestModel([2, 2], {
    nodes: [
      node("MatMul", ["x", "x"], "a"),
      node("Relu", ["a"], "b"),
      node("MatMul", ["b", "b"], "c"),
      node("Relu", ["c"], "y"),
    ],
  });
  const original = source.graph();
  const tagged = await source.optimize(["RepeatedLayer"], "TagGroups");
  assert.equal(tagged.fusionCount(), 1);
  const nodes = tagged.graph().nodes;
  assert.deepEqual(
    nodes.map(({ repeatedLayer, ...node }) => node),
    original.nodes,
  );
  assert.deepEqual(
    nodes.map((node) => node.repeatedLayer),
    [
      "family=0;occurrence=0",
      "family=0;occurrence=0",
      "family=0;occurrence=1",
      "family=0;occurrence=1",
    ],
  );
  assert.deepEqual(source.graph(), original);
});

test("model comparison uses SDK rewrites, including changed attributes, without changing either model", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "fusion.onnx");
  const target = loadModel(
    modelBytes("fusion-scaled.onnx"),
    "fusion-scaled.onnx",
  );
  const sourceGraph = source.graph();
  const targetGraph = target.graph();
  assert.deepEqual(await diffModels(source, source), {
    steps: [],
    moves: [],
    opsets: [],
    functions: [],
    replacedFunctions: [],
  });
  const result = await diffModels(source, target);
  assert.ok(
    result.steps.some((step) => step.addedInitializers.includes("scale")),
  );
  const step = result.steps.find((entry) =>
    entry.impact.before.some((node) => node.opType === "MatMul"),
  );
  assert.deepEqual(
    step.impact.after.map((node) => node.opType),
    ["MatMul", "Mul"],
  );
  assert.deepEqual(source.graph(), sourceGraph);
  assert.deepEqual(target.graph(), targetGraph);

  const transpose = (permutation) =>
    Buffer.concat([
      bytesField(1, "x"),
      bytesField(2, "y"),
      bytesField(4, "Transpose"),
      bytesField(
        5,
        Buffer.concat([
          bytesField(1, "perm"),
          ...permutation.map((index) => varintField(8, index)),
          varintField(20, 7),
        ]),
      ),
    ]);
  const before = memoryTestModel([2, 2], { nodes: [transpose([0, 1])] });
  const after = memoryTestModel([2, 2], { nodes: [transpose([1, 0])] });
  const changed = await diffModels(before, after);
  assert.deepEqual(changed.steps[0].impact.before[0].attributes, [
    { name: "perm", value: "[0, 1]" },
  ]);
  assert.deepEqual(changed.steps[0].impact.after[0].attributes, [
    { name: "perm", value: "[1, 0]" },
  ]);
});

test("model comparison upgrades older opsets and IR versions without changing either model", async () => {
  const softmax = (explicitAxis = false) =>
    Buffer.concat([
      bytesField(1, "x"),
      bytesField(2, "y"),
      bytesField(4, "Softmax"),
      ...(!explicitAxis
        ? []
        : [
            bytesField(
              5,
              Buffer.concat([
                bytesField(1, "axis"),
                Buffer.concat([
                  varint(3 * 8),
                  Buffer.from("ffffffffffffffffff01", "hex"),
                ]),
                varintField(20, 2),
              ]),
            ),
          ]),
    ]);
  const empty = {
    steps: [],
    moves: [],
    opsets: [],
    functions: [],
    replacedFunctions: [],
  };
  for (const [sourceOptions, targetOptions] of [
    [{ opset: 17 }, { opset: 18 }],
    [{ irVersion: 8 }, { irVersion: 10 }],
    [
      { opset: 17, irVersion: 10 },
      { opset: 18, irVersion: 8 },
    ],
    [
      { opset: 12, irVersion: 7, nodes: [softmax()] },
      { opset: 13, irVersion: 8, nodes: [softmax(true)] },
    ],
  ]) {
    const source = memoryTestModel([2, 2], sourceOptions);
    const target = memoryTestModel([2, 2], targetOptions);
    const sourceBytes = Buffer.from(await source.serialize());
    const targetBytes = Buffer.from(await target.serialize());
    assert.deepEqual(await diffModels(source, target), empty);
    assert.deepEqual(await diffModels(target, source), empty);
    assert.deepEqual(Buffer.from(await source.serialize()), sourceBytes);
    assert.deepEqual(Buffer.from(await target.serialize()), targetBytes);
  }
  const source = memoryTestModel([2], { opset: 17 });
  const changed = memoryTestModel([2], {
    opset: 18,
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(2, "y"),
        bytesField(4, "Sigmoid"),
      ]),
    ],
  });
  const diff = await diffModels(source, changed);
  assert.ok(
    diff.steps.some(
      (step) =>
        step.impact.before.some((node) => node.opType === "Relu") &&
        step.impact.after.some((node) => node.opType === "Sigmoid"),
    ),
  );
  const unsupported = memoryTestModel([2], { opset: 999 });
  await assert.rejects(diffModels(source, unsupported), /invalid version/i);
});

test("model comparison preserves local functions when aligning opsets", async () => {
  const model = async (opset) => {
    const graph = memoryTestModel([2], {
      opset,
      extraOpsets: [["example", 1]],
      nodes: [
        Buffer.concat([
          bytesField(1, "x"),
          bytesField(2, "y"),
          bytesField(4, "MyRelu"),
          bytesField(7, "example"),
        ]),
      ],
    });
    const definition = Buffer.concat([
      bytesField(1, "MyRelu"),
      bytesField(4, "X"),
      bytesField(5, "Y"),
      bytesField(
        7,
        Buffer.concat([
          bytesField(1, "X"),
          bytesField(2, "Y"),
          bytesField(4, "Relu"),
        ]),
      ),
      bytesField(9, varintField(2, opset)),
      bytesField(10, "example"),
    ]);
    return loadModel(
      Buffer.concat([await graph.serialize(), bytesField(25, definition)]),
      "functions.onnx",
    );
  };
  const older = await model(17);
  const newer = await model(18);
  const empty = {
    steps: [],
    moves: [],
    opsets: [],
    functions: [],
    replacedFunctions: [],
  };
  assert.deepEqual(await diffModels(older, newer), empty);
  assert.deepEqual(await diffModels(newer, older), empty);
});

test("model comparison restores omitted inline weights and reads external weights from each model directory", async (t) => {
  const directories = [
    mkdtempSync(path.join(tmpdir(), "model-diff-source-")),
    mkdtempSync(path.join(tmpdir(), "model-diff-target-")),
  ];
  t.after(() => {
    for (const directory of directories)
      rmSync(directory, { recursive: true, force: true });
  });
  const model = (byte) =>
    memoryTestModel([128], {
      nodes: [
        Buffer.concat([
          bytesField(1, "x"),
          bytesField(1, "weight"),
          bytesField(2, "y"),
          bytesField(4, "Add"),
        ]),
      ],
      initializers: [
        Buffer.concat([
          varintField(1, 128),
          varintField(2, 1),
          bytesField(8, "weight"),
          bytesField(9, Buffer.alloc(512, byte)),
        ]),
      ],
    });
  const inline = [model(0x3f), model(0x40)];
  const paths = directories.map((directory) =>
    path.join(directory, "inline.onnx"),
  );
  for (let i = 0; i < paths.length; i++)
    writeFileSync(paths[i], await inline[i].serialize());
  const loaded = await Promise.all(
    paths.map((file) => loadModelFile(file, "inline.onnx")),
  );
  const snapshots = loaded.map((value) => value.graph());
  const changed = await diffModels(loaded[0], loaded[1]);
  assert.ok(
    changed.steps.some(
      (step) =>
        step.removedInitializers.includes(0) &&
        step.addedInitializers.includes("weight"),
    ),
  );
  assert.deepEqual(
    loaded.map((value) => value.graph()),
    snapshots,
  );
  assert.deepEqual(await diffModels(loaded[0], loaded[0]), {
    steps: [],
    moves: [],
    opsets: [],
    functions: [],
    replacedFunctions: [],
  });

  const externalFiles = await Promise.all(
    inline.map((value) => value.serializeFiles(512, "weights.bin")),
  );
  const externalPaths = directories.map((directory) =>
    path.join(directory, "external.onnx"),
  );
  for (let i = 0; i < externalPaths.length; i++) {
    writeFileSync(externalPaths[i], externalFiles[i].model);
    for (const weight of externalFiles[i].weights)
      writeFileSync(path.join(directories[i], weight.name), weight.bytes);
  }
  const external = await Promise.all(
    externalPaths.map((file) => loadModelFile(file, "external.onnx")),
  );
  const externalDiff = await diffModels(external[0], external[1]);
  assert.ok(
    externalDiff.steps.some((step) =>
      step.addedInitializers.includes("weight"),
    ),
  );
  const weightName = externalFiles[0].weights[0].name;
  assert.equal(externalFiles[1].weights[0].name, weightName);
  assert.deepEqual(external[0].externalDataLocations(), [weightName]);
  const virtual = loadModel(externalFiles[0].model, "virtual.onnx");
  await assert.rejects(
    diffModels(virtual, virtual),
    /external weights requires a local path/i,
  );

  const unsafe = Buffer.from(externalFiles[0].model);
  const offset = unsafe.indexOf(weightName);
  assert.ok(offset >= 0);
  unsafe.write(`../${"x".repeat(weightName.length - 3)}`, offset);
  const unsafePath = path.join(directories[0], "unsafe.onnx");
  writeFileSync(unsafePath, unsafe);
  await assert.rejects(
    diffModels(await loadModelFile(unsafePath, "unsafe.onnx"), external[1]),
    /safe relative path/,
  );

  writeFileSync(
    paths[0],
    Buffer.concat([readFileSync(paths[0]), Buffer.of(0)]),
  );
  await assert.rejects(diffModels(loaded[0], loaded[1]), /changed on disk/);
});

test("model comparison reports unsupported interfaces and pipeline containers", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "fusion.onnx");
  const incompatible = loadModel(modelBytes("relu.onnx"), "relu.onnx");
  await assert.rejects(
    diffModels(source, incompatible),
    /interface|input|output/i,
  );
  const pipeline = loadModel(modelBytes("tiny.pipe-onnx"), "tiny.pipe-onnx");
  assert.throws(() => diffModels(source, pipeline), /PipelineProto/);
});

test("model comparison reports nested graph rewrites, moves and added opsets", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = loadModel(nestedOptimizationModelBytes(1), "nested.onnx");
  const optimized = await source.optimize(["MatMulAdd"], "Optimize");
  const nested = await diffModels(source, optimized);
  const changedScopes = nested.steps.filter((step) => step.impact.scope.length);
  assert.ok(changedScopes.length > 0);
  assert.ok(
    changedScopes.some((step) =>
      step.impact.before.some((node) => node.opType === "MatMul"),
    ),
  );
  assert.ok(
    changedScopes.some((step) =>
      step.impact.after.some((node) => node.opType === "Gemm"),
    ),
  );

  const node = (op, inputs, output) =>
    Buffer.concat([
      ...inputs.map((input) => bytesField(1, input)),
      bytesField(2, output),
      bytesField(4, op),
    ]);
  const first = node("Relu", ["x"], "first");
  const second = node("Relu", ["x"], "second");
  const last = node("Add", ["first", "second"], "y");
  const original = memoryTestModel([2], { nodes: [first, second, last] });
  const reordered = memoryTestModel([2], { nodes: [second, first, last] });
  const moved = await diffModels(original, reordered);
  assert.ok(moved.moves.length > 0);

  const addedOpset = memoryTestModel([2], { extraOpsets: [["example", 1]] });
  const plain = memoryTestModel([2]);
  const declarations = await diffModels(plain, addedOpset);
  assert.deepEqual(declarations.opsets, [{ domain: "example", version: "1" }]);
});

test("lists atomic dimensions and replaces their occurrences inside expressions without changing the original", async () => {
  const original = memoryTestModel([
    "batch",
    "batch_size",
    "batch_size + batch + 1",
    8,
    null,
  ]);
  assert.deepEqual(original.symbolicDimensions(), ["batch", "batch_size"]);
  const before = Buffer.from(await original.serialize());
  const edited = original.mergeDimensions("batch_size", "batch");
  assert.equal(edited.count, 4);
  assert.deepEqual(edited.model.symbolicDimensions(), ["batch"]);
  assert.deepEqual(edited.model.graph().tensors[0].shape, [
    "batch",
    "batch",
    "batch+batch+1",
    "8",
    "?",
  ]);
  assert.deepEqual(Buffer.from(await original.serialize()), before);
  const reloaded = loadModel(await edited.model.serialize(), "merged.onnx");
  assert.deepEqual(reloaded.symbolicDimensions(), ["batch"]);
  reloaded.verify();
  for (const args of [
    [],
    ["batch"],
    [null, "batch"],
    ["batch", 1],
    ["", "batch"],
    ["batch", ""],
    ["batch", "batch"],
  ])
    assert.throws(() => original.mergeDimensions(...args), /dimension/i);
  const unchanged = original.mergeDimensions("absent", "batch");
  assert.equal(unchanged.count, 0);
  assert.deepEqual(unchanged.model.graph(), original.graph());
  assert.deepEqual(memoryTestModel([8, null]).symbolicDimensions(), []);
  const distinct = memoryTestModel([
    "batch",
    "batch_size",
    "batch + batch_size",
  ]);
  assert.deepEqual(
    distinct.mergeDimensions("batch", "n").model.graph().tensors[0].shape,
    ["n", "batch_size", "n+batch_size"],
  );
});

test("symbolic listing reads nested-only metadata without changing the model", async () => {
  const value = (name, dimension) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(2, bytesField(1, bytesField(2, dimension))),
          ]),
        ),
      ),
    ]);
  const source = memoryTestModel(["root"], {
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(2, "y"),
        bytesField(4, "Metadata"),
        bytesField(7, "example"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "body"),
            varintField(20, 5),
            bytesField(6, bytesField(13, value("nested", "nested_only"))),
          ]),
        ),
      ]),
    ],
    extraOpsets: [["example", 1]],
  });
  const model = loadModel(
    Buffer.concat([
      Buffer.from(await source.serialize()),
      bytesField(
        25,
        Buffer.concat([
          bytesField(1, "MetadataFunction"),
          bytesField(10, "example"),
          bytesField(12, value("function", "function_only")),
        ]),
      ),
    ]),
    "nested-labels.onnx",
  );
  const before = Buffer.from(await model.serialize());
  for (let index = 0; index < 3; index++)
    assert.deepEqual(model.symbolicDimensions(), [
      "function_only",
      "nested_only",
      "root",
    ]);
  assert.deepEqual(Buffer.from(await model.serialize()), before);
});

test("batch dimension equalities retain one snapshot generation and replace expressions together", async () => {
  const dimensions = Array.from({ length: 1000 }, (_, i) => `d${i}`);
  const original = memoryTestModel(["keep", ...dimensions, "d0 + d1 + d2"]);
  const equalities = dimensions.map((source) => ({ source, target: "keep" }));
  const before = Buffer.from(await original.serialize());
  const edited = original.mergeDimensionsBatch(equalities);
  assert.equal(edited.count, 2002);
  assert.equal(snapshotDepth(edited.model), snapshotDepth(original) + 1);
  assert.deepEqual(edited.model.symbolicDimensions(), ["keep"]);
  assert.deepEqual(edited.model.graph().tensors[0].shape, [
    "keep",
    ...dimensions.map(() => "keep"),
    "keep+keep+keep",
  ]);
  assert.deepEqual(Buffer.from(await original.serialize()), before);
  const reloaded = loadModel(await edited.model.serialize(), "batch.onnx");
  assert.deepEqual(reloaded.symbolicDimensions(), ["keep"]);
  for (const invalid of [
    null,
    [],
    [null],
    [{ source: "d0", target: "" }],
    [{ source: "d0", target: "d0" }],
    [equalities[0], equalities[0]],
    [
      { source: "d0", target: "d1" },
      { source: "d1", target: "keep" },
    ],
  ])
    assert.throws(() => original.mergeDimensionsBatch(invalid), /dimension/i);
});

test("symbolic equality edits include nested metadata, fusion undo and canonical Save", async () => {
  const original = loadModel(
    modelBytes("prefixed-dimensions.onnx"),
    "prefixed",
  );
  const names = original.symbolicDimensions();
  const source = "component.model.past_sequence_len";
  const target = "component.model.batch";
  assert.ok(names.includes(source));
  assert.ok(names.includes(target));
  const preview = await original.previewFusion("TransposeTranspose");
  const fused = await preview.model.applyFusion("TransposeTranspose", [
    preview.matches[0].anchor,
  ]);
  const edited = fused.mergeDimensions(source, target).model;
  for (const model of [edited, edited.undoFusion()]) {
    assert.equal(model.symbolicDimensions().includes(source), false);
    assert.deepEqual(
      model
        .graph(false, [{ function: 0 }])
        .tensors.find(({ name }) => name === "fx").shape,
      [target, `${target}+sequence_len`],
    );
    const saved = Buffer.from(await model.serialize());
    assert.equal(saved.includes(Buffer.from(source)), false);
    loadModel(saved, "merged.onnx").verify();
  }
  assert.deepEqual(original.symbolicDimensions(), names);
});

test("pipeline symbolic equalities span stages and survive undo, shortening and Save", async () => {
  const original = loadModel(
    pipelineBytes({
      embedding: await memoryTestModel([
        "component.model.batch",
        3,
      ]).serialize(),
      prefill: await loadModel(
        modelBytes("prefixed-dimensions.onnx"),
        "prefixed",
      ).serialize(),
      decode: await dimensionInferenceModel([2, 3]).serialize(),
    }),
    "dimensions.pipe-onnx",
  );
  const path = [{ pipeline: "prefill" }];
  const preview = await original.previewFusion(
    "TransposeTranspose",
    undefined,
    path,
  );
  const fused = await preview.model.applyFusion(
    "TransposeTranspose",
    [preview.matches[0].anchor],
    path,
  );
  const source = "component.model.past_sequence_len";
  const target = "component.model.batch";
  const edited = fused.mergeDimensions(source, target).model;
  for (const model of [edited, edited.undoFusion()]) {
    assert.equal(model.symbolicDimensions().includes(source), false);
    assert.ok(model.symbolicDimensions().includes(target));
    const saved = loadModel(await model.serialize(), "merged.pipe-onnx");
    assert.deepEqual(saved.symbolicDimensions(), model.symbolicDimensions());
    saved.verify();
  }
  for (const model of [
    edited.shortenDimensionNames().model,
    fused
      .shortenDimensionNames()
      .model.mergeDimensions("past_sequence_len", "batch").model,
  ]) {
    assert.deepEqual(model.symbolicDimensions(), ["batch", "sequence_len"]);
    assert.deepEqual(model.undoFusion().symbolicDimensions(), [
      "batch",
      "sequence_len",
    ]);
  }
  const staticPath = [{ pipeline: "decode" }];
  const before = original.graph(false, staticPath);
  edited.graph(true, staticPath);
  assert.deepEqual(original.graph(false, staticPath), before);
  assert.ok(original.symbolicDimensions().includes(source));
});

test("pipeline batch equalities survive nested metadata, undo and Save without retaining caller mutations", async () => {
  const stage = loadModel(
    modelBytes("prefixed-dimensions.onnx"),
    "prefill",
  ).shortenDimensionNames().model;
  const original = loadModel(
    pipelineBytes({
      embedding: await memoryTestModel(["batch", "sequence_len"]).serialize(),
      prefill: await stage.serialize(),
    }),
    "batch.pipe-onnx",
  );
  const path = [{ pipeline: "prefill" }];
  const preview = await original.previewFusion(
    "TransposeTranspose",
    undefined,
    path,
  );
  const fused = await preview.model.applyFusion(
    "TransposeTranspose",
    [preview.matches[0].anchor],
    path,
  );
  const equalities = [
    { source: "past_sequence_len", target: "batch" },
    { source: "sequence_len", target: "batch" },
  ];
  const edited = fused.mergeDimensionsBatch(equalities).model;
  equalities[0].target = "wrong";
  equalities.push({ source: "batch", target: "wrong" });
  for (const model of [edited, edited.undoFusion()]) {
    assert.deepEqual(model.symbolicDimensions(), ["batch"]);
    assert.deepEqual(
      model
        .graph(false, [...path, { function: 0 }])
        .tensors.find(({ name }) => name === "fx").shape,
      ["batch", "batch+batch"],
    );
    const saved = loadModel(await model.serialize(), "batch.pipe-onnx");
    assert.deepEqual(saved.symbolicDimensions(), ["batch"]);
    saved.verify();
  }
  assert.deepEqual(original.symbolicDimensions(), [
    "batch",
    "past_sequence_len",
    "sequence_len",
  ]);
});

test("shortens symbolic dimension prefixes throughout model metadata and saves the edit", async () => {
  const bytes = modelBytes("prefixed-dimensions.onnx");
  const original = loadModel(bytes, "prefixed");
  const originalBytes = Buffer.from(await original.serialize());
  const before = original.graph();
  const edited = original.shortenDimensionNames();
  assert.equal(edited.prefix, "component.model.");
  assert.ok(edited.count > 10);
  assert.equal(edited.model.dimensionPrefix(), "");
  assert.deepEqual(
    edited.model.graph().tensors.find(({ name }) => name === "x").shape,
    ["batch", "past_sequence_len + sequence_len"],
  );
  assert.deepEqual(original.graph(), before);
  assert.equal(original.dimensionPrefix(), "component.model.");
  edited.model.verify();
  const saved = Buffer.from(await edited.model.serialize());
  assert.equal(saved.includes(Buffer.from("component.model.")), false);
  const reloaded = loadModel(saved, "prefixed");
  assert.deepEqual(reloaded.graph(), edited.model.graph());
  assert.deepEqual(
    await reloaded.tensorStatistics("weight"),
    await original.tensorStatistics("weight"),
  );
  assert.deepEqual(Buffer.from(await original.serialize()), originalBytes);
  const repeated = edited.model.shortenDimensionNames();
  assert.equal(repeated.count, 0);
  assert.deepEqual(repeated.model.graph(), edited.model.graph());
});

test("dimension prefix edits preserve distinct names and concrete or anonymous dimensions", () => {
  for (const [shape, expectedPrefix, expected] of [
    [
      ["module.axis_a", "module.axis_b", 8, null],
      "module.axis_",
      ["a", "b", "8", "?"],
    ],
    [["batch", "batch_size", 0], "", ["batch", "batch_size", "0"]],
    [["module.batch", "batch"], "", ["module.batch", "batch"]],
    [[2, null], null, ["2", "?"]],
  ]) {
    const model = memoryTestModel(shape);
    assert.equal(model.dimensionPrefix(), expectedPrefix);
    const edited = model.shortenDimensionNames();
    assert.equal(Boolean(edited.count), Boolean(expectedPrefix));
    assert.deepEqual(edited.model.graph().tensors[0].shape, expected);
  }
  const model = memoryTestModel(["module.batch", "module.sequence"]);
  for (const prefix of ["module.batch", "other.", 1, null])
    assert.throws(() => model.shortenDimensionNames(prefix), /prefix/i);
  assert.equal(model.dimensionPrefix(), "module.");
});

function dimensionInferenceModel(shape) {
  return memoryTestModel(shape, {
    nodes: [
      ["x", "hidden"],
      ["hidden", "y"],
    ].map(([input, output]) =>
      Buffer.concat([
        bytesField(1, input),
        bytesField(2, output),
        bytesField(4, "Relu"),
      ]),
    ),
  });
}

test("no-op dimension edits keep inference independent of the original snapshot", () => {
  for (const [shape, prefix] of [
    [[2, 3], undefined],
    [["batch", 3], undefined],
    [["module.batch", 3], ""],
  ]) {
    for (const method of ["graph", "summary"]) {
      const original = dimensionInferenceModel(shape);
      const before = original.graph();
      const edited = original.shortenDimensionNames(prefix);
      assert.equal(edited.count, 0);
      edited.model[method](true);
      assert.notDeepEqual(edited.model.graph(), before);
      assert.deepEqual(original.graph(), before);
    }
  }
});

test("dimension edits isolate static pipeline stages during inference", async () => {
  const original = loadModel(
    pipelineBytes({
      embedding: await dimensionInferenceModel([2, 3]).serialize(),
      prefill: await memoryTestModel(["module.batch", 3]).serialize(),
    }),
    "mixed-dimensions.pipe-onnx",
  );
  const stage = [{ pipeline: "embedding" }];
  const before = original.graph(false, stage);
  const edited = original.shortenDimensionNames();
  assert.ok(edited.count > 0);
  edited.model.graph(true, stage);
  assert.notDeepEqual(edited.model.graph(false, stage), before);
  assert.deepEqual(original.graph(false, stage), before);
});

test("dimension prefix edits never read omitted initializer payloads", async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), "onnx-dimension-prefix-"));
  t.after(() => rmSync(root, { force: true, recursive: true }));
  const file = path.join(root, "large.onnx");
  const source = memoryTestModel(["module.batch", 8], {
    initializers: [
      Buffer.concat([
        bytesField(8, "weight"),
        varintField(1, 1024 * 1024),
        varintField(2, 1),
        bytesField(9, Buffer.alloc(4 * 1024 * 1024)),
      ]),
    ],
  });
  writeFileSync(file, await source.serialize());
  const model = await loadModelFile(file, "large.onnx");
  rmSync(file);
  const edited = model.shortenDimensionNames();
  assert.equal(edited.prefix, "module.");
  assert.deepEqual(
    edited.model.graph().tensors.find(({ name }) => name === "x").shape,
    ["batch", "8"],
  );
  assert.equal(edited.model.graph().initializerCount, 1);
});

test("dimension edits survive fusion undo and canonical rewriting serialization", async () => {
  const source = loadModel(modelBytes("prefixed-dimensions.onnx"), "prefixed");
  const preview = await source.previewFusion("TransposeTranspose");
  const fused = await preview.model.applyFusion("TransposeTranspose", [0]);
  const edited = fused.shortenDimensionNames().model;
  assert.equal(edited.fusionCount(), 1);
  const shape = (model) =>
    model.graph().tensors.find(({ name }) => name === "x").shape;
  assert.deepEqual(shape(edited.undoFusion()), [
    "batch",
    "past_sequence_len + sequence_len",
  ]);
  const saved = Buffer.from(await edited.serialize(undefined, undefined, true));
  assert.equal(saved.includes(Buffer.from("component.model.")), false);
  assert.deepEqual(shape(loadModel(saved, "prefixed")), [
    "batch",
    "past_sequence_len + sequence_len",
  ]);
  assert.deepEqual(shape(fused), [
    "component.model.batch",
    "component.model.past_sequence_len + sequence_len",
  ]);
});

test("pipeline dimension edits use one prefix and preserve stage undo and Save", async () => {
  const source = loadModel(
    pipelineBytes({
      embedding: modelBytes("prefixed-dimensions.onnx"),
      prefill: modelBytes("prefixed-dimensions.onnx"),
    }),
    "dimensions.pipe-onnx",
  );
  const stage = [{ pipeline: "embedding" }];
  const preview = await source.previewFusion(
    "TransposeTranspose",
    undefined,
    stage,
  );
  const fused = await preview.model.applyFusion(
    "TransposeTranspose",
    [0],
    stage,
  );
  const edited = fused.shortenDimensionNames();
  assert.equal(edited.prefix, "component.model.");
  for (const role of ["embedding", "prefill"]) {
    const shape = (model) =>
      model
        .graph(false, [{ pipeline: role }])
        .tensors.find(({ name }) => name === "x").shape;
    assert.deepEqual(shape(edited.model), [
      "batch",
      "past_sequence_len + sequence_len",
    ]);
    assert.deepEqual(shape(edited.model.undoFusion()), shape(edited.model));
    assert.match(shape(source)[0], /^component/);
  }
  const recorded = await edited.model.recordRewriting(
    "Shortened",
    false,
    undefined,
    stage,
  );
  const restoredRecording = await recorded.fusionPrefix(0);
  const shortenedSource = source.shortenDimensionNames().model;
  for (const role of ["embedding", "prefill"]) {
    const path = [{ pipeline: role }];
    assert.deepEqual(
      recorded.undoFusion().graph(false, path),
      shortenedSource.graph(false, path),
    );
    assert.deepEqual(
      restoredRecording.graph(false, path),
      shortenedSource.graph(false, path),
    );
  }
  const saved = Buffer.from(
    await edited.model.serialize(undefined, undefined, true),
  );
  assert.equal(saved.includes(Buffer.from("component.model.")), false);
  loadModel(saved, "dimensions.pipe-onnx").verify();
  const prefill = [{ pipeline: "prefill" }];
  const nextPreview = await edited.model.previewFusion(
    "TransposeTranspose",
    undefined,
    prefill,
  );
  const next = await nextPreview.model.applyFusion(
    "TransposeTranspose",
    [0],
    prefill,
  );
  const restored = next.clone().undoFusion().undoFusion();
  const expected = source.shortenDimensionNames().model;
  for (const role of ["embedding", "prefill"])
    assert.deepEqual(
      restored.graph(false, [{ pipeline: role }]),
      expected.graph(false, [{ pipeline: role }]),
    );
  const equalities = [{ source: "batch", target: "sequence_len" }];
  const merged = next.mergeDimensionsBatch(equalities).model;
  const recordedMerged = await merged.recordRewriting(
    "Merged",
    false,
    undefined,
    prefill,
  );
  const uneditedMerged = expected.mergeDimensionsBatch(equalities).model;
  const restoredMerged = await recordedMerged.fusionPrefix(0);
  for (const role of ["embedding", "prefill"]) {
    const path = [{ pipeline: role }];
    assert.deepEqual(
      restoredMerged.graph(false, path),
      uneditedMerged.graph(false, path),
    );
  }
  const mixed = loadModel(
    pipelineBytes({
      embedding: await memoryTestModel(["shared.embedding.batch"]).serialize(),
      prefill: await memoryTestModel(["shared.prefill.batch"]).serialize(),
    }),
    "mixed.pipe-onnx",
  ).shortenDimensionNames();
  assert.equal(mixed.prefix, "shared.");
  assert.deepEqual(
    mixed.model.graph(false, [{ pipeline: "prefill" }]).tensors[0].shape,
    ["prefill.batch"],
  );
});

test("native CPU support supplies custom shapes and memory estimates before pattern selection", async () => {
  const source = memoryTestModel([2, 3], {
    outputDimensions: ["Rows", "Columns"],
    extraOpsets: [["com.microsoft", 1]],
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(1, "x"),
        bytesField(2, "y"),
        bytesField(4, "CDist"),
        bytesField(7, "com.microsoft"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "metric"),
            bytesField(4, "sqeuclidean"),
            varintField(20, 3),
          ]),
        ),
      ]),
    ],
  });
  assert.deepEqual(
    source.graph(true).tensors.find(({ name }) => name === "y").shape,
    ["2", "2"],
  );
  const profile = await source.memoryProfile({});
  assert.equal(profile.events.length, 1);
  assert.equal(profile.peakBytes, 40);
  assert.equal(profile.events[0].scratchBytes, 0);
  assert.equal(profile.events[0].scratchAverageBytes, 0);
  assert.equal(profile.events[0].outputs[0].shape, "[2,2]");
  assert.deepEqual(
    source
      .optimizationPatterns()
      .filter((pattern) => pattern.groups.includes("onnx-light-cpu"))
      .map((pattern) => pattern.name)
      .sort(),
    [
      "MicrosoftBiasGelu",
      "MicrosoftCDist",
      "MicrosoftGroupQueryAttention",
      "MicrosoftLinearAttention",
      "MicrosoftMatMulNBitsBias",
      "MicrosoftMoE",
      "MicrosoftNormalizationCast",
    ],
  );
});

test("CPU patterns fuse custom operators with shape and memory metadata", async () => {
  const source = memoryTestModel([3], {
    opset: 20,
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(1, "x"),
        bytesField(2, "added"),
        bytesField(4, "Add"),
      ]),
      Buffer.concat([
        bytesField(1, "added"),
        bytesField(2, "y"),
        bytesField(4, "Gelu"),
      ]),
    ],
  });
  const preview = await source.previewFusion("MicrosoftBiasGelu");
  assert.equal(preview.matches.length, 1);
  const fused = await preview.model.applyFusion("MicrosoftBiasGelu", [
    preview.matches[0].anchor,
  ]);
  assert.deepEqual(
    fused.graph(true).nodes.map(({ domain, opType }) => [domain, opType]),
    [["com.microsoft", "BiasGelu"]],
  );
  const profile = await fused.memoryProfile({});
  assert.equal(profile.events.length, 1);
  assert.equal(profile.events[0].outputs[0].shape, "[3]");
  assert.equal(profile.events[0].scratchBytes, 0);
  assert.deepEqual(
    source.graph().nodes.map(({ opType }) => opType),
    ["Add", "Gelu"],
  );
});

test("memory estimates bind anonymous and repeated dimensions and retain zero-sized tensors", async () => {
  const model = memoryTestModel([null, "N", "N"]);
  assert.deepEqual(
    model.memoryProfileInputs().map(({ key }) => key),
    ["input:0:0", "symbol:N"],
  );
  const nonempty = await model.memoryProfile({ "input:0:0": 2, "symbol:N": 3 });
  assert.equal(nonempty.peakBytes, 144);
  assert.equal(nonempty.events[0].memory.total_bytes, 144);
  assert.equal(nonempty.events[0].scratchBytes, 0);
  const original = model.graph();
  for (const dimensions of [
    { "input:0:0": 2, "symbol:N": 0 },
    { "input:0:0": 0, "symbol:N": 3 },
    { "input:0:0": 0, "symbol:N": 0 },
  ]) {
    const profile = await model.memoryProfile(dimensions);
    assert.equal(profile.peakBytes, 0);
    assert.equal(profile.events[0].memory.total_bytes, 0);
    assert.equal(profile.events[0].deviceBytes, profile.events[0].scratchBytes);
    assert.equal(
      profile.events[0].outputs[0].shape,
      `[${dimensions["input:0:0"]},${dimensions["symbol:N"]},${dimensions["symbol:N"]}]`,
    );
  }
  assert.deepEqual(model.graph(), original);
  const empty = memoryTestModel([Number.MAX_SAFE_INTEGER, 0]);
  const emptyProfile = await empty.memoryProfile({});
  assert.equal(emptyProfile.peakBytes, 0);
  assert.equal(emptyProfile.events[0].memory.total_bytes, 0);
});

test("native memory estimates concretize symbolic inputs without editing the model", async () => {
  const model = loadModel(modelBytes("inference.onnx"), "inference.onnx");
  const original = model.graph();
  assert.deepEqual(model.memoryProfileInputs(), [
    { key: "symbol:N", label: "N", defaultValue: 1 },
  ]);
  const profile = await model.memoryProfile({ "symbol:N": 2 });
  assert.equal(profile.device, "CPU");
  assert.equal(profile.events.length, original.nodes.length);
  assert.equal(profile.peakBytes, 132);
  assert.equal(
    Math.max(...profile.events.map((event) => event.memory.total_bytes)),
    132,
  );
  assert.equal(typeof profile.events[0].memory.total_bytes, "number");
  assert.equal(typeof profile.events[0].symbolicMemory.total_bytes, "string");
  assert.match(profile.events[0].symbolicMemory.total_bytes, /N/);
  for (const event of profile.events) {
    assert.equal(event.memory.already_allocated_bytes, event.existingBytes);
    assert.equal(event.memory.output_allocation_bytes, event.outputBytes);
    for (const key of ["inputs", "initializers", "intermediates", "outputs"]) {
      assert.equal(typeof event.memory[key], "object");
      assert.equal(typeof event.symbolicMemory[key], "object");
      for (const bytes of Object.values(event.memory[key]))
        assert.ok(Number.isSafeInteger(bytes) && bytes >= 0);
    }
  }
  assert.equal(profile.events[1].outputBytes, 0);
  for (const event of profile.events) {
    assert.equal(
      event.memory.total_bytes,
      event.existingBytes + event.outputBytes,
    );
    assert.equal(event.deviceBytes, event.memory.during_bytes);
    assert.equal(event.scratchBytes, 0);
    assert.equal(event.scratchAverageBytes, 0);
    assert.equal(event.deviceBytes, event.memory.total_bytes);
    assert.equal(
      event.symbolicMemory.during_bytes,
      event.symbolicMemory.total_bytes,
    );
  }
  assert.deepEqual(
    profile.events.map((event) => event.afterBytes),
    profile.events.map((event) => event.memory.after_bytes),
  );
  assert.ok(
    profile.events[1].decisions.some(
      (decision) =>
        decision.action === "inplace" &&
        decision.input === "hidden" &&
        decision.output === "reshaped" &&
        decision.kind === "equal",
    ),
  );
  assert.ok(
    profile.events[1].decisions.some(
      (decision) => decision.action === "release" && decision.name === "hidden",
    ),
  );
  assert.deepEqual(profile.events[0].inputs[0], {
    name: "x",
    type: "FLOAT",
    shape: "[2,3]",
    tag: "weight",
  });
  assert.deepEqual(profile.events[1].outputs[0], {
    name: "reshaped",
    type: "FLOAT",
    shape: "[2,3,1]",
    tag: "weight",
  });
  const larger = await model.memoryProfile({ "symbol:N": 4 });
  assert.equal(larger.peakBytes, 228);
  assert.ok(
    larger.events.at(-1).memory.total_bytes >
      profile.events.at(-1).memory.total_bytes,
  );
  assert.deepEqual(model.graph(), original);
  const relu = loadModel(modelBytes("relu.onnx"), "relu.onnx");
  const reluProfile = await relu.memoryProfile({});
  const event = reluProfile.events[0];
  assert.equal(reluProfile.peakBytes, 24);
  assert.equal(event.scratchBytes, 0);
  assert.equal(event.scratchAverageBytes, 0);
  assert.equal(event.deviceBytes, 24);
  assert.equal(event.memory.during_bytes, event.deviceBytes);
  assert.equal(event.memory.released_bytes, event.scratchBytes);
  assert.equal(event.afterBytes, 24);
});

test("memory profiles transport SDK shape-release decisions and concrete scalar shapes", async () => {
  const node = (opType, inputs, output) =>
    Buffer.concat([
      ...inputs.map((name) => bytesField(1, name)),
      bytesField(2, output),
      bytesField(4, opType),
    ]);
  const model = memoryTestModel([2, 3], {
    nodes: [
      node("Relu", ["x"], "hidden"),
      node("Shape", ["hidden"], "target"),
      node("Reshape", ["hidden", "target"], "reshaped"),
      node("Identity", ["reshaped"], "y"),
    ],
  });
  const original = model.graph();
  const profile = await model.memoryProfile({});
  assert.ok(
    profile.events[2].decisions.some(
      (decision) =>
        decision.action === "release_shape_tag" && decision.name === "target",
    ),
  );
  assert.ok(
    profile.events[2].decisions.some(
      (decision) => decision.action === "release" && decision.name === "target",
    ),
  );
  assert.deepEqual(profile.events[1].outputs, [
    { name: "target", type: "INT64", shape: "[2]", tag: "shape" },
  ]);
  assert.deepEqual(model.graph(), original);
  const scalar = await memoryTestModel([]).memoryProfile({});
  assert.equal(scalar.events[0].outputs[0].shape, "[]");
  assert.equal(
    scalar.events[0].afterBytes,
    scalar.events[0].memory.after_bytes,
  );
});

test("native memory estimates reject missing, invalid and unresolved dimensions explicitly", async () => {
  const model = loadModel(modelBytes("inference.onnx"), "inference.onnx");
  for (const values of [
    {},
    { "symbol:N": -1 },
    { "symbol:N": 1.5 },
    { "symbol:N": "2" },
    { "symbol:N": null },
    { "symbol:N": undefined },
    { "symbol:N": false },
    { "symbol:N": NaN },
    { "symbol:N": Infinity },
    { "symbol:N": Number.MAX_SAFE_INTEGER + 1 },
    { "symbol:N": 2, extra: 1 },
  ])
    assert.throws(() => model.memoryProfile(values), /dimensions|integer/);
  await assert.rejects(
    model.memoryProfile({ "symbol:N": Number.MAX_SAFE_INTEGER }),
    /exact integer range/,
  );
  assert.throws(
    () => model.memoryProfile({}, [{ function: 0 }]),
    /whole model/,
  );
  const invalid = loadModel(
    modelBytes("invalid-graph.onnx"),
    "invalid-graph.onnx",
  );
  await assert.rejects(invalid.memoryProfile({}), /./);
  const empty = loadModel(
    Buffer.concat([varintField(1, 9), bytesField(7, bytesField(2, "Empty"))]),
    "empty.onnx",
  );
  assert.equal((await empty.memoryProfile({})).peakBytes, null);
});

test("pipeline memory estimates require a stage and leave every model unchanged", async () => {
  const model = loadModel(modelBytes("tiny.pipe-onnx"), "tiny.pipe-onnx");
  const original = model.graph();
  assert.throws(() => model.memoryProfileInputs(), /Choose a pipeline stage/);
  const path = [{ pipeline: "embedding" }];
  const dimensions = Object.fromEntries(
    model
      .memoryProfileInputs(path)
      .map(({ key, defaultValue }) => [key, defaultValue]),
  );
  const profile = await model.memoryProfile(dimensions, path);
  assert.equal(profile.events.length, model.graph(false, path).nodes.length);
  assert.deepEqual(model.graph(), original);
});

function attentionMemoryModel(
  shape,
  {
    linear = false,
    past = false,
    queryHeads = 2,
    keyValueHeads = 2,
    keyShape,
    valueShape,
    outputDimensions = shape,
  } = {},
) {
  const integerAttribute = (name, value) =>
    bytesField(
      5,
      Buffer.concat([
        bytesField(1, name),
        varintField(3, value),
        varintField(20, 2),
      ]),
    );
  const stateShape = [
    shape[0],
    keyValueHeads,
    shape[2] / queryHeads,
    (valueShape ?? shape)[2] / keyValueHeads,
  ];
  return memoryTestModel(shape, {
    opset: linear ? 27 : 23,
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(1, keyShape ? "key" : "x"),
        bytesField(1, valueShape ? "value" : "x"),
        ...(past ? [bytesField(1, "state")] : []),
        bytesField(2, "y"),
        bytesField(4, linear ? "LinearAttention" : "Attention"),
        ...(linear
          ? [
              integerAttribute("q_num_heads", queryHeads),
              integerAttribute("kv_num_heads", keyValueHeads),
            ]
          : []),
      ]),
    ],
    initializers: [
      ...(past ? [["state", stateShape]] : []),
      ...(keyShape ? [["key", keyShape]] : []),
      ...(valueShape ? [["value", valueShape]] : []),
    ].map(([name, dimensions]) =>
      Buffer.concat([
        ...dimensions.map((dimension) => varintField(1, dimension)),
        varintField(2, 1),
        bytesField(8, name),
      ]),
    ),
    outputDimensions,
  });
}

test("memory estimates include SDK worst-case Attention scratch in device totals and peaks", async () => {
  const model = attentionMemoryModel([1, 2, 4, 8]);
  const original = model.graph();
  const profile = await model.memoryProfile({});
  assert.ok(profile.events[0].scratchBytes > 0);
  assert.equal(profile.events[0].scratchAverageBytes, null);
  assert.equal(
    profile.events[0].scratchBytes,
    profile.events[0].memory.during_bytes -
      profile.events[0].memory.total_bytes,
  );
  assert.equal(
    profile.events[0].deviceBytes,
    profile.events[0].scratchBytes + profile.events[0].memory.total_bytes,
  );
  assert.equal(profile.peakBytes, profile.events[0].deviceBytes);
  assert.deepEqual(model.graph(), original);
  const symbolic = attentionMemoryModel([1, 2, "S", 8]);
  const bound = await symbolic.memoryProfile({ "symbol:S": 4 });
  assert.equal(bound.peakBytes, profile.peakBytes);
  assert.equal(bound.events[0].scratchBytes, profile.events[0].scratchBytes);
  assert.equal(bound.events[0].scratchAverageBytes, null);
  assert.match(bound.events[0].symbolicMemory.during_bytes, /S/);
});

test("memory profiles treat unregistered LinearAttention scratch as zero", async () => {
  for (const past of [false, true]) {
    const model = attentionMemoryModel([1, 4, 8], { linear: true, past });
    const original = model.graph();
    const profile = await model.memoryProfile({});
    assert.equal(profile.events[0].scratchBytes, 0);
    assert.equal(
      profile.events[0].deviceBytes,
      profile.events[0].memory.total_bytes,
    );
    assert.equal(profile.peakBytes, profile.events[0].deviceBytes);
    assert.deepEqual(model.graph(), original);
  }
});

function varint(value) {
  const bytes = [];
  do {
    bytes.push((value % 128) | (value >= 128 ? 128 : 0));
    value = Math.floor(value / 128);
  } while (value);
  return Buffer.from(bytes);
}

function varintField(number, value) {
  return Buffer.concat([varint(number * 8), varint(value)]);
}

function bytesField(number, value) {
  const bytes = Buffer.isBuffer(value) ? value : Buffer.from(value);
  return Buffer.concat([varint(number * 8 + 2), varint(bytes.length), bytes]);
}

function fusionWithLateMetadata(opType) {
  const tensorType = bytesField(
    1,
    Buffer.concat([
      varintField(1, 1),
      bytesField(
        2,
        Buffer.concat(
          [2, 2].map((size) => bytesField(1, varintField(1, size))),
        ),
      ),
    ]),
  );
  const valueInfo = (name) =>
    Buffer.concat([bytesField(1, name), bytesField(2, tensorType)]);
  const perm = bytesField(
    5,
    Buffer.concat([
      bytesField(1, "perm"),
      varintField(8, 1),
      varintField(8, 0),
      varintField(20, 7),
    ]),
  );
  const node = (name, op, input, output, attributes = []) =>
    bytesField(
      1,
      Buffer.concat([
        bytesField(1, input),
        bytesField(2, output),
        bytesField(3, name),
        bytesField(4, op),
        ...attributes,
      ]),
    );
  return Buffer.concat([
    varintField(1, 9),
    bytesField(8, varintField(2, 18)),
    bytesField(
      7,
      Buffer.concat([
        node("first", "Transpose", "x", "xt", [perm]),
        node("second", "Transpose", "xt", "a", [perm]),
        node("third", "Transpose", "x", "yt", [perm]),
        node("fourth", "Transpose", "yt", "b", [perm]),
        node("fifth", "Transpose", "x", "zt", [perm]),
        node("sixth", "Transpose", "zt", "c", [perm]),
        node("metadata", opType, "a", "metadata"),
        bytesField(2, "late-metadata"),
        bytesField(11, valueInfo("x")),
        bytesField(12, valueInfo("a")),
        bytesField(12, valueInfo("b")),
        bytesField(12, valueInfo("c")),
        bytesField(
          12,
          Buffer.concat([
            bytesField(1, "metadata"),
            bytesField(
              2,
              bytesField(
                1,
                Buffer.concat([
                  varintField(1, 7),
                  bytesField(
                    2,
                    opType === "Shape"
                      ? bytesField(1, varintField(1, 2))
                      : Buffer.alloc(0),
                  ),
                ]),
              ),
            ),
          ]),
        ),
      ]),
    ),
  ]);
}

function pipelineBytes({
  embedding,
  prefill = modelBytes("relu.onnx"),
  decode,
} = {}) {
  return Buffer.concat([
    bytesField(1, "Test pipeline"),
    varintField(5, 0),
    ...(embedding ? [bytesField(7, embedding)] : []),
    ...(prefill ? [bytesField(8, prefill)] : []),
    ...(decode ? [bytesField(9, decode)] : []),
    varintField(10, 4),
    Buffer.concat([varint(11 * 8 + 5), Buffer.from([0, 0, 0, 0])]),
    varintField(12, 42),
    varintField(14, 0),
    bytesField(17, "input_ids"),
    bytesField(18, "logits"),
    bytesField(
      21,
      Buffer.concat([bytesField(1, "source"), bytesField(2, "test")]),
    ),
  ]);
}

test("opens and transforms the bundled three-stage pipeline through native file loading", async () => {
  const file = path.join(__dirname, "models", "tiny.pipe-onnx");
  const model = await loadModelFile(file, "tiny.pipe-onnx");
  assert.deepEqual(
    model.graph().nodes.map((node) => node.name),
    ["embedding", "prefill", "decode"],
  );
  for (const stage of model.graph().nodes) {
    const stageGraph = model.graph(false, [{ pipeline: stage.name }]);
    assert.equal(stage.pipelineModel.nodeCount, stageGraph.nodes.length);
    assert.equal(
      stage.pipelineModel.functionCount,
      stageGraph.localFunctions.length,
    );
    assert.equal(
      stage.pipelineModel.operatorTypes.reduce(
        (count, operator) => count + operator.count,
        0,
      ),
      stageGraph.nodes.length,
    );
  }
  assert.equal(
    model.summary().nodeCount,
    model
      .graph()
      .nodes.reduce((count, stage) => count + stage.pipelineModel.nodeCount, 0),
  );
  const embeddingPath = [{ pipeline: "embedding" }];
  const prefillPath = [{ pipeline: "prefill" }];
  const decodePath = [{ pipeline: "decode" }];
  const embedding = model.graph(false, embeddingPath);
  assert.equal(embedding.nodes[0].opType, "Gather");
  assert.equal(
    embedding.nodes[0].parameters[0].name,
    "embedding.transition_table",
  );
  const prefill = model.graph(true, prefillPath);
  assert.deepEqual(
    prefill.tensors.find((tensor) => tensor.name === "prefill.transposed")
      .shape,
    ["batch", "3", "sequence"],
  );
  const preview = await model.previewFusion(
    "TransposeTranspose",
    undefined,
    prefillPath,
  );
  assert.equal(preview.matches.length, 1);
  const fused = await preview.model.applyFusion(
    "TransposeTranspose",
    [0],
    prefillPath,
  );
  const restored = loadModel(await fused.serialize(), "copy.pipe-onnx");
  assert.deepEqual(
    restored.graph(false, prefillPath).nodes.map((node) => node.opType),
    ["Identity"],
  );
  assert.deepEqual(restored.graph(false, embeddingPath), embedding);
  assert.deepEqual(
    restored.graph(false, decodePath),
    model.graph(false, decodePath),
  );
  assert.deepEqual(restored.metadata(), model.metadata());
});

test("pipeline statistics use summaries without projecting stages or repeating inference", () => {
  const summaryCalls = [];
  const graphCalls = [];
  const model = {
    summary(inferShapes) {
      summaryCalls.push(inferShapes);
      return {
        name: "main_graph",
        inputs: [],
        outputs: [],
        initializerCount: 0,
        tensors: [],
        irVersion: "9",
        opsets: [],
        nodeCount: 0,
        functionCount: 0,
        denseInitializerCount: 0,
        sparseInitializerCount: 0,
        encodedInitializerCount: 0,
        operatorTypes: [],
        statisticsAvailable: true,
      };
    },
    graph(inferShapes) {
      graphCalls.push(inferShapes);
      return {
        nodes: [],
        localFunctions: [],
        initializers: [],
        sparseInitializers: [],
        encodedInitializers: [],
      };
    },
  };
  const pipeline = new PipelineModel(
    {
      name: "pipeline",
      metadata: [],
      models: { embedding: model },
      assemble: async () => new Uint8Array(),
    },
    "pipeline.pipe-onnx",
  );
  pipeline.summary(true);
  assert.deepEqual(summaryCalls, [true]);
  assert.deepEqual(graphCalls, []);

  const unavailable = new PipelineModel(
    {
      name: "pipeline",
      metadata: [],
      models: {
        embedding: {
          ...model,
          summary(inferShapes) {
            return {
              ...model.summary(inferShapes),
              statisticsAvailable: false,
            };
          },
        },
      },
      assemble: async () => new Uint8Array(),
    },
    "pipeline.pipe-onnx",
  );
  assert.equal(
    unavailable.graph().nodes[0].pipelineModel.statisticsAvailable,
    false,
  );
});

test("opens PipelineProto stages, rebases nested links and preserves settings on save", async () => {
  const bytes = pipelineBytes({
    embedding: modelBytes("functions.onnx"),
    decode: modelBytes("nested-if.onnx"),
  });
  const model = loadModel(bytes, "test.pipe-onnx");
  const overview = model.graph();
  assert.deepEqual(
    overview.nodes.map((node) => node.name),
    ["embedding", "prefill", "decode"],
  );
  assert.equal(overview.canFuse, false);
  assert.deepEqual(overview.pipelineStages, [
    { name: "embedding", path: [{ pipeline: "embedding" }] },
    { name: "prefill", path: [{ pipeline: "prefill" }] },
    { name: "decode", path: [{ pipeline: "decode" }] },
  ]);
  assert.equal(
    new Set(overview.tensors.map((tensor) => tensor.name)).size,
    overview.tensors.length,
  );
  const prefillPath = overview.nodes[1].attributes[0].graphs[0].path;
  const stage = model.graph(true, prefillPath);
  assert.equal(stage.nodes[0].opType, "Relu");
  assert.equal(stage.canFuse, true);
  assert.deepEqual(
    stage.breadcrumbs.map((crumb) => crumb.name),
    ["Test pipeline", "prefill"],
  );
  const embedding = model.graph(false, [{ pipeline: "embedding" }]);
  const call = embedding.nodes.find((node) => node.function);
  assert.deepEqual(call.function.path[0], { pipeline: "embedding" });
  assert.ok(model.graph(false, call.function.path).nodes.length);
  const decode = model.graph(false, [{ pipeline: "decode" }]);
  const link = decode.nodes.flatMap((node) =>
    node.attributes.flatMap((attr) => attr.graphs ?? []),
  )[0];
  assert.deepEqual(link.path[0], { pipeline: "decode" });
  const nested = model.graph(false, link.path);
  assert.deepEqual(nested.pipelineStages, overview.pipelineStages);
  assert.equal(nested.canFuse, false);
  assert.equal(nested.breadcrumbs[1].name, "decode");
  assert.ok(model.metadata(prefillPath).nodes.length);
  const metadata = model.metadata();
  assert.deepEqual(metadata.model, [
    { key: "name", value: "Test pipeline" },
    { key: "pipeline_version", value: "0" },
    { key: "max_new_tokens", value: "4" },
    { key: "temperature", value: "0" },
    { key: "seed", value: "42" },
    { key: "pad_token_id", value: "0" },
    { key: "input_ids_name", value: "input_ids" },
    { key: "logits_name", value: "logits" },
    { key: "metadata_props.source", value: "test" },
  ]);
  const restored = loadModel(await model.serialize(), "saved.pipe-onnx");
  assert.deepEqual(restored.metadata(), metadata);
  assert.deepEqual(
    restored.graph(false, prefillPath),
    model.graph(false, prefillPath),
  );
  assert.deepEqual(decodeGraph(bytes, "test.pipe-onnx"), overview);
});

test("pipeline metadata preserves present empty strings, exact integers and untruncated literal text", () => {
  const description = '<img src=x onerror="alert(1)">\n' + "x".repeat(5000);
  const topP = Buffer.alloc(4);
  topP.writeFloatLE(0.25);
  const bytes = Buffer.concat([
    pipelineBytes(),
    bytesField(2, ""),
    bytesField(6, description),
    varint(12 * 8),
    Buffer.from([0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x10]),
    varintField(15, 0),
    varint(16 * 8 + 5),
    topP,
    varintField(22, 2),
    varintField(22, 1),
  ]);
  const model = loadModel(bytes, "metadata.pipe-onnx");
  const metadata = model.metadata();
  const entries = Object.fromEntries(
    metadata.model.map(({ key, value }) => [key, value]),
  );
  assert.equal(entries.producer_name, "");
  assert.equal(entries.doc_string, description);
  assert.equal(entries.seed, "9007199254740993");
  assert.equal(entries.top_k, "0");
  assert.equal(entries.top_p, "0.25");
  assert.equal(entries.eos_token_ids, "2, 1");
  metadata.model[0].value = "changed";
  assert.equal(model.metadata().model[0].value, "Test pipeline");
});

test("projects exact model IR versions in graph scopes, summaries and pipeline stages", () => {
  const functionsBytes = Buffer.concat([
    modelBytes("functions.onnx"),
    varintField(1, 8),
  ]);
  const nestedBytes = Buffer.concat([
    modelBytes("subgraphs.onnx"),
    varintField(1, 10),
  ]);
  const exactBytes = Buffer.concat([
    modelBytes("relu.onnx"),
    Buffer.from([8, 0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x10]),
  ]);
  const functions = loadModel(functionsBytes, "functions.onnx");
  const functionPath = functions.graph().nodes.find((node) => node.function)
    .function.path;
  assert.equal(functions.summary().irVersion, "8");
  assert.equal(functions.graph(false, functionPath).irVersion, "8");

  const nested = loadModel(nestedBytes, "subgraphs.onnx");
  const nestedPath = nested
    .graph()
    .nodes.flatMap((node) =>
      node.attributes.flatMap((item) => item.graphs ?? []),
    )[0].path;
  assert.equal(nested.graph().irVersion, "10");
  assert.equal(nested.graph(false, nestedPath).irVersion, "10");

  const exact = loadModel(exactBytes, "exact.onnx");
  assert.equal(exact.graph().irVersion, "9007199254740993");
  assert.equal(exact.summary().irVersion, "9007199254740993");

  const pipeline = loadModel(
    pipelineBytes({
      embedding: functionsBytes,
      prefill: nestedBytes,
      decode: exactBytes,
    }),
    "versions.pipe-onnx",
  );
  const overview = pipeline.graph();
  assert.equal(overview.irVersion, null);
  assert.equal(pipeline.summary().irVersion, null);
  for (const [index, [role, version]] of [
    ["embedding", "8"],
    ["prefill", "10"],
    ["decode", "9007199254740993"],
  ].entries()) {
    assert.equal(overview.nodes[index].pipelineModel.irVersion, version);
    assert.equal(
      pipeline.graph(false, [{ pipeline: role }]).irVersion,
      version,
    );
  }
});

test("projects all declared opsets, including unused domains and function-specific imports", () => {
  const bytes = Buffer.concat([
    modelBytes("custom.onnx"),
    bytesField(
      8,
      Buffer.concat([bytesField(1, "unused.domain"), varintField(2, 7)]),
    ),
  ]);
  const model = loadModel(bytes, "imports.onnx");
  const expected = [
    { domain: "ai.onnx", version: "13" },
    { domain: "example", version: "1" },
    { domain: "unused.domain", version: "7" },
  ];
  assert.deepEqual(model.graph().opsets, expected);
  assert.deepEqual(model.summary().opsets, expected);
  const functions = loadModel(modelBytes("functions.onnx"), "functions.onnx");
  const root = functions.graph();
  assert.deepEqual(root.opsets, [{ domain: "example", version: "1" }]);
  assert.deepEqual(functions.graph(false, root.nodes[0].function.path).opsets, [
    { domain: "ai.onnx", version: "11" },
    { domain: "example", version: "1" },
  ]);
  const pipeline = loadModel(
    pipelineBytes({
      embedding: modelBytes("softmax-11.onnx"),
      prefill: bytes,
      decode: modelBytes("relu.onnx"),
    }),
    "imports.pipe-onnx",
  );
  assert.deepEqual(pipeline.graph().opsets, [
    { domain: "ai.onnx", version: "11" },
    ...expected,
  ]);
  assert.deepEqual(pipeline.graph().nodes[0].pipelineModel.opsets, [
    { domain: "ai.onnx", version: "11" },
  ]);
  assert.deepEqual(pipeline.graph().nodes[1].pipelineModel.opsets, expected);
  assert.deepEqual(
    pipeline.graph(false, [{ pipeline: "prefill" }]).opsets,
    expected,
  );
});

test("projects stage statistics without inspecting operator attributes or schemas", () => {
  for (const bytes of [
    modelBytes("relu.onnx"),
    modelBytes("parameters.onnx"),
    encodedModel(),
    encodedModel({ structured: true, logical: false }),
    modelBytes("functions.onnx"),
  ]) {
    const model = loadModel(bytes, "stage.onnx");
    const graph = model.graph();
    const ports = new Set([...graph.inputs, ...graph.outputs]);
    const operators = new Map();
    for (const node of graph.nodes) {
      const key = JSON.stringify([node.domain, node.opType]);
      const operator = operators.get(key);
      if (operator) operator.count++;
      else
        operators.set(key, {
          domain: node.domain,
          opType: node.opType,
          count: 1,
        });
    }
    const summary = model.summary();
    summary.operatorTypes.sort(
      (left, right) =>
        left.domain.localeCompare(right.domain) ||
        left.opType.localeCompare(right.opType),
    );
    assert.deepEqual(summary, {
      name: graph.name,
      irVersion: graph.irVersion,
      opsets: graph.opsets,
      inputs: graph.inputs,
      outputs: graph.outputs,
      initializerCount: graph.initializerCount,
      nodeCount: graph.nodes.length,
      functionCount: graph.localFunctions.length,
      denseInitializerCount: graph.initializers.length,
      sparseInitializerCount: graph.sparseInitializers.length,
      encodedInitializerCount: graph.encodedInitializers.length,
      operatorTypes: [...operators.values()].sort(
        (left, right) =>
          left.domain.localeCompare(right.domain) ||
          left.opType.localeCompare(right.opType),
      ),
      statisticsAvailable: true,
      tensors: graph.tensors.filter(({ name }) => ports.has(name)),
    });
  }
  const model = loadModel(
    pipelineBytes({ prefill: modelBytes("missing-operator.onnx") }),
    "deferred.pipe-onnx",
  );
  const overview = model.graph();
  assert.equal(overview.nodes[0].attributes[0].graphs[0].nodeCount, 1);
  assert.throws(
    () => model.graph(false, [{ pipeline: "prefill" }]),
    /no ONNX operator type/,
  );
  assert.deepEqual(model.graph(), overview);
});

test("transforms only the chosen PipelineProto stage and saves the whole cloned container", async () => {
  const bytes = pipelineBytes({
    prefill: modelBytes("fusion.onnx"),
    decode: modelBytes("inference.onnx"),
  });
  const model = loadModel(bytes, "fusion.pipe-onnx");
  const path = [{ pipeline: "prefill" }];
  assert.throws(() => model.fusionPatterns(), /Choose a pipeline stage/);
  assert.ok(model.fusionPatterns(path).includes("TransposeTranspose"));
  const preview = await model.previewFusion(
    "TransposeTranspose",
    undefined,
    path,
  );
  const fused = await preview.model.applyFusion(
    "TransposeTranspose",
    [0],
    path,
  );
  const decodePath = [{ pipeline: "decode" }];
  const originalDecode = model.graph(false, decodePath);
  assert.equal(
    fused.graph(false, path).nodes.length,
    model.graph(false, path).nodes.length - 1,
  );
  assert.deepEqual(
    fused.graph(false, [{ pipeline: "decode" }]),
    model.graph(false, [{ pipeline: "decode" }]),
  );
  fused.graph(true, decodePath);
  assert.deepEqual(model.graph(false, decodePath), originalDecode);
  const clone = fused.clone();
  clone.graph(true, path);
  const restored = loadModel(await clone.serialize(), "copy.pipe-onnx");
  assert.deepEqual(restored.graph(false, path), clone.graph(false, path));
  assert.deepEqual(restored.metadata(), model.metadata());
  const { graph } = restored;
  assert.deepEqual(graph(false, path), restored.graph(false, path));
  assert.equal(model.graph(false, path).nodes[0].opType, "Transpose");
  await assert.rejects(model.serialize("password"), /PipelineProto encryption/);
  await assert.rejects(
    model.serialize(undefined, undefined, false, "ort"),
    /single model.*PipelineProto/,
  );
  assert.throws(
    () => model.graph(false, [{ pipeline: "embedding" }]),
    /Invalid pipeline stage/,
  );
  assert.throws(
    () => model.graph(false, [{ node: 0, attribute: 0, graph: 0 }]),
    /Choose a pipeline stage/,
  );
  assert.throws(
    () => loadModel(pipelineBytes({ prefill: null }), "bad.pipe-onnx"),
    /prefill model/,
  );
});

test("streams pipeline weights, restores omitted payloads and partitions stage files without collisions", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "pipeline-weights-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const payload = Buffer.alloc(256, 63);
  const bytes = pipelineBytes({
    embedding: matmulWithWeight(9, payload),
    prefill: matmulWithWeight(4, payload),
  });
  const file = path.join(directory, "weights.pipe-onnx");
  writeFileSync(file, bytes);
  const model = await loadModelFile(file, "weights.pipe-onnx");
  const complete = loadModel(bytes, "weights.pipe-onnx");
  assert.deepEqual(
    Buffer.from(await model.clone().serialize()),
    Buffer.from(await complete.serialize()),
  );
  const saved = await model.serializeFiles(1024, "weights");
  assert.equal(saved.weights.length, 2);
  assert.equal(new Set(saved.weights.map((weight) => weight.name)).size, 2);
  assert.ok(saved.weights.some((weight) => weight.name.includes("embedding")));
  for (const weight of saved.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  const externalFile = path.join(directory, "external.pipe-onnx");
  writeFileSync(externalFile, saved.model);
  const external = await loadModelFile(externalFile, "external.pipe-onnx");
  assert.equal(external.externalDataLocations().length, 2);
  const restored = loadModel(await external.serialize(), "restored.pipe-onnx");
  const repartitioned = await restored.serializeFiles(1024, "roundtrip");
  assert.deepEqual(
    repartitioned.weights.map((weight) => Buffer.from(weight.bytes)),
    saved.weights.map((weight) => Buffer.from(weight.bytes)),
  );
  const reused = await external.serializeFiles(1024, "reused", undefined, true);
  assert.equal(reused.weights.length, 0);
  assert.deepEqual(
    loadModel(reused.model, "reused.pipe-onnx").externalDataLocations(),
    external.externalDataLocations(),
  );
  writeFileSync(file, Buffer.concat([bytes, varintField(12, 43)]));
  await assert.rejects(model.serialize(), /source model changed/);
});

test("rejects incomplete, duplicate-stage and training-info pipeline exports explicitly", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "pipeline-invalid-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  assert.throws(
    () => loadModel(Buffer.from([0x42, 0x80]), "bad.pipe-onnx"),
    Error,
  );
  assert.throws(
    () =>
      loadModel(
        pipelineBytes({ prefill: modelBytes("missing-ir.onnx") }),
        "bad.pipe-onnx",
      ),
    /Invalid pipeline model/,
  );
  assert.throws(
    () =>
      loadModel(
        Buffer.concat([
          pipelineBytes(),
          bytesField(8, modelBytes("relu.onnx")),
        ]),
        "bad.pipe-onnx",
      ),
    /Duplicate singular/,
  );
  const bytes = pipelineBytes({
    prefill: Buffer.concat([
      modelBytes("relu.onnx"),
      bytesField(20, Buffer.alloc(0)),
    ]),
  });
  const file = path.join(directory, "training.pipe-onnx");
  writeFileSync(file, bytes);
  for (const model of [
    loadModel(bytes, "training.pipe-onnx"),
    await loadModelFile(file, "training.pipe-onnx"),
  ]) {
    assert.equal(
      model.graph(false, [{ pipeline: "prefill" }]).nodes[0].opType,
      "Relu",
    );
    await assert.rejects(model.serialize(), /training_info.*not supported/);
    await assert.rejects(
      model.serializeFiles(1024, "weights"),
      /training_info.*not supported/,
    );
  }
});

test("recovers stage payloads without allocating unrelated pipeline weights", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "pipeline-stage-recovery-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "large.pipe-onnx");
  const size = 256 * 1024 * 1024;
  const tensorHeader = Buffer.concat([
    varintField(1, size),
    varintField(2, 2),
    bytesField(8, "unrelated"),
    varint(9 * 8 + 2),
    varint(size),
  ]);
  const graphHeader = Buffer.concat([
    bytesField(2, "large"),
    varint(5 * 8 + 2),
    varint(tensorHeader.length + size),
    tensorHeader,
  ]);
  const modelHeader = Buffer.concat([
    varintField(1, 8),
    varint(7 * 8 + 2),
    varint(graphHeader.length + size),
    graphHeader,
  ]);
  const selected = matmulWithWeight(9, Buffer.alloc(256, 63));
  const fd = openSync(file, "w");
  try {
    let offset = 0;
    for (const [field, header, hole] of [
      [7, modelHeader, size],
      [8, selected, 0],
      [9, modelHeader, size],
    ]) {
      const bytes = Buffer.concat([
        varint(field * 8 + 2),
        varint(header.length + hole),
        header,
      ]);
      writeSync(fd, bytes, 0, bytes.length, offset);
      offset += bytes.length + hole;
      ftruncateSync(fd, offset);
    }
  } finally {
    closeSync(fd);
  }
  const model = await loadModelFile(file, "large.pipe-onnx");
  const rss = process.memoryUsage().rss;
  const preview = await model.previewFusion("TransposeTranspose", undefined, [
    { pipeline: "prefill" },
  ]);
  assert.equal(preview.matches.length, 0);
  assert.ok(process.memoryUsage().rss - rss < 64 * 1024 * 1024);
  assert.equal(
    preview.model.graph(false, [{ pipeline: "prefill" }]).nodes[0].parameters[0]
      .storage.external,
    false,
  );
});

function encodedModel({
  external,
  logical = true,
  structured = false,
  logicalType,
  rawData,
  layout: suppliedLayout,
} = {}) {
  const scale = Buffer.alloc(4);
  scale.writeFloatLE(0.5);
  const layout =
    suppliedLayout ??
    (structured
      ? bytesField(
          2,
          bytesField(
            3,
            Buffer.concat([
              bytesField(
                1,
                Buffer.concat([bytesField(1, "code"), varintField(2, 3)]),
              ),
              varintField(2, 8),
            ]),
          ),
        )
      : bytesField(
          1,
          Buffer.concat([
            varintField(1, 26), // UINT2
            bytesField(
              2,
              Buffer.concat([varintField(2, 1), bytesField(9, scale)]),
            ),
          ]),
        ));
  const type =
    logicalType ??
    bytesField(
      1,
      Buffer.concat([
        varintField(1, 1),
        bytesField(2, bytesField(1, varintField(1, 8))),
      ]),
    );
  const payload = external
    ? Buffer.concat([
        ...Object.entries({ location: external, offset: "1", length: "2" }).map(
          ([key, value]) =>
            bytesField(
              5,
              Buffer.concat([bytesField(1, key), bytesField(2, value)]),
            ),
        ),
        varintField(6, 1),
      ])
    : bytesField(
        4,
        rawData ?? Buffer.from(structured ? [0x88, 0xc6, 0xfa] : [0xe4, 0xe4]),
      );
  const value = Buffer.concat([
    layout,
    ...(logical ? [bytesField(3, type)] : []),
    payload,
    bytesField(7, "weight"),
  ]);
  return Buffer.concat([
    varintField(1, 10),
    bytesField(8, Buffer.concat([bytesField(1, "example"), varintField(2, 1)])),
    bytesField(
      7,
      Buffer.concat([
        bytesField(
          1,
          Buffer.concat([
            bytesField(1, "weight"),
            bytesField(2, "y"),
            bytesField(4, "Inspect"),
            bytesField(7, "example"),
          ]),
        ),
        bytesField(1000, bytesField(1, value)),
        bytesField(
          12,
          Buffer.concat([bytesField(1, "y"), bytesField(2, type)]),
        ),
      ]),
    ),
  ]);
}

test("displays opaque and structured ports, resolving model-scoped struct types", async () => {
  const opaque = bytesField(
    7,
    Buffer.concat([bytesField(1, "example"), bytesField(2, "Handle")]),
  );
  const declaration = Buffer.concat([
    bytesField(
      2,
      bytesField(
        1,
        Buffer.concat([bytesField(1, "handle"), bytesField(2, opaque)]),
      ),
    ),
    bytesField(7, "Record"),
    varintField(10, 7),
  ]);
  const bytes = Buffer.concat([
    varintField(1, 10),
    bytesField(1000, declaration),
    bytesField(
      7,
      Buffer.concat([
        bytesField(
          11,
          Buffer.concat([bytesField(1, "opaque"), bytesField(2, opaque)]),
        ),
        bytesField(
          11,
          Buffer.concat([
            bytesField(1, "record"),
            bytesField(2, bytesField(1000, varintField(4, 7))),
          ]),
        ),
      ]),
    ),
  ]);
  const model = loadModel(bytes, "types.onnx");
  const tensors = model.graph().tensors;
  assert.match(tensors[0].type, /^OPAQUE .*example.*Handle/);
  assert.match(tensors[1].type, /^STRUCT .*handle.*Record/);
  for (const tensor of tensors) assert.equal(tensor.shape, undefined);
  assert.deepEqual(
    loadModel(await model.serialize(), "types.onnx").graph(),
    model.graph(),
  );
});

test("reuses model-scoped struct declarations for repeated and missing references", () => {
  const reference = (id) => varintField(4, id);
  const logicalType = (id) => bytesField(1000, reference(id));
  const declaration = (id, name) =>
    bytesField(1000, Buffer.concat([bytesField(7, name), varintField(10, id)]));
  const snapshots = [];
  for (const name of ["FirstModel", "SecondModel"]) {
    const ids = [7, 99, 7, 99, 7];
    const model = loadModel(
      Buffer.concat([
        varintField(1, 10),
        ...Array.from({ length: 64 }, (_, i) => declaration(i + 100, "Unused")),
        declaration(7, name),
        declaration(7, "Duplicate"),
        bytesField(
          7,
          Buffer.concat([
            ...ids.map((id, index) =>
              bytesField(
                11,
                Buffer.concat([
                  bytesField(1, `input${index}`),
                  bytesField(2, logicalType(id)),
                ]),
              ),
            ),
            bytesField(
              1,
              Buffer.concat([
                ...ids.map((_, index) => bytesField(1, `weight${index}`)),
                bytesField(4, "Inspect"),
              ]),
            ),
            ...ids.map((id, index) =>
              bytesField(
                1000,
                bytesField(
                  1,
                  Buffer.concat([
                    bytesField(2, reference(id)),
                    bytesField(3, logicalType(id)),
                    bytesField(7, `weight${index}`),
                  ]),
                ),
              ),
            ),
          ]),
        ),
      ]),
      "references",
    );
    const graph = model.graph();
    snapshots.push({ model, graph });
    for (const [index, id] of ids.entries()) {
      const type = graph.tensors.find((v) => v.name === `input${index}`).type;
      const parameter = graph.nodes[0].parameters[index];
      assert.equal(parameter.type, type);
      assert.equal(parameter.encoding, type);
      if (id === 7) {
        assert.match(
          type,
          new RegExp(`^STRUCT .*name: "${name}".*type_id: 7`, "s"),
        );
        assert.doesNotMatch(type, /Duplicate|Unused/);
        assert.ok(
          parameter.encodingDetails.entries.some(
            ({ key, value }) => key === "Name" && value === name,
          ),
        );
      } else {
        assert.match(type, /^STRUCT .*type_ref: 99/s);
        assert.doesNotMatch(type, /type_id/);
        assert.ok(
          parameter.encodingDetails.entries.some(
            ({ key, value }) =>
              key === "Reference" && value === "Declaration not found.",
          ),
        );
      }
    }
    assert.equal(graph.tensors[0].type, graph.tensors[2].type);
  }
  for (const { model, graph } of snapshots)
    assert.deepEqual(model.graph(), graph);
});

test("keeps recursive struct references bounded when resolving declarations", () => {
  const reference = bytesField(1000, varintField(4, 7));
  const model = loadModel(
    Buffer.concat([
      varintField(1, 10),
      bytesField(
        1000,
        Buffer.concat([
          bytesField(
            2,
            bytesField(
              1,
              Buffer.concat([bytesField(1, "self"), bytesField(2, reference)]),
            ),
          ),
          bytesField(7, "Recursive"),
          varintField(10, 7),
        ]),
      ),
      bytesField(
        7,
        bytesField(
          11,
          Buffer.concat([bytesField(1, "record"), bytesField(2, reference)]),
        ),
      ),
    ]),
    "recursive",
  );
  const { type } = model.graph().tensors[0];
  assert.match(type, /^STRUCT .*self.*type_ref: 7.*Recursive.*type_id: 7/s);
  // Preview() in native/tensor_preview.h limits the body, excluding this prefix.
  const maxPreviewLength = 4096;
  assert.ok(type.length <= "STRUCT ".length + maxPreviewLength);
});

test("truncates long opaque type previews with an ellipsis", () => {
  const opaque = bytesField(
    7,
    Buffer.concat([bytesField(1, "example"), bytesField(2, "x".repeat(8192))]),
  );
  const model = loadModel(
    Buffer.concat([
      varintField(1, 10),
      bytesField(
        7,
        bytesField(
          11,
          Buffer.concat([bytesField(1, "handle"), bytesField(2, opaque)]),
        ),
      ),
    ]),
    "long-opaque-type.onnx",
  );
  const { type } = model.graph().tensors[0];
  assert.match(type, /^OPAQUE .*example.*x+\.{3}$/);
  assert.equal(type.length, "OPAQUE ".length + 4096);
});

for (const bits of [4, 8]) {
  test(`inspects and round-trips the ${bits}-bit quantized example`, async (t) => {
    const file = path.resolve(
      __dirname,
      `../examples/quantized-${bits}bit.onnx`,
    );
    const directory = mkdtempSync(path.join(tmpdir(), "encoded-model-"));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const layout = layoutTensors(readFileSync(file));
    assert.ok(layout.length > 0);
    for (const model of [
      loadModel(readFileSync(file), file),
      await loadModelFile(file, file),
    ]) {
      const graph = model.graph();
      assert.equal(graph.initializerCount, 1);
      assert.deepEqual(graph.inputs, ["x"]);
      const [parameter] = graph.nodes[0].parameters;
      assert.equal(parameter.name, "weight");
      assert.equal(parameter.type, "FLOAT");
      assert.deepEqual(parameter.shape, ["8", "4"]);
      assert.deepEqual(parameter.storage, { external: false, location: null });
      assert.match(
        parameter.encoding,
        new RegExp(`^STRUCT .*quantization.v1/int${bits}`),
      );
      assert.ok(parameter.encoding.length < 4104);
      assert.deepEqual(parameter.typeDetails, {
        kind: "FLOAT",
        entries: [{ key: "Type", value: "FLOAT", shape: "[8, 4]" }],
      });
      const details = Object.fromEntries(
        parameter.encodingDetails.entries.map(({ key, value }) => [key, value]),
      );
      assert.equal(details.Name, `onnx_light.quantization.v1/int${bits}`);
      assert.equal(details["blocks.run_0.Length"], "1");
      assert.equal(
        details["blocks.run_0.Element [0].parameters"],
        "Constant INT64",
      );
      const data = Object.fromEntries(
        parameter.encodingDetails.entries.map(({ key, data }) => [key, data]),
      );
      assert.equal(
        data["blocks.run_0.Element [0].parameters"],
        `[32, 0, ${bits}, 1, 1, 0, 1, 0, 10]`,
      );
      assert.equal(data["blocks.run_0.Element [0].scale"], "[1]");
      assert.equal(data["blocks.run_0.Element [0].zero_point"], "[0]");
      assert.equal(data["blocks.run_0.Element [0].offset"], "[0]");
      assert.equal(data.permutation, undefined);
      assert.equal(
        data["blocks.run_0.Element [0].codes"],
        bits === 4
          ? "[255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 16, 17, 17] ... (first 15 of 16 elements)"
          : "[255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0] ... (first 15 of 32 elements)",
      );
      assert.equal(details["blocks.run_0.Element [0].codes"], "UINT8");
      assert.equal(
        parameter.encodingDetails.entries.find(
          ({ key }) => key === "blocks.run_0.Element [0].codes",
        ).shape,
        `[${bits * 4}]`,
      );
      assert.equal(
        parameter.encodingDetails.entries.some(
          ({ key }) => key === "Shape" || key.endsWith(".Shape"),
        ),
        false,
      );
      assert.equal(
        parameter.encodingDetails.entries.filter(({ key }) => key === "blocks")
          .length,
        1,
      );
      for (const entry of parameter.encodingDetails.entries) {
        if (entry.shape === "[0]") assert.equal(entry.data, undefined);
      }
      assert.equal(parameter.value, undefined);
      assert.deepEqual(model.externalDataLocations(), []);
      assert.equal(
        model.metadata().values.find((v) => v.name === "weight").constant,
        true,
      );
      const saved = await model.serialize();
      assert.deepEqual(loadModel(saved, "saved").graph(), graph);
      assert.deepEqual(layoutTensors(saved), layout);
      const split = await model.serializeFiles(1024, "weights");
      assert.deepEqual(layoutTensors(split.model), layout);
      writeFileSync(path.join(directory, "split.onnx"), split.model);
      for (const weight of split.weights)
        writeFileSync(path.join(directory, weight.name), weight.bytes);
      const reloaded = await loadModelFile(
        path.join(directory, "split.onnx"),
        file,
      );
      const reused = await reloaded.serializeFiles(
        1024,
        "reused",
        path.join(directory, "split.onnx"),
        true,
      );
      assert.deepEqual(layoutTensors(reused.model), layout);
      assert.deepEqual(reused.weights, []);
      assert.deepEqual(
        loadModel(await reloaded.serialize(), "saved").graph(),
        graph,
      );
      assert.deepEqual(
        model.graph(true).tensors.find((v) => v.name === "decoded"),
        {
          name: "decoded",
          type: "FLOAT",
          shape: ["8", "4"],
        },
      );
    }
  });
}

test("shows affine and shape-less bit-packed encoded initializers", async () => {
  const affine = loadModel(encodedModel(), "affine");
  const [parameter] = affine.graph().nodes[0].parameters;
  assert.match(parameter.encoding, /^AFFINE .*storage_type: 26.*scale:/);
  assert.deepEqual(parameter.encodingDetails, {
    kind: "AFFINE",
    entries: [
      { key: "Storage type", value: "INT2" },
      { key: "Scale", value: "Constant FLOAT", shape: "[]", data: "[0.5]" },
      { key: "Codes", value: "INT2", data: "[0, 1, -2, -1, 0, 1, -2, -1]" },
    ],
  });
  assert.deepEqual(parameter.shape, ["8"]);
  assert.equal(parameter.value, undefined);
  const structured = loadModel(
    encodedModel({ structured: true, logical: false }),
    "packed",
  );
  const [packed] = structured.graph().nodes[0].parameters;
  assert.equal(packed.type, "ENCODED");
  assert.equal(packed.shape, null);
  assert.match(packed.encoding, /^STRUCT .*bit_width: 3/);
  assert.deepEqual(packed.encodingDetails, {
    kind: "STRUCT",
    entries: [
      {
        key: "Payload preview",
        value: "First record of 1; stored fields, not dequantized weights.",
      },
      { key: "Layout", value: "Bit packing" },
      { key: "Groups", value: "8", parent: 1 },
      {
        key: "code",
        value: "3 bits",
        parent: 1,
        data: "[0, 1, 2, 3, 4, 5, 6, 7]",
      },
    ],
  });
  assert.deepEqual(
    loadModel(await structured.serialize(), "packed").graph(),
    structured.graph(),
  );
});

test("previews physical arrays and unaligned fields without losing subsequent offsets", () => {
  const tensor = (type, dims = []) =>
    bytesField(
      1,
      Buffer.concat([
        varintField(1, type),
        bytesField(
          2,
          Buffer.concat(
            dims.map((size) => bytesField(1, varintField(1, size))),
          ),
        ),
      ]),
    );
  const structure = (fields) =>
    bytesField(
      2,
      Buffer.concat(
        fields.map(([name, type]) =>
          bytesField(
            1,
            Buffer.concat([bytesField(1, name), bytesField(2, type)]),
          ),
        ),
      ),
    );
  const inspect = (fields, rawData) =>
    loadModel(
      encodedModel({
        layout: bytesField(2, structure(fields)),
        rawData,
      }),
      "physical-fields",
    ).graph().nodes[0].parameters[0].encodingDetails.entries;
  const array = bytesField(
    1000,
    bytesField(
      1,
      Buffer.concat([bytesField(1, tensor(2, [2])), varintField(2, 10)]),
    ),
  );
  const payload = Buffer.alloc(28);
  for (let index = 0; index < 20; ++index) payload[index] = index;
  payload.writeBigInt64LE(9007199254740993n, 20);
  const fields = [
    ["empty", tensor(2, [0])],
    ["emptyMatrix", tensor(2, [2, 0, 3])],
    ["items", array],
    ["after", tensor(7)],
  ];
  const rows = inspect(fields, payload);
  for (const [key, shape] of [
    ["empty", "[0]"],
    ["emptyMatrix", "[2, 0, 3]"],
  ]) {
    const entry = rows.find((entry) => entry.key === key);
    assert.equal(entry.shape, shape);
    assert.equal(entry.data, undefined);
  }
  assert.equal(
    rows.find(({ key }) => key === "items.Element [0]").data,
    "[0, 1]",
  );
  assert.equal(
    rows.find(({ key }) => key === "items.Element [7]").data,
    "[14, 15]",
  );
  assert.equal(
    rows.some(({ key }) => key === "items.Element [8]"),
    false,
  );
  assert.ok(
    rows.some(({ value }) => /first 8 of 10 array elements/.test(value)),
  );
  assert.equal(
    rows.find(({ key }) => key === "after").data,
    "[9007199254740993]",
  );
  assert.match(
    inspect(fields, Buffer.concat([payload, payload]))[0].value,
    /First record of 2/,
  );

  const packing = bytesField(
    1000,
    bytesField(
      3,
      Buffer.concat([
        bytesField(
          1,
          Buffer.concat([bytesField(1, "code"), varintField(2, 3)]),
        ),
        varintField(2, 2),
      ]),
    ),
  );
  const packed = Buffer.alloc(4);
  packed.writeUInt32LE(
    Number(
      2n |
        (BigInt.asUintN(16, -12345n) << 2n) |
        (5n << 18n) |
        (2n << 21n) |
        (77n << 24n),
    ),
  );
  const unaligned = inspect(
    [
      ["prefix", tensor(25)],
      ["middle", tensor(5)],
      ["packed", packing],
      ["after", tensor(2)],
    ],
    packed,
  );
  assert.equal(unaligned.find(({ key }) => key === "prefix").data, "[2]");
  assert.equal(unaligned.find(({ key }) => key === "middle").data, "[-12345]");
  assert.equal(
    unaligned.find(({ key }) => key === "packed.code").data,
    "[5, 2]",
  );
  assert.equal(unaligned.find(({ key }) => key === "after").data, "[77]");

  let nested = tensor(2);
  for (let depth = 0; depth < 10; ++depth)
    nested = bytesField(
      1000,
      bytesField(1, Buffer.concat([bytesField(1, nested), varintField(2, 1)])),
    );
  const deep = inspect(
    [
      ["nested", nested],
      ["after", tensor(2)],
    ],
    Buffer.from([7, 99]),
  );
  assert.ok(deep.some(({ value }) => /Maximum type nesting depth/.test(value)));
  assert.equal(deep.find(({ key }) => key === "after").data, "[99]");
  const large = inspect(
    [
      ["values", tensor(2, [32])],
      ["after", tensor(2)],
    ],
    Buffer.from([...Array.from({ length: 32 }, (_, index) => index), 77]),
  );
  assert.match(
    large.find(({ key }) => key === "values").data,
    /first 15 of 32 elements/,
  );
  assert.equal(large.find(({ key }) => key === "after").data, "[77]");
});

test("encoded physical previews report external, truncated and invalid layouts explicitly", () => {
  for (const [bytes, reason] of [
    [
      encodedModel({
        structured: true,
        logical: false,
        external: "missing.bin",
      }),
      /External payload/,
    ],
    [
      encodedModel({
        structured: true,
        logical: false,
        rawData: Buffer.from([0, 1]),
      }),
      /record size/,
    ],
    [
      encodedModel({
        structured: true,
        logical: false,
        rawData: Buffer.alloc(0),
      }),
      /empty/,
    ],
    [
      Buffer.concat([
        encodedModel({ structured: true, logical: false }),
        bytesField(1000, bytesField(7, "Invalid declaration")),
      ]),
      /type_id|declaration/,
    ],
  ]) {
    const entries = loadModel(bytes, "unavailable-fields").graph().nodes[0]
      .parameters[0].encodingDetails.entries;
    assert.match(
      entries.find(({ key }) => key === "Payload preview").value,
      reason,
    );
    assert.match(
      entries.find(({ key }) => key === "code").data,
      /Unavailable:/,
    );
  }
});

test("keeps encoded type tables bounded for recursive references and large layouts", () => {
  const reference = bytesField(1000, varintField(4, 7));
  const recursive = loadModel(
    Buffer.concat([
      encodedModel({ logicalType: reference }),
      bytesField(
        1000,
        Buffer.concat([
          bytesField(
            2,
            bytesField(
              1,
              Buffer.concat([bytesField(1, "self"), bytesField(2, reference)]),
            ),
          ),
          varintField(10, 7),
        ]),
      ),
    ]),
    "recursive-encoded",
  ).graph().nodes[0].parameters[0].typeDetails;
  assert.ok(
    recursive.entries.some(({ value }) => /Recursive reference/.test(value)),
  );
  assert.ok(recursive.entries.length < 20);
  const large = loadModel(
    encodedModel({
      logicalType: bytesField(
        1000,
        bytesField(
          3,
          Buffer.concat([
            ...Array.from({ length: 300 }, (_, index) =>
              bytesField(
                1,
                Buffer.concat([
                  bytesField(1, `component_${index}`),
                  varintField(2, 1),
                ]),
              ),
            ),
            varintField(2, 1),
          ]),
        ),
      ),
    }),
    "large-encoded",
  ).graph().nodes[0].parameters[0].typeDetails;
  assert.ok(large.entries.length < 300);
  assert.match(large.entries.at(-1).value, /Additional type fields omitted/);
  assert.equal(
    large.entries.some(({ key }) => key === "component_299"),
    false,
  );
});

test("keeps encoded parameter fields separate from common tensor metadata", () => {
  for (const options of [{}, { structured: true, logical: false }]) {
    const graph = loadModel(encodedModel(options), "encoded").graph();
    const [parameter] = graph.nodes[0].parameters;
    const tensor = graph.tensors.find((tensor) => tensor.name === "weight");
    const {
      storage,
      encoding,
      typeDetails,
      encodingDetails,
      distribution,
      ...metadata
    } = parameter;
    assert.notStrictEqual(parameter, tensor);
    assert.deepEqual(metadata, tensor);
    assert.deepEqual(storage, { external: false, location: null });
    assert.equal(typeof encoding, "string");
    assert.equal(Object.hasOwn(tensor, "storage"), false);
    assert.equal(Object.hasOwn(tensor, "encoding"), false);
    assert.equal(Object.hasOwn(tensor, "distribution"), false);
    parameter.type = "changed";
    assert.notEqual(tensor.type, parameter.type);
  }
});

test("lists and safely embeds external encoded payloads when saving", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "encoded-external-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "model.onnx");
  writeFileSync(file, encodedModel({ external: "codes.bin" }));
  writeFileSync(
    path.join(directory, "codes.bin"),
    Buffer.from([0, 0xe4, 0xe4]),
  );
  const model = await loadModelFile(file, "external");
  assert.deepEqual(model.externalDataLocations(), ["codes.bin"]);
  assert.deepEqual(model.graph().nodes[0].parameters[0].storage, {
    external: true,
    location: "codes.bin",
  });
  const bytes = await model.serialize();
  assert.ok(bytes.includes(bytesField(4, Buffer.from([0xe4, 0xe4]))));
  const embedded = loadModel(bytes, "embedded");
  assert.deepEqual(embedded.externalDataLocations(), []);
  assert.deepEqual(
    embedded.graph(),
    loadModel(encodedModel(), "embedded").graph(),
  );
  await assert.rejects(
    loadModel(encodedModel({ external: "codes.bin" }), "buffer").serialize(),
    /local source model path/,
  );
  await assert.rejects(
    loadModel(encodedModel({ external: "../codes.bin" }), "unsafe").serialize(
      undefined,
      file,
    ),
    /safe relative path/,
  );
  writeFileSync(path.join(directory, "codes.bin"), Buffer.from([0]));
  await assert.rejects(model.serialize(), /length exceeds/);
});

test("retains inline encoded payloads across the tensor omission threshold", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "encoded-inline-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  for (const size of [255, 256, 1024]) {
    const rawData = Buffer.alloc(size, 0xe4);
    const logicalType = bytesField(
      1,
      Buffer.concat([
        varintField(1, 1),
        bytesField(2, bytesField(1, varintField(1, size * 4))),
      ]),
    );
    const bytes = encodedModel({ rawData, logicalType });
    const file = path.join(directory, `inline-${size}.onnx`);
    writeFileSync(file, bytes);
    const model = await loadModelFile(file, "inline");
    assert.deepEqual(model.graph(), loadModel(bytes, "inline").graph());
    assert.deepEqual(model.graph().nodes[0].parameters[0].storage, {
      external: false,
      location: null,
    });
    assert.deepEqual(model.externalDataLocations(), []);
    rmSync(file);
    const saved = await model.serialize();
    assert.ok(saved.includes(bytesField(4, rawData)));
    assert.deepEqual(loadModel(saved, "inline").graph(), model.graph());
  }
});

test("resolves model-scoped logical types of encoded initializers", () => {
  const declaration = Buffer.concat([
    bytesField(
      2,
      bytesField(
        1,
        Buffer.concat([
          bytesField(1, "handle"),
          bytesField(2, bytesField(7, bytesField(2, "Handle"))),
        ]),
      ),
    ),
    bytesField(7, "Record"),
    varintField(10, 7),
  ]);
  const model = loadModel(
    Buffer.concat([
      encodedModel({ logicalType: bytesField(1000, varintField(4, 7)) }),
      bytesField(1000, declaration),
    ]),
    "encoded-record",
  );
  const graph = model.graph();
  const [parameter] = graph.nodes[0].parameters;
  const tensor = graph.tensors.find((tensor) => tensor.name === "weight");
  assert.match(parameter.type, /^STRUCT .*handle.*Record/);
  const {
    storage,
    encoding,
    typeDetails,
    encodingDetails,
    distribution,
    ...metadata
  } = parameter;
  assert.deepEqual(metadata, tensor);
  assert.equal(typeDetails.kind, "STRUCT");
  assert.ok(
    typeDetails.entries.some(
      ({ key, value }) => key === "handle.Name" && value === "Handle",
    ),
  );
});

test("fusion embeds external encoded payloads and requires a safe local source", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "encoded-fusion-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "model.onnx");
  const bytes = encodedModel({ external: "codes.bin" });
  writeFileSync(file, bytes);
  writeFileSync(
    path.join(directory, "codes.bin"),
    Buffer.from([0, 0xe4, 0xe4]),
  );
  await assert.rejects(
    loadModel(bytes, "buffer").previewFusion("TransposeTranspose"),
    /local source path/,
  );
  const model = await loadModelFile(file, "external");
  const preview = await model.previewFusion("TransposeTranspose");
  assert.deepEqual(preview.model.externalDataLocations(), []);
  assert.deepEqual(
    loadModel(await preview.model.serialize(), "embedded").graph(),
    loadModel(encodedModel(), "embedded").graph(),
  );
  writeFileSync(path.join(directory, "codes.bin"), Buffer.from([0]));
  await assert.rejects(
    model.previewFusion("TransposeTranspose"),
    /length exceeds/,
  );
});

function matmulWithWeight(dataField, data = Buffer.alloc(256)) {
  const dimension = (size) =>
    bytesField(
      1,
      typeof size === "string" ? bytesField(2, size) : varintField(1, size),
    );
  const valueInfo = (name) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(2, Buffer.concat([dimension("N"), dimension(8)])),
          ]),
        ),
      ),
    ]);
  const weight = Buffer.concat([
    varintField(1, 8),
    varintField(1, 8),
    varintField(2, 1),
    bytesField(8, "weight"),
    bytesField(dataField, data),
  ]);
  const node = Buffer.concat([
    bytesField(1, "x"),
    bytesField(1, "weight"),
    bytesField(2, "y"),
    bytesField(4, "MatMul"),
  ]);
  const graph = Buffer.concat([
    bytesField(1, node),
    bytesField(2, "analysis after loading"),
    bytesField(5, weight),
    bytesField(11, valueInfo("x")),
    bytesField(12, valueInfo("y")),
  ]);
  return Buffer.concat([
    varintField(1, 8),
    bytesField(8, varintField(2, 13)),
    bytesField(7, graph),
  ]);
}

function encryptModelBytes(bytes, password, version) {
  const magic = Buffer.from(`ONNXCRY${version}`);
  const salt = Buffer.alloc(16, 17);
  const nonce = Buffer.alloc(version === 1 ? 16 : 12, 23);
  const key = pbkdf2Sync(password, salt, 100000, 32, "sha256");
  const algorithm = ["aes-256-cbc", "chacha20-poly1305", "aes-256-gcm"][
    version - 1
  ];
  const cipher = createCipheriv(algorithm, key, nonce, { authTagLength: 16 });
  const header = Buffer.concat([magic, salt, nonce]);
  if (version === 3) cipher.setAAD(header);
  const payload = Buffer.concat([cipher.update(bytes), cipher.final()]);
  return Buffer.concat([
    header,
    ...(version === 1 ? [] : [cipher.getAuthTag()]),
    payload,
  ]);
}

test("loads all three encrypted ModelProto formats from buffers and files", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-crypt-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const password = "model round-trip passphrase";
  const bytes = Buffer.concat([
    modelBytes("inference.onnx"),
    bytesField(6, "model documentation ".repeat(110000)),
  ]);
  const expected = loadModel(bytes, "inference.onnx").graph(true);
  for (const version of [1, 2, 3]) {
    const encrypted = encryptModelBytes(bytes, password, version);
    assert.equal(isEncryptedModel(encrypted), true);
    const file = path.join(directory, `模型-${version}.onnx.enc`);
    writeFileSync(file, encrypted);
    for (const model of [
      loadModel(encrypted, "inference.onnx", password),
      await loadModelFile(file, "inference.onnx", password),
    ]) {
      assert.deepEqual(model.graph(true), expected);
      assert.deepEqual(
        loadModel(await model.serialize(), "inference.onnx").graph(),
        expected,
      );
    }
    assert.throws(() => loadModel(encrypted, "encrypted", "wrong password"));
    await assert.rejects(loadModelFile(file, "encrypted", "wrong password"));
    if (version !== 1) {
      const corrupted = Buffer.from(encrypted);
      corrupted[corrupted.length - 1] ^= 1;
      assert.throws(() => loadModel(corrupted, "corrupted", password));
    }
  }
});

test("does not disclose decrypted bytes in inspection or parser diagnostics", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-private-errors-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const marker = "LEAKME42";
  const invalid = Buffer.concat([varint(807), Buffer.from(marker)]);
  const password = "malformed input password";
  for (const version of [1, 2, 3]) {
    for (const malformed of [
      Buffer.concat([varintField(1, 8), bytesField(7, invalid)]),
      Buffer.concat([varintField(1, 8), invalid]),
    ]) {
      const encrypted = encryptModelBytes(malformed, password, version);
      const file = path.join(directory, `invalid-${version}.onnx.enc`);
      writeFileSync(file, encrypted);
      const safeError = (error) => {
        assert.equal(
          error.message,
          "Could not decode the decrypted ONNX model.",
        );
        assert.equal(error.stack.includes(marker), false);
        return true;
      };
      assert.throws(() => loadModel(encrypted, "invalid", password), safeError);
      await assert.rejects(loadModelFile(file, "invalid", password), safeError);
    }
  }
});

test("enumerates external sources in nested graphs, sparse tensors and function defaults without loading them", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-external-sources-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const tensor = (location, type = 1) =>
    Buffer.concat([
      varintField(1, 1),
      varintField(2, type),
      bytesField(8, location),
      ...["ignored.bin", location].map((value) =>
        bytesField(
          13,
          Buffer.concat([bytesField(1, "location"), bytesField(2, value)]),
        ),
      ),
      varintField(14, 1),
    ]);
  const graph = Buffer.concat([
    bytesField(5, tensor("dense.bin")),
    bytesField(
      15,
      Buffer.concat([
        bytesField(1, tensor("values.bin")),
        bytesField(2, tensor("indices.bin", 7)),
        varintField(3, 1),
      ]),
    ),
    bytesField(
      1,
      Buffer.concat([
        bytesField(4, "Inspect"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "body"),
            bytesField(6, bytesField(5, tensor("nested.bin"))),
            varintField(20, 5),
          ]),
        ),
      ]),
    ),
  ]);
  const bytes = Buffer.concat([
    varintField(1, 8),
    bytesField(7, graph),
    bytesField(
      25,
      Buffer.concat([
        bytesField(1, "FunctionWithDefault"),
        bytesField(10, "example"),
        bytesField(
          11,
          Buffer.concat([
            bytesField(1, "weight"),
            bytesField(5, tensor("function.bin")),
            varintField(20, 4),
          ]),
        ),
      ]),
    ),
  ]);
  const file = path.join(directory, "source.onnx");
  writeFileSync(file, bytes);
  for (const model of [
    loadModel(bytes, "source"),
    await loadModelFile(file, "source"),
  ])
    assert.deepEqual(model.externalDataLocations(), [
      "dense.bin",
      "function.bin",
      "indices.bin",
      "nested.bin",
      "values.bin",
    ]);
});

test("inspects models with training_info but rejects every export before unsupported fields are lost", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-training-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const training = bytesField(
    20,
    Buffer.concat([
      bytesField(1, bytesField(2, "initialization graph")),
      bytesField(2, bytesField(2, "training algorithm")),
    ]),
  );
  const original = Buffer.concat([modelBytes("relu.onnx"), training]);
  for (const version of [0, 1, 2, 3]) {
    const password = version ? "training password" : undefined;
    const bytes = version
      ? encryptModelBytes(original, password, version)
      : original;
    const file = path.join(directory, `training-${version}.onnx`);
    writeFileSync(file, bytes);
    for (const model of [
      loadModel(bytes, "training", password),
      await loadModelFile(file, "training", password),
    ]) {
      assert.equal(model.graph().nodes[0].opType, "Relu");
      await assert.rejects(model.serialize(), /training_info.*not supported/);
      await assert.rejects(
        model.serialize("export password"),
        /training_info.*not supported/,
      );
      await assert.rejects(
        model.serializeFiles(1024, "weights"),
        /training_info.*not supported/,
      );
    }
    assert.deepEqual(readFileSync(file), bytes);
  }

  const statisticsFile = path.join(directory, "training-statistics.onnx");
  writeFileSync(
    statisticsFile,
    Buffer.concat([matmulWithWeight(9, Buffer.alloc(256, 63)), training]),
  );
  const statisticsModel = await loadModelFile(
    statisticsFile,
    "training-statistics.onnx",
  );
  assert.equal((await statisticsModel.tensorStatistics("weight")).count, "64");
});

test("saves complete streamed weights, inferred shapes and authenticated encrypted copies", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-save-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  for (const field of [4, 9]) {
    const data = Buffer.alloc(256, 63);
    const bytes = matmulWithWeight(field, data);
    const file = path.join(directory, `weights-${field}.onnx`);
    writeFileSync(file, bytes);
    const streamed = await loadModelFile(file, "weights.onnx");
    const complete = loadModel(bytes, "weights.onnx");
    streamed.graph(true);
    complete.graph(true);
    const expected = Buffer.from(await complete.serialize());
    assert.equal(expected.includes(data), true);
    assert.deepEqual(Buffer.from(await streamed.serialize()), expected);
    const password = "export passphrase";
    const encrypted = Buffer.from(await streamed.serialize(password));
    assert.equal(encrypted.subarray(0, 8).toString(), "ONNXCRY3");
    const decipher = createDecipheriv(
      "aes-256-gcm",
      pbkdf2Sync(password, encrypted.subarray(8, 24), 100000, 32, "sha256"),
      encrypted.subarray(24, 36),
    );
    decipher.setAAD(encrypted.subarray(0, 36));
    decipher.setAuthTag(encrypted.subarray(36, 52));
    assert.deepEqual(
      Buffer.concat([
        decipher.update(encrypted.subarray(52)),
        decipher.final(),
      ]),
      expected,
    );
    assert.deepEqual(
      loadModel(encrypted, "weights.onnx", password).graph(),
      complete.graph(),
    );
    assert.notDeepEqual(
      Buffer.from(await streamed.serialize(password)),
      encrypted,
    );
    assert.deepEqual(readFileSync(file), bytes);
    const moved = path.join(directory, `moved-${field}.onnx`);
    renameSync(file, moved);
    assert.deepEqual(
      Buffer.from(await streamed.serialize(undefined, moved)),
      expected,
    );
    writeFileSync(moved, Buffer.concat([bytes, Buffer.from([0])]));
    await assert.rejects(
      streamed.serialize(undefined, moved),
      /source model changed/,
    );
  }
  const external = loadModel(
    modelBytes("initializers.onnx"),
    "initializers.onnx",
  );
  await assert.rejects(
    external.serialize(),
    /External weights require a local source model path/,
  );
});

test("ORT-format serialization restores streamed and external weights without mutating the retained model", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "viewer-ort-weights-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const payload = Buffer.alloc(256);
  for (let offset = 0; offset < payload.length; offset += 4)
    payload.writeFloatLE(1, offset);
  for (const field of [4, 9]) {
    const bytes = matmulWithWeight(field, payload);
    const complete = loadModel(bytes, "weights.onnx");
    const source = path.join(directory, `source-${field}.onnx`);
    writeFileSync(source, bytes);
    const streamed = await loadModelFile(source, "weights.onnx");
    const before = streamed.graph();
    const expected = Buffer.from(
      await complete.serialize(undefined, undefined, false, "ort"),
    );
    assert.equal(expected.subarray(4, 8).toString(), "ORTM");
    assert.deepEqual(
      Buffer.from(await streamed.serialize(undefined, undefined, false, "ort")),
      expected,
    );
    assert.deepEqual(streamed.graph(), before);
    assert.deepEqual(readFileSync(source), bytes);
    const split = await complete.serializeFiles(1024, `weights-${field}`);
    const externalFile = path.join(directory, `external-${field}.onnx`);
    writeFileSync(externalFile, split.model);
    for (const weight of split.weights)
      writeFileSync(path.join(directory, weight.name), weight.bytes);
    assert.ok(split.weights.length > 0);
    const external = await loadModelFile(externalFile, "external.onnx");
    const ortFile = path.join(directory, `model-${field}.ort`);
    const ortBytes = Buffer.from(
      await external.serialize(undefined, undefined, false, "ort"),
    );
    assert.deepEqual(ortBytes, expected);
    writeFileSync(ortFile, ortBytes);
    for (const restored of [
      loadModel(ortBytes, "renamed.onnx"),
      await loadModelFile(ortFile, "model.ort"),
    ]) {
      assert.equal(restored.graph().nodes[0].opType, "MatMul");
      assert.equal((await restored.tensorStatistics("weight")).mean, 1);
      const plain = loadModel(await restored.serialize(), "restored.onnx");
      assert.equal((await plain.tensorStatistics("weight")).mean, 1);
      writeFileSync(
        ortFile,
        await restored.serialize(undefined, undefined, false, "ort"),
      );
    }
  }
  const relu = loadModel(modelBytes("relu.onnx"), "relu");
  assert.throws(
    () => relu.serialize(undefined, undefined, false, "invalid"),
    /serialization format/,
  );
  assert.throws(
    () => relu.serialize("secret", undefined, false, "ort"),
    /encryption/,
  );
});

test("selection FunctionPatterns retain exports and catalog across repeated matches, undo and optimize", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = loadModel(modelBytes("fusion.onnx"), "selection");
  const original = source.graph();
  const originalBytes = Buffer.from(await source.serialize());
  const definition = source.createFunctionPattern(
    [1, 0],
    "SelectedTransposePair",
  );
  assert.equal(definition.name, "SelectedTransposePair");
  assert.match(definition.text, /SelectedTransposePair/);
  assert.match(definition.text, /Transpose/);
  assert.equal(definition.replacement, definition.text);
  assert.match(definition.text, /opset_import: \["" : 13\]/);
  assert.match(definition.text, /^# A=x\n/);
  assert.match(definition.text, /SelectedTransposePair \(A\) => \(C\)/);
  assert.match(definition.text, /^\s+B = Transpose/m);
  assert.match(definition.text, /^\s+C = Transpose/m);
  assert.deepEqual(
    source.optimizationPatterns().find(({ name }) => name === definition.name),
    {
      name: definition.name,
      priority: 1,
      device: "Undefined",
      enabledByDefault: false,
      groups: ["Selection patterns", "all"],
      definition,
    },
  );
  assert.ok(
    !loadModel(modelBytes("fusion.onnx"), "independent")
      .fusionPatterns()
      .includes(definition.name),
  );
  const preview = await source.clone().previewFusion(definition.name);
  assert.deepEqual(
    preview.matches.map(({ nodes }) => [...nodes].sort()),
    [
      [0, 1],
      [2, 3],
    ],
  );
  for (const match of preview.matches) {
    assert.equal(match.replacement[0].opType, definition.name);
    assert.equal(
      (await source.explainFusion(definition.name, match.anchor)).status,
      "matched",
    );
  }
  const fused = await preview.model.applyFusion(
    definition.name,
    preview.matches.map(({ anchor }) => anchor),
  );
  fused.verify();
  const calls = fused.graph().nodes.filter(({ function: fn }) => fn);
  assert.equal(calls.length, 2);
  assert.equal(
    calls[0].function.path.at(-1).function,
    calls[1].function.path.at(-1).function,
  );
  assert.deepEqual(
    fused
      .graph(false, calls[0].function.path)
      .nodes.map(({ opType }) => opType),
    ["Transpose", "Transpose"],
  );
  assert.deepEqual(
    fused
      .graph(false, calls[0].function.path)
      .nodes.map(({ outputs }) => outputs),
    [["B"], ["C"]],
  );
  fused.createFunctionPattern(
    [fused.graph().nodes.length - 1],
    "SelectedMatMul",
  );
  const undone = fused.undoFusion();
  assert.deepEqual(undone.graph(), original);
  assert.ok(undone.fusionPatterns().includes("SelectedMatMul"));
  assert.deepEqual(
    undone.optimizationPatterns().find(({ name }) => name === definition.name)
      .definition,
    definition,
  );
  assert.equal(
    (await undone.previewFusion("SelectedMatMul")).matches.length,
    1,
  );
  const optimized = await source.optimize(["SelectedMatMul"], "Optimize");
  optimized.verify();
  assert.equal(
    optimized.graph().nodes.filter(({ opType }) => opType === "SelectedMatMul")
      .length,
    1,
  );
  const optimizedAfterFusion = await fused.optimize(
    ["SelectedMatMul"],
    "Optimize",
  );
  optimizedAfterFusion.verify();
  assert.equal(
    optimizedAfterFusion
      .graph()
      .nodes.filter(({ opType }) => opType === "SelectedMatMul").length,
    1,
  );
  const [optimizedPlan] = rewritingPlans(
    Buffer.from(
      await optimizedAfterFusion.serialize(undefined, undefined, true),
    ),
  );
  const optimizedReplay = loadModel(optimizedPlan.bytes, "optimized-replay");
  optimizedReplay.verify();
  const callsByName = (model) =>
    model
      .graph()
      .nodes.map(({ opType, domain, inputs, outputs, function: fn }) => ({
        opType,
        domain,
        inputs,
        outputs,
        function: fn?.name,
      }));
  assert.deepEqual(
    callsByName(optimizedReplay),
    callsByName(optimizedAfterFusion),
  );
  for (const fn of optimizedAfterFusion.graph().localFunctions) {
    const replayedFn = optimizedReplay
      .graph()
      .localFunctions.find(({ name }) => name === fn.name);
    assert.ok(replayedFn);
    assert.deepEqual(
      optimizedReplay.graph(false, replayedFn.path).nodes,
      optimizedAfterFusion.graph(false, fn.path).nodes,
    );
  }
  const loaded = loadModel(await fused.serialize(), "exported");
  loaded.verify();
  assert.deepEqual(loaded.graph(), fused.graph());
  assert.throws(
    () => loaded.createFunctionPattern([0], definition.name),
    /already exists: SelectedTransposePair.*function present in the loaded ONNX model/i,
  );
  const [plan] = rewritingPlans(
    Buffer.from(await fused.serialize(undefined, undefined, true)),
  );
  const replayed = loadModel(plan.bytes, "replayed");
  replayed.verify();
  assert.deepEqual(replayed.graph(), fused.graph());
  assert.deepEqual(Buffer.from(await source.serialize()), originalBytes);
});

test("updates existing model function bodies for every call, save and fusion replay", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "editable-functions");
  source.createFunctionPattern([0, 1], "TTPattern");
  const preview = await source.previewFusion("TTPattern");
  const fused = await preview.model.applyFusion(
    "TTPattern",
    preview.matches.map(({ anchor }) => anchor),
  );
  const [definition] = fused.modelFunctions();
  const text = definition.text.replaceAll("[1, 0]", "[0, 1]");
  const edited = fused.updateModelFunction(definition.functionIndex, text);
  const expectEdited = (model) => {
    const calls = model.graph().nodes.filter(({ function: fn }) => fn);
    assert.equal(calls.length, 2);
    for (const call of calls)
      for (const node of model.graph(false, call.function.path).nodes)
        assert.equal(
          node.attributes.find(({ name }) => name === "perm").value,
          "[0, 1]",
        );
  };
  expectEdited(edited);
  assert.equal(fused.modelFunctions()[0].text, definition.text);
  const saved = loadModel(await edited.serialize(), "saved");
  assert.equal(saved.modelFunctions()[0].text, text);
  expectEdited(saved);
  const savedAgain = saved.updateModelFunction(0, definition.text);
  assert.equal(savedAgain.modelFunctions()[0].text, definition.text);
  assert.equal(edited.fusionCount(), fused.fusionCount());
  assert.deepEqual(edited.undoFusion().graph(), source.graph());
  const queued = loadModel(
    await edited.serialize(undefined, undefined, true),
    "rewritings",
  );
  const [scenario] = queued.rewritingScenarios();
  const replayed = await queued.applyRewritingScenario(scenario.name, true);
  expectEdited(replayed);
  for (const [index, invalid] of [
    [-1, text],
    [0.5, text],
    [1, text],
    ["0", text],
    [0, undefined],
    [0, "not function syntax"],
    [0, text.replace("TTPattern (A)", "Renamed (A)")],
    [0, text.replace("TTPattern (A)", "TTPattern (A, Z)")],
    [0, text.replace(" (A)\n", " (missing)\n")],
  ]) {
    assert.throws(() => saved.updateModelFunction(index, invalid));
    assert.equal(saved.modelFunctions()[0].text, text);
  }
});

test("model function catalogs do not load unused external attributes and selected bodies load independently", async (t) => {
  const fn = (name, node) =>
    bytesField(
      25,
      Buffer.concat([
        bytesField(1, name),
        bytesField(4, "x"),
        bytesField(5, "y"),
        bytesField(7, node),
        bytesField(9, varintField(2, 13)),
        bytesField(10, "extra"),
      ]),
    );
  const external = Buffer.concat([
    bytesField(2, "y"),
    bytesField(4, "Constant"),
    bytesField(
      5,
      Buffer.concat([
        bytesField(1, "value"),
        bytesField(
          5,
          Buffer.concat([
            varintField(1, 128),
            varintField(2, 1),
            bytesField(
              13,
              Buffer.concat([
                bytesField(1, "location"),
                bytesField(2, "unavailable.bin"),
              ]),
            ),
            varintField(14, 1),
          ]),
        ),
        varintField(20, 4),
      ]),
    ),
  ]);
  const source = loadModel(
    Buffer.concat([
      modelBytes("relu.onnx"),
      fn("UnavailableConstant", external),
      fn(
        "HealthyFunction",
        Buffer.concat([
          bytesField(1, "x"),
          bytesField(2, "y"),
          bytesField(4, "Relu"),
        ]),
      ),
    ]),
    "unused-external.onnx",
  );
  const descriptors = source.modelFunctionDescriptors();
  assert.deepEqual(
    descriptors.map(({ functionIndex }) => functionIndex),
    [0, 1],
  );
  assert.equal(descriptors[0].text, undefined);
  assert.match(source.modelFunction(1).text, /Relu/);
  assert.throws(() => source.modelFunction(0), /local source path/);
  assert.throws(() => source.modelFunctions(), /local source path/);
  for (const index of [-1, 0.5, 2, "1", undefined])
    assert.throws(() => source.modelFunction(index), /function index/);

  const directory = mkdtempSync(path.join(tmpdir(), "viewer-lazy-functions-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const payload = Buffer.alloc(128 * 4);
  payload.writeFloatLE(0.25);
  const file = path.join(directory, "inline.onnx");
  writeFileSync(
    file,
    Buffer.concat([
      modelBytes("relu.onnx"),
      fn(
        "FirstFunction",
        Buffer.concat([
          bytesField(1, "x"),
          bytesField(2, "y"),
          bytesField(4, "Relu"),
        ]),
      ),
      fn(
        "InlineConstant",
        Buffer.concat([
          bytesField(2, "y"),
          bytesField(4, "Constant"),
          bytesField(
            5,
            Buffer.concat([
              bytesField(1, "value"),
              bytesField(
                5,
                Buffer.concat([
                  varintField(1, 128),
                  varintField(2, 1),
                  bytesField(9, payload),
                ]),
              ),
              varintField(20, 4),
            ]),
          ),
        ]),
      ),
    ]),
  );
  const loaded = await loadModelFile(file, "inline.onnx");
  assert.match(loaded.modelFunction(1).text, /\{0\.25,/);
  assert.match(loaded.modelFunction(0).text, /Relu/);
});

test("model function edits replace omitted Constant payloads without restoring the old bytes on save", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "viewer-function-constant-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const payload = Buffer.alloc(128 * 4);
  for (let i = 0; i < 128; ++i) payload.writeFloatLE(i + 0.25, i * 4);
  const tensor = Buffer.concat([
    varintField(1, 128),
    varintField(2, 1),
    bytesField(9, payload),
  ]);
  const definition = bytesField(
    25,
    Buffer.concat([
      bytesField(1, "ConstantFunction"),
      bytesField(5, "y"),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "y"),
          bytesField(4, "Constant"),
          bytesField(
            5,
            Buffer.concat([
              bytesField(1, "value"),
              bytesField(5, tensor),
              varintField(20, 4),
            ]),
          ),
        ]),
      ),
      bytesField(9, varintField(2, 13)),
      bytesField(10, "extra"),
    ]),
  );
  const file = path.join(directory, "constant.onnx");
  writeFileSync(file, Buffer.concat([modelBytes("relu.onnx"), definition]));
  const source = await loadModelFile(file, "constant.onnx");
  const [fn] = source.modelFunctions();
  assert.match(fn.text, /\{0\.25,/);
  const edited = source.updateModelFunction(
    0,
    fn.text.replace("{0.25,", "{9.25,"),
  );
  const saved = loadModel(await edited.serialize(undefined, file), "saved");
  assert.match(saved.modelFunctions()[0].text, /\{9\.25,/);
  assert.match(source.modelFunctions()[0].text, /\{0\.25,/);
  assert.match(source.modelFunction(0).text, /\{0\.25,/);
  renameSync(file, path.join(directory, "moved.onnx"));
  assert.equal(source.modelFunctionDescriptors().length, 1);
  assert.throws(() => source.modelFunction(0));
});

test("model function edits remain stage-local and survive pipeline undo", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "stage");
  source.createFunctionPattern([0, 1], "TTPattern");
  const preview = await source.previewFusion("TTPattern");
  const fused = await preview.model.applyFusion(
    "TTPattern",
    preview.matches.map(({ anchor }) => anchor),
  );
  const bytes = Buffer.from(await fused.serialize());
  const pipeline = loadModel(
    pipelineBytes({ prefill: bytes, decode: bytes }),
    "editable.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const decode = [{ pipeline: "decode" }];
  const original = pipeline.modelFunctions(prefill)[0].text;
  const text = original.replaceAll("[1, 0]", "[0, 1]");
  pipeline.createFunctionPattern([2], "Projection", decode);
  const match = await pipeline.previewFusion("Projection", undefined, decode);
  const optimized = await match.model.applyFusion(
    "Projection",
    match.matches.map(({ anchor }) => anchor),
    decode,
  );
  const edited = optimized.updateModelFunction(0, text, prefill);
  assert.equal(edited.modelFunctions(prefill)[0].text, text);
  assert.equal(edited.modelFunctions(decode)[0].text, original);
  assert.equal(edited.undoFusion().modelFunctions(prefill)[0].text, text);
  const saved = loadModel(await edited.serialize(), "saved.pipe-onnx");
  assert.equal(saved.modelFunctions(prefill)[0].text, text);
  assert.equal(saved.modelFunctions(decode)[0].text, original);
});

test("model function edits share repeated pipeline stage histories and leave rejected batches untouched", async () => {
  const count = 8;
  const stage = memoryTestModel([2, 3], {
    nodes: Array.from({ length: 2 * count }, (_, index) =>
      Buffer.concat([
        bytesField(1, index ? `t${index - 1}` : "x"),
        bytesField(2, index === 2 * count - 1 ? "y" : `t${index}`),
        bytesField(4, "Transpose"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "perm"),
            varintField(8, 1),
            varintField(8, 0),
            varintField(20, 7),
          ]),
        ),
      ]),
    ),
  });
  let pipeline = loadModel(
    pipelineBytes({
      prefill: await stage.serialize(),
      decode: modelBytes("relu.onnx"),
    }),
    "repeated.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const decode = [{ pipeline: "decode" }];
  const original = pipeline;
  const untouched = pipeline.graph(false, decode);
  for (let i = 0; i < count; ++i) {
    const nodes = pipeline
      .graph(false, prefill)
      .nodes.filter(({ opType }) => opType === "Transpose")
      .slice(0, 2)
      .map(({ id }) => Number(id.slice(5)));
    const name = `TransposePair${i}`;
    pipeline.createFunctionPattern(nodes, name, prefill);
    const preview = await pipeline.previewFusion(name, undefined, prefill);
    pipeline = await preview.model.applyFusion(
      name,
      [preview.matches[0].anchor],
      prefill,
    );
  }
  const definition = pipeline.modelFunction(0, prefill);
  const text = definition.text.replaceAll("[1, 0]", "[0, 1]");
  let edited = pipeline.updateModelFunction(0, text, prefill);
  for (let i = count; i > 0; --i) {
    assert.equal(edited.fusionCount(), i);
    assert.equal(edited.modelFunction(0, prefill).text, text);
    assert.deepEqual(edited.graph(false, decode), untouched);
    edited = edited.undoFusion();
  }
  assert.deepEqual(
    edited.graph(false, prefill),
    original.graph(false, prefill),
  );
  assert.equal(pipeline.modelFunction(0, prefill).text, definition.text);

  const native = pipeline.models.prefill;
  const before = Buffer.from(await native.serialize());
  assert.throws(() => updateModelFunctionHistory([], 0, text));
  assert.throws(
    () => updateModelFunctionHistory([native, {}], 0, text),
    /native model handle/,
  );
  assert.throws(() => updateModelFunctionHistory([native], 0, "invalid"));
  assert.deepEqual(Buffer.from(await native.serialize()), before);
});

test("selection FunctionPatterns omit original operator names without changing the source model", async () => {
  const source = memoryTestModel([2, 3, 4], {
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(2, "y"),
        bytesField(3, "model/Shape_node_9"),
        bytesField(4, "Shape"),
        ...[
          ["end", 2],
          ["start", 1],
        ].map(([name, value]) =>
          bytesField(
            5,
            Buffer.concat([
              bytesField(1, name),
              varintField(3, value),
              varintField(20, 2),
            ]),
          ),
        ),
      ]),
    ],
    outputType: 7,
    outputDimensions: [1],
  });
  const original = Buffer.from(await source.serialize());
  const definition = source.createFunctionPattern([0], "ShortShape");
  assert.match(
    definition.text,
    /^\s+B = Shape <end: int = 2, start: int = 1> \(A\)$/m,
  );
  for (const text of [definition.text, definition.replacement])
    assert.doesNotMatch(text, /model\/Shape_node_9/);
  assert.equal(source.graph().nodes[0].name, "model/Shape_node_9");
  assert.deepEqual(Buffer.from(await source.serialize()), original);
  source.updateFunctionPattern(
    definition.name,
    definition.text,
    definition.replacement,
  );
  const preview = await source.previewFusion(definition.name);
  assert.equal(preview.matches.length, 1);
  const fused = await preview.model.applyFusion(definition.name, [
    preview.matches[0].anchor,
  ]);
  fused.verify();
});

test("optimization does not add unselected viewer Canonicalize rewrites", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "selected-pattern-only");
  const definition = source.createFunctionPattern([0, 1], "OnlyTransposePair");
  const original = source.graph();
  source.updateFunctionPattern(
    definition.name,
    definition.text.replaceAll("[1, 0]", "[0, 1]"),
    definition.replacement,
  );
  const optimized = await source.optimize([definition.name], "Optimize");
  assert.ok(
    optimized
      .fusionHistory()
      .flatMap(({ matches }) => matches)
      .every(({ pattern }) => pattern !== "Canonicalize"),
  );
  assert.deepEqual(optimized.graph(), original);
  assert.equal(optimized.fusionCount(), 0);
  assert.deepEqual(source.graph(), original);
});

test("portable pattern libraries reuse SDK definitions across models and retain lineage ownership", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "source");
  const definition = source.createFunctionPattern([0, 1], "PortablePair");
  const library = new PatternLibrary();
  library.merge([definition]);
  const restored = new PatternLibrary();
  restored.merge(restored.parse(library.serialize()));
  assert.deepEqual(restored.snapshot().patterns, [definition]);
  const target = loadModel(modelBytes("fusion.onnx"), "target");
  restored.install(target);
  const clone = target.clone();
  const preview = await target.previewFusion(definition.name);
  assert.equal(preview.matches.length, 2);
  const fused = await preview.model.applyFusion(
    definition.name,
    preview.matches.map(({ anchor }) => anchor),
  );
  const replacement = definition.replacement.replaceAll("[1, 0]", "[0, 1]");
  restored.update(definition.name, definition.text, replacement, 1);
  restored.install(target);
  for (const model of [target, clone, fused.undoFusion()])
    assert.equal(
      model.optimizationPatterns().find(({ name }) => name === definition.name)
        .definition.replacement,
      replacement,
    );
  assert.equal(
    source.optimizationPatterns().find(({ name }) => name === definition.name)
      .definition.replacement,
    definition.replacement,
  );
  const updated = await target.previewFusion(definition.name);
  const edited = await updated.model.applyFusion(definition.name, [
    updated.matches[0].anchor,
  ]);
  edited.verify();
  assert.match(edited.modelFunctions()[0].text, /perm: ints = \[0, 1\]/);
  assert.match(fused.modelFunctions()[0].text, /perm: ints = \[1, 0\]/);
});

test("invalid portable libraries and stale edits leave the library and native catalogs unchanged", () => {
  const model = loadModel(modelBytes("fusion.onnx"), "validation");
  const definition = model.createFunctionPattern([0, 1], "ValidPair");
  const library = new PatternLibrary();
  library.merge([definition]);
  library.install(model);
  const snapshot = library.snapshot();
  const wrap = (patterns, version = 1) =>
    Buffer.from(
      JSON.stringify({
        format: "onnx-light-viewer.patterns",
        version,
        patterns,
      }),
    );
  for (const invalid of [
    { ...definition, name: "not an identifier" },
    { ...definition, name: "TransposeTranspose" },
    { ...definition, name: "BadText", text: "not a function" },
    { ...definition, functionIndex: 0 },
  ]) {
    assert.throws(() => library.parse(wrap([definition, invalid])));
    assert.throws(() => library.merge([definition, invalid]));
    assert.throws(() => model.setFunctionPatterns([definition, invalid]));
    assert.deepEqual(library.snapshot(), snapshot);
    assert.deepEqual(
      model
        .optimizationPatterns()
        .filter(({ definition }) => definition)
        .map(({ definition }) => definition),
      snapshot.patterns,
    );
  }
  for (const bytes of [
    Buffer.from("not JSON"),
    Buffer.from([0xff]),
    wrap([definition], 2),
    wrap([definition, definition]),
  ])
    assert.throws(() => library.parse(bytes));
  assert.throws(
    () =>
      library.update(
        definition.name,
        definition.text,
        definition.replacement,
        0,
      ),
    /library changed/,
  );
  assert.deepEqual(library.snapshot(), snapshot);
});

test("selection FunctionPatterns update SDK text atomically and use both edited bodies everywhere", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = loadModel(modelBytes("fusion.onnx"), "editable-selection");
  const original = source.graph();
  const definition = source.createFunctionPattern([0, 1], "EditablePair");
  const roundTrip = source.updateFunctionPattern(
    definition.name,
    definition.text,
    definition.replacement,
  );
  assert.equal(roundTrip.text, definition.text);
  assert.equal(roundTrip.replacement, definition.replacement);
  const clone = source.clone();
  const pending = clone.previewFusion(definition.name);
  const noMatch = source.updateFunctionPattern(
    definition.name,
    definition.text.replaceAll("[1, 0]", "[0, 1]"),
    definition.replacement,
  );
  assert.equal((await pending).matches.length, 2);
  assert.equal((await clone.previewFusion(definition.name)).matches.length, 0);
  assert.deepEqual(
    clone.optimizationPatterns().find(({ name }) => name === definition.name)
      .definition,
    noMatch,
  );
  for (const [name, text, replacement] of [
    [undefined, definition.text, definition.replacement],
    [definition.name, null, definition.replacement],
    [definition.name, definition.text, {}],
    ["TransposeTranspose", definition.text, definition.replacement],
    ["MissingCustomPattern", definition.text, definition.replacement],
    [definition.name, "not function syntax", definition.replacement],
    [definition.name, definition.text, "not function syntax"],
    [definition.name, `${definition.text}\ntrailing`, definition.replacement],
    [definition.name, definition.text, `${definition.replacement}\ntrailing`],
    [
      definition.name,
      definition.text,
      '<domain: "onnx_light.viewer", opset_import: ["" : 13]> Invalid(x, y) => (a) { a = Add(x, y) }',
    ],
  ]) {
    assert.throws(() => source.updateFunctionPattern(name, text, replacement));
    assert.deepEqual(
      source.optimizationPatterns().find(({ name }) => name === definition.name)
        .definition,
      noMatch,
    );
  }
  const updated = source.updateFunctionPattern(
    definition.name,
    definition.text,
    '<domain: "onnx_light.viewer", opset_import: ["" : 13]> EditedReplacement(x) => (a) { a = Identity(x) }',
  );
  assert.match(updated.text, /Transpose/);
  assert.match(updated.replacement, /Identity/);
  assert.doesNotMatch(updated.replacement, /Transpose/);
  assert.deepEqual(
    source.updateFunctionPattern(
      definition.name,
      updated.text,
      updated.replacement,
    ),
    updated,
  );
  const preview = await clone.previewFusion(definition.name);
  assert.equal(preview.matches.length, 2);
  assert.equal(preview.matches[0].replacement[0].opType, "EditedReplacement");
  const fused = await source.applyFusion(definition.name, [
    preview.matches[0].anchor,
  ]);
  fused.verify();
  const call = fused
    .graph()
    .nodes.find(({ opType }) => opType === "EditedReplacement");
  assert.deepEqual(
    fused.graph(false, call.function.path).nodes.map(({ opType }) => opType),
    ["Identity"],
  );
  const undone = fused.undoFusion();
  assert.deepEqual(undone.graph(), original);
  assert.deepEqual(
    undone.optimizationPatterns().find(({ name }) => name === definition.name)
      .definition,
    updated,
  );
  const matmul = source.createFunctionPattern([4], "MatMulTemplate");
  const optimizedDefinition = source.updateFunctionPattern(
    definition.name,
    matmul.text,
    '<domain: "onnx_light.viewer", opset_import: ["" : 13]> OptimizedReplacement(x, weight) => (z) { temp = MatMul(x, weight) z = Identity(temp) }',
  );
  assert.equal((await source.previewFusion(definition.name)).matches.length, 1);
  const optimized = await undone.optimize([definition.name], "Optimize");
  optimized.verify();
  assert.equal(
    optimized
      .graph()
      .nodes.filter(({ opType }) => opType === "OptimizedReplacement").length,
    1,
  );
  const optimizedCall = optimized
    .graph()
    .nodes.find(({ opType }) => opType === "OptimizedReplacement");
  assert.deepEqual(
    optimized
      .graph(false, optimizedCall.function.path)
      .nodes.map(({ opType }) => opType),
    ["MatMul", "Identity"],
  );
  assert.deepEqual(
    optimized
      .optimizationPatterns()
      .find(({ name }) => name === definition.name).definition,
    optimizedDefinition,
  );
  assert.deepEqual(source.graph(), original);
});

test("selection FunctionPatterns preserve initializer inputs and every escaping output", async () => {
  const node = (op, inputs, output) =>
    Buffer.concat([
      ...inputs.map((input) => bytesField(1, input)),
      bytesField(2, output),
      bytesField(4, op),
    ]);
  const source = memoryTestModel([2], {
    nodes: [
      node("Add", ["x", "bias"], "sum"),
      node("Relu", ["sum"], "activated"),
      node("Add", ["sum", "activated"], "y"),
    ],
    initializers: [
      Buffer.concat([
        varintField(1, 2),
        varintField(2, 1),
        bytesField(8, "bias"),
        bytesField(9, Buffer.alloc(8)),
      ]),
    ],
  });
  const definition = source.createFunctionPattern([0, 1], "AddAndRelu");
  assert.match(definition.text, /^# A=x\n# B=bias\n# C=sum\n# D=activated\n/);
  assert.match(definition.text, /AddAndRelu \(A, B\) => \(C, D\)/);
  const preview = await source.previewFusion("AddAndRelu");
  assert.equal(preview.matches.length, 1);
  assert.deepEqual(preview.matches[0].replacement[0].inputs, ["x", "bias"]);
  assert.deepEqual(preview.matches[0].replacement[0].outputs, [
    "sum",
    "activated",
  ]);
  const fused = await preview.model.applyFusion("AddAndRelu", [
    preview.matches[0].anchor,
  ]);
  fused.verify();
  assert.equal(fused.graph().nodes.length, 2);
});

test("selection FunctionPattern aliases cover inputs, keep standalone original-name comments and continue past Z", async () => {
  const weight = "/modelbuilder/checkpoint/lm_head.weight";
  const nodes = Array.from({ length: 28 }, (_, index) =>
    Buffer.concat([
      bytesField(1, index ? `result_${index - 1}` : weight),
      ...(index ? [] : [bytesField(1, "x")]),
      bytesField(2, index === 27 ? "y" : `result_${index}`),
      bytesField(4, index ? "Relu" : "Add"),
    ]),
  );
  const source = memoryTestModel([2], {
    nodes,
    initializers: [
      Buffer.concat([
        varintField(1, 2),
        varintField(2, 1),
        bytesField(8, weight),
        bytesField(9, Buffer.alloc(8)),
      ]),
    ],
  });
  const original = Buffer.from(await source.serialize());
  const definition = source.createFunctionPattern(
    nodes.map((_, index) => index),
    "ReadableResults",
  );
  assert.match(
    definition.text,
    /^# A=\/modelbuilder\/checkpoint\/lm_head.weight\n# B=x\n/,
  );
  assert.match(definition.text, /ReadableResults \(A, B\) => \(AD\)/);
  assert.match(definition.text, /C = Add \(A, B\)/);
  assert.match(definition.text, /AA = Relu \(Z\)/);
  assert.match(definition.text, /AD = Relu \(AC\)/);
  const body = definition.text
    .split("\n")
    .filter((line) => !line.startsWith("#"))
    .join("\n");
  assert.doesNotMatch(body, /result_|modelbuilder|lm_head/);
  assert.deepEqual(Buffer.from(await source.serialize()), original);
  const annotated = "# note: ''' \\\\ and \"quotes\"\r\n" + definition.text;
  const roundTrip = source.updateFunctionPattern(
    definition.name,
    annotated,
    definition.replacement,
  );
  assert.equal(roundTrip.text, annotated);
  assert.equal(roundTrip.replacement, definition.replacement);
  const preview = await source.previewFusion(definition.name);
  assert.equal(preview.matches.length, 1);
  const fused = await preview.model.applyFusion(definition.name, [
    preview.matches[0].anchor,
  ]);
  fused.verify();
  assert.deepEqual(fused.graph().nodes[0].inputs, [weight, "x"]);
  assert.deepEqual(fused.graph().nodes[0].outputs, ["y"]);
});

test("selection FunctionPatterns keep weight arguments lazy without reopening their source", async (t) => {
  const directory = mkdtempSync(path.join(__dirname, ".function-pattern-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "weights.onnx");
  const count = 1024 * 1024;
  const source = memoryTestModel([count], {
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(1, "weights"),
        bytesField(2, "y"),
        bytesField(4, "Add"),
      ]),
    ],
    initializers: [
      Buffer.concat([
        varintField(1, count),
        varintField(2, 1),
        bytesField(8, "weights"),
        bytesField(9, Buffer.alloc(count * 4)),
      ]),
    ],
  });
  writeFileSync(file, Buffer.from(await source.serialize()));
  const local = await loadModelFile(file, "weights.onnx");
  rmSync(file);
  const definition = local.createFunctionPattern([0], "LazyWeights");
  assert.match(definition.text, /^# A=x\n# B=weights\n/);
  assert.match(definition.text, /C = Add \(A, B\)/);
});

test("selection FunctionPatterns restore omitted and external Constant payloads before export", async (t) => {
  const directory = mkdtempSync(path.join(__dirname, ".function-pattern-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const raw = Buffer.alloc(512);
  for (let i = 0; i < 128; i++) raw.writeFloatLE(i + 0.25, i * 4);
  writeFileSync(path.join(directory, "tensor.bin"), raw);
  for (const external of [false, true]) {
    const payload = external
      ? Buffer.concat([
          bytesField(
            13,
            Buffer.concat([
              bytesField(1, "location"),
              bytesField(2, "tensor.bin"),
            ]),
          ),
          bytesField(
            13,
            Buffer.concat([
              bytesField(1, "length"),
              bytesField(2, String(raw.length)),
            ]),
          ),
          varintField(14, 1),
        ])
      : bytesField(9, raw);
    const nodes = [
      Buffer.concat([
        bytesField(2, "literal"),
        bytesField(4, "Constant"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "value"),
            bytesField(
              5,
              Buffer.concat([varintField(1, 128), varintField(2, 1), payload]),
            ),
            varintField(20, 4),
          ]),
        ),
      ]),
      Buffer.concat([
        bytesField(1, "literal"),
        bytesField(2, "y"),
        bytesField(4, "Relu"),
      ]),
    ];
    const port = (name) =>
      Buffer.concat([
        bytesField(1, name),
        bytesField(
          2,
          bytesField(
            1,
            Buffer.concat([
              varintField(1, 1),
              bytesField(2, bytesField(1, varintField(1, 128))),
            ]),
          ),
        ),
      ]);
    const file = path.join(
      directory,
      external ? "external.onnx" : "constant.onnx",
    );
    writeFileSync(
      file,
      Buffer.concat([
        varintField(1, 9),
        bytesField(8, varintField(2, 18)),
        bytesField(
          7,
          Buffer.concat([
            ...nodes.map((node) => bytesField(1, node)),
            bytesField(2, "constant"),
            bytesField(11, port("x")),
            bytesField(12, port("y")),
          ]),
        ),
      ]),
    );
    const local = await loadModelFile(file, "constant");
    const definition = local.createFunctionPattern([0, 1], "SelectedConstant");
    local.setFunctionPatterns([definition]);
    assert.equal(
      (await local.previewFusion(definition.name)).matches.length,
      1,
    );
    const roundTrip = local.updateFunctionPattern(
      definition.name,
      definition.text,
      definition.replacement,
    );
    assert.equal(roundTrip.text, definition.text);
    assert.equal(roundTrip.replacement, definition.replacement);
    assert.match(definition.text, /float\[128\][^\n]*\{0\.25,.*127\.25\}/);
    assert.deepEqual(
      local.optimizationPatterns().find(({ name }) => name === definition.name)
        .definition,
      roundTrip,
    );
  }
});

test("selection FunctionPatterns reject invalid transport and name collisions without registering", () => {
  const source = loadModel(modelBytes("fusion.onnx"), "selection");
  for (const nodes of [null, undefined, {}, "0"])
    assert.throws(
      () => source.createFunctionPattern(nodes, "InvalidSelection"),
      /expected/i,
    );
  for (const name of [null, undefined, 1, {}])
    assert.throws(() => source.createFunctionPattern([0], name), /expected/i);
  for (const nodes of [
    [],
    [-1],
    [0.5],
    [NaN],
    [Infinity],
    [99],
    ["0"],
    [0, 0],
  ]) {
    assert.throws(
      () => source.createFunctionPattern(nodes, "InvalidSelection"),
      /select|index|duplicate/i,
    );
    assert.ok(!source.fusionPatterns().includes("InvalidSelection"));
  }
  for (const name of ["", "not a name", "bad-name", "1name", "a\0b"])
    assert.throws(() => source.createFunctionPattern([0, 1], name), /name/i);
  for (const name of ["TransposeTranspose", "IdentityRemoval"])
    assert.throws(
      () => source.createFunctionPattern([0, 1], name),
      /already exists.*registered native pattern/i,
    );
  source.createFunctionPattern([0, 1], "UniqueSelection");
  assert.throws(
    () => source.createFunctionPattern([0, 1], "UniqueSelection"),
    /already exists.*created in this viewer session/i,
  );
});

test("selection FunctionPatterns survive pipeline undo after another stage creates a pattern", async () => {
  const source = loadModel(
    pipelineBytes({
      prefill: modelBytes("fusion.onnx"),
      decode: modelBytes("fusion.onnx"),
    }),
    "selection.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const decode = [{ pipeline: "decode" }];
  source.createFunctionPattern([0, 1], "PrefillPair", prefill);
  assert.ok(!source.fusionPatterns(decode).includes("PrefillPair"));
  const preview = await source.previewFusion("PrefillPair", undefined, prefill);
  const fused = await preview.model.applyFusion(
    "PrefillPair",
    [preview.matches[0].anchor],
    prefill,
  );
  const selected = fused.createFunctionPattern([0, 1], "DecodePair", decode);
  const definition = fused.updateFunctionPattern(
    selected.name,
    selected.text,
    '<domain: "onnx_light.viewer", opset_import: ["" : 13]> DecodeReplacement(x) => (a) { a = Identity(x) }',
    decode,
  );
  const undone = fused.undoFusion();
  assert.deepEqual(undone.graph(false, prefill), source.graph(false, prefill));
  assert.ok(undone.fusionPatterns(prefill).includes("PrefillPair"));
  assert.deepEqual(
    undone
      .optimizationPatterns(decode)
      .find(({ name }) => name === "DecodePair").definition,
    definition,
  );
  assert.equal(
    (await undone.previewFusion("DecodePair", undefined, decode)).matches
      .length,
    2,
  );
});

test("previews native fusion matches and applies only selected disjoint matches without changing the source", async () => {
  const model = loadModel(modelBytes("fusion.onnx"), "fusion");
  const original = Buffer.from(await model.serialize());
  assert.ok(model.fusionPatterns().includes("TransposeTranspose"));
  assert.ok(
    !loadModel(modelBytes("relu.onnx"), "relu")
      .fusionPatterns()
      .includes("TransposeTranspose"),
  );
  const preview = await model.previewFusion("TransposeTranspose");
  assert.deepEqual(
    preview.matches.map(({ anchor, nodes }) => ({ anchor, nodes })),
    [
      { anchor: 0, nodes: [0, 1] },
      { anchor: 2, nodes: [2, 3] },
    ],
  );
  assert.deepEqual(
    preview.matches[0].replacement.map((node) => [
      node.opType,
      node.inputs,
      node.outputs,
    ]),
    [["Identity", ["x"], ["a"]]],
  );
  for (const [anchors, expected] of [
    [[0], ["Identity", "Transpose", "Transpose", "MatMul"]],
    [[2], ["Transpose", "Transpose", "Identity", "MatMul"]],
    [
      [0, 2],
      ["Identity", "Identity", "MatMul"],
    ],
  ]) {
    const fused = await preview.model.applyFusion(
      "TransposeTranspose",
      anchors,
    );
    assert.deepEqual(
      fused.graph().nodes.map((node) => node.opType),
      expected,
    );
    const clone = fused.clone();
    clone.graph(true);
    assert.deepEqual(
      loadModel(await fused.serialize(), "fusion")
        .graph()
        .nodes.map((node) => node.opType),
      expected,
    );
  }
  await assert.rejects(
    preview.model.applyFusion("TransposeTranspose", []),
    /distinct/,
  );
  await assert.rejects(
    preview.model.applyFusion("TransposeTranspose", [0, 0]),
    /distinct/,
  );
  await assert.rejects(
    preview.model.applyFusion("TransposeTranspose", [1]),
    /no longer applicable/,
  );
  assert.throws(
    () => preview.model.applyFusion("TransposeTranspose", [-1]),
    /index/,
  );
  await assert.rejects(model.previewFusion("not-a-pattern"), /pattern/i);
  assert.deepEqual(Buffer.from(await model.serialize()), original);
  assert.deepEqual(Buffer.from(await preview.model.serialize()), original);
});

test("undoes successive fusions and saves concatenated replayable rewritings without mutating history", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "fusion");
  const initial = original.graph();
  assert.equal(original.fusionCount(), 0);
  assert.throws(() => original.undoFusion(), /No fusion operation/);
  const firstPreview = await original.previewFusion("TransposeTranspose");
  const first = await firstPreview.model.applyFusion("TransposeTranspose", [0]);
  const secondPreview = await first.clone().previewFusion("TransposeTranspose");
  const second = await secondPreview.model.applyFusion(
    "TransposeTranspose",
    [1],
  );
  assert.equal(first.fusionCount(), 1);
  assert.equal(second.fusionCount(), 2);
  assert.deepEqual(first.fusionHistory(), [
    { matches: [{ pattern: "TransposeTranspose", nodes: [0] }] },
  ]);
  assert.deepEqual(second.fusionHistory(), [
    { matches: [{ pattern: "TransposeTranspose", nodes: [0] }] },
    { matches: [{ pattern: "TransposeTranspose", nodes: [1] }] },
  ]);
  const impact = first.fusionHistory(true)[0].matches[0].impact;
  assert.deepEqual(
    impact.before.map((node) => node.index),
    firstPreview.matches[0].nodes,
  );
  assert.deepEqual(
    impact.before.map((node) => node.opType),
    ["Transpose", "Transpose"],
  );
  assert.deepEqual(
    impact.after.map((node) => node.opType),
    ["Identity"],
  );
  assert.equal(first.fusionHistory(true)[0].matches[0].nodes.length, 1);
  assert.deepEqual(second.fusionHistory(true)[0].matches[0].impact, impact);
  const fused = second.graph();
  const plain = Buffer.from(await second.serialize());
  assert.deepEqual(rewritingPlans(plain), []);
  assert.deepEqual(loadModel(plain, "fusion").graph(), fused);
  const withPlans = Buffer.from(
    await second.serialize(undefined, undefined, true),
  );
  assert.deepEqual(loadModel(withPlans, "fusion").graph(), initial);
  const [plan] = rewritingPlans(withPlans);
  assert.equal(plan.name, "onnx-light-viewer.fusions");
  assert.equal(plan.count, 2);
  assert.deepEqual(loadModel(plan.bytes, "fusion").graph(), fused);
  const undone = second.clone().undoFusion();
  assert.equal(undone.fusionCount(), 1);
  assert.deepEqual(undone.graph(), first.graph());
  assert.deepEqual(undone.fusionHistory(), first.fusionHistory());
  const [remaining] = rewritingPlans(
    Buffer.from(await undone.serialize(undefined, undefined, true)),
  );
  assert.equal(remaining.count, 1);
  assert.deepEqual(loadModel(remaining.bytes, "fusion").graph(), first.graph());
  assert.deepEqual(undone.undoFusion().graph(), initial);
  assert.equal(undone.undoFusion().fusionCount(), 0);
  assert.equal(second.fusionCount(), 2);
  assert.deepEqual(second.graph(), fused);
  const loaded = loadModel(withPlans, "fusion");
  assert.equal(rewritingPlans(Buffer.from(await loaded.serialize())).length, 0);
  const variantPreview = await loaded.previewFusion("TransposeTranspose");
  const variant = await variantPreview.model.applyFusion(
    "TransposeTranspose",
    [0],
  );
  const variants = rewritingPlans(
    Buffer.from(await variant.serialize(undefined, undefined, true)),
  );
  assert.deepEqual(variants.map(({ name }) => name).sort(), [
    "onnx-light-viewer.fusions",
    "onnx-light-viewer.fusions.2",
  ]);
  assert.deepEqual(variants.map(({ count }) => count).sort(), [1, 2]);
  const clone = second.clone();
  const encrypted = await clone.serialize("rewrites", undefined, true);
  const decrypted = loadModel(encrypted, "fusion", "rewrites");
  assert.equal(
    rewritingPlans(
      Buffer.from(await decrypted.serialize(undefined, undefined, true)),
    )[0].count,
    2,
  );
  const external = await second.serializeFiles(
    1024 * 1024,
    "rewrites",
    undefined,
    false,
    true,
  );
  assert.equal(rewritingPlans(Buffer.from(external.model))[0].count, 2);
});

test("remaps fused pattern selections when earlier nodes are replaced", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "fusion");
  const first = await original.applyFusion("TransposeTranspose", [2]);
  assert.deepEqual(first.fusionHistory(), [
    { matches: [{ pattern: "TransposeTranspose", nodes: [2] }] },
  ]);
  const preview = await first.clone().previewFusion("TransposeTranspose");
  const second = await preview.model.applyFusion("TransposeTranspose", [0]);
  assert.deepEqual(second.fusionHistory(), [
    { matches: [{ pattern: "TransposeTranspose", nodes: [1] }] },
    { matches: [{ pattern: "TransposeTranspose", nodes: [0] }] },
  ]);
  assert.deepEqual(first.fusionHistory()[0].matches[0].nodes, [2]);
  assert.deepEqual(second.undoFusion().fusionHistory(), first.fusionHistory());
});

test("keeps fused match selections in finalized Shape/Size order across fusion and undo", async () => {
  for (const opType of ["Shape", "Size"]) {
    const original = loadModel(fusionWithLateMetadata(opType), "late-metadata");
    const first = await original.applyFusion("TransposeTranspose", [2]);
    assert.deepEqual(
      first.graph().nodes.map((node) => node.opType),
      ["Transpose", "Transpose", "Identity", "Transpose", "Transpose", opType],
    );
    assert.deepEqual(first.fusionHistory(), [
      { matches: [{ pattern: "TransposeTranspose", nodes: [2] }] },
    ]);
    const second = await first.applyFusion("TransposeTranspose", [3]);
    assert.deepEqual(second.fusionHistory(), [
      { matches: [{ pattern: "TransposeTranspose", nodes: [2] }] },
      { matches: [{ pattern: "TransposeTranspose", nodes: [3] }] },
    ]);
    assert.deepEqual(
      second.undoFusion().fusionHistory(),
      first.fusionHistory(),
    );
    assert.deepEqual(
      second.undoFusion().undoFusion().graph(),
      original.graph(),
    );
  }
});

test("preserves SDK Shape/Size relocation through optimization, subsequent edits and saved replay", async () => {
  for (const opType of ["Shape", "Size"]) {
    const source = loadModel(fusionWithLateMetadata(opType), "metadata");
    const optimized = await source.optimize([], "Optimize");
    assert.ok(optimized.optimizationReport().movedShapeAndSizeNodes > 0);
    assert.equal(optimized.graph().nodes[2].opType, opType);
    const preview = await optimized.previewFusion("TransposeTranspose");
    const fused = await preview.model.applyFusion("TransposeTranspose", [
      preview.matches.at(-1).anchor,
    ]);
    assert.deepEqual(fused.undoFusion().graph(), optimized.graph());
    const bytes = Buffer.from(
      await fused.serialize(undefined, undefined, true),
    );
    const [plan] = rewritingPlans(bytes);
    assert.deepEqual(loadModel(plan.bytes, "replayed").graph(), fused.graph());
    const saved = loadModel(bytes, "saved");
    const replayed = await saved.applyRewritingScenario(
      saved.rewritingScenarios()[0].name,
      true,
    );
    assert.deepEqual(replayed.graph(), fused.graph());
  }
});

function functionOptimizationBytes({
  rootRewrite = false,
  metadataOp,
  notPair = false,
} = {}) {
  const node = (name, op, input, output, domain = "") =>
    Buffer.concat([
      bytesField(1, input),
      ...output.map((value) => bytesField(2, value)),
      bytesField(3, name),
      bytesField(4, op),
      ...(domain ? [bytesField(7, domain)] : []),
      ...(op === "Transpose"
        ? [
            bytesField(
              5,
              Buffer.concat([
                bytesField(1, "perm"),
                varintField(8, 1),
                varintField(8, 0),
                varintField(20, 7),
              ]),
            ),
          ]
        : []),
    ]);
  const value = (name, type, shape) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, type),
            bytesField(
              2,
              Buffer.concat(
                shape.map((size) => bytesField(1, varintField(1, size))),
              ),
            ),
          ]),
        ),
      ),
    ]);
  const body = metadataOp
    ? [
        node("produce", "Relu", "X", ["A"]),
        node("consume", "Relu", "A", ["B"]),
        node("metadata", metadataOp, "A", ["M"]),
        node("finish", "Relu", "B", ["Y"]),
      ]
    : [
        node("first", "Transpose", "X", ["T"]),
        node("second", "Transpose", "T", ["A"]),
        ...(notPair
          ? [
              node("not-first", "Not", "A", ["N"]),
              node("not-second", "Not", "N", ["B"]),
            ]
          : []),
        node("finish", notPair ? "Identity" : "Relu", notPair ? "B" : "A", [
          "Y",
        ]),
      ];
  return Buffer.concat([
    varintField(1, 9),
    bytesField(8, varintField(2, 18)),
    bytesField(
      8,
      Buffer.concat([bytesField(1, "review.scope"), varintField(2, 1)]),
    ),
    bytesField(
      7,
      Buffer.concat([
        ...(rootRewrite
          ? [
              bytesField(1, node("root-first", "Transpose", "x", ["t"])),
              bytesField(1, node("root-second", "Transpose", "t", ["a"])),
            ]
          : []),
        bytesField(
          1,
          node(
            "call",
            "Block",
            rootRewrite ? "a" : "x",
            metadataOp ? ["y", "metadata"] : ["y"],
            "review.scope",
          ),
        ),
        bytesField(2, "function-optimization"),
        bytesField(11, value("x", notPair ? 9 : 1, [2, 2])),
        bytesField(12, value("y", notPair ? 9 : 1, [2, 2])),
        ...(metadataOp
          ? [
              bytesField(
                12,
                value("metadata", 7, metadataOp === "Shape" ? [2] : []),
              ),
            ]
          : []),
      ]),
    ),
    bytesField(
      25,
      Buffer.concat([
        bytesField(1, "Block"),
        bytesField(4, "X"),
        bytesField(5, "Y"),
        ...(metadataOp ? [bytesField(5, "M")] : []),
        ...body.map((item) => bytesField(7, item)),
        bytesField(9, varintField(2, 18)),
        bytesField(10, "review.scope"),
      ]),
    ),
  ]);
}

test("keeps local function replacements with and without root rewrites through undo and replay", async () => {
  for (const rootRewrite of [false, true]) {
    const source = loadModel(
      functionOptimizationBytes({ rootRewrite }),
      "functions",
    );
    const optimized = await source.optimize(["TransposeTranspose"], "Optimize");
    const functionGraph = (model) =>
      model.graph(
        false,
        model.graph().nodes.find((node) => node.opType === "Block").function
          .path,
      );
    assert.ok(optimized.optimizationReport().rewrites > 0);
    assert.equal(
      functionGraph(optimized).nodes.some(
        (node) => node.opType === "Transpose",
      ),
      false,
    );
    assert.equal(optimized.fusionCount(), 1);
    assert.deepEqual(optimized.undoFusion().graph(), source.graph());
    assert.deepEqual(
      functionGraph(optimized.undoFusion()),
      functionGraph(source),
    );
    const bytes = Buffer.from(
      await optimized.serialize(undefined, undefined, true),
    );
    const [plan] = rewritingPlans(bytes);
    const replayed = loadModel(plan.bytes, "replayed");
    assert.deepEqual(functionGraph(replayed), functionGraph(optimized));
    const saved = loadModel(bytes, "saved");
    const scenario = saved.rewritingScenarios()[0];
    assert.ok(scenario.available);
    assert.ok(scenario.steps.length > 0);
    const applied = await saved.applyRewritingScenario(scenario.name, true);
    assert.deepEqual(applied.graph(), optimized.graph());
    assert.deepEqual(functionGraph(applied), functionGraph(optimized));
    assert.equal(
      applied.rewritingScenarios()[0].applied,
      scenario.steps.length,
    );
    assert.equal(applied.rewritingScenarios()[0].available, false);
    assert.equal(applied.undoFusion().rewritingScenarios()[0].available, true);
    if (!rootRewrite) {
      assert.equal(optimized.fusionHistory()[0].matches.length, 1);
      const undone = await optimized.fusionPrefix(0);
      assert.deepEqual(undone.graph(), source.graph());
      assert.deepEqual(functionGraph(undone), functionGraph(source));
      assert.deepEqual(
        functionGraph(await optimized.fusionPrefix(1)),
        functionGraph(optimized),
      );
      const stepwise = await saved.applyRewritingScenario(scenario.name, false);
      assert.deepEqual(functionGraph(stepwise), functionGraph(optimized));
      await assert.rejects(
        stepwise.applyRewritingScenario(scenario.name, false),
        /No remaining/,
      );
    }
  }
});

test("keeps function-scoped Shape/Size relocations through optimization, subsequent edits and saved replay", async () => {
  for (const metadataOp of ["Shape", "Size"]) {
    const source = loadModel(
      functionOptimizationBytes({ rootRewrite: true, metadataOp }),
      "functions",
    );
    const optimized = await source.optimize([], "Optimize");
    const functionGraph = (model) => model.graph(false, [{ function: 0 }]);
    assert.equal(functionGraph(source).nodes[2].opType, metadataOp);
    assert.equal(functionGraph(optimized).nodes[1].opType, metadataOp);
    assert.equal(optimized.fusionCount(), 1);
    const fused = await optimized.applyFusion("TransposeTranspose", [0]);
    assert.deepEqual(
      functionGraph(fused.undoFusion()),
      functionGraph(optimized),
    );
    const bytes = Buffer.from(
      await fused.serialize(undefined, undefined, true),
    );
    const [plan] = rewritingPlans(bytes);
    assert.deepEqual(
      functionGraph(loadModel(plan.bytes, "replayed")),
      functionGraph(optimized),
    );
    const saved = loadModel(bytes, "saved");
    const applied = await saved.applyRewritingScenario(
      saved.rewritingScenarios()[0].name,
      true,
    );
    assert.deepEqual(applied.graph(), fused.graph());
    assert.deepEqual(functionGraph(applied), functionGraph(fused));
  }
});

test("saves successive replacements of the same canonical function with its final body", async () => {
  const source = loadModel(
    functionOptimizationBytes({ notPair: true }),
    "successive-replacements",
  );
  const first = await source.optimize(["TransposeTranspose"], "Optimize");
  const second = await first.optimize(["NotNot"], "Optimize");
  const functionGraph = (model) => model.graph(false, [{ function: 0 }]);
  assert.equal(first.fusionCount(), 1);
  assert.equal(second.fusionCount(), 2);
  assert.equal(
    functionGraph(first).nodes.filter((node) => node.opType === "Not").length,
    2,
  );
  assert.equal(
    functionGraph(second).nodes.filter((node) => node.opType === "Not").length,
    0,
  );
  const bytes = Buffer.from(await second.serialize(undefined, undefined, true));
  const [plan] = rewritingPlans(bytes);
  assert.deepEqual(
    functionGraph(loadModel(plan.bytes, "replayed")),
    functionGraph(second),
  );
  const saved = loadModel(bytes, "saved");
  const applied = await saved.applyRewritingScenario(
    saved.rewritingScenarios()[0].name,
    true,
  );
  assert.deepEqual(functionGraph(applied), functionGraph(second));
  assert.deepEqual(functionGraph(second.undoFusion()), functionGraph(first));
});

test("saves replacement of a helper introduced by an earlier fusion as a new canonical declaration", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "introduced-helper");
  const definition = source.createFunctionPattern([0, 1], "IntroducedPair");
  const preview = await source.previewFusion(definition.name);
  const fused = await preview.model.applyFusion(definition.name, [
    preview.matches[0].anchor,
  ]);
  const optimized = await fused.optimize(["TransposeTranspose"], "Optimize");
  const functionGraph = (model) =>
    model.graph(
      false,
      model.graph().nodes.find((node) => node.function).function.path,
    );
  assert.equal(source.modelFunctions().length, 0);
  assert.equal(fused.fusionCount(), 1);
  assert.equal(optimized.fusionCount(), 2);
  assert.deepEqual(
    functionGraph(fused).nodes.map((node) => node.opType),
    ["Transpose", "Transpose"],
  );
  assert.deepEqual(
    functionGraph(optimized).nodes.map((node) => node.opType),
    ["Identity"],
  );
  const bytes = Buffer.from(
    await optimized.serialize(undefined, undefined, true),
  );
  const [plan] = rewritingPlans(bytes);
  const replayed = loadModel(plan.bytes, "replayed");
  assert.deepEqual(replayed.graph(), optimized.graph());
  assert.deepEqual(functionGraph(replayed), functionGraph(optimized));
  const saved = loadModel(bytes, "saved");
  const applied = await saved.applyRewritingScenario(
    saved.rewritingScenarios()[0].name,
    true,
  );
  assert.deepEqual(functionGraph(applied), functionGraph(optimized));
  assert.deepEqual(functionGraph(optimized.undoFusion()), functionGraph(fused));
});

test("replays successive fusion plans through intervening Shape/Size materialization", async () => {
  for (const opType of ["Shape", "Size"]) {
    const original = loadModel(fusionWithLateMetadata(opType), "late-metadata");
    const first = await original.applyFusion("TransposeTranspose", [2]);
    const second = await first.applyFusion("TransposeTranspose", [3]);
    const saved = Buffer.from(
      await second.serialize(undefined, undefined, true),
    );
    assert.deepEqual(
      loadModel(saved, "late-metadata").graph(),
      original.graph(),
    );
    const [plan] = rewritingPlans(saved);
    assert.deepEqual(
      loadModel(plan.bytes, "late-metadata").graph(),
      second.graph(),
    );
  }
});

async function savedFusionScenario(
  bytes = modelBytes("fusion.onnx"),
  anchors = [0, 1],
) {
  const stages = [loadModel(bytes, "scenario")];
  for (const anchor of anchors)
    stages.push(
      await stages.at(-1).applyFusion("TransposeTranspose", [anchor]),
    );
  return {
    stages,
    bytes: Buffer.from(
      await stages.at(-1).serialize(undefined, undefined, true),
    ),
  };
}

function optimizationModel() {
  return loadModel(
    readFileSync(path.join(__dirname, "../examples/optimization.onnx")),
    "Optimization playground",
  );
}

test("optimization keeps external weights unloaded through rewriting, clone and undo, and saves them later", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "optimization-unloaded-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const node = (op, inputs, output, attributes = []) =>
    Buffer.concat([
      ...inputs.map((name) => bytesField(1, name)),
      bytesField(2, output),
      bytesField(4, op),
      ...attributes,
    ]);
  const perm = bytesField(
    5,
    Buffer.concat([
      bytesField(1, "perm"),
      varintField(8, 1),
      varintField(8, 0),
      varintField(20, 7),
    ]),
  );
  const weight = Buffer.concat([
    varintField(1, 128),
    varintField(1, 64),
    varintField(2, 1),
    bytesField(8, "weight"),
    bytesField(9, Buffer.alloc(128 * 64 * 4, 63)),
  ]);
  const inline = memoryTestModel([128, 64], {
    nodes: [
      node("Transpose", ["x"], "transposed", [perm]),
      node("Transpose", ["transposed"], "restored", [perm]),
      node("Add", ["restored", "weight"], "y"),
    ],
    initializers: [weight],
  });
  const files = await inline.serializeFiles(128 * 64 * 4, "weight");
  const file = path.join(directory, "model.onnx");
  writeFileSync(file, files.model);
  const source = await loadModelFile(file, "model.onnx");
  const original = source.graph();
  const locations = source.externalDataLocations();
  assert.equal(locations.length, 1);
  const optimized = await source.optimize(
    source
      .optimizationPatterns()
      .filter(({ enabledByDefault }) => enabledByDefault)
      .map(({ name }) => name),
    "Optimize",
  );
  optimized.verify();
  assert.deepEqual(
    optimized.graph().nodes.map(({ opType }) => opType),
    ["Identity", "Add"],
  );
  assert.deepEqual(optimized.externalDataLocations(), locations);
  assert.equal(optimized.graph().nodes[1].parameters[0].storage.external, true);
  assert.deepEqual(optimized.clone().externalDataLocations(), locations);
  assert.deepEqual(optimized.undoFusion().graph(), original);
  assert.deepEqual(source.graph(), original);
  const repeated = await optimized.optimize(["TransposeTranspose"], "Optimize");
  assert.deepEqual(repeated.graph(), optimized.graph());
  assert.deepEqual(repeated.externalDataLocations(), locations);
  const recorded = await optimized.recordRewriting("Lazy", false);
  assert.deepEqual(recorded.graph(), optimized.graph());
  assert.deepEqual(recorded.externalDataLocations(), locations);

  for (const weight of files.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  const saved = loadModel(await optimized.serialize(), "saved");
  saved.verify();
  assert.deepEqual(saved.externalDataLocations(), []);
  assert.equal(saved.graph().nodes[1].parameters[0].storage.external, false);
  const [plan] = rewritingPlans(
    Buffer.from(await optimized.serialize(undefined, undefined, true)),
  );
  assert.deepEqual(loadModel(plan.bytes, "replayed").graph(), saved.graph());
});

test("optimization accepts unloaded encoded weights without a local source path", async () => {
  const source = loadModel(encodedModel({ external: "absent.bin" }), "encoded");
  const original = source.graph();
  const optimized = await source.optimize(
    source
      .optimizationPatterns()
      .filter(({ enabledByDefault }) => enabledByDefault)
      .map(({ name }) => name),
    "Optimize",
  );
  optimized.verify();
  assert.deepEqual(optimized.graph(), original);
  assert.deepEqual(optimized.externalDataLocations(), ["absent.bin"]);
  await assert.rejects(optimized.serialize(), /local source model path/);
});

test("optimization shares large initializer and Constant payloads across snapshots", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "optimization-payloads-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const size = 64 * 1024 * 1024;
  for (const storage of ["initializer", "Constant", "external"]) {
    const external = storage === "external";
    const tensor = Buffer.concat([
      varintField(1, size / 4),
      varintField(2, 1),
      bytesField(8, "weight"),
      bytesField(9, Buffer.alloc(size, 63)),
    ]);
    const node = (op, inputs, output, attributes = []) =>
      Buffer.concat([
        ...inputs.map((name) => bytesField(1, name)),
        bytesField(2, output),
        bytesField(4, op),
        ...attributes,
      ]);
    const perm = bytesField(
      5,
      Buffer.concat([
        bytesField(1, "perm"),
        varintField(8, 1),
        varintField(8, 0),
        varintField(20, 7),
      ]),
    );
    const nodes = [
      ...(storage === "Constant"
        ? [
            node("Constant", [], "weight", [
              bytesField(
                5,
                Buffer.concat([
                  bytesField(1, "value"),
                  bytesField(5, tensor),
                  varintField(20, 4),
                ]),
              ),
            ]),
          ]
        : []),
      node("Transpose", ["x"], "transposed", [perm]),
      node("Transpose", ["transposed"], "restored", [perm]),
      node("Transpose", ["restored"], "transposedAgain", [perm]),
      node("Transpose", ["transposedAgain"], "restoredAgain", [perm]),
      ...Array.from({ length: 2000 }, (_, i) =>
        node("Relu", [i ? `r${i - 1}` : "restoredAgain"], `r${i}`),
      ),
      node("Add", ["r1999", "weight"], "y"),
    ];
    const file = path.join(directory, `${storage}.onnx`);
    const model = memoryTestModel([1, size / 4], {
      nodes,
      initializers: storage === "Constant" ? [] : [tensor],
    });
    if (external) {
      const files = await model.serializeFiles(size, "weight");
      writeFileSync(file, files.model);
      for (const weight of files.weights)
        writeFileSync(path.join(directory, weight.name), weight.bytes);
    } else {
      writeFileSync(file, await model.serialize());
    }
    const measurement = JSON.parse(
      execFileSync(
        process.execPath,
        [
          "--expose-gc",
          "-e",
          `
          const assert = require("node:assert/strict");
          const { readFileSync } = require("node:fs");
          const { loadModel, loadModelFile } = require(${JSON.stringify(require.resolve("../dist/graph"))});
          (async () => {
            const source = loadModel(readFileSync(${JSON.stringify(file)}), "large");
            const preview = await source.previewFusion("TransposeTranspose", ${JSON.stringify(file)});
            assert.equal(preview.matches.length, 3);
            global.gc();
            const before = process.memoryUsage.rss();
            let peak = before;
            const sample = () => { peak = Math.max(peak, process.memoryUsage.rss()); };
            const sampling = setInterval(sample, 1);
            sampling.unref();
            const clones = [preview.model.clone(), preview.model.clone()];
            sample();
            const started = process.hrtime.bigint();
            const optimized = await clones[0].optimize(["TransposeTranspose"], "Optimize");
            const elapsedMs = Number(process.hrtime.bigint() - started) / 1e6;
            sample();
            const matched = await clones[1].previewFusion("TransposeTranspose");
            sample();
            clearInterval(sampling);
            global.gc();
            const recordingBefore = process.memoryUsage.rss();
            let recordingPeak = recordingBefore;
            const sampleRecording = () => { recordingPeak = Math.max(recordingPeak, process.memoryUsage.rss()); };
            const recordingSampling = setInterval(sampleRecording, 1);
            const recorded = await optimized.recordRewriting("Large", false);
            sampleRecording();
            clearInterval(recordingSampling);
            assert.deepEqual(recorded.graph(), optimized.graph());
            assert.equal(matched.matches.length, 3);
            optimized.verify();
            assert.equal(optimized.optimizationReport().rewrites, 2);
            const lazy = await loadModelFile(${JSON.stringify(file)}, "large");
            const lazyOptimized = await lazy.optimize(["TransposeTranspose"], "Optimize");
            global.gc();
            const prefixBefore = process.memoryUsage.rss();
            let prefixPeak = prefixBefore;
            const samplePrefix = () => { prefixPeak = Math.max(prefixPeak, process.memoryUsage.rss()); };
            const prefixSampling = setInterval(samplePrefix, 1);
            const prefix = await lazyOptimized.fusionPrefix(1);
            samplePrefix();
            const savedPrefix = await recorded.fusionPrefix(1);
            samplePrefix();
            clearInterval(prefixSampling);
            assert.equal(prefix.fusionHistory()[0].matches.length, 1);
            assert.deepEqual(prefix.externalDataLocations(), lazyOptimized.externalDataLocations());
            if (${JSON.stringify(external)})
              assert.deepEqual(
                prefix.graph().nodes.map(({ opType, inputs, outputs }) => ({ opType, inputs, outputs })),
                savedPrefix.graph().nodes.map(({ opType, inputs, outputs }) => ({ opType, inputs, outputs })),
              );
            else
              assert.deepEqual(prefix.graph(), savedPrefix.graph());
            const increase = peak - before;
            console.log(JSON.stringify({
              increase,
              recordingIncrease: recordingPeak - recordingBefore,
              prefixIncrease: prefixPeak - prefixBefore,
              elapsedMs,
              matchingTimeNs: optimized.optimizationReport().matchingTimeNs,
            }));
          })().catch(error => { console.error(error); process.exitCode = 1; });
          `,
        ],
        { encoding: "utf8" },
      ),
    );
    t.diagnostic(`${storage}: ${JSON.stringify(measurement)}`);
    assert.ok(
      measurement.increase < (size * 3) / 4,
      `${storage}: snapshots allocated ${measurement.increase} bytes`,
    );
    assert.ok(
      measurement.recordingIncrease < (size * 3) / 4,
      `${storage}: recording allocated ${measurement.recordingIncrease} bytes`,
    );
    assert.ok(
      measurement.prefixIncrease < (size * 3) / 4,
      `${storage}: partial replay allocated ${measurement.prefixIncrease} bytes`,
    );
    assert.ok(
      measurement.matchingTimeNs < 3e9,
      `${storage}: matching exceeded three seconds`,
    );
  }
});

test("explains one native pattern/node without changing matching, history or the source model", async () => {
  const source = loadModel(modelBytes("fusion.onnx"), "fusion");
  const original = source.graph();
  const matched = await source.explainFusion("TransposeTranspose", 0);
  assert.equal(matched.status, "matched");
  assert.equal(matched.pattern, "TransposeTranspose");
  assert.equal(matched.anchor, 0);
  const rejected = await source.explainFusion("TransposeTranspose", 1);
  assert.equal(rejected.status, "rejected");
  assert.equal(rejected.anchor, 1);
  assert.equal(rejected.candidate, 1);
  assert.match(rejected.reason, /Transpose/);
  assert.match(rejected.source.file, /transpose_pattern\.cc$/);
  assert.ok(rejected.source.line > 0);
  const incompatible = await source.explainFusion("TransposeTranspose", 4);
  assert.equal(incompatible.status, "op-type-mismatch");
  assert.match(incompatible.reason, /MatMul.*FastOpType.*Transpose/);
  assert.equal(incompatible.source, undefined);
  assert.deepEqual(source.graph(), original);
  assert.equal(source.fusionCount(), 0);
  for (const index of [-1, 5, 0.5, NaN, Infinity])
    assert.throws(
      () => source.explainFusion("TransposeTranspose", index),
      /Invalid diagnostic node index/,
    );
  assert.throws(() => source.explainFusion("unknown", 0), /Unknown|registered/);
  const preview = await source.previewFusion("TransposeTranspose");
  assert.deepEqual(
    preview.matches.map((match) => match.anchor),
    [0, 2],
  );
  const fused = await preview.model.applyFusion("TransposeTranspose", [0]);
  assert.equal(fused.fusionCount(), 1);
});

test("retains native optimizer reports for changed and no-op snapshots, clone and undo", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = optimizationModel();
  assert.equal(source.optimizationReport(), null);
  const started = process.hrtime.bigint();
  const optimized = await source.optimize(["TransposeTranspose"], "Optimize");
  const elapsedNs = Number(process.hrtime.bigint() - started);
  const report = optimized.optimizationReport();
  assert.ok(report.wallTimeNs > 0);
  assert.ok(report.wallTimeNs <= elapsedNs);
  assert.ok(report.wallTimeNs >= report.totalTimeNs);
  assert.ok(report.iterations > 0);
  assert.ok(report.rewrites > 0);
  const transpose = report.patterns.find(
    (pattern) => pattern.name === "TransposeTranspose",
  );
  assert.equal(transpose.matches, 1);
  assert.ok(transpose.attempts >= transpose.matches);
  assert.ok(transpose.matchTimeNs >= 0);
  assert.ok(transpose.applyTimeNs >= 0);
  assert.ok(
    transpose.noMatches.some(
      (reason) =>
        reason.occurrences > 0 &&
        reason.sourceLine > 0 &&
        reason.reason &&
        reason.sourceFile,
    ),
  );
  assert.equal(
    report.totalTimeNs,
    report.matchingTimeNs +
      report.rewritingTimeNs +
      report.cleanupTimeNs +
      report.moveShapeAndSizeTimeNs +
      report.constantFoldingTimeNs +
      report.subgraphOptimizationTimeNs,
  );
  assert.deepEqual(optimized.clone().optimizationReport(), report);
  const detached = optimized.optimizationReport();
  detached.patterns.length = 0;
  assert.deepEqual(optimized.optimizationReport(), report);
  assert.equal(optimized.undoFusion().optimizationReport(), null);
  assert.equal(source.optimizationReport(), null);
  const preview = await optimized.previewFusion("MatMulAdd");
  assert.deepEqual(preview.model.optimizationReport(), report);
  const fused = await preview.model.applyFusion("MatMulAdd", [
    preview.matches[0].anchor,
  ]);
  assert.equal(fused.optimizationReport(), null);
  assert.deepEqual(fused.undoFusion().optimizationReport(), report);
  const noop = await optimized.optimize(["TransposeTranspose"], "Optimize");
  assert.equal(noop.optimizationReport().rewrites, 0);
  assert.ok(noop.optimizationReport().wallTimeNs > 0);
  assert.equal(noop.fusionCount(), optimized.fusionCount());
  assert.deepEqual(noop.graph(), optimized.graph());
  assert.equal(noop.undoFusion().optimizationReport(), null);
  const relu = loadModel(modelBytes("relu.onnx"), "relu");
  const unchanged = await relu.optimize(["TransposeTranspose"], "Optimize");
  assert.equal(unchanged.optimizationReport().rewrites, 0);
  assert.ok(unchanged.optimizationReport().wallTimeNs > 0);
  assert.equal(unchanged.fusionCount(), 0);
});

function nestedOptimizationModelBytes(
  depth,
  alias = false,
  lateMetadata = false,
) {
  const value = (name, type = 1, dims = [2, 2]) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, type),
            bytesField(
              2,
              Buffer.concat(
                dims.map((dim) => bytesField(1, varintField(1, dim))),
              ),
            ),
          ]),
        ),
      ),
    ]);
  const node = (op, inputs, output, attributes = []) =>
    bytesField(
      1,
      Buffer.concat([
        ...inputs.map((name) => bytesField(1, name)),
        bytesField(2, output),
        bytesField(4, op),
        ...attributes,
      ]),
    );
  const graph = (level, output) =>
    Buffer.concat([
      ...(level
        ? [
            node(
              "If",
              ["cond"],
              output,
              ["then_branch", "else_branch"].map((name) =>
                bytesField(
                  5,
                  Buffer.concat([
                    bytesField(1, name),
                    bytesField(6, graph(level - 1, "result")),
                    varintField(20, 5),
                  ]),
                ),
              ),
            ),
          ]
        : [
            node("Identity", [alias ? "source" : "x"], "copied"),
            node("MatMul", ["copied", "w"], "product"),
            node("Add", ["product", "b"], output),
          ]),
      bytesField(2, "branch"),
      bytesField(12, value(output)),
    ]);
  return Buffer.concat([
    varintField(1, 9),
    bytesField(8, varintField(2, 18)),
    bytesField(
      7,
      Buffer.concat([
        ...(lateMetadata
          ? ["xt", "a"].map((output, i) =>
              node("Transpose", [i ? "xt" : "x"], output, [
                bytesField(
                  5,
                  Buffer.concat([
                    bytesField(1, "perm"),
                    varintField(8, 1),
                    varintField(8, 0),
                    varintField(20, 7),
                  ]),
                ),
              ]),
            )
          : []),
        ...(alias ? [node("Identity", ["x"], "source")] : []),
        graph(depth, "y"),
        ...(lateMetadata
          ? [
              node("Shape", ["a"], "metadata"),
              bytesField(12, value("a")),
              bytesField(12, value("metadata", 7, [2])),
            ]
          : []),
        ...["x", "w", "b"].map((name) => bytesField(11, value(name))),
        bytesField(11, value("cond", 9, [])),
      ]),
    ),
  ]);
}

function inspectScopedGraphs(model, path = []) {
  const graph = model.graph(false, path);
  return {
    graph,
    children: graph.nodes.flatMap((node) =>
      node.attributes.flatMap((attribute) =>
        (attribute.graphs ?? []).map((child) =>
          inspectScopedGraphs(model, child.path),
        ),
      ),
    ),
  };
}

test("preserves nested scope identities through canonicalization, fusion and rewriting replay", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  for (const [depth, alias] of [
    [1, false],
    [2, true],
  ]) {
    const source = loadModel(
      nestedOptimizationModelBytes(depth, alias),
      "nested",
    );
    const original = inspectScopedGraphs(source);
    const preview = await source.previewFusion("IdentityRemoval");
    assert.deepEqual(preview.matches[0].nodes, alias ? [0, 1] : [0]);
    assert.deepEqual(
      preview.matches[0].replacement.map((node) => node.opType),
      ["If"],
    );
    const cleaned = await preview.model.applyFusion("IdentityRemoval", [0]);
    const optimized = await source.optimize(["MatMulAdd"], "Optimize");
    const continued = await cleaned.optimize(["MatMulAdd"], "Optimize");
    const result = inspectScopedGraphs(optimized);
    const cleanedResult = inspectScopedGraphs(
      await optimized.optimize([], "IdentityRemoval"),
    );
    assert.deepEqual(inspectScopedGraphs(continued), cleanedResult);
    const leaves = (tree) =>
      tree.children.length
        ? tree.children.flatMap(leaves)
        : [tree.graph.nodes.map((node) => node.opType)];
    assert.deepEqual(
      leaves(result),
      Array.from({ length: 2 ** depth }, () => ["Identity", "Gemm"]),
    );
    assert.equal(
      optimized
        .fusionHistory()[0]
        .matches.filter((match) => match.pattern === "MatMulAdd").length,
      2 ** depth,
    );
    assert.deepEqual(inspectScopedGraphs(optimized.undoFusion()), original);
    assert.deepEqual(inspectScopedGraphs(source), original);
    for (const model of [optimized, continued]) {
      model.verify();
      const bytes = Buffer.from(
        await model.serialize(undefined, undefined, true),
      );
      const [plan] = rewritingPlans(bytes);
      assert.deepEqual(
        inspectScopedGraphs(loadModel(plan.bytes, "replayed")),
        inspectScopedGraphs(model),
      );
      const saved = loadModel(bytes, "saved");
      const replayed = await saved.applyRewritingScenario(
        saved.rewritingScenarios()[0].name,
        true,
      );
      assert.deepEqual(
        inspectScopedGraphs(replayed),
        inspectScopedGraphs(model),
      );
    }
  }
});

test("replays nested optimization after a fusion finalizes the parent node order", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = loadModel(
    nestedOptimizationModelBytes(1, false, true),
    "nested-metadata",
  );
  const fused = await source.applyFusion("TransposeTranspose", [0]);
  assert.deepEqual(
    fused.graph().nodes.map((node) => node.opType),
    ["Identity", "If", "Shape"],
  );
  const optimized = await fused.optimize(["MatMulAdd"], "Optimize");
  const report = optimized.optimizationReport();
  assert.equal(report.subgraphs.length, 2);
  assert.ok(
    report.subgraphs.every(
      (subgraph) =>
        subgraph.path.length === 1 &&
        subgraph.rewrites > 0 &&
        subgraph.iterations > 0 &&
        subgraph.elapsedTimeNs >= 0,
    ),
  );
  assert.ok(
    report.rewrites >=
      report.subgraphs.reduce((sum, subgraph) => sum + subgraph.rewrites, 0),
  );
  assert.equal(
    report.patterns.find((pattern) => pattern.name === "MatMulAdd").matches,
    2,
  );
  assert.deepEqual(
    inspectScopedGraphs(optimized).children.map((child) =>
      child.graph.nodes.map((node) => node.opType),
    ),
    [
      ["Identity", "Gemm"],
      ["Identity", "Gemm"],
    ],
  );
  assert.deepEqual(
    inspectScopedGraphs(optimized.undoFusion()),
    inspectScopedGraphs(fused),
  );
  const bytes = Buffer.from(
    await optimized.serialize(undefined, undefined, true),
  );
  const [plan] = rewritingPlans(bytes);
  assert.deepEqual(
    inspectScopedGraphs(loadModel(plan.bytes, "replayed")),
    inspectScopedGraphs(optimized),
  );
  const saved = loadModel(bytes, "saved");
  const scenario = saved.rewritingScenarios()[0];
  assert.ok(scenario.steps.some((step) => step.pattern === "MatMulAdd"));
  const replayed = await saved.applyRewritingScenario(scenario.name, true);
  assert.deepEqual(
    inspectScopedGraphs(replayed),
    inspectScopedGraphs(optimized),
  );
});

function rotaryModelBytes() {
  const value = (name, shape) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(
              2,
              Buffer.concat(
                shape.map((dim) => bytesField(1, varintField(1, dim))),
              ),
            ),
          ]),
        ),
      ),
    ]);
  const integer = (name, number) =>
    bytesField(
      5,
      Buffer.concat([
        bytesField(1, name),
        varintField(3, number),
        varintField(20, 2),
      ]),
    );
  const node = (op, inputs, outputs, attributes = []) =>
    bytesField(
      1,
      Buffer.concat([
        ...inputs.map((name) => bytesField(1, name)),
        ...outputs.map((name) => bytesField(2, name)),
        bytesField(4, op),
        ...attributes,
      ]),
    );
  return Buffer.concat([
    varintField(1, 9),
    bytesField(8, varintField(2, 18)),
    bytesField(
      7,
      Buffer.concat([
        node(
          "Split",
          ["X"],
          ["x1", "x2"],
          [integer("axis", 3), integer("num_outputs", 2)],
        ),
        node("Neg", ["x2"], ["negated"]),
        node("Concat", ["negated", "x1"], ["rotated"], [integer("axis", 3)]),
        node("Mul", ["rotated", "sin"], ["rotated_sin"]),
        node("Mul", ["X", "cos"], ["scaled"]),
        node("Add", ["rotated_sin", "scaled"], ["Y"]),
        bytesField(2, "rotary"),
        bytesField(11, value("X", [1, 2, 3, 8])),
        bytesField(11, value("cos", [3, 8])),
        bytesField(11, value("sin", [3, 8])),
        bytesField(12, value("Y", [1, 2, 3, 8])),
      ]),
    ),
  ]);
}

function tracingModelBytes(names, edits) {
  const node = (name) =>
    Buffer.concat([
      bytesField(1, "x"),
      bytesField(2, name),
      bytesField(3, name),
      bytesField(4, "Relu"),
    ]);
  return Buffer.concat([
    bytesField(
      7,
      Buffer.concat(names.map((name) => bytesField(1, node(name)))),
    ),
    bytesField(
      1001,
      Buffer.concat([
        bytesField(1, "trace"),
        bytesField(
          2,
          Buffer.concat(
            edits.map(({ removed, added, nested }) =>
              bytesField(
                1,
                Buffer.concat([
                  bytesField(1, "Trace test"),
                  ...(nested ? [bytesField(2, "nested")] : []),
                  ...removed.map((index) => varintField(3, index)),
                  ...added.map(([name]) => bytesField(5, node(name))),
                  ...added.map(([, position]) => varintField(6, position)),
                ]),
              ),
            ),
          ),
        ),
      ]),
    ),
  ]);
}

test("resolves rewrite provenance through replacements, deletions and reordering", () => {
  const bytes = tracingModelBytes(
    ["a", "b", "c", "d"],
    [
      { removed: [0, 2], added: [["f", 1]] },
      {
        removed: [1],
        added: [
          ["f", 0],
          ["g", 2],
        ],
      },
      { removed: [2, 3], added: [["h", 1]] },
      { removed: [0], added: [] },
      { removed: [999], added: [], nested: true },
      { removed: [], added: [] },
      {
        removed: [0, 1],
        added: [
          ["b", 0],
          ["h", 1],
        ],
      },
    ],
  );
  const result = traceRewritings(bytes);
  assert.deepEqual(result.order, ["b", "h"]);
  assert.deepEqual(result.history, [
    [[], [0], [], [1]],
    [[], [1], [1], [], [], [], [0, 1]],
  ]);
  const reference = traceRewritings(bytes, true);
  assert.deepEqual(result.order, reference.order);
  assert.deepEqual(result.history, reference.history);
});

test("tracks independent rewrites without changing earlier selections", () => {
  const names = Array.from({ length: 256 }, (_, i) => `original-${i}`);
  const bytes = tracingModelBytes(
    names,
    names.map((_, i) => ({
      removed: [i],
      added: [[`replacement-${i}`, i]],
    })),
  );
  const result = traceRewritings(bytes);
  assert.deepEqual(
    result.order,
    names.map((_, i) => `replacement-${i}`),
  );
  const selections = names.map((_, i) => [i]);
  assert.deepEqual(result.history, [selections, selections]);
  const reference = traceRewritings(bytes, true);
  assert.deepEqual(result.history, reference.history);
});

test("inspects long saved rewriting scenarios with indexed node provenance", () => {
  const names = Array.from({ length: 10000 }, (_, i) => `original-${i}`);
  const bytes = tracingModelBytes(
    names,
    Array.from({ length: 500 }, (_, i) => ({
      removed: [i],
      added: [[`replacement-${i}`, i]],
    })),
  );
  const saved = loadModel(
    Buffer.concat([varintField(1, 9), bytes]),
    "Large saved scenario",
  );
  const [scenario] = saved.rewritingScenarios();
  assert.equal(scenario.steps.length, 500);
  assert.deepEqual(scenario.steps[0].nodes, [0]);
  for (const [i, step] of scenario.steps.entries()) {
    assert.equal(step.inspectionError, undefined);
    assert.equal(step.impact.before[0].name, names[i]);
    assert.equal(step.impact.after[0].name, `replacement-${i}`);
  }
});

test("agrees with sequential tracing across mixed deterministic rewrite sequences", () => {
  const names = Array.from({ length: 32 }, (_, i) => `original-${i}`);
  let current = [...names];
  let seed = 42;
  const random = (limit) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed % limit;
  };
  const edits = [];
  for (let step = 0; step < 200; ++step) {
    const removed = [];
    const count = Math.min(current.length, random(4));
    while (removed.length < count) {
      const index = random(current.length);
      if (!removed.includes(index)) removed.push(index);
    }
    const keep = current.filter((_, i) => !removed.includes(i));
    const size = random(4);
    const positions = [];
    while (positions.length < size) {
      const index = random(keep.length + size);
      if (!positions.includes(index)) positions.push(index);
    }
    positions.sort((a, b) => a - b);
    const added = positions.map((position, i) => [
      i === 0 && removed.length && random(2)
        ? current[removed[0]]
        : `added-${step}-${i}`,
      position,
    ]);
    edits.push({ removed, added });
    for (const [name, position] of added) keep.splice(position, 0, name);
    current = keep;
  }
  const bytes = tracingModelBytes(names, edits);
  const result = traceRewritings(bytes);
  const reference = traceRewritings(bytes, true);
  assert.deepEqual(result.order, current);
  assert.deepEqual(result.order, reference.order);
  assert.deepEqual(result.history, reference.history);
});

test("optimizes function-generating patterns and replays their declarations", async () => {
  const source = loadModel(rotaryModelBytes(), "rotary");
  const optimized = await source.optimize(
    ["FunctionHalfRotaryEmbedding"],
    "Optimize",
  );
  optimized.verify();
  const [call] = optimized.graph().nodes;
  assert.equal(call.opType, "HalfRotaryEmbedding");
  assert.equal(call.domain, "intermediate");
  assert.ok(optimized.graph(false, call.function.path).nodes.length > 1);
  assert.deepEqual(optimized.fusionHistory()[0].matches.at(-1).nodes, [0]);
  assert.deepEqual(optimized.undoFusion().graph(), source.graph());
  const bytes = Buffer.from(
    await optimized.serialize(undefined, undefined, true),
  );
  const [plan] = rewritingPlans(bytes);
  assert.deepEqual(
    loadModel(plan.bytes, "replayed").graph(),
    optimized.graph(),
  );
  const saved = loadModel(bytes, "saved");
  const replayed = await saved.applyRewritingScenario(
    saved.rewritingScenarios()[0].name,
    true,
  );
  assert.deepEqual(replayed.graph(), optimized.graph());
  assert.deepEqual(
    replayed.graph(false, replayed.graph().nodes[0].function.path),
    optimized.graph(false, call.function.path),
  );
});

test("rejects empty global-pass applications without corrupting pipeline history", async () => {
  const relu = loadModel(modelBytes("relu.onnx"), "relu");
  const source = loadModel(
    pipelineBytes({
      prefill: readFileSync(
        path.join(__dirname, "../examples/optimization.onnx"),
      ),
      decode: modelBytes("relu.onnx"),
    }),
    "cleanup.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const edited = await source.applyFusion("IdentityRemoval", [0], prefill);
  const history = edited.fusionHistory();
  for (const pass of [
    "IdentityRemoval",
    "ConstantFolding",
    "RemoveUnusedNodes",
  ]) {
    await assert.rejects(relu.applyFusion(pass, [0]), /no longer applicable/);
    await assert.rejects(
      edited.applyFusion(pass, [0], [{ pipeline: "decode" }]),
      /no longer applicable/,
    );
    assert.deepEqual(edited.fusionHistory(), history);
  }
  assert.deepEqual(
    edited.undoFusion().graph(false, prefill),
    source.graph(false, prefill),
  );
});

test("previews global cleanup passes independently, folds real values and preserves undo and saved rewritings", async () => {
  const source = optimizationModel();
  const original = source.graph();
  const identityPreview = await source.previewFusion("IdentityRemoval");
  assert.equal(identityPreview.matches[0].global, true);
  assert.equal(
    identityPreview.matches[0].replacement.some(
      (node) => node.opType === "Identity",
    ),
    false,
  );
  const identities = await identityPreview.model.applyFusion(
    "IdentityRemoval",
    [0],
  );
  const foldingPreview = await identities.previewFusion("ConstantFolding");
  const folded = await foldingPreview.model.applyFusion("ConstantFolding", [0]);
  assert.deepEqual(source.graph(), original);
  assert.equal(identities.fusionCount(), 1);
  assert.equal(folded.fusionCount(), 2);
  assert.equal(
    identities.graph().nodes.some((node) => node.opType === "Identity"),
    false,
  );
  assert.equal(
    identities.graph().nodes.find((node) => node.name === "transpose")
      .inputs[0],
    "x",
  );
  const graph = folded.graph();
  const foldedMatch = folded
    .fusionHistory(true)
    .at(-1)
    .matches.find((match) => match.pattern === "ConstantFolding");
  assert.ok(
    foldedMatch.impact.before.some((node) => node.name === "constant_sum"),
  );
  assert.ok(foldedMatch.impact.addedInitializers > 0);
  assert.equal(
    graph.nodes.some((node) => node.name === "constant_sum"),
    false,
  );
  assert.equal(
    graph.nodes.find((node) => node.name === "matmul").parameters[0].value,
    "[2, 0, 0, 2]",
  );
  folded.verify();
  assert.deepEqual(folded.undoFusion().graph(), identities.graph());
  assert.deepEqual(folded.undoFusion().undoFusion().graph(), original);
  const noMatches = await folded.previewFusion("ConstantFolding");
  assert.deepEqual(noMatches.matches, []);
  const noop = noMatches.model;
  assert.equal(noop.fusionCount(), folded.fusionCount());
  assert.deepEqual(noop.graph(), graph);
  assert.deepEqual(noop.undoFusion().graph(), identities.graph());
  const plain = loadModel(await folded.serialize(), "plain");
  assert.deepEqual(plain.graph(), graph);
  assert.deepEqual(plain.rewritingScenarios(), []);
  const saved = loadModel(
    await folded.serialize(undefined, undefined, true),
    "saved",
  );
  assert.deepEqual(saved.graph(), original);
  const scenario = saved.rewritingScenarios().at(-1);
  assert.deepEqual(
    scenario.steps
      .filter((step) => !step.pattern.startsWith("Finalize"))
      .map((step) => step.pattern),
    ["IdentityRemoval", "ConstantFolding"],
  );
  const replayed = await saved.applyRewritingScenario(scenario.name, true);
  assert.deepEqual(replayed.graph(), graph);
});

test("matches and applies unused-code removal including initializer-only changes", async () => {
  const source = optimizationModel();
  assert.ok(source.fusionPatterns().includes("RemoveUnusedNodes"));
  const preview = await source.previewFusion("RemoveUnusedNodes");
  assert.equal(preview.matches.length, 1);
  assert.equal(preview.matches[0].global, true);
  assert.deepEqual(preview.matches[0].replacement, []);
  const cleaned = await preview.model.applyFusion("RemoveUnusedNodes", [0]);
  assert.equal(
    cleaned.graph().nodes.some((node) => node.name === "unused_relu"),
    false,
  );
  assert.ok(source.graph().nodes.some((node) => node.name === "unused_relu"));
  const folding = await cleaned.previewFusion("ConstantFolding");
  const folded = await folding.model.applyFusion("ConstantFolding", [0]);
  const unused = await folded.previewFusion("RemoveUnusedNodes");
  assert.equal(unused.matches.length, 1);
  assert.deepEqual(unused.matches[0].nodes, []);
  const result = await unused.model.applyFusion("RemoveUnusedNodes", [0]);
  const cleanup = result.fusionHistory(true).at(-1).matches[0];
  assert.deepEqual(cleanup.nodes, []);
  assert.deepEqual(cleanup.impact.before, []);
  assert.deepEqual(cleanup.impact.after, []);
  assert.ok(cleanup.impact.removedInitializers > 0);
  assert.ok(result.graph().initializerCount < folded.graph().initializerCount);
  assert.deepEqual(result.graph().nodes, folded.graph().nodes);
  assert.equal(result.fusionCount(), 3);
  assert.deepEqual(result.undoFusion().graph(), folded.graph());
  const saved = loadModel(
    await result.serialize(undefined, undefined, true),
    "saved",
  );
  const replayed = await saved.applyRewritingScenario(
    saved.rewritingScenarios()[0].name,
    true,
  );
  assert.deepEqual(replayed.graph(), result.graph());
  await assert.rejects(
    source.applyFusion(["IdentityRemoval", "RemoveUnusedNodes"], [0, 0]),
    /global pass individually/,
  );
});

test("exposes native pattern sets including explicitly enabled Layer patterns", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = optimizationModel();
  const catalog = source.optimizationPatterns();
  assert.equal(
    new Set(catalog.map((pattern) => pattern.name)).size,
    catalog.length,
  );
  for (const pattern of catalog) {
    assert.ok(pattern.groups.includes("all"));
    assert.equal(typeof pattern.enabledByDefault, "boolean");
  }
  const layer = catalog.find((pattern) => pattern.name === "RepeatedLayer");
  assert.deepEqual(layer.groups, ["Layer", "all"]);
  assert.equal(layer.enabledByDefault, false);
  assert.ok(source.fusionPatterns().includes(layer.name));
  for (const name of ["L1", "L2"]) {
    const members = catalog.filter((pattern) => pattern.groups.includes(name));
    assert.ok(members.length > 0);
    assert.ok(members.every((pattern) => pattern.enabledByDefault));
    const optimized = await source.optimize(
      members.map((pattern) => pattern.name),
      "Optimize",
    );
    assert.ok(optimized.optimizationReport());
  }
  assert.deepEqual(source.optimizationPatterns(), catalog);
});

test("function declaration comparison ignores annotation ordering without hiding conflicts", () => {
  const definition = ({
    metadata = [
      ["tag", "SHAPE"],
      ["constant", "true"],
    ],
    opType = "Identity",
    opset = 18,
  } = {}) =>
    Buffer.concat([
      bytesField(1, "Block"),
      bytesField(4, "X"),
      bytesField(5, "Y"),
      bytesField(
        7,
        Buffer.concat([
          bytesField(1, "X"),
          bytesField(2, "Y"),
          bytesField(4, opType),
        ]),
      ),
      bytesField(9, varintField(2, opset)),
      bytesField(10, "test"),
      bytesField(
        12,
        Buffer.concat([
          bytesField(1, "Y"),
          ...metadata.map(([key, value]) =>
            bytesField(
              4,
              Buffer.concat([
                ...(key === undefined ? [] : [bytesField(1, key)]),
                bytesField(2, value),
              ]),
            ),
          ),
        ]),
      ),
    ]);
  const compare = (left, right) =>
    equalFunctionDeclarations(
      Buffer.concat([
        bytesField(25, definition(left)),
        bytesField(25, definition(right)),
      ]),
    );
  assert.deepEqual(
    compare(
      {},
      {
        metadata: [
          ["constant", "true"],
          ["tag", "SHAPE"],
        ],
      },
    ),
    { equal: true, difference: "", unchanged: true },
  );
  for (const [change, field] of [
    [
      {
        metadata: [
          ["tag", "SHAPE"],
          ["constant", "false"],
        ],
      },
      "metadata_props",
    ],
    [
      {
        metadata: [
          ["other", "SHAPE"],
          ["constant", "true"],
        ],
      },
      "metadata_props",
    ],
    [{ metadata: [["tag", "SHAPE"]] }, "metadata_props"],
    [{ opType: "Relu" }, "op_type"],
    [{ opset: 19 }, "version"],
  ]) {
    const result = compare({}, change);
    assert.equal(result.equal, false);
    assert.ok(result.difference.includes(field), result.difference);
    assert.equal(result.unchanged, true);
  }
  const presence = compare(
    { metadata: [[undefined, "value"]] },
    { metadata: [["", "value"]] },
  );
  assert.equal(presence.equal, false);
  assert.match(presence.difference, /key/);
  assert.equal(presence.unchanged, true);
});

test("uses the full catalog and native priorities without absorbing Gemm output transposes", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const source = optimizationModel();
  const catalog = source.optimizationPatterns();
  assert.equal(source.fusionPatterns().includes("GemmTranspose"), false);
  assert.ok(catalog.some((pattern) => pattern.name === "GemmTranspose"));
  const selected = ["TransposeTranspose", "MatMulAdd", "GemmTranspose"];
  const optimized = await source.optimize(selected, "Optimize");
  const all = await source.optimize(
    catalog.map((pattern) => pattern.name),
    "Optimize",
  );
  const patterns = optimized
    .fusionHistory()[0]
    .matches.map((match) => match.pattern);
  assert.ok(patterns.includes("MatMulAdd"));
  assert.equal(patterns.includes("GemmTranspose"), false);
  assert.ok(
    optimized
      .graph()
      .nodes.some(
        (node) =>
          node.name === "output_transpose" && node.opType === "Transpose",
      ),
  );
  assert.ok(patterns.includes("TransposeTranspose"));
  assert.equal(optimized.fusionCount(), 1);
  assert.equal(
    optimized.graph().nodes.some((node) => node.name === "unused_relu"),
    false,
  );
  assert.ok(optimized.graph().nodes.some((node) => node.opType === "Identity"));
  assert.equal(
    optimized.graph().nodes.some((node) => node.opType === "MatMul"),
    false,
  );
  assert.ok(optimized.graph().nodes.some((node) => node.opType === "Gemm"));
  assert.ok(
    all
      .fusionHistory()[0]
      .matches.some((match) => match.pattern === "PartitionGroup"),
  );
  assert.deepEqual(all.undoFusion().graph(), source.graph());
  assert.deepEqual(optimized.undoFusion().graph(), source.graph());
  const transposeOnly = await source.optimize(
    ["TransposeTranspose"],
    "Optimize",
  );
  assert.ok(
    transposeOnly.graph().nodes.some((node) => node.opType === "MatMul"),
  );
  assert.equal(
    transposeOnly.graph().nodes.some((node) => node.opType === "Gemm"),
    false,
  );
  const manual = await source.applyFusion("TransposeTranspose", [2]);
  const continued = await manual.optimize(selected, "Optimize");
  assert.equal(continued.fusionCount(), 2);
  assert.deepEqual(continued.undoFusion().graph(), manual.graph());
  const bytes = Buffer.from(
    await continued.serialize(undefined, undefined, true),
  );
  const freshReplay = execFileSync(
    process.execPath,
    [
      "-e",
      `const {loadModel}=require('./dist/graph');
       const model=loadModel(require('node:fs').readFileSync(0),'saved');
       model.applyRewritingScenario(model.rewritingScenarios()[0].name,true)
         .then(result=>console.log(JSON.stringify(result.graph())))
         .catch(error=>{console.error(error);process.exitCode=1;});`,
    ],
    { input: bytes },
  );
  assert.deepEqual(JSON.parse(freshReplay), continued.graph());
  const plans = rewritingPlans(bytes);
  assert.equal(plans.length, 1);
  assert.deepEqual(
    loadModel(plans[0].bytes, "replayed").graph(),
    continued.graph(),
  );
  const loaded = loadModel(bytes, "saved");
  const replayed = await loaded.applyRewritingScenario(
    loaded.rewritingScenarios()[0].name,
    true,
  );
  assert.deepEqual(replayed.graph(), continued.graph());
  const relu = loadModel(modelBytes("relu.onnx"), "relu");
  const noop = await relu.optimize(selected, "Optimize");
  assert.equal(noop.fusionCount(), 0);
  assert.deepEqual(noop.graph(), relu.graph());
  assert.throws(
    () => source.optimize(["unknown"], "Optimize"),
    /Unknown|unknown|registered/,
  );
  assert.throws(
    () => source.optimize(["TransposeTranspose"], "ConstantFolding"),
    /Global passes/,
  );
});

test("optimizes one pipeline stage without adding no-op undo entries or changing other stages", async (t) => {
  if (sdkReplaySkip) return t.skip(sdkReplaySkip);
  const stagePath = [{ pipeline: "prefill" }];
  const source = loadModel(
    pipelineBytes({
      embedding: modelBytes("relu.onnx"),
      prefill: readFileSync(
        path.join(__dirname, "../examples/optimization.onnx"),
      ),
      decode: modelBytes("relu.onnx"),
    }),
    "optimization.pipe-onnx",
  );
  const patterns = source
    .optimizationPatterns(stagePath)
    .map((pattern) => pattern.name);
  const optimized = await source.optimize(
    patterns,
    "Optimize",
    undefined,
    stagePath,
  );
  assert.equal(optimized.fusionCount(), 1);
  assert.equal(optimized.fusionHistory()[0].stage, "prefill");
  assert.ok(optimized.optimizationReport(stagePath).wallTimeNs > 0);
  assert.ok(
    optimized
      .optimizationReport(stagePath)
      .patterns.some((pattern) => pattern.name === "MatMulAdd"),
  );
  assert.equal(optimized.optimizationReport([{ pipeline: "decode" }]), null);
  const diagnosis = await source.explainFusion(
    "TransposeTranspose",
    2,
    undefined,
    stagePath,
  );
  assert.equal(diagnosis.status, "matched");
  assert.throws(() => source.optimizationReport(), /Choose a pipeline stage/);
  await assert.rejects(
    source.explainFusion("TransposeTranspose", 0),
    /Choose a pipeline stage/,
  );
  assert.deepEqual(
    optimized.graph(false, [{ pipeline: "embedding" }]),
    source.graph(false, [{ pipeline: "embedding" }]),
  );
  assert.deepEqual(
    optimized.graph(false, [{ pipeline: "decode" }]),
    source.graph(false, [{ pipeline: "decode" }]),
  );
  const noop = await optimized.optimize([], "IdentityRemoval", undefined, [
    { pipeline: "decode" },
  ]);
  assert.equal(noop.fusionCount(), 1);
  assert.deepEqual(noop.fusionHistory(), optimized.fusionHistory());
  assert.deepEqual(
    noop.undoFusion().graph(false, stagePath),
    source.graph(false, stagePath),
  );
  assert.equal(noop.undoFusion().optimizationReport(stagePath), null);
  const saved = loadModel(
    await optimized.serialize(undefined, undefined, true),
    "saved.pipe-onnx",
  );
  const replayed = await saved.applyRewritingScenario(
    saved.rewritingScenarios(stagePath)[0].name,
    true,
    undefined,
    stagePath,
  );
  assert.deepEqual(
    replayed.graph(false, stagePath),
    optimized.graph(false, stagePath),
  );
  assert.deepEqual(saved.rewritingState(), { names: [] });
  assert.equal(
    replayed.rewritingState(stagePath).selected,
    saved.rewritingScenarios(stagePath)[0].name,
  );
  assert.deepEqual(
    replayed.withoutFusions().graph(false, stagePath),
    saved.graph(false, stagePath),
  );
  assert.equal(replayed.withoutFusions().fusionCount(), 0);
});

test("records optimized models as new named rewritings or extensions without changing their graphs", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "Named rewritings");
  const first = await original.applyFusion("TransposeTranspose", [0]);
  const ep1 = await first.recordRewriting("EP1", false);
  assert.deepEqual(ep1.graph(), first.graph());
  assert.deepEqual(ep1.rewritingState(), { names: ["EP1"], selected: "EP1" });
  const optimized = await ep1.optimize(["TransposeTranspose"], "Optimize");
  const report = optimized.optimizationReport();
  const appended = await optimized.recordRewriting("EP1", true);
  appended.verify();
  assert.deepEqual(appended.graph(), optimized.graph());
  assert.deepEqual(appended.optimizationReport(), report);
  assert.equal(appended.rewritingScenarios()[0].steps.length, 2);
  assert.equal(ep1.rewritingScenarios()[0].steps.length, 1);
  const ep2 = await optimized.recordRewriting("EP2", false);
  assert.deepEqual(ep2.graph(), optimized.graph());
  const saved = loadModel(
    await ep2.serialize(undefined, undefined, true),
    "Saved named rewritings",
  );
  assert.deepEqual(saved.rewritingState().names, ["EP1", "EP2"]);
  assert.deepEqual(saved.graph(), original.graph());
  for (const [name, expected] of [
    ["EP1", first],
    ["EP2", optimized],
  ]) {
    const replayed = await saved.applyRewritingScenario(name, true);
    assert.deepEqual(replayed.graph(), expected.graph());
  }
  await assert.rejects(
    optimized.recordRewriting("EP1", false),
    /already exists/,
  );
  await assert.rejects(optimized.recordRewriting("missing", true), /Unknown/);
  await assert.rejects(
    original.recordRewriting("empty", false),
    /no native edits/,
  );
  assert.throws(() => first.recordRewriting(" ", false), /non-empty/);
  const partial = await saved.applyRewritingScenario("EP2", false);
  await assert.rejects(
    partial.recordRewriting("EP2", true),
    /complete selected/,
  );
  assert.deepEqual(partial.graph(), first.graph());
  partial.createFunctionPattern([1, 2], "DifferentPair");
  const branched = await partial.applyFusion("DifferentPair", [2]);
  const updated = await branched.recordRewriting("EP2", true);
  assert.deepEqual(updated.graph(), branched.graph());
  const savedBranch = loadModel(
    await updated.serialize(undefined, undefined, true),
    "Branched rewriting",
  );
  assert.deepEqual(
    (await savedBranch.applyRewritingScenario("EP2", true)).graph(),
    branched.graph(),
  );
  assert.deepEqual(
    (await saved.applyRewritingScenario("EP2", true)).graph(),
    optimized.graph(),
  );
  assert.deepEqual(optimized.graph(), ep2.graph());
  const pipeline = new PipelineModel(
    {
      name: "Named stage",
      metadata: [],
      models: { prefill: original.clone(), decode: original.clone() },
      assemble: async () => {
        throw new Error("This test does not serialize the container.");
      },
    },
    "named.pipe-onnx",
  );
  const path = [{ pipeline: "prefill" }];
  const stageFirst = await pipeline.applyFusion(
    "TransposeTranspose",
    [0],
    path,
  );
  const stageFull = await stageFirst.applyFusion(
    "TransposeTranspose",
    [1],
    path,
  );
  const stageRecorded = await stageFull.recordRewriting(
    "Stage",
    false,
    undefined,
    path,
  );
  assert.deepEqual(
    stageRecorded.graph(false, path),
    stageFull.graph(false, path),
  );
  assert.equal(stageRecorded.fusionCount(), 1);
  assert.equal(stageRecorded.fusionHistory().length, 1);
  assert.equal(stageRecorded.fusionHistory()[0].stage, "prefill");
  assert.deepEqual(stageRecorded.rewritingState(path).names, ["Stage"]);
  assert.deepEqual(
    stageRecorded.rewritingState([{ pipeline: "decode" }]).names,
    [],
  );
  assert.deepEqual(
    stageRecorded.graph(false, [{ pipeline: "decode" }]),
    pipeline.graph(false, [{ pipeline: "decode" }]),
  );
});

test("replays and records each selected manual match as an independent rewriting step", async () => {
  for (const [file, patterns, anchors] of [
    ["fusion.onnx", ["TransposeTranspose", "TransposeTranspose"], [0, 2]],
    [
      "fusion.onnx",
      ["Projection", "TransposeTranspose", "TransposeTranspose"],
      [4, 0, 2],
    ],
    ["fusion-scaled.onnx", ["MatMulScaleFusion", "TransposeTranspose"], [4, 0]],
  ]) {
    const original = loadModel(modelBytes(file), "Manual steps");
    if (patterns.includes("Projection"))
      original.createFunctionPattern([4], "Projection");
    const first = await original.applyFusion(patterns[0], [anchors[0]]);
    const full = await original.applyFusion(patterns, anchors);
    const prefix = await full.fusionPrefix(1);
    prefix.verify();
    assert.deepEqual(prefix.graph(), first.graph());
    assert.equal(prefix.fusionHistory()[0].matches.length, 1);
    assert.deepEqual((await full.fusionPrefix(0)).graph(), original.graph());
    if (patterns.length === 3) {
      const second = await first.applyFusion(patterns[1], [anchors[1]]);
      assert.deepEqual((await full.fusionPrefix(2)).graph(), second.graph());
    }
    assert.deepEqual(
      (await full.fusionPrefix(patterns.length)).graph(),
      full.graph(),
    );
    const recorded = await full.recordRewriting("Manual", false);
    assert.equal(
      recorded.rewritingScenarios()[0].steps.length,
      patterns.length,
    );
    assert.equal(recorded.rewritingScenarios()[0].applied, patterns.length);
    assert.deepEqual((await recorded.fusionPrefix(1)).graph(), first.graph());
    const saved = loadModel(
      await recorded.serialize(undefined, undefined, true),
      "Saved manual steps",
    );
    const replayed = await saved.applyRewritingScenario("Manual", false);
    assert.deepEqual(replayed.graph(), first.graph());
    let stepwise = replayed;
    for (let i = 1; i < patterns.length; ++i)
      stepwise = await stepwise.applyRewritingScenario("Manual", false);
    assert.deepEqual(stepwise.graph(), full.graph());
    assert.deepEqual(
      (await saved.applyRewritingScenario("Manual", true)).graph(),
      full.graph(),
    );
  }
});

test("recording interleaved pipeline edits aligns undo order and retains named alternatives", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "Interleaved steps");
  const baseline = (
    await (
      await original.applyFusion("TransposeTranspose", [0])
    ).recordRewriting("Baseline", false)
  ).withoutFusions();
  const source = new PipelineModel(
    {
      name: "Interleaved",
      metadata: [],
      models: { prefill: baseline, decode: original.clone() },
      assemble: async (models) => pipelineBytes(models),
    },
    "interleaved.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const decode = [{ pipeline: "decode" }];
  const first = await source.applyFusion("TransposeTranspose", [0], prefill);
  const other = await first.applyFusion("TransposeTranspose", [0], decode);
  const namedOther = await other.recordRewriting(
    "Decode",
    false,
    undefined,
    decode,
  );
  const full = await namedOther.applyFusion("TransposeTranspose", [1], prefill);
  const recorded = await full.recordRewriting(
    "Prefill",
    false,
    undefined,
    prefill,
  );
  assert.deepEqual(recorded.graph(false, prefill), full.graph(false, prefill));
  assert.deepEqual(recorded.graph(false, decode), full.graph(false, decode));
  assert.deepEqual(
    recorded.fusionHistory().map((operation) => operation.stage),
    ["decode", "prefill"],
  );
  const partial = await recorded.fusionPrefix(2);
  assert.deepEqual(partial.graph(false, prefill), first.graph(false, prefill));
  assert.deepEqual(partial.graph(false, decode), other.graph(false, decode));
  const before = await recorded.fusionPrefix(1);
  assert.equal(before.fusionCount(), 1);
  assert.deepEqual(before.graph(false, prefill), source.graph(false, prefill));
  assert.deepEqual(before.graph(false, decode), other.graph(false, decode));
  assert.deepEqual(before.rewritingState(prefill).names, [
    "Baseline",
    "Prefill",
  ]);
  assert.deepEqual(before.rewritingState(decode).names, ["Decode"]);
  assert.deepEqual(
    recorded.undoFusion().graph(false, decode),
    before.graph(false, decode),
  );
  const empty = before.undoFusion();
  assert.equal(empty.fusionCount(), 0);
  assert.deepEqual(empty.graph(false, prefill), source.graph(false, prefill));
  assert.deepEqual(empty.graph(false, decode), source.graph(false, decode));
  assert.deepEqual(empty.rewritingState(prefill).names, [
    "Baseline",
    "Prefill",
  ]);
  assert.deepEqual(empty.rewritingState(decode).names, ["Decode"]);
  const replayed = await empty.applyRewritingScenario(
    "Prefill",
    true,
    undefined,
    prefill,
  );
  assert.deepEqual(replayed.graph(false, prefill), full.graph(false, prefill));
});

test("restores exactly one rewriting from native batches and independent pipeline stages", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "Exact steps");
  const first = await original.applyFusion("TransposeTranspose", [0]);
  const full = await original.optimize(["TransposeTranspose"], "Optimize");
  assert.equal(full.fusionHistory()[0].matches.length, 2);
  const prefix = await full.fusionPrefix(1);
  prefix.verify();
  assert.deepEqual(prefix.graph(), first.graph());
  assert.deepEqual(prefix.optimizationReport(), full.optimizationReport());
  assert.equal(prefix.fusionHistory()[0].matches.length, 1);
  assert.deepEqual((await full.fusionPrefix(0)).graph(), original.graph());
  assert.deepEqual((await full.fusionPrefix(2)).graph(), full.graph());
  for (const invalid of [-1, 0.5, 3, NaN, Infinity])
    assert.throws(
      () => full.fusionPrefix(invalid),
      /Invalid rewriting step count/,
    );
  const recorded = await full.recordRewriting("EP2", false);
  const saved = loadModel(
    await recorded.serialize(undefined, undefined, true),
    "Saved steps",
  );
  const replayed = await saved.applyRewritingScenario("EP2", true);
  const savedPrefix = await replayed.fusionPrefix(1);
  assert.deepEqual(savedPrefix.graph(), first.graph());
  assert.equal(savedPrefix.rewritingScenarios()[0].applied, 1);
  assert.deepEqual(
    (await savedPrefix.applyRewritingScenario("EP2", false)).graph(),
    replayed.graph(),
  );
  assert.deepEqual(
    savedPrefix
      .rewritingScenarios()[0]
      .steps[1].impact.before.map((node) => node.opType),
    ["Transpose", "Transpose"],
  );
  full.createFunctionPattern([2], "Projection");
  const cleaned = await full.applyFusion("Projection", [2]);
  const third = await cleaned.recordRewriting("EP3", false);
  const threeOrMore = loadModel(
    await third.serialize(undefined, undefined, true),
    "Longer scenario",
  );
  const one = await threeOrMore.applyRewritingScenario("EP3", false);
  const rest = await one.applyRewritingScenario("EP3", true);
  assert.ok(rest.fusionHistory()[1].matches.length > 1);
  const two = await rest.fusionPrefix(2);
  assert.deepEqual(two.graph().nodes, full.graph().nodes);
  assert.equal(two.rewritingScenarios()[0].applied, 2);
  const pipeline = new PipelineModel(
    {
      name: "Exact pipeline",
      metadata: [],
      models: { prefill: original.clone(), decode: original.clone() },
      assemble: async () => {
        throw new Error("This test does not serialize the pipeline.");
      },
    },
    "exact.pipe-onnx",
  );
  const prefill = [{ pipeline: "prefill" }];
  const decode = [{ pipeline: "decode" }];
  const other = await pipeline.applyFusion("TransposeTranspose", [0], decode);
  const stages = await other.optimize(
    ["TransposeTranspose"],
    "Optimize",
    undefined,
    prefill,
  );
  const partial = await stages.fusionPrefix(2);
  const stageFirst = await other.applyFusion(
    "TransposeTranspose",
    [0],
    prefill,
  );
  assert.deepEqual(
    partial.graph(false, prefill),
    stageFirst.graph(false, prefill),
  );
  assert.deepEqual(partial.graph(false, decode), other.graph(false, decode));
  assert.deepEqual(
    (await stages.fusionPrefix(1)).graph(false, prefill),
    pipeline.graph(false, prefill),
  );
  assert.deepEqual(
    (await stages.fusionPrefix(0)).graph(false, decode),
    pipeline.graph(false, decode),
  );
});

test("opens the saved rewriting example and replays both patterns with undo", async () => {
  const loaded = loadModel(
    readFileSync(path.join(__dirname, "../examples/rewriting-scenarios.onnx")),
    "Saved rewriting example",
  );
  loaded.verify();
  const [scenario] = loaded.rewritingScenarios();
  assert.equal(scenario.name, "onnx-light-viewer.fusions");
  assert.equal(scenario.steps.length, 2);
  const first = await loaded.applyRewritingScenario(scenario.name, false);
  const second = await first.applyRewritingScenario(scenario.name, false);
  const all = await loaded.applyRewritingScenario(scenario.name, true);
  second.verify();
  assert.deepEqual(second.graph(), all.graph());
  assert.deepEqual(second.undoFusion().graph(), first.graph());
  assert.deepEqual(second.undoFusion().undoFusion().graph(), loaded.graph());
});

test("loads independent EP1 and EP2 rewriting plans and preserves their replay and undo on save", async () => {
  const source = loadModel(modelBytes("rewritings-ep1-ep2.onnx"), "EP plans");
  source.verify();
  assert.deepEqual(source.rewritingState().names, ["EP1", "EP2"]);
  assert.deepEqual(
    source.rewritingScenarios().map(({ name, applied, available, steps }) => ({
      name,
      applied,
      available,
      steps: steps.length,
    })),
    [
      { name: "EP1", applied: 0, available: true, steps: 1 },
      { name: "EP2", applied: 0, available: true, steps: 2 },
    ],
  );
  const ep1 = await source.applyRewritingScenario("EP1", true);
  ep1.verify();
  assert.deepEqual(
    ep1.graph().nodes.map((node) => node.opType),
    ["Identity", "Transpose", "Transpose"],
  );
  await assert.rejects(ep1.applyRewritingScenario("EP2", true), /Unfuse/);
  const partial = await ep1.undoFusion().applyRewritingScenario("EP2", false);
  assert.deepEqual(partial.graph(), ep1.graph());
  const ep2 = await partial.applyRewritingScenario("EP2", false);
  ep2.verify();
  assert.deepEqual(
    ep2.graph().nodes.map((node) => node.opType),
    ["Identity", "Identity"],
  );
  const all = await source.applyRewritingScenario("EP2", true);
  assert.deepEqual(all.graph(), ep2.graph());
  assert.deepEqual(ep2.undoFusion().graph(), partial.graph());
  assert.deepEqual(ep2.undoFusion().undoFusion().graph(), source.graph());
  assert.deepEqual(all.undoFusion().graph(), source.graph());
  assert.ok(
    source.rewritingScenarios().every((scenario) => scenario.applied === 0),
  );
  const saved = loadModel(
    await source.serialize(undefined, undefined, true),
    "Saved EP plans",
  );
  assert.deepEqual(saved.rewritingScenarios(), source.rewritingScenarios());
  for (const [name, expected] of [
    ["EP1", ep1],
    ["EP2", ep2],
  ]) {
    const replayed = await saved.applyRewritingScenario(name, true);
    replayed.verify();
    assert.deepEqual(replayed.graph(), expected.graph());
  }
});

test("replays opset-only scenarios as one undoable step and preserves them on save", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "opset-only");
  const bytes = captureRewritingPlans(
    Buffer.concat([
      Buffer.from(await original.serialize()),
      bytesField(
        1001,
        Buffer.concat([
          bytesField(1, "opset-only"),
          bytesField(
            2,
            bytesField(
              2,
              Buffer.concat([
                bytesField(1, "scenario.custom"),
                varintField(2, 1),
              ]),
            ),
          ),
        ]),
      ),
    ]),
  );
  const saved = loadModel(bytes, "opset-only");
  const [scenario] = saved.rewritingScenarios();
  assert.equal(scenario.available, true);
  assert.equal(scenario.steps.length, 1);
  for (const all of [false, true]) {
    const applied = await saved.applyRewritingScenario(scenario.name, all);
    assert.ok(
      applied
        .graph()
        .opsets.some((opset) => opset.domain === "scenario.custom"),
    );
    assert.deepEqual(applied.graph().nodes, original.graph().nodes);
    assert.equal(applied.fusionCount(), 1);
    assert.equal(applied.rewritingScenarios()[0].available, false);
    assert.deepEqual(applied.undoFusion().graph(), saved.graph());
    const exported = Buffer.from(
      await applied.serialize(undefined, undefined, true),
    );
    const plan = rewritingPlans(exported).find((plan) =>
      plan.name.startsWith("onnx-light-viewer.fusions"),
    );
    assert.deepEqual(
      loadModel(plan.bytes, "replayed").graph(),
      applied.graph(),
    );
    const declarationOnly = await applied.recordRewriting(
      "Declarations alone",
      false,
    );
    const declarationsReloaded = loadModel(
      await declarationOnly.serialize(undefined, undefined, true),
      "Saved declaration-only steps",
    );
    const replayedDeclarations =
      await declarationsReloaded.applyRewritingScenario(
        "Declarations alone",
        all,
      );
    assert.deepEqual(replayedDeclarations.graph(), applied.graph());
    assert.equal(replayedDeclarations.fusionHistory()[0].matches.length, 1);
    const fused = await applied.applyFusion("TransposeTranspose", [0]);
    const recorded = await fused.recordRewriting(
      "Declarations and fusion",
      false,
    );
    const recordedScenario = recorded
      .rewritingScenarios()
      .find((item) => item.name === "Declarations and fusion");
    assert.equal(recordedScenario.steps.length, 2);
    assert.equal(recordedScenario.applied, 2);
    assert.deepEqual(recordedScenario.steps[0].nodes, []);
    assert.deepEqual((await recorded.fusionPrefix(1)).graph(), applied.graph());
    assert.deepEqual((await recorded.fusionPrefix(0)).graph(), saved.graph());
    const reloaded = loadModel(
      await recorded.serialize(undefined, undefined, true),
      "Saved declaration and fusion steps",
    );
    const pending = reloaded
      .rewritingScenarios()
      .find((item) => item.name === "Declarations and fusion");
    assert.equal(
      pending.steps[0].pattern,
      "Stored declarations and node moves",
    );
    assert.deepEqual(pending.steps[0].nodes, []);
    assert.equal(pending.steps[0].impact, undefined);
    const declared = await reloaded.applyRewritingScenario(
      "Declarations and fusion",
      false,
    );
    assert.deepEqual(declared.graph(), applied.graph());
    const replayed = await declared.applyRewritingScenario(
      "Declarations and fusion",
      false,
    );
    assert.deepEqual(replayed.graph(), fused.graph());
    assert.deepEqual(replayed.undoFusion().graph(), declared.graph());
    assert.deepEqual(
      (
        await reloaded.applyRewritingScenario("Declarations and fusion", true)
      ).graph(),
      fused.graph(),
    );
    const rerecorded = await (
      await declared.applyFusion("TransposeTranspose", [0])
    ).recordRewriting("Recorded again", false);
    assert.equal(
      rerecorded
        .rewritingScenarios()
        .find((item) => item.name === "Recorded again").steps.length,
      2,
    );
  }
});

test("preserves consecutive declaration-only boundaries through recording and prefixes", async () => {
  const original = loadModel(modelBytes("fusion.onnx"), "Declaration branches");
  const saved = loadModel(
    captureRewritingPlans(
      Buffer.concat([
        Buffer.from(await original.serialize()),
        bytesField(
          1001,
          Buffer.concat([
            bytesField(1, "Declarations"),
            bytesField(
              2,
              Buffer.concat([
                bytesField(
                  2,
                  Buffer.concat([
                    bytesField(1, "scenario.custom"),
                    varintField(2, 1),
                  ]),
                ),
                bytesField(
                  3,
                  Buffer.concat([
                    bytesField(
                      1,
                      "onnx-light-viewer.declaration-step-positions",
                    ),
                    bytesField(2, "0,0"),
                  ]),
                ),
              ]),
            ),
          ]),
        ),
      ]),
    ),
    "Consecutive declarations",
  );
  const applied = await saved.applyRewritingScenario("Declarations", true);
  assert.equal(applied.fusionHistory()[0].matches.length, 2);
  const recorded = await applied.recordRewriting(
    "Recorded declarations",
    false,
  );
  const prefix = await recorded.fusionPrefix(1);
  assert.equal(prefix.fusionHistory()[0].matches.length, 1);
  const rerecorded = await prefix.recordRewriting("First declaration", false);
  assert.equal(
    rerecorded
      .rewritingScenarios()
      .find((item) => item.name === "First declaration").steps.length,
    1,
  );
  const reloaded = loadModel(
    await recorded.serialize(undefined, undefined, true),
    "Reloaded declarations",
  );
  const first = await reloaded.applyRewritingScenario(
    "Recorded declarations",
    false,
  );
  await assert.rejects(
    first.recordRewriting("Recorded declarations", true),
    /complete selected/,
  );
  assert.equal(
    first
      .rewritingScenarios()
      .find((item) => item.name === "Recorded declarations").steps.length,
    2,
  );
  assert.equal(
    first
      .rewritingScenarios()
      .find((item) => item.name === "Recorded declarations").applied,
    1,
  );
  const second = await first.applyRewritingScenario(
    "Recorded declarations",
    false,
  );
  assert.equal(second.fusionCount(), 2);
  assert.deepEqual(second.graph(), applied.graph());
  assert.deepEqual(second.undoFusion().graph(), first.graph());
  const branched = await first.applyFusion("TransposeTranspose", [0]);
  const updated = await branched.recordRewriting("Recorded declarations", true);
  const savedBranch = loadModel(
    await updated.serialize(undefined, undefined, true),
    "Declaration branch",
  );
  assert.deepEqual(
    (
      await savedBranch.applyRewritingScenario("Recorded declarations", true)
    ).graph(),
    branched.graph(),
  );
});

test("validates saved scenario hashes before recapturing a strict prefix", async () => {
  const original = memoryTestModel([1]);
  const edit = bytesField(
    1,
    Buffer.concat([
      bytesField(1, "Keep Relu"),
      varintField(3, 0),
      bytesField(
        5,
        Buffer.concat([
          bytesField(1, "x"),
          bytesField(2, "y"),
          bytesField(4, "Relu"),
        ]),
      ),
      varintField(6, 0),
    ]),
  );
  const source = loadModel(
    Buffer.concat([
      Buffer.from(await original.serialize()),
      bytesField(
        1001,
        Buffer.concat([
          bytesField(1, "bad-hashes"),
          bytesField(
            2,
            Buffer.concat([edit, edit, varintField(6, 1), varintField(7, 2)]),
          ),
        ]),
      ),
    ]),
    "bad-hashes",
  );
  await assert.rejects(
    source.applyRewritingScenario("bad-hashes", false),
    /hash/i,
  );
  assert.deepEqual(source.graph(), original.graph());
  assert.equal(source.fusionCount(), 0);
});

test("applies saved rewriting scenarios all at once or stepwise with independent undo and exports", async () => {
  const { stages, bytes } = await savedFusionScenario();
  const name = "onnx-light-viewer.fusions";
  const loaded = loadModel(bytes, "scenario");
  assert.deepEqual(
    loaded.rewritingScenarios().map(({ steps, ...scenario }) => ({
      ...scenario,
      steps: steps.map(({ impact, ...step }) => step),
    })),
    [
      {
        name,
        applied: 0,
        available: true,
        steps: [
          { pattern: "TransposeTranspose", path: [], nodes: [0, 1] },
          { pattern: "TransposeTranspose", path: [], nodes: [] },
        ],
      },
    ],
  );
  const partial = await loaded.applyRewritingScenario(name, false);
  assert.deepEqual(partial.graph(), stages[1].graph());
  assert.equal(partial.rewritingScenarios()[0].applied, 1);
  assert.deepEqual(
    partial.rewritingScenarios()[0].steps.map((step) => step.nodes),
    [[0], [1, 2]],
  );
  const preview = await partial.clone().previewFusion("TransposeTranspose");
  const full = await preview.model.applyRewritingScenario(name, false);
  assert.deepEqual(full.graph(), stages[2].graph());
  assert.equal(full.fusionCount(), 2);
  assert.equal(full.rewritingScenarios()[0].available, false);
  assert.deepEqual(
    full.rewritingScenarios()[0].steps.map((step) => step.nodes),
    [[0], [1]],
  );
  assert.deepEqual(full.undoFusion().graph(), partial.graph());
  assert.deepEqual(full.undoFusion().undoFusion().graph(), loaded.graph());
  const all = await loaded.applyRewritingScenario(name, true);
  assert.deepEqual(all.graph(), full.graph());
  assert.equal(all.fusionCount(), 1);
  assert.deepEqual(all.undoFusion().graph(), loaded.graph());
  await assert.rejects(
    full.applyRewritingScenario(name, false),
    /No remaining/,
  );
  await assert.rejects(
    loaded.applyRewritingScenario("missing", true),
    /Unknown/,
  );
  const manual = await partial.applyFusion("TransposeTranspose", [1]);
  assert.equal(manual.rewritingScenarios()[0].available, false);
  assert.ok(
    manual.rewritingScenarios()[0].steps.every((step) => !step.nodes.length),
  );
  await assert.rejects(
    manual.applyRewritingScenario(name, true),
    /Unfuse current edits/,
  );
  const continued = await manual
    .undoFusion()
    .applyRewritingScenario(name, true);
  assert.deepEqual(continued.graph(), full.graph());
  const exported = Buffer.from(
    await full.serialize(undefined, undefined, true),
  );
  const plan = rewritingPlans(exported).find((plan) =>
    plan.name.endsWith(".2"),
  );
  assert.deepEqual(loadModel(plan.bytes, "scenario").graph(), full.graph());
  assert.deepEqual(
    loadModel(await full.serialize(), "scenario").graph(),
    full.graph(),
  );
  const encrypted = loadModel(
    await full.serialize("scenario-secret"),
    "scenario",
    "scenario-secret",
  );
  assert.deepEqual(encrypted.graph(), full.graph());
  const alternatives = loadModel(
    Buffer.from(await partial.serialize(undefined, undefined, true)),
    "scenario",
  );
  const selected = await alternatives.applyRewritingScenario(name, false);
  await assert.rejects(
    selected.applyRewritingScenario(`${name}.2`, true),
    /Unfuse/,
  );
  const alternative = await selected
    .undoFusion()
    .applyRewritingScenario(`${name}.2`, true);
  assert.deepEqual(alternative.graph(), partial.graph());
});

test("replays stored prefixes from canonical order despite Shape/Size finalization and rejects invalid plans", async () => {
  for (const opType of ["Shape", "Size"]) {
    const { stages, bytes } = await savedFusionScenario(
      fusionWithLateMetadata(opType),
      [2, 3],
    );
    const loaded = loadModel(bytes, "scenario");
    let applied = loaded;
    const scenario = loaded.rewritingScenarios()[0];
    for (let i = 0; i < scenario.steps.length; ++i) {
      applied = await applied.applyRewritingScenario(scenario.name, false);
      assert.equal(applied.rewritingScenarios()[0].applied, i + 1);
    }
    assert.deepEqual(applied.graph(), stages.at(-1).graph());
    assert.equal(applied.fusionCount(), scenario.steps.length);
    const plans = rewritingPlans(
      Buffer.from(await applied.serialize(undefined, undefined, true)),
    );
    assert.deepEqual(
      loadModel(
        plans.find((plan) => plan.name.endsWith(".2")).bytes,
        "scenario",
      ).graph(),
      applied.graph(),
    );
  }
  const malformed = Buffer.concat([
    (await savedFusionScenario()).bytes,
    bytesField(
      1001,
      Buffer.concat([
        bytesField(1, "bad"),
        bytesField(2, bytesField(1, varintField(3, 999))),
      ]),
    ),
  ]);
  const invalid = loadModel(malformed, "invalid");
  const original = invalid.graph();
  const scenarios = invalid.rewritingScenarios();
  assert.match(
    scenarios.find((scenario) => scenario.name === "bad").steps[0]
      .inspectionError,
    /\S/,
  );
  assert.deepEqual(
    scenarios.find((scenario) => scenario.name === "bad").steps[0].nodes,
    [],
  );
  assert.deepEqual(
    scenarios.find((scenario) => scenario.name === "onnx-light-viewer.fusions")
      .steps[0].nodes,
    [0, 1],
  );
  assert.ok(invalid.fusionPatterns().includes("TransposeTranspose"));
  await assert.rejects(invalid.applyRewritingScenario("bad", true));
  assert.deepEqual(invalid.graph(), original);
  assert.equal(invalid.fusionCount(), 0);
  const valid = await invalid.applyRewritingScenario(
    "onnx-light-viewer.fusions",
    true,
  );
  valid.verify();
  assert.equal(valid.graph().nodes.length, original.nodes.length - 2);
});

test("maps the next saved pattern to current nodes after Shape/Size reordering", async () => {
  const edit = (matched, position, output) =>
    bytesField(
      1,
      Buffer.concat([
        bytesField(1, "TransposeTranspose"),
        ...matched.map((index) => varintField(3, index)),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "x"),
            bytesField(2, output),
            bytesField(4, "Identity"),
          ]),
        ),
        varintField(6, position),
      ]),
    );
  for (const opType of ["Shape", "Size"]) {
    const bytes = Buffer.concat([
      fusionWithLateMetadata(opType),
      bytesField(
        1001,
        Buffer.concat([
          bytesField(1, "two-pairs"),
          bytesField(
            2,
            Buffer.concat([edit([2, 3], 2, "b"), edit([3, 4], 3, "c")]),
          ),
        ]),
      ),
    ]);
    const saved = loadModel(captureRewritingPlans(bytes), "late-metadata");
    assert.deepEqual(saved.rewritingScenarios()[0].steps[0].nodes, [2, 3]);
    const first = await saved.applyRewritingScenario("two-pairs", false);
    const [scenario] = first.rewritingScenarios();
    assert.deepEqual(scenario.steps[1].nodes, [3, 4]);
    assert.deepEqual(
      scenario.steps[1].nodes.map((index) => first.graph().nodes[index].name),
      ["fifth", "sixth"],
    );
    const second = await first.applyRewritingScenario("two-pairs", false);
    assert.deepEqual(
      second.undoFusion().rewritingScenarios()[0].steps[1].nodes,
      [3, 4],
    );
  }
});

test("applies terminal scenario moves only after all edits and retains mapped history on save", async () => {
  const edit = (matched, position, output) =>
    bytesField(
      1,
      Buffer.concat([
        bytesField(1, "TransposeTranspose"),
        ...matched.map((index) => varintField(3, index)),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "x"),
            bytesField(2, output),
            bytesField(4, "Identity"),
          ]),
        ),
        varintField(6, position),
      ]),
    );
  for (const opType of ["Shape", "Size"]) {
    const bytes = captureRewritingPlans(
      Buffer.concat([
        fusionWithLateMetadata(opType),
        bytesField(
          1001,
          Buffer.concat([
            bytesField(1, "terminal-moves"),
            bytesField(
              2,
              Buffer.concat([
                edit([2, 3], 2, "b"),
                edit([3, 4], 3, "c"),
                bytesField(
                  8,
                  Buffer.concat([varintField(1, 4), varintField(2, 2)]),
                ),
              ]),
            ),
          ]),
        ),
      ]),
    );
    const source = loadModel(bytes, "terminal-moves");
    const expected = loadModel(rewritingPlans(bytes)[0].bytes, "expected");
    const full = await source.applyRewritingScenario("terminal-moves", true);
    assert.deepEqual(full.graph(), expected.graph());
    assert.deepEqual(
      full.fusionHistory()[0].matches.map((match) => match.nodes),
      [[3], [4]],
    );
    const partial = await source.applyRewritingScenario(
      "terminal-moves",
      false,
    );
    assert.equal(partial.graph().nodes[2].opType, "Identity");
    assert.equal(partial.rewritingScenarios()[0].applied, 1);
    const continued = await partial.applyRewritingScenario(
      "terminal-moves",
      false,
    );
    assert.deepEqual(continued.graph(), expected.graph());
    assert.deepEqual(continued.undoFusion().graph(), partial.graph());
    const plans = rewritingPlans(
      Buffer.from(await continued.serialize(undefined, undefined, true)),
    );
    assert.deepEqual(
      loadModel(
        plans.find((plan) => plan.name === "onnx-light-viewer.fusions").bytes,
        "replayed",
      ).graph(),
      expected.graph(),
    );
    const preview = await full.previewFusion("TransposeTranspose");
    const third = await full.applyFusion("TransposeTranspose", [
      preview.matches[0].anchor,
    ]);
    const recorded = await third.recordRewriting("Recorded moves", false);
    assert.deepEqual((await recorded.fusionPrefix(2)).graph(), full.graph());
    assert.deepEqual((await recorded.fusionPrefix(1)).graph(), partial.graph());
    assert.deepEqual((await recorded.fusionPrefix(0)).graph(), source.graph());
    const reloaded = loadModel(
      await recorded.serialize(undefined, undefined, true),
      "Saved recorded moves",
    );
    assert.equal(
      reloaded
        .rewritingScenarios()
        .find((item) => item.name === "Recorded moves").steps.length,
      3,
    );
    const first = await reloaded.applyRewritingScenario(
      "Recorded moves",
      false,
    );
    assert.deepEqual(first.graph(), partial.graph());
    const second = await first.applyRewritingScenario("Recorded moves", false);
    assert.deepEqual(second.graph(), full.graph());
    assert.deepEqual(
      (await second.applyRewritingScenario("Recorded moves", false)).graph(),
      third.graph(),
    );
  }
});

test("restores scenario-only initializers, imports and functions from embedded or external storage", async (t) => {
  const node = (op, inputs, output, domain = "") =>
    Buffer.concat([
      ...inputs.map((input) => bytesField(1, input)),
      bytesField(2, output),
      bytesField(4, op),
      bytesField(7, domain),
    ]);
  const type = bytesField(
    2,
    bytesField(
      1,
      Buffer.concat([
        varintField(1, 1),
        bytesField(2, bytesField(1, varintField(1, 1))),
      ]),
    ),
  );
  const value = (name) => Buffer.concat([bytesField(1, name), type]);
  const bias = Buffer.alloc(4);
  bias.writeFloatLE(2.5);
  const plan = (payload) =>
    Buffer.concat([
      bytesField(
        1,
        Buffer.concat([
          bytesField(1, "Shift with bias"),
          varintField(3, 0),
          bytesField(5, node("Shift", ["x", "bias"], "y", "scenario.custom")),
          varintField(6, 0),
          bytesField(
            7,
            Buffer.concat([
              varintField(1, 1),
              varintField(2, 1),
              bytesField(8, "bias"),
              ...payload,
            ]),
          ),
          varintField(8, 0),
        ]),
      ),
      bytesField(
        2,
        Buffer.concat([bytesField(1, "scenario.custom"), varintField(2, 1)]),
      ),
      bytesField(
        4,
        Buffer.concat([
          bytesField(1, "Shift"),
          bytesField(4, "X"),
          bytesField(4, "B"),
          bytesField(5, "Y"),
          bytesField(7, node("Add", ["X", "B"], "Y")),
          bytesField(9, varintField(2, 18)),
          bytesField(10, "scenario.custom"),
        ]),
      ),
    ]);
  const bytes = (payload) =>
    captureRewritingPlans(
      Buffer.concat([
        varintField(1, 9),
        bytesField(8, varintField(2, 18)),
        bytesField(
          7,
          Buffer.concat([
            bytesField(1, node("Identity", ["x"], "y")),
            bytesField(2, "scenario"),
            bytesField(11, value("x")),
            bytesField(12, value("y")),
          ]),
        ),
        bytesField(
          1001,
          Buffer.concat([bytesField(1, "shift"), bytesField(2, plan(payload))]),
        ),
      ]),
    );
  const embedded = loadModel(bytes([bytesField(9, bias)]), "scenario");
  const applied = await embedded.applyRewritingScenario("shift", true);
  assert.equal(applied.graph().nodes[0].opType, "Shift");
  assert.ok(
    applied.graph().opsets.some((opset) => opset.domain === "scenario.custom"),
  );
  assert.equal(
    applied.graph(false, applied.graph().nodes[0].function.path).nodes[0]
      .opType,
    "Add",
  );
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-scenario-weights-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const source = path.join(directory, "scenario.onnx");
  writeFileSync(
    source,
    bytes([
      varintField(14, 1),
      bytesField(
        13,
        Buffer.concat([bytesField(1, "location"), bytesField(2, "bias.bin")]),
      ),
    ]),
  );
  writeFileSync(path.join(directory, "bias.bin"), bias);
  const external = await loadModelFile(source, "scenario");
  const externalApplied = await external.applyRewritingScenario("shift", false);
  assert.deepEqual(externalApplied.graph(), applied.graph());
  assert.deepEqual(
    Buffer.from(await externalApplied.serialize()),
    Buffer.from(await applied.serialize()),
  );
  const replay = rewritingPlans(
    Buffer.from(await externalApplied.serialize(undefined, undefined, true)),
  );
  assert.deepEqual(
    loadModel(
      replay.find((plan) => plan.name === "onnx-light-viewer.fusions").bytes,
      "scenario",
    ).graph(),
    applied.graph(),
  );
});

test("keeps saved scenario progress and undo ordering independent across pipeline stages", async () => {
  const { bytes } = await savedFusionScenario();
  const pipeline = loadModel(
    pipelineBytes({ embedding: bytes, prefill: bytes }),
    "scenarios.pipe-onnx",
  );
  const embedding = [{ pipeline: "embedding" }];
  const prefill = [{ pipeline: "prefill" }];
  const name = pipeline.rewritingScenarios(embedding)[0].name;
  const first = await pipeline.applyRewritingScenario(
    name,
    false,
    undefined,
    embedding,
  );
  const second = await first
    .clone()
    .applyRewritingScenario(name, true, undefined, prefill);
  assert.equal(second.fusionCount(), 2);
  assert.equal(second.rewritingScenarios(embedding)[0].applied, 1);
  assert.equal(second.rewritingScenarios(prefill)[0].applied, 2);
  const undone = second.undoFusion();
  assert.equal(undone.rewritingScenarios(prefill)[0].applied, 0);
  assert.equal(undone.rewritingScenarios(embedding)[0].applied, 1);
  assert.deepEqual(
    undone.graph(false, embedding),
    first.graph(false, embedding),
  );
  const continued = await undone.applyRewritingScenario(
    name,
    true,
    undefined,
    embedding,
  );
  assert.equal(continued.rewritingScenarios(embedding)[0].applied, 2);
  assert.equal(continued.fusionCount(), 2);
});

test("tracks fused pattern descendants when a later fusion consumes them", async () => {
  const tensorType = bytesField(
    1,
    Buffer.concat([
      varintField(1, 1),
      bytesField(
        2,
        Buffer.concat(
          [2, 2, 2].map((size) => bytesField(1, varintField(1, size))),
        ),
      ),
    ]),
  );
  const valueInfo = (name) =>
    Buffer.concat([bytesField(1, name), bytesField(2, tensorType)]);
  const nodes = ["x", "t1", "t2"].map((input, index) =>
    bytesField(
      1,
      Buffer.concat([
        bytesField(1, input),
        bytesField(2, index === 2 ? "y" : `t${index + 1}`),
        bytesField(3, `transpose${index}`),
        bytesField(4, "Transpose"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "perm"),
            varintField(8, 1),
            varintField(8, 2),
            varintField(8, 0),
            varintField(20, 7),
          ]),
        ),
      ]),
    ),
  );
  const original = loadModel(
    Buffer.concat([
      varintField(1, 9),
      bytesField(8, varintField(2, 18)),
      bytesField(
        7,
        Buffer.concat([
          ...nodes,
          bytesField(2, "chain"),
          bytesField(11, valueInfo("x")),
          bytesField(12, valueInfo("y")),
        ]),
      ),
    ]),
    "chain",
  );
  const first = await original.applyFusion("TransposeTranspose", [0]);
  assert.equal(first.graph().nodes[0].opType, "Transpose");
  const second = await first.applyFusion("TransposeTranspose", [0]);
  assert.deepEqual(
    second.graph().nodes.map((node) => node.opType),
    ["Identity"],
  );
  assert.deepEqual(second.fusionHistory(), [
    { matches: [{ pattern: "TransposeTranspose", nodes: [0] }] },
    { matches: [{ pattern: "TransposeTranspose", nodes: [0] }] },
  ]);
});

test("replays concatenated fusions that materialize new weights and restores them on undo", async () => {
  const model = loadModel(modelBytes("fusion-scaled.onnx"), "scaled");
  const scalePreview = await model.previewFusion("MatMulScaleFusion");
  const scaled = await scalePreview.model.applyFusion("MatMulScaleFusion", [
    scalePreview.matches[0].anchor,
  ]);
  const transposePreview = await scaled.previewFusion("TransposeTranspose");
  const fused = await transposePreview.model.applyFusion("TransposeTranspose", [
    transposePreview.matches[0].anchor,
  ]);
  const [plan] = rewritingPlans(
    Buffer.from(await fused.serialize(undefined, undefined, true)),
  );
  assert.equal(plan.count, 2);
  assert.deepEqual(loadModel(plan.bytes, "scaled").graph(), fused.graph());
  assert.deepEqual(fused.undoFusion().graph(), scaled.graph());
  assert.deepEqual(fused.undoFusion().undoFusion().graph(), model.graph());
});

test("undoes pipeline stage fusions in global application order", async () => {
  const model = loadModel(
    pipelineBytes({
      embedding: modelBytes("fusion.onnx"),
      prefill: modelBytes("fusion.onnx"),
    }),
    "history.pipe-onnx",
  );
  const embedding = [{ pipeline: "embedding" }];
  const prefill = [{ pipeline: "prefill" }];
  const firstPreview = await model.previewFusion(
    "TransposeTranspose",
    undefined,
    embedding,
  );
  const first = await firstPreview.model.applyFusion(
    "TransposeTranspose",
    [0],
    embedding,
  );
  const secondPreview = await first
    .clone()
    .previewFusion("TransposeTranspose", undefined, prefill);
  const second = await secondPreview.model.applyFusion(
    "TransposeTranspose",
    [0],
    prefill,
  );
  assert.equal(second.fusionCount(), 2);
  assert.deepEqual(second.fusionHistory(), [
    {
      matches: [{ pattern: "TransposeTranspose", nodes: [0] }],
      stage: "embedding",
    },
    {
      matches: [{ pattern: "TransposeTranspose", nodes: [0] }],
      stage: "prefill",
    },
  ]);
  const restored = second.clone().undoFusion();
  assert.equal(restored.fusionCount(), 1);
  assert.deepEqual(restored.fusionHistory(), first.fusionHistory());
  assert.deepEqual(
    restored.graph(false, embedding),
    first.graph(false, embedding),
  );
  assert.deepEqual(restored.graph(false, prefill), model.graph(false, prefill));
  assert.deepEqual(
    restored.undoFusion().graph(false, embedding),
    model.graph(false, embedding),
  );
  const saved = loadModel(
    await second.serialize(undefined, undefined, true),
    "history.pipe-onnx",
  );
  assert.deepEqual(
    saved.graph(false, embedding),
    model.graph(false, embedding),
  );
  assert.deepEqual(saved.graph(false, prefill), model.graph(false, prefill));
});

test("applies disjoint candidates from different patterns atomically on original node indices", async () => {
  const model = loadModel(modelBytes("fusion-scaled.onnx"), "fusion");
  const original = Buffer.from(await model.serialize());
  const preview = await model.previewFusion("TransposeTranspose");
  const fused = await preview.model.applyFusion(
    ["TransposeTranspose", "MatMulScaleFusion"],
    [0, 4],
  );
  assert.deepEqual(
    fused.graph().nodes.map((node) => node.opType),
    ["Identity", "Transpose", "Transpose", "MatMul"],
  );
  const reversed = await preview.model.applyFusion(
    ["MatMulScaleFusion", "TransposeTranspose"],
    [4, 0],
  );
  assert.deepEqual(reversed.graph(), fused.graph());
  await assert.rejects(
    preview.model.applyFusion(
      ["TransposeTranspose", "SameChildrenFromInput"],
      [0, 0],
    ),
    /overlap/,
  );
  await assert.rejects(
    preview.model.applyFusion(
      ["TransposeTranspose", "TransposeTranspose"],
      [0, 0],
    ),
    /distinct/,
  );
  assert.throws(
    () => preview.model.applyFusion(["TransposeTranspose"], [0, 4]),
    /one fusion pattern/,
  );
  assert.deepEqual(Buffer.from(await model.serialize()), original);
  assert.deepEqual(Buffer.from(await preview.model.serialize()), original);
});

test("rejects overlapping native matches without modifying the source", async () => {
  const node = (input, output) =>
    bytesField(
      1,
      Buffer.concat([
        bytesField(1, input),
        bytesField(2, output),
        bytesField(4, "Transpose"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "perm"),
            varintField(20, 7),
            varintField(8, 1),
            varintField(8, 0),
          ]),
        ),
      ]),
    );
  const value = (name, dimensions) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(
              2,
              Buffer.concat(
                dimensions.map((dimension) =>
                  bytesField(1, varintField(1, dimension)),
                ),
              ),
            ),
          ]),
        ),
      ),
    ]);
  const model = loadModel(
    Buffer.concat([
      varintField(1, 9),
      bytesField(8, varintField(2, 13)),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "overlap"),
          bytesField(11, value("x", [2, 8])),
          bytesField(12, value("c", [8, 2])),
          node("x", "a"),
          node("a", "b"),
          node("b", "c"),
        ]),
      ),
    ]),
    "overlap",
  );
  const original = Buffer.from(await model.serialize());
  const preview = await model.previewFusion("TransposeTranspose");
  assert.deepEqual(
    preview.matches.map((match) => match.nodes),
    [
      [0, 1],
      [1, 2],
    ],
  );
  await assert.rejects(
    preview.model.applyFusion("TransposeTranspose", [0, 1]),
    /overlap/,
  );
  assert.deepEqual(Buffer.from(await model.serialize()), original);
});

test("previews multiple constant-folding matches without leaking trial weights into the model", async () => {
  const branches = [2, 3, 4];
  const node = (opType, inputs, output) =>
    bytesField(
      1,
      Buffer.concat([
        ...inputs.map((input) => bytesField(1, input)),
        bytesField(2, output),
        bytesField(4, opType),
      ]),
    );
  const valueInfo = (name) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(
              2,
              Buffer.concat(
                [8, 8].map((dim) => bytesField(1, varintField(1, dim))),
              ),
            ),
          ]),
        ),
      ),
    ]);
  const tensor = (name, dims, values) => {
    const data = Buffer.alloc(values.length * 4);
    values.forEach((value, i) => data.writeFloatLE(value, i * 4));
    return bytesField(
      5,
      Buffer.concat([
        ...dims.map((dim) => varintField(1, dim)),
        varintField(2, 1),
        bytesField(8, name),
        bytesField(9, data),
      ]),
    );
  };
  const model = loadModel(
    Buffer.concat([
      varintField(1, 9),
      bytesField(8, varintField(2, 13)),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "shared folding weights"),
          ...branches.flatMap((scale, i) => [
            node("MatMul", ["x", "weight"], `matrix${i}`),
            node("Mul", [`matrix${i}`, `scale${i}`], `y${i}`),
            tensor(`scale${i}`, [], [scale]),
            bytesField(12, valueInfo(`y${i}`)),
          ]),
          tensor(
            "weight",
            [8, 8],
            Array.from({ length: 64 }, (_, i) => i + 1),
          ),
          bytesField(11, valueInfo("x")),
        ]),
      ),
    ]),
    "shared folding weights",
  );
  const original = Buffer.from(await model.serialize());
  const preview = await model.previewFusion("MatMulScaleFusion");
  assert.deepEqual(
    preview.matches.map(({ anchor, nodes }) => ({ anchor, nodes })),
    branches.map((_, i) => ({ anchor: i * 2, nodes: [i * 2, i * 2 + 1] })),
  );
  for (const [i, match] of preview.matches.entries()) {
    assert.equal(match.replacement.length, 1);
    assert.equal(match.replacement[0].opType, "MatMul");
    assert.deepEqual(match.replacement[0].outputs, [`y${i}`]);
    const fused = await preview.model.applyFusion("MatMulScaleFusion", [
      match.anchor,
    ]);
    const files = await fused.serializeFiles(256, "folded.data");
    const expected = Buffer.alloc(256);
    for (let j = 0; j < 64; j++)
      expected.writeFloatLE((j + 1) * branches[i], j * 4);
    assert.ok(
      files.weights.some(({ bytes }) => Buffer.from(bytes).equals(expected)),
    );
  }
  assert.deepEqual(
    (await model.previewFusion("MatMulScaleFusion")).matches,
    preview.matches,
  );
  assert.deepEqual(Buffer.from(await preview.model.serialize()), original);
  assert.deepEqual(Buffer.from(await model.serialize()), original);
});

test("writes newly folded weights while reusing unchanged external payloads", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-fusion-fold-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const original = loadModel(modelBytes("fusion-scaled.onnx"), "fusion");
  const files = await original.serializeFiles(1024, "original.data");
  const source = path.join(directory, "source.onnx");
  writeFileSync(source, files.model);
  for (const file of files.weights)
    writeFileSync(path.join(directory, file.name), file.bytes);
  const model = await loadModelFile(source, "fusion");
  const preview = await model.previewFusion("MatMulScaleFusion");
  assert.equal(preview.matches.length, 1);
  const fused = await preview.model.applyFusion("MatMulScaleFusion", [
    preview.matches[0].anchor,
  ]);
  const reused = await fused.serializeFiles(1024, "new.data", source, true);
  assert.equal(reused.weights.length, 1);
  const expected = Buffer.alloc(256);
  for (let i = 0; i < 64; i++) expected.writeFloatLE(i * 2, i * 4);
  assert.deepEqual(Buffer.from(reused.weights[0].bytes), expected);
  for (const weight of reused.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  const copy = path.join(directory, "copy.onnx");
  writeFileSync(copy, reused.model);
  assert.deepEqual(
    loadModel(
      await (await loadModelFile(copy, "fusion")).serialize(),
      "fusion",
    ).graph(),
    loadModel(await fused.serialize(), "fusion").graph(),
  );
  for (const file of files.weights)
    assert.deepEqual(
      readFileSync(path.join(directory, file.name)),
      Buffer.from(file.bytes),
    );
});

test("dimension edits and clones share cached external weight payloads", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-dimension-cache-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const size = 16 * 1024 * 1024;
  const columns = size / 4;
  const weight = Buffer.concat([
    varintField(1, columns),
    varintField(2, 1),
    bytesField(8, "weight"),
    bytesField(9, Buffer.alloc(size)),
  ]);
  const source = memoryTestModel(["component.model.N", columns], {
    initializers: [weight],
    nodes: [
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(1, "weight"),
        bytesField(2, "y"),
        bytesField(4, "Add"),
      ]),
    ],
  });
  const file = path.join(directory, "source.onnx");
  const files = await source.serializeFiles(size * 2, "weights.bin");
  writeFileSync(file, files.model);
  for (const weight of files.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  const model = await loadModelFile(file, "external");
  const cached = (await model.previewFusion("TransposeTranspose")).model;
  const rss = process.memoryUsage().rss;
  const clones = Array.from({ length: 8 }, () => cached.clone());
  assert.equal(cached.dimensionPrefix(), "component.model.");
  const edited = cached.shortenDimensionNames();
  assert.ok(
    process.memoryUsage().rss - rss < 32 * 1024 * 1024,
    "Cloning cached weights must not allocate copies of their tensor payloads",
  );
  assert.equal(
    edited.model.graph().tensors.find(({ name }) => name === "x").shape[0],
    "N",
  );
  for (const clone of clones)
    assert.equal(
      clone.graph().tensors.find(({ name }) => name === "x").shape[0],
      "component.model.N",
    );
});

test("fused models reuse original external weights and detect changed backing data", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-fusion-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const model = loadModel(modelBytes("fusion.onnx"), "fusion");
  const files = await model.serializeFiles(1024, "original.data");
  assert.equal(files.weights.length, 1);
  const source = path.join(directory, "source.onnx");
  writeFileSync(source, files.model);
  for (const weight of files.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  const native = await loadModelFile(source, "fusion");
  const preview = await native.previewFusion("TransposeTranspose");
  const fused = await preview.model.applyFusion("TransposeTranspose", [0, 2]);
  const copy = await fused.serializeFiles(1024, "new.data", source, true);
  assert.equal(copy.weights.length, 0);
  assert.deepEqual(fused.externalDataLocations(), [files.weights[0].name]);
  const destination = path.join(directory, "copy.onnx");
  writeFileSync(destination, copy.model);
  const reopened = await loadModelFile(destination, "fusion");
  assert.deepEqual(
    Buffer.from(await reopened.serialize()),
    Buffer.from(await fused.serialize()),
  );
  const ordinary = await native.serializeFiles(
    1024,
    "ordinary.data",
    source,
    true,
  );
  assert.equal(ordinary.weights.length, 0);
  const copied = await fused.serializeFiles(1024, "copied.data");
  assert.equal(copied.weights.length, 1);
  const changed = Buffer.from(files.weights[0].bytes);
  changed[0] ^= 1;
  writeFileSync(path.join(directory, files.weights[0].name), changed);
  await assert.rejects(
    fused.serializeFiles(1024, "changed.data", source, true),
    /changed on disk/,
  );
  assert.deepEqual(readFileSync(source), Buffer.from(files.model));
});

test("reuses external tensors with identical names without confusing payloads, types or dimensions", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-reuse-index-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const tensors = [
    { type: 1, dims: [64], data: Buffer.alloc(256, 1) },
    { type: 1, dims: [64], data: Buffer.alloc(256, 2) },
    { type: 1, dims: [8, 8], data: Buffer.alloc(256, 1) },
    { type: 11, dims: [32], data: Buffer.alloc(256, 1) },
  ];
  const model = loadModel(
    Buffer.concat([
      varintField(1, 9),
      bytesField(8, varintField(2, 13)),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "colliding tensor names"),
          ...tensors.map(({ type, dims, data }, i) =>
            bytesField(
              1,
              Buffer.concat([
                bytesField(2, `constant${i}`),
                bytesField(4, "Constant"),
                bytesField(
                  5,
                  Buffer.concat([
                    bytesField(1, "value"),
                    varintField(20, 4),
                    bytesField(
                      5,
                      Buffer.concat([
                        ...dims.map((dim) => varintField(1, dim)),
                        varintField(2, type),
                        bytesField(8, "weight"),
                        bytesField(9, data),
                      ]),
                    ),
                  ]),
                ),
              ]),
            ),
          ),
        ]),
      ),
    ]),
    "colliding tensor names",
  );
  const expected = Buffer.from(await model.serialize());
  const files = await model.serializeFiles(1024, "original.data");
  const source = path.join(directory, "source.onnx");
  writeFileSync(source, files.model);
  for (const file of files.weights)
    writeFileSync(path.join(directory, file.name), file.bytes);
  const external = await loadModelFile(source, "colliding tensor names");
  const reused = await external.serializeFiles(1024, "new.data", source, true);
  assert.equal(reused.weights.length, 0);
  assert.deepEqual(
    Buffer.from(
      await loadModel(reused.model, "reused").serialize(undefined, source),
    ),
    expected,
  );
});

test("embeds external weights with offsets and repartitions plain external copies without modifying sources", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-external-模型-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const data = [Buffer.alloc(128, 37), Buffer.alloc(128, 53)];
  const weightName = "poids-é-模型.data";
  const entry = (key, value) =>
    bytesField(13, Buffer.concat([bytesField(1, key), bytesField(2, value)]));
  const modelBytes = (external, location = weightName) =>
    Buffer.concat([
      varintField(1, 8),
      bytesField(8, varintField(2, 13)),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "external weights"),
          ...data.map((bytes, index) =>
            bytesField(
              5,
              Buffer.concat([
                varintField(1, 32),
                varintField(2, 1),
                bytesField(8, `weight${index}`),
                ...(external
                  ? [
                      entry("location", location),
                      entry("offset", String(17 + index * bytes.length)),
                      entry("length", String(bytes.length)),
                      varintField(14, 1),
                    ]
                  : [bytesField(9, bytes)]),
              ]),
            ),
          ),
        ]),
      ),
    ]);
  const source = path.join(directory, "модель.onnx");
  const weights = path.join(directory, weightName);
  const originalWeights = Buffer.concat([Buffer.alloc(17), ...data]);
  writeFileSync(source, modelBytes(true));
  writeFileSync(weights, originalWeights);
  const model = await loadModelFile(source, "external");
  const expected = Buffer.from(
    await loadModel(modelBytes(false), "external").serialize(),
  );
  assert.deepEqual(Buffer.from(await model.serialize()), expected);
  const reused = await model.serializeFiles(128, "reused.data", source, true);
  assert.equal(reused.weights.length, 0);
  assert.deepEqual(
    Buffer.from(
      await loadModel(reused.model, "external").serialize(undefined, source),
    ),
    expected,
  );
  const encrypted = await model.serialize("external passphrase");
  assert.deepEqual(
    Buffer.from(
      await loadModel(encrypted, "external", "external passphrase").serialize(),
    ),
    expected,
  );
  const files = await model.serializeFiles(128, "copy.data");
  assert.equal(files.weights.length, 2);
  for (const { name, bytes } of files.weights) {
    assert.equal(name.startsWith("copy.data"), true);
    assert.ok(bytes.byteLength <= 128);
    writeFileSync(path.join(directory, name), bytes);
  }
  const copy = path.join(directory, "copy.onnx");
  writeFileSync(copy, files.model);
  assert.deepEqual(
    Buffer.from(await (await loadModelFile(copy, "external")).serialize()),
    expected,
  );
  await assert.rejects(
    model.serializeFiles(127, "too-small.data"),
    /size|tensor|external/i,
  );
  assert.deepEqual(readFileSync(source), modelBytes(true));
  assert.deepEqual(readFileSync(weights), originalWeights);
  writeFileSync(weights, originalWeights.subarray(0, 17));
  await assert.rejects(
    model.serialize(),
    /External weight length exceeds the available data/,
  );
  writeFileSync(weights, originalWeights.subarray(0, 16));
  await assert.rejects(
    model.serialize(),
    /External weight offset is past the end of the file/,
  );
  writeFileSync(weights, originalWeights);
  for (const location of [
    "../outside.data",
    "a/../outside.data",
    path.resolve(directory, "outside.data"),
  ])
    await assert.rejects(
      loadModel(modelBytes(true, location), "unsafe").serialize(
        undefined,
        source,
      ),
      /safe relative path/,
    );
  const outside = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-outside-"),
  );
  t.after(() => rmSync(outside, { recursive: true, force: true }));
  writeFileSync(path.join(outside, "weights.data"), originalWeights);
  symlinkSync(outside, path.join(directory, "alias"), "junction");
  await assert.rejects(
    loadModel(modelBytes(true, "alias/weights.data"), "unsafe").serialize(
      undefined,
      source,
    ),
    /outside the model directory/,
  );
  const hardlink = path.join(directory, "hardlink.data");
  linkSync(weights, hardlink);
  await assert.rejects(
    loadModel(modelBytes(true, "hardlink.data"), "unsafe").serialize(
      undefined,
      source,
    ),
    /multiple hard links/,
  );
  rmSync(hardlink);
  renameSync(weights, `${weights}.missing`);
  await assert.rejects(model.serialize());
});

test("external export validates chunk sizes and filenames and preserves the retained inline model", async () => {
  for (const field of [4, 9]) {
    const model = loadModel(
      matmulWithWeight(field, Buffer.alloc(256, 37)),
      "weights",
    );
    const expected = Buffer.from(await model.serialize());
    const files = await model.serializeFiles(256, "weights.data");
    assert.equal(files.weights.length, 1);
    assert.equal(files.weights[0].bytes.byteLength, 256);
    assert.deepEqual(
      Buffer.from(files.weights[0].bytes),
      Buffer.alloc(256, 37),
    );
    assert.deepEqual(Buffer.from(await model.serialize()), expected);
    for (const size of [0, -1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1])
      assert.throws(
        () => model.serializeFiles(size, "weights"),
        /integer|size/,
      );
    for (const prefix of [
      "",
      ".",
      "..",
      "../weights",
      "dir\\weights",
      "weights\0",
    ])
      assert.throws(() => model.serializeFiles(256, prefix), /prefix/);
  }
});

test("embeds external sparse values and indices before encrypting the whole model", async (t) => {
  const directory = mkdtempSync(
    path.join(tmpdir(), "onnx-light-viewer-sparse-save-"),
  );
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const values = Buffer.alloc(64, 37);
  const indices = Buffer.alloc(128);
  for (let index = 0; index < 16; index++)
    indices.writeBigInt64LE(BigInt(index), index * 8);
  const tensor = (name, type, bytes, offset, external) =>
    Buffer.concat([
      varintField(1, 16),
      varintField(2, type),
      bytesField(8, name),
      ...(external
        ? [
            ...Object.entries({
              location: "sparse.data",
              offset: String(offset),
              length: String(bytes.length),
            }).map(([key, value]) =>
              bytesField(
                13,
                Buffer.concat([bytesField(1, key), bytesField(2, value)]),
              ),
            ),
            varintField(14, 1),
          ]
        : [bytesField(9, bytes)]),
    ]);
  const modelBytes = (external) =>
    Buffer.concat([
      varintField(1, 8),
      bytesField(
        7,
        Buffer.concat([
          bytesField(2, "sparse weights"),
          bytesField(
            15,
            Buffer.concat([
              bytesField(1, tensor("sparse", 1, values, 0, external)),
              bytesField(
                2,
                tensor("indices", 7, indices, values.length, external),
              ),
              varintField(3, 128),
            ]),
          ),
        ]),
      ),
    ]);
  const source = path.join(directory, "sparse.onnx");
  writeFileSync(source, modelBytes(true));
  writeFileSync(
    path.join(directory, "sparse.data"),
    Buffer.concat([values, indices]),
  );
  const model = await loadModelFile(source, "sparse");
  const expected = Buffer.from(
    await loadModel(modelBytes(false), "sparse").serialize(),
  );
  assert.deepEqual(Buffer.from(await model.serialize()), expected);
  const encrypted = await model.serialize("sparse password");
  assert.deepEqual(
    Buffer.from(
      await loadModel(encrypted, "sparse", "sparse password").serialize(),
    ),
    expected,
  );
});

test("streams local models, retains small shape constants and never opens external weights", async (t) => {
  for (const name of [
    "inference.onnx",
    "initializers.onnx",
    "subgraphs.onnx",
  ]) {
    const file = path.join(__dirname, "models", name);
    const model = await loadModelFile(file, name);
    assert.deepEqual(model.graph(), loadModel(modelBytes(name), name).graph());
    if (name === "inference.onnx") {
      const inferred = model.graph(true);
      assert.deepEqual(
        inferred.tensors.find(({ name }) => name === "reshaped").shape,
        ["N", "3", "1"],
      );
      assert.deepEqual(model.graph(), inferred);
    }
  }
  await assert.rejects(
    loadModelFile(path.join(__dirname, "models", "absent.onnx"), "absent"),
  );
  await assert.rejects(
    loadModelFile(path.join(__dirname, "models", "missing-ir.onnx"), "invalid"),
    /ONNX model graph/,
  );
  assert.throws(() => loadModelFile(null, "invalid"), TypeError);
  assert.throws(
    () => loadModelFile("invalid\0path", "invalid"),
    /Invalid model file path/,
  );
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-模型-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const unicodePath = path.join(directory, "модель.onnx");
  writeFileSync(unicodePath, modelBytes("relu.onnx"));
  assert.equal(
    (await loadModelFile(unicodePath, "unicode.onnx")).graph().nodes[0].opType,
    "Relu",
  );
});

test("skips a large embedded weight without allocating its payload or blocking the host", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "large.onnx");
  const varint = (value) => {
    const bytes = [];
    do {
      bytes.push((value % 128) | (value >= 128 ? 128 : 0));
      value = Math.floor(value / 128);
    } while (value);
    return Buffer.from(bytes);
  };
  // Model -> graph -> initializer -> raw_data, ending in a sparse file hole.
  const size = 256 * 1024 * 1024;
  const tensorHeader = Buffer.concat([
    Buffer.from([0x08]),
    varint(size), // dims
    Buffer.from([0x10, 0x02, 0x42, 0x01, 0x77, 0x4a]),
    varint(size),
  ]);
  const graphHeader = Buffer.concat([
    Buffer.from([0x12, 0x05]),
    Buffer.from("large"),
    Buffer.from([0x2a]),
    varint(tensorHeader.length + size),
    tensorHeader,
  ]);
  const header = Buffer.concat([
    Buffer.from([0x08, 0x08, 0x3a]),
    varint(graphHeader.length + size),
    graphHeader,
  ]);
  const fd = openSync(file, "w");
  try {
    writeSync(fd, header);
    ftruncateSync(fd, header.length + size);
  } finally {
    closeSync(fd);
  }
  const rss = process.memoryUsage().rss;
  let settled = false;
  const pending = loadModelFile(file, "large.onnx").then((model) => {
    settled = true;
    return model;
  });
  await Promise.resolve();
  assert.equal(settled, false);
  const model = await pending;
  assert.equal(model.graph().name, "large");
  assert.equal(model.graph().initializerCount, 1);
  assert.deepEqual(model.graph().tensors, [
    { name: "w", type: "UINT8", shape: [String(size)] },
  ]);
  assert.ok(process.memoryUsage().rss - rss < 64 * 1024 * 1024);
});

test("skips a large packed float initializer without allocating its payload", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "large-packed.onnx");
  const size = 256 * 1024 * 1024;
  const tensorHeader = Buffer.concat([
    Buffer.from([0x08]),
    varint(size / 4),
    Buffer.from([0x10, 0x01, 0x42, 0x01, 0x77, 0x22]),
    varint(size),
  ]);
  const graphHeader = Buffer.concat([
    Buffer.from([0x12, 0x05]),
    Buffer.from("large"),
    Buffer.from([0x2a]),
    varint(tensorHeader.length + size),
    tensorHeader,
  ]);
  const header = Buffer.concat([
    Buffer.from([0x08, 0x08, 0x3a]),
    varint(graphHeader.length + size),
    graphHeader,
  ]);
  const fd = openSync(file, "w");
  try {
    writeSync(fd, header);
    ftruncateSync(fd, header.length + size);
  } finally {
    closeSync(fd);
  }
  const rss = process.memoryUsage().rss;
  const model = await loadModelFile(file, "large-packed.onnx");
  assert.equal(model.graph().initializerCount, 1);
  assert.deepEqual(model.graph().tensors, [
    { name: "w", type: "FLOAT", shape: [String(size / 4)] },
  ]);
  assert.ok(process.memoryUsage().rss - rss < 64 * 1024 * 1024);
});

test("rejects duplicate graphs before applying skipped tensor paths", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "duplicate-graph.onnx");
  const size = 256 * 1024 * 1024;
  const tensorHeader = Buffer.concat([
    Buffer.from([0x08]),
    varint(size),
    Buffer.from([0x10, 0x02, 0x42, 0x01, 0x77, 0x4a]),
    varint(size),
  ]);
  const graphHeader = Buffer.concat([
    Buffer.from([0x2a]),
    varint(tensorHeader.length + size),
    tensorHeader,
  ]);
  const prefix = Buffer.concat([
    varintField(1, 8),
    bytesField(8, varintField(2, 13)),
    Buffer.from([0x3a]),
    varint(graphHeader.length + size),
    graphHeader,
  ]);
  const duplicate = bytesField(7, Buffer.alloc(0));
  const fd = openSync(file, "w");
  try {
    writeSync(fd, prefix);
    ftruncateSync(fd, prefix.length + size + duplicate.length);
    writeSync(fd, duplicate, 0, duplicate.length, prefix.length + size);
  } finally {
    closeSync(fd);
  }
  await assert.rejects(
    loadModelFile(file, "duplicate-graph.onnx"),
    /Duplicate singular protobuf message field/,
  );
});

test("isolates untracked messages before a Constant with an omitted tensor payload", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "constant.onnx");
  const size = 256 * 1024 * 1024;
  const valueInfo = (name) =>
    Buffer.concat([
      bytesField(1, name),
      bytesField(
        2,
        bytesField(
          1,
          Buffer.concat([
            varintField(1, 1),
            bytesField(2, bytesField(1, varintField(1, 1))),
          ]),
        ),
      ),
    ]);
  const tensorHeader = Buffer.concat([
    varintField(1, size / 4),
    varintField(2, 1),
    bytesField(8, "constant"),
    varint(9 * 8 + 2),
    varint(size),
  ]);
  const attributeHeader = Buffer.concat([
    bytesField(1, "value"),
    varintField(20, 4),
    varint(5 * 8 + 2),
    varint(tensorHeader.length + size),
    tensorHeader,
  ]);
  const nodeHeader = Buffer.concat([
    bytesField(2, "constant"),
    bytesField(4, "Constant"),
    varint(5 * 8 + 2),
    varint(attributeHeader.length + size),
    attributeHeader,
  ]);
  const graphHeader = Buffer.concat([
    bytesField(11, valueInfo("input")),
    bytesField(2, "input before node"),
    bytesField(12, valueInfo("constant")),
    varint(1 * 8 + 2),
    varint(nodeHeader.length + size),
    nodeHeader,
  ]);
  const header = Buffer.concat([
    varintField(1, 8),
    bytesField(8, varintField(2, 13)),
    varint(7 * 8 + 2),
    varint(graphHeader.length + size),
    graphHeader,
  ]);
  const fd = openSync(file, "w");
  try {
    writeSync(fd, header);
    ftruncateSync(fd, header.length + size);
  } finally {
    closeSync(fd);
  }

  const graph = (await loadModelFile(file, "constant.onnx")).graph();
  assert.equal(graph.nodes.length, 1);
  assert.equal(graph.nodes[0].opType, "Constant");
});

test("allows shape and metadata analysis after omitting raw or typed initializers", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "onnx-light-viewer-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));

  for (const [name, dataField] of [
    ["raw", 9],
    ["typed", 4],
  ]) {
    const file = path.join(directory, `matmul-${name}.onnx`);
    writeFileSync(file, matmulWithWeight(dataField));
    const model = await loadModelFile(file, `matmul-${name}.onnx`);
    const [parameter] = model.graph().nodes[0].parameters;
    assert.deepEqual(parameter.storage, { external: false, location: null });
    assert.equal(parameter.value, undefined);
    assert.deepEqual(model.externalDataLocations(), []);
    assert.deepEqual(
      model.graph(true).tensors.find(({ name }) => name === "y").shape,
      ["N", "8"],
    );
    assert.equal(model.metadata().nodes.length, 1);
  }
});

test("verifies retained models and every pipeline stage without inference or edits", async () => {
  for (const name of [
    "inference.onnx",
    "nested-if.onnx",
    "functions.onnx",
    "tiny.pipe-onnx",
  ]) {
    const model = loadModel(modelBytes(name), name);
    const before = model.graph();
    const bytes = await model.serialize();
    model.verify();
    assert.deepEqual(model.graph(), before);
    assert.deepEqual(await model.serialize(), bytes);
  }
  for (const role of ["embedding", "prefill", "decode"]) {
    const model = loadModel(
      pipelineBytes({ [role]: modelBytes("invalid-graph.onnx") }),
      "invalid.pipe-onnx",
    );
    const before = model.graph();
    assert.throws(() => model.verify(), /VerifyModel:/);
    assert.deepEqual(model.graph(), before);
  }
});

test("verifies invalid graph connectivity before inference and metadata without changing the model", () => {
  const bytes = modelBytes("invalid-graph.onnx");
  const model = loadModel(bytes, "invalid-graph.onnx");
  const before = model.graph();
  for (const action of [
    () => model.verify(),
    () => model.graph(true),
    () => model.metadata(),
    () => decodeGraph(bytes, "invalid-graph.onnx", true),
  ]) {
    assert.throws(action, /VerifyModel:/);
  }
  assert.deepEqual(model.graph(), before);
  assert.deepEqual(modelBytes("invalid-graph.onnx"), bytes);
});

test("lists the released native backend tests and opens node and model cases on demand", () => {
  const tests = listBackendTests();
  assert.equal(new Set(tests.map(({ id }) => id)).size, tests.length);
  const reluCase = tests.find(({ name }) => name === "test_cc_relu");
  assert.deepEqual(
    tests.find(({ name }) => name === "test_cc_relu"),
    {
      id: reluCase.id,
      name: "test_cc_relu",
      modelName: "test_cc_relu",
      kind: "node",
      tag: "",
    },
  );
  assert.equal(
    tests.find(({ name }) => name === "test_cc_constant_add_chain").kind,
    "model",
  );
  const relu = loadBackendTest(reluCase.id);
  assert.equal(relu.graph().nodes[0].opType, "Relu");
  assert.deepEqual(
    relu.graph(true).tensors.find(({ name }) => name === "Y"),
    {
      name: "Y",
      type: "FLOAT",
      shape: ["2", "3"],
    },
  );
  const model = loadBackendTest(
    tests.find(({ name }) => name === "test_cc_constant_add_chain").id,
  );
  assert.deepEqual(
    model.graph().nodes.map(({ opType }) => opType),
    ["Add", "Add"],
  );
  assert.equal(model.graph(true).initializerCount, 1);
  assert.throws(
    () => loadBackendTest(tests.length),
    /Unknown onnx-light backend test ID/,
  );
  assert.throws(() => loadBackendTest(null), TypeError);
  for (const invalid of [-1, NaN, Infinity, 0.5]) {
    assert.throws(() => loadBackendTest(invalid), RangeError);
  }
  for (const op of ["greater_or_equal", "less_or_equal"]) {
    for (const type of ["float16", "bfloat16"]) {
      for (const suffix of ["", "_2d"]) {
        const name = `test_cc_${op}_${type}${suffix}`;
        const matches = tests.filter((test) => test.name === name);
        assert.equal(matches.length, 1, `Expected one backend case: ${name}`);
        assert.equal(
          loadBackendTest(matches[0].id).graph().nodes[0].opType,
          op === "greater_or_equal" ? "GreaterOrEqual" : "LessOrEqual",
        );
      }
    }
  }
});

test("opens all released Qwen variants, including their symbolic input and output metadata", () => {
  const cases = listBackendTests();
  for (const suffix of ["", "_fused", "_persistent", "_persistent_paged"]) {
    const name = `test_cc_shape_inference_big_qwen3_4_layers_like${suffix}`;
    const entry = cases.find((test) => test.name === name);
    assert.ok(entry, `Missing Qwen backend case: ${name}`);
    const graph = loadBackendTest(entry.id).graph();
    assert.equal(graph.name, name);
    assert.ok(graph.nodes.some((node) => node.opType === "MatMul"));
    assert.deepEqual(
      graph.tensors.find((tensor) => tensor.name === "input_ids").shape,
      ["batch_size", "sequence_length"],
    );
    assert.deepEqual(
      graph.tensors.find((tensor) => tensor.name === "output_0"),
      {
        name: "output_0",
        type: "FLOAT16",
        shape: ["batch_size", "sequence_length", "32000"],
      },
    );
  }
});

test("loads a real one-node ONNX model file matching the demo", () => {
  const bytes = modelBytes("relu.onnx");
  assert.deepEqual(decodeGraph(bytes, "relu.onnx"), {
    ...demoGraph,
    valueTags: [
      { name: "input", tag: "weight" },
      { name: "output", tag: "weight" },
    ],
    constantAnalysis: { values: [], nodes: [] },
  });
});

test("lists unused local definitions and opens them directly, including pipeline stages", () => {
  const definition = (overload) =>
    bytesField(
      25,
      Buffer.concat([
        bytesField(1, "Unused"),
        bytesField(4, "x"),
        bytesField(5, "y"),
        bytesField(
          7,
          Buffer.concat([
            bytesField(1, "x"),
            bytesField(2, "y"),
            bytesField(4, "Identity"),
          ]),
        ),
        bytesField(9, varintField(2, 13)),
        bytesField(10, "extra"),
        bytesField(13, overload),
      ]),
    );
  const bytes = Buffer.concat([
    modelBytes("relu.onnx"),
    definition("fast"),
    definition("slow"),
  ]);
  const model = loadModel(bytes, "unused.onnx");
  const root = model.graph();
  assert.ok(root.nodes.every((node) => !node.function));
  assert.deepEqual(root.localFunctions, [
    {
      name: "extra::Unused [fast]",
      functionName: "Unused",
      path: [{ function: 0 }],
      nodeCount: 1,
    },
    {
      name: "extra::Unused [slow]",
      functionName: "Unused",
      path: [{ function: 1 }],
      nodeCount: 1,
    },
  ]);
  for (const link of root.localFunctions) {
    const body = model.graph(false, link.path);
    assert.equal(body.name, link.name);
    assert.deepEqual(body.inputs, ["x"]);
    assert.deepEqual(body.outputs, ["y"]);
    assert.equal(body.nodes[0].opType, "Identity");
    assert.deepEqual(body.localFunctions, []);
    assert.deepEqual(body.breadcrumbs.at(-1).path, link.path);
    assert.equal(model.metadata(link.path).nodes.length, 1);
  }
  for (const path of [
    [{ function: -1 }],
    [{ function: 0.5 }],
    [{ function: 2 }],
    [{ node: undefined, function: 0 }],
  ])
    assert.throws(() => model.graph(false, path), /subgraph path/);
  const pipeline = loadModel(
    pipelineBytes({ prefill: bytes }),
    "unused.pipe-onnx",
  );
  assert.deepEqual(pipeline.graph().localFunctions, []);
  const stage = pipeline.graph(false, [{ pipeline: "prefill" }]);
  for (const [index, link] of stage.localFunctions.entries()) {
    assert.deepEqual(link.path, [{ pipeline: "prefill" }, { function: index }]);
    assert.equal(pipeline.graph(false, link.path).name, link.name);
    assert.equal(pipeline.metadata(link.path).nodes.length, 1);
  }
});

test("navigates local function definitions, overloads and their nested graphs without caller captures", async () => {
  const bytes = modelBytes("functions.onnx");
  for (const model of [
    loadModel(bytes, "functions.onnx"),
    await loadModelFile(
      path.join(__dirname, "models", "functions.onnx"),
      "functions.onnx",
    ),
  ]) {
    const root = model.graph();
    for (const definition of root.localFunctions) {
      const body = model.graph(false, definition.path);
      assert.equal(body.name, definition.name);
      assert.equal(body.nodes.length, definition.nodeCount);
      assert.equal(body.breadcrumbs.length, 2);
    }
    const call = root.nodes[0].function;
    assert.deepEqual(call.path, [{ node: 0, function: 0 }]);
    assert.equal(call.name, "example::Transform");
    assert.equal(call.nodeCount, 3);
    assert.equal(root.nodes[0].schema, null);
    const body = model.graph(false, call.path);
    assert.deepEqual(body.inputs, ["x", "cond"]);
    assert.deepEqual(body.outputs, ["y"]);
    assert.equal(body.initializerCount, 0);
    assert.equal(body.tensors.find(({ name }) => name === "x").shape, null);
    assert.equal(body.nodes[1].opset, "11");
    assert.equal(
      body.nodes[1].schema.defaults.find(({ name }) => name === "axis").value,
      "1",
    );
    assert.equal(
      model.metadata(call.path).values.find(({ name }) => name === "x")
        .constant,
      false,
    );
    const branch = body.nodes[0].attributes.find(
      ({ name }) => name === "then_branch",
    ).graphs[0];
    const child = model.graph(false, branch.path);
    assert.equal(child.nodes[0].opType, "Relu");
    assert.equal(child.breadcrumbs.length, 3);
    assert.deepEqual(child.inputs, ["x"]);
    assert.equal(child.nodes[0].opset, "11");
    const nested = model.graph(false, body.nodes[2].function.path);
    assert.equal(nested.nodes[0].opType, "Sigmoid");
    assert.equal(nested.name, "example::Identity [fast]");
    assert.equal(nested.breadcrumbs.length, 3);
    assert.equal(
      model.graph(false, root.nodes[1].function.path).nodes[0].opType,
      "Neg",
    );
    for (const invalid of [
      [{ node: 0, function: 1 }],
      [{ node: 99, function: 0 }],
      [{ node: 0, function: 99 }],
      [{ node: 0, function: -1 }],
      [{ node: 0, function: 0.5 }],
    ]) {
      assert.throws(() => model.graph(false, invalid), /subgraph path/);
      assert.throws(() => model.metadata(invalid), /subgraph path/);
    }
    assert.equal(model.graph(true, call.path).name, call.name);
    assert.equal(model.metadata(branch.path).nodes.length, 1);
    assert.deepEqual(
      model.graph().nodes.map(({ function: link }) => link),
      root.nodes.map(({ function: link }) => link),
    );
  }
  assert.deepEqual(modelBytes("functions.onnx"), bytes);
});

test("opens nested GRAPH and GRAPHS attributes with scoped captures, parameters and schemas", () => {
  const bytes = modelBytes("subgraphs.onnx");
  const model = loadModel(bytes, "subgraphs.onnx");
  const root = model.graph();
  const branch = (graph, node, attribute) =>
    graph.nodes[node].attributes.find(({ name }) => name === attribute)
      .graphs[0];
  const then = branch(root, 0, "then_branch");
  const otherwise = branch(root, 0, "else_branch");
  assert.equal(then.name, otherwise.name);
  assert.notDeepEqual(then.path, otherwise.path);
  assert.deepEqual(new Set(root.nodes[0].captures), new Set(["x", "bias"]));
  const child = model.graph(false, then.path);
  assert.deepEqual(
    child.nodes.map(({ opType }) => opType),
    ["Add", "If"],
  );
  assert.deepEqual(new Set(child.inputs), new Set(["x", "condition"]));
  assert.deepEqual(child.tensors.find(({ name }) => name === "x").shape, [
    "N",
    "3",
  ]);
  assert.deepEqual(child.nodes[0].parameters[0].shape, ["3"]);
  assert.equal(child.nodes[0].opset, "13");
  assert.ok(child.nodes[0].schema.doc);
  assert.equal(child.initializerCount, 1);
  assert.ok(!child.tensors.some(({ name }) => name === "z"));
  const inner = branch(child, 1, "then_branch");
  const leaf = model.graph(false, inner.path);
  assert.equal(leaf.breadcrumbs.length, 3);
  assert.deepEqual(leaf.inputs, ["sum"]);
  assert.equal(model.graph(false, otherwise.path).nodes[0].opType, "Identity");
  const graphs = root.nodes[1].attributes[0].graphs;
  assert.equal(graphs.length, 2);
  assert.equal(model.graph(false, graphs[0].path).nodes.length, 0);
  const shadow = model.graph(false, graphs[1].path);
  assert.deepEqual(shadow.tensors.find(({ name }) => name === "x").shape, [
    "2",
  ]);
  assert.deepEqual(shadow.nodes[0].parameters[0].shape, ["2"]);
  // Shadowed names remain inspectable, but violate ONNX SSA for analysis.
  assert.throws(
    () => model.metadata(then.path),
    /VerifyModel:[\s\S]*SSA violation/,
  );
  assert.deepEqual(model.graph(), root);
  assert.deepEqual(modelBytes("subgraphs.onnx"), bytes);
  for (const path of [
    [null],
    [{ node: -1, attribute: 0, graph: 0 }],
    [{ node: 0.5, attribute: 0, graph: 0 }],
    [{ node: 99, attribute: 0, graph: 0 }],
    [{ node: 0, attribute: 99, graph: 0 }],
    [{ node: 0, attribute: 0, graph: 99 }],
  ]) {
    assert.throws(() => model.graph(false, path), /subgraph path/);
    assert.throws(() => model.metadata(path), /subgraph path/);
  }
});

test("refreshes shapes inside a nested graph using the retained enclosing model", () => {
  const model = loadModel(modelBytes("nested-if.onnx"), "nested-if.onnx");
  const then = model
    .graph()
    .nodes[0].attributes.find(({ name }) => name === "then_branch").graphs[0];
  const child = model.graph(false, then.path);
  assert.equal(
    model.metadata(then.path).values.find(({ name }) => name === "bias")
      .constant,
    true,
  );
  assert.ok(child.constantAnalysis.values.includes("bias"));
  assert.ok(!child.constantAnalysis.values.includes("x"));
  const childMetadata = model.metadata(then.path);
  assert.deepEqual(
    child.constantAnalysis.nodes,
    childMetadata.nodes.filter(({ constant }) => constant).map(({ id }) => id),
  );
  assert.equal(model.metadata(then.path).nodes.length, 2);
  const leafPath = child.nodes[1].attributes.find(
    ({ name }) => name === "then_branch",
  ).graphs[0].path;
  const leaf = model.graph(true, leafPath);
  assert.deepEqual(leaf.tensors.find(({ name }) => name === "sum").shape, [
    "N",
    "3",
  ]);
  assert.deepEqual(model.graph(false, leafPath), leaf);
});

test("opens the released Loop and Scan bodies with their inferred output shapes", () => {
  const cases = listBackendTests();
  for (const [name, output, shape] of [
    ["test_cc_loop_basic_trip_count", "scan_out", ["1"]],
    ["test_cc_scan_basic_trip_count", "y_elt", ["2"]],
  ]) {
    const model = loadBackendTest(cases.find((test) => test.name === name).id);
    const body = model
      .graph()
      .nodes.flatMap((node) =>
        node.attributes.flatMap((attribute) => attribute.graphs ?? []),
      )[0];
    const graph = model.graph(true, body.path);
    assert.equal(graph.breadcrumbs.length, 2);
    assert.deepEqual(
      graph.tensors.find(({ name }) => name === output).shape,
      shape,
    );
  }
});

test("analyzes constants, tags and last-use releases without reading weights or changing stored metadata", () => {
  const bytes = modelBytes("analysis.onnx");
  const model = loadModel(bytes, "analysis.onnx");
  const graph = model.graph();
  const metadata = model.metadata();
  assert.deepEqual(metadata.model, [
    { key: "purpose", value: "metadata <inspection>" },
  ]);
  assert.deepEqual(metadata.graph, [
    { key: "graph_note", value: "Keep all entries" },
  ]);
  assert.deepEqual(
    metadata.nodes.map((node) => node.constant),
    [true, true, false, false, false, false],
  );
  assert.equal(metadata.nodes[3].tag, "shape");
  assert.deepEqual(metadata.nodes[1].releaseAfter, ["constant"]);
  assert.deepEqual(metadata.nodes[1].lastUse, ["bias"]);
  assert.deepEqual(metadata.nodes[2].lastUse, ["input"]);
  assert.deepEqual(metadata.nodes[3].releaseAfter, ["dimensions"]);
  assert.deepEqual(metadata.nodes[4].releaseAfter, ["unused"]);
  assert.deepEqual(metadata.nodes[5].releaseAfter, [
    "shared;activation",
    "constant_sum",
  ]);
  assert.deepEqual(metadata.nodes[3].unusedOutputs, ["dimensions"]);
  assert.deepEqual(metadata.nodes[4].unusedOutputs, ["unused"]);
  assert.deepEqual(metadata.nodes[5].unusedOutputs, []);
  assert.deepEqual(metadata.nodes[5].entries, [
    { key: "node_note", value: "<script>not executable</script>" },
  ]);
  assert.deepEqual(
    metadata.values.find((value) => value.name === "bias"),
    {
      name: "bias",
      constant: true,
      tag: "weight",
      entries: [{ key: "weight_note", value: "External payload is absent" }],
    },
  );
  assert.equal(
    metadata.values.find((value) => value.name === "constant_sum").constant,
    true,
  );
  assert.equal(
    metadata.values.find((value) => value.name === "dimensions").tag,
    "shape",
  );
  assert.equal(
    graph.valueTags.find((value) => value.name === "dimensions").tag,
    "shape",
  );
  assert.equal(
    graph.valueTags.find((value) => value.name === "bias").tag,
    "weight",
  );
  assert.deepEqual(
    graph.constantAnalysis.values,
    metadata.values.filter(({ constant }) => constant).map(({ name }) => name),
  );
  assert.deepEqual(
    graph.constantAnalysis.nodes,
    metadata.nodes.filter(({ constant }) => constant).map(({ id }) => id),
  );
  assert.deepEqual(model.graph(), graph);
  assert.deepEqual(modelBytes("analysis.onnx"), bytes);
  assert.throws(() => model.metadata(true), TypeError);

  const kept = loadModel(
    modelBytes("analysis-kept-output.onnx"),
    "kept.onnx",
  ).metadata();
  assert.deepEqual(kept.nodes[5].releaseAfter, ["constant_sum"]);
  assert.ok(
    kept.nodes.every(
      (node) => !node.unusedOutputs.includes("shared;activation"),
    ),
  );
  assert.deepEqual(
    loadModel(modelBytes("passthrough.onnx"), "pass.onnx").metadata().nodes,
    [],
  );
  assert.equal(
    loadModel(modelBytes("custom.onnx"), "custom.onnx").metadata().nodes[1].tag,
    "weight",
  );
});

test("preserves unnamed and custom operators, omits optional ports and initializer inputs", () => {
  const graph = decodeGraph(modelBytes("custom.onnx"), "model.onnx");
  assert.equal(graph.name, "Custom operators");
  assert.deepEqual(graph.inputs, ["x"]);
  assert.deepEqual(graph.outputs, ["y"]);
  assert.equal(graph.initializerCount, 2);
  assert.equal(graph.nodes[0].name, "Add_1");
  assert.deepEqual(graph.nodes[0].inputs, ["x", "weight"]);
  assert.deepEqual(graph.nodes[0].outputs, ["intermediate"]);
  assert.equal(graph.nodes[1].domain, "example");
  assert.deepEqual(graph.nodes[1].inputs, ["intermediate"]);
  assert.deepEqual(graph.nodes[1].outputs, ["y"]);
  assert.notEqual(graph.nodes[0].id, graph.nodes[1].id);
});

test("rejects malformed model bytes, missing model metadata and missing operators", () => {
  assert.throws(() => decodeGraph(Uint8Array.from([255]), "bad.onnx"));
  assert.throws(
    () => decodeGraph(new Uint8Array(), "empty.onnx"),
    /ONNX model graph/,
  );
  assert.throws(
    () => decodeGraph(modelBytes("missing-ir.onnx"), "missing-ir.onnx"),
    /ONNX model graph/,
  );
  assert.throws(
    () => decodeGraph(modelBytes("missing-graph.onnx"), "missing-graph.onnx"),
    /ONNX model graph/,
  );
  assert.throws(
    () =>
      decodeGraph(modelBytes("missing-operator.onnx"), "missing-operator.onnx"),
    /operator type/,
  );
});

test("accepts a valid graph with no operators", () => {
  const graph = decodeGraph(modelBytes("passthrough.onnx"), "identity.onnx");
  assert.deepEqual(graph.nodes, []);
  assert.deepEqual(graph.inputs, graph.outputs);
  assert.equal(
    decodeGraph(modelBytes("unnamed.onnx"), "unnamed.onnx").name,
    "unnamed.onnx",
  );
});

test("the native decoder respects Uint8Array offsets and does not retain its input buffer", () => {
  const bytes = modelBytes("relu.onnx");
  const padded = new Uint8Array(bytes.length + 16);
  padded.fill(255);
  padded.set(bytes, 8);
  const graph = decodeGraph(padded.subarray(8, 8 + bytes.length), "relu.onnx");
  padded.fill(0);
  assert.deepEqual(graph, {
    ...demoGraph,
    valueTags: [
      { name: "input", tag: "weight" },
      { name: "output", tag: "weight" },
    ],
    constantAnalysis: { values: [], nodes: [] },
  });
});

test("native input errors are JavaScript exceptions, not process crashes", () => {
  assert.throws(() => decodeGraph("not bytes", "model.onnx"), TypeError);
  assert.throws(
    () => decodeGraph(new Int32Array([1]), "model.onnx"),
    TypeError,
  );
  assert.throws(() => decodeGraph(modelBytes("relu.onnx"), null), TypeError);
});

test("loads typed attributes and dense/sparse initializer parameters without losing int64 precision", () => {
  const graph = decodeGraph(modelBytes("parameters.onnx"), "parameters.onnx");
  const [conv, activation, custom] = graph.nodes;
  assert.deepEqual(
    conv.attributes.map(({ name, type }) => ({ name, type })),
    [
      { name: "kernel_shape", type: "INTS" },
      { name: "strides", type: "INTS" },
    ],
  );
  assert.equal(conv.attributes[1].value, "[2, 2]");
  assert.equal(activation.attributes[0].value, "0.125");
  assert.equal(conv.parameters[0].name, "kernel");
  assert.equal(conv.parameters[0].type, "FLOAT");
  assert.deepEqual(conv.parameters[0].shape, ["1", "1", "3", "3"]);
  assert.deepEqual(conv.parameters[0].storage, {
    external: false,
    location: null,
  });
  assert.equal(
    conv.parameters[0].value,
    `[${Array(9).fill("0.5").join(", ")}]`,
  );
  assert.equal(custom.parameters[0].name, "sparse");
  assert.equal(custom.parameters[0].type, "SPARSE FLOAT");
  const attributes = Object.fromEntries(
    custom.attributes.map((a) => [a.name, a]),
  );
  assert.equal(attributes.threshold.value, "1152921504606846977");
  assert.equal(attributes.ratios.value, "[0.5, 1.5]");
  assert.equal(attributes.labels.value, "['left', 'right']");
  assert.equal(attributes.text.value, "<b>model text</b>");
  assert.match(attributes.value.value, /int64_data: \[3, 7\]/);
  assert.equal(
    attributes.long_list.value,
    "[0, 1, 2, 3, 4, 5, 6, 7] ... (2000 elements)",
  );
  for (const name of ["long_floats", "long_strings", "sparse_value"]) {
    assert.match(attributes[name].value, /\.\.\. \(12 elements\)/);
    assert.ok(attributes[name].value.length < 512);
  }
  assert.match(attributes.long_floats.value, /\[0, 1, 2, 3, 4, 5, 6, 7\]/);
  assert.doesNotMatch(attributes.long_strings.value, /label8/);
  assert.match(
    attributes.sparse_value.value,
    /int64_data: \[0, 1, 2, 3, 4, 5, 6, 7\]/,
  );
  for (const name of [
    "long_list",
    "long_floats",
    "long_strings",
    "sparse_value",
  ])
    assert.equal(attributes[name].truncated, true, name);
  for (const name of ["threshold", "ratios", "labels", "text"])
    assert.equal(attributes[name].truncated, undefined, name);
  const model = loadModel(modelBytes("parameters.onnx"), "parameters.onnx");
  const nodeIndex = Number(custom.id.slice("node-".length));
  assert.equal(
    model.attributeValue([], nodeIndex, "long_list"),
    `[${Array.from({ length: 2000 }, (_, index) => index).join(", ")}]`,
  );
  assert.match(
    model.attributeValue([], nodeIndex, "long_strings"),
    /'label11'\]$/,
  );
  assert.throws(
    () => model.attributeValue([], nodeIndex, "missing"),
    /Attribute 'missing' was not found/,
  );
  assert.throws(
    () => model.attributeValue([], 99, "long_list"),
    /Node index is out of range/,
  );
});

test("displays tensor-type attributes and schema defaults with SDK type names without modifying the model", async () => {
  const cases = [
    ["Cast", "to", 1, "FLOAT"],
    ["Cast", "to", 7, "INT64"],
    ["LayerNormalization", "stash_type", 16, "BFLOAT16"],
    ["RandomNormal", "dtype", 10, "FLOAT16"],
    ["HannWindow", "output_datatype", 11, "DOUBLE"],
    ["QuantizeLinear", "output_dtype", 2, "UINT8"],
    ["Cast", "to", 999, "999"],
    ["Cast", "to", 4294967297, "4294967297"],
    ["Concat", "axis", 1, "1"],
    ["Custom", "to", 1, "1", "example"],
  ];
  const model = memoryTestModel([1], {
    opset: 24,
    extraOpsets: [["example", 1]],
    nodes: cases.map(([opType, name, value, , domain = ""]) =>
      Buffer.concat([
        bytesField(1, "x"),
        bytesField(2, "y"),
        bytesField(4, opType),
        bytesField(7, domain),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, name),
            varintField(3, value),
            varintField(20, 2),
          ]),
        ),
      ]),
    ),
  });
  const original = await model.serialize();
  const graph = model.graph();
  assert.deepEqual(
    graph.nodes.map((node) => node.attributes[0].value),
    cases.map(([, , , expected]) => expected),
  );
  for (const [index, name] of [
    [2, "stash_type"],
    [3, "dtype"],
  ]) {
    assert.equal(
      graph.nodes[index].schema.defaults.find(
        (attribute) => attribute.name === name,
      ).value,
      "FLOAT",
    );
    assert.match(graph.nodes[index].schema.doc, /Default: FLOAT/);
  }
  assert.deepEqual(await model.serialize(), original);
});

test("lists local dense, sparse and encoded initializers, including unused weights but not captures", () => {
  const tensor = (name, value) =>
    Buffer.concat([
      varintField(1, 1),
      varintField(2, 7),
      bytesField(7, varint(value)),
      bytesField(8, name),
    ]);
  const bytes = Buffer.concat([
    varintField(1, 10),
    bytesField(8, varintField(2, 18)),
    bytesField(
      7,
      Buffer.concat([
        bytesField(5, tensor("captured", 11)),
        bytesField(5, tensor("unused_dense", 12)),
        bytesField(
          15,
          Buffer.concat([
            bytesField(1, tensor("unused_sparse", 13)),
            bytesField(2, tensor("indices", 0)),
            varintField(3, 1),
          ]),
        ),
        bytesField(
          1000,
          bytesField(
            1,
            Buffer.concat([
              bytesField(1, varintField(1, 26)),
              bytesField(4, Buffer.from([0])),
              bytesField(7, "unused_encoded"),
            ]),
          ),
        ),
        bytesField(
          1,
          Buffer.concat([
            bytesField(2, "y"),
            bytesField(4, "Container"),
            bytesField(
              5,
              Buffer.concat([
                bytesField(1, "body"),
                varintField(20, 5),
                bytesField(
                  6,
                  Buffer.concat([
                    bytesField(
                      1,
                      Buffer.concat([
                        bytesField(1, "captured"),
                        bytesField(2, "child_y"),
                        bytesField(4, "Identity"),
                      ]),
                    ),
                    bytesField(12, bytesField(1, "child_y")),
                  ]),
                ),
              ]),
            ),
          ]),
        ),
      ]),
    ),
  ]);
  const model = loadModel(bytes, "local-initializers.onnx");
  const graph = model.graph();
  assert.deepEqual(
    graph.initializers.map(({ name }) => name),
    ["captured", "unused_dense"],
  );
  assert.equal(graph.initializers[1].value, "[12]");
  assert.deepEqual(
    graph.sparseInitializers.map(({ name }) => name),
    ["unused_sparse"],
  );
  assert.deepEqual(
    graph.encodedInitializers.map(({ name }) => name),
    ["unused_encoded"],
  );
  assert.match(graph.encodedInitializers[0].encoding, /^AFFINE/);
  assert.equal(graph.encodedInitializers[0].value, undefined);
  const child = model.graph(false, graph.nodes[0].attributes[0].graphs[0].path);
  assert.deepEqual(child.initializers, []);
  assert.deepEqual(child.sparseInitializers, []);
  assert.deepEqual(child.encodedInitializers, []);
  assert.equal(child.nodes[0].parameters[0].name, "captured");
  const pipeline = loadModel(
    pipelineBytes({ prefill: bytes }),
    "local.pipe-onnx",
  );
  const stage = pipeline.graph(false, [{ pipeline: "prefill" }]);
  for (const field of [
    "initializers",
    "sparseInitializers",
    "encodedInitializers",
  ])
    assert.deepEqual(stage[field], graph[field]);
});

test("exposes connected initializer metadata and tiny values without external reads", () => {
  const graph = decodeGraph(
    modelBytes("initializers.onnx"),
    "initializers.onnx",
  );
  const parameters = graph.nodes[0].parameters;
  assert.equal(graph.initializerCount, 12);
  assert.equal(parameters.length, 12);
  assert.deepEqual(graph.initializers, parameters.slice(0, 11));
  assert.deepEqual(graph.sparseInitializers, parameters.slice(11));
  assert.deepEqual(graph.encodedInitializers, []);
  assert.deepEqual(parameters[9], {
    name: "weight_9",
    type: "FLOAT",
    shape: ["1"],
    storage: { external: false, location: null },
    distribution: { kind: "dense", elementCount: "1", logicalSizeBytes: "4" },
    value: "[9.25]",
  });
  assert.deepEqual(parameters[10].storage, {
    external: true,
    location: "weights/decoder.bin",
  });
  assert.deepEqual(parameters[11], {
    name: "external_sparse",
    type: "SPARSE FLOAT",
    shape: ["1"],
    storage: { external: true, location: "weights/values.bin" },
    indicesStorage: { external: true, location: "weights/indices.bin" },
    distribution: { kind: "sparse", elementCount: "1", logicalSizeBytes: "4" },
  });
  assert.ok(parameters.slice(0, 10).every((parameter) => "value" in parameter));
  assert.equal("value" in parameters[10], false);
  assert.deepEqual(
    loadModel(modelBytes("initializers.onnx"), "initializers.onnx").graph(),
    graph,
  );
});

test("stored tensor distributions use SDK logical sizes without reading external or encoded data", () => {
  const graph = loadModel(
    modelBytes("tiny-initializers.onnx"),
    "sizes.onnx",
  ).graph();
  const find = (name) =>
    [...graph.initializers, ...graph.sparseInitializers].find(
      (tensor) => tensor.name === name,
    ).distribution;
  for (const [name, elementCount, logicalSizeBytes] of [
    ["typed_floats", "3", "12"],
    ["uint4", "3", "2"],
    ["empty", "0", "0"],
    ["scalar", "1", "8"],
    ["strings", "2", null],
    ["large_sparse", "1000000", "4000000"],
  ])
    assert.deepEqual(find(name), {
      kind: name === "large_sparse" ? "sparse" : "dense",
      elementCount,
      logicalSizeBytes,
    });
  const encoded = loadModel(
    encodedModel({ external: "missing-payload.bin" }),
    "encoded.onnx",
  ).graph().encodedInitializers[0];
  assert.deepEqual(encoded.distribution, {
    kind: "encoded",
    elementCount: "8",
    logicalSizeBytes: "32",
  });
  for (const options of [
    { logical: false },
    { logicalType: bytesField(1, varintField(1, 1)) },
    {
      logicalType: bytesField(
        1,
        Buffer.concat([
          varintField(1, 1),
          bytesField(2, bytesField(1, bytesField(2, "batch"))),
        ]),
      ),
    },
  ]) {
    const unknown = loadModel(encodedModel(options), "opaque.onnx").graph()
      .encodedInitializers[0];
    assert.deepEqual(unknown.distribution, {
      kind: "encoded",
      elementCount: null,
      logicalSizeBytes: null,
    });
  }
});

test("stored tensor sizes retain integer precision above JavaScript's safe range", () => {
  const huge = Buffer.concat([
    varint(8),
    Buffer.from([0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x10]),
    varintField(2, 2),
    bytesField(8, "huge"),
    bytesField(
      13,
      Buffer.concat([bytesField(1, "location"), bytesField(2, "missing.bin")]),
    ),
    varintField(14, 1),
  ]);
  const graph = memoryTestModel([1], { initializers: [huge] }).graph();
  assert.deepEqual(graph.initializers[0].distribution, {
    kind: "dense",
    elementCount: "9007199254740993",
    logicalSizeBytes: "9007199254740993",
  });
});

test("tensor inspection returns values below 32 elements and retains statistics at the boundary", async (t) => {
  const tiny = loadModel(modelBytes("tiny-initializers.onnx"), "tiny.onnx");
  for (const [name, values] of [
    ["typed_floats", "[0.5, -2, 3]"],
    ["raw_int64", "[1152921504606846977, -1152921504606846979]"],
    ["uint64_max", "[18446744073709551615]"],
    ["strings", '["<img src=x onerror=alert(1)>", "hello"]'],
    ["empty", "[]"],
    ["scalar", "[0.125]"],
    ["uint4", "[1, 15, 2]"],
  ]) {
    const inspection = await tiny.tensorStatistics(name, [], true);
    assert.equal(inspection.values, values, name);
    assert.equal(inspection.mean, undefined, name);
    assert.equal(inspection.rectangleMap, undefined, name);
  }
  for (const count of [31, 32]) {
    const raw = Buffer.alloc(count * 4);
    for (let i = 0; i < count; ++i) raw.writeFloatLE(i, i * 4);
    const model = memoryTestModel([count], {
      initializers: [
        Buffer.concat([
          varintField(1, count),
          varintField(2, 1),
          bytesField(8, "weight"),
          bytesField(9, raw),
        ]),
      ],
    });
    const inspection = await model.tensorStatistics("weight", [], true);
    assert.equal(inspection.count, String(count));
    if (count < 32) {
      assert.equal(
        inspection.values,
        `[${Array.from({ length: count }, (_, i) => i).join(", ")}]`,
      );
      assert.equal(inspection.mean, undefined);
      const directory = mkdtempSync(path.join(tmpdir(), "tensor-values-"));
      t.after(() => rmSync(directory, { recursive: true, force: true }));
      const files = await model.serializeFiles(1024, "weights");
      for (const file of files.weights)
        writeFileSync(path.join(directory, file.name), file.bytes);
      const file = path.join(directory, "small.onnx");
      writeFileSync(file, files.model);
      const external = await loadModelFile(file, "small.onnx");
      const graph = external.graph();
      assert.deepEqual(
        await external.tensorStatistics("weight", [], true),
        inspection,
      );
      assert.deepEqual(external.graph(), graph);
    } else {
      assert.equal(inspection.values, undefined);
      assert.equal(inspection.mean, 15.5);
      assert.equal(inspection.rectangleMap.length, 1024);
    }
  }
});

test("tensor statistics report dense values, quartiles, histogram and a square map", async () => {
  const model = loadModel(
    modelBytes("tiny-initializers.onnx"),
    "statistics.onnx",
  );
  const graph = model.graph();
  const stats = await model.tensorStatistics("typed_floats");
  assert.equal(stats.dtype, "FLOAT");
  assert.deepEqual(stats.shape, ["3"]);
  assert.equal(stats.count, "3");
  assert.equal(stats.sizeBytes, "12");
  assert.equal(stats.mean, 0.5);
  assert.equal(stats.median, 0.5);
  assert.equal(stats.min, -2);
  assert.equal(stats.max, 3);
  assert.deepEqual(stats.quantiles, [-0.75, 0.5, 1.75]);
  assert.deepEqual(stats.distribution, []);
  assert.deepEqual(stats.rectangleShape, [32, 32]);
  assert.equal(stats.rectangleMap.length, 1024);
  const histogram = await model.tensorStatistics("raw_fifteen");
  assert.equal(histogram.mean, 7);
  assert.equal(histogram.median, 7);
  assert.equal(histogram.distribution.length, 10);
  assert.equal(histogram.binEdges.length, 11);
  assert.equal(
    histogram.distribution.reduce((a, b) => a + BigInt(b), 0n),
    15n,
  );
  assert.equal(histogram.binEdges[0], 0);
  assert.equal(histogram.binEdges.at(-1), 14);
  assert.deepEqual((await model.tensorStatistics("scalar")).shape, []);
  const empty = await model.tensorStatistics("empty");
  assert.equal(empty.count, "0");
  assert.equal(empty.mean, "NaN");
  assert.equal(empty.median, "NaN");
  assert.deepEqual(empty.quantiles, ["NaN", "NaN", "NaN"]);
  assert.deepEqual(empty.rectangleMap, []);
  assert.deepEqual(model.graph(), graph);
});

test("tensor statistics use SDK decoding for low-bit and encoded quantized tensors", async () => {
  const model = loadModel(
    modelBytes("tiny-initializers.onnx"),
    "statistics.onnx",
  );
  for (const [name, min, max, median] of [
    ["uint4", 1, 15, 2],
    ["int4", -8, 7, -1],
    ["uint2", 0, 3, 2],
    ["int2", -2, 1, -1],
    ["float4", -1, 1, 0],
    ["float8", -2, 1, -0.5],
    ["float6", 1, 3, 2],
    ["float16", -2, 1, -0.5],
    ["bfloat16", -2, 1, -0.5],
    ["booleans", 0, 1, 0.5],
  ]) {
    const stats = await model.tensorStatistics(name);
    assert.equal(stats.min, min, name);
    assert.equal(stats.max, max, name);
    assert.equal(stats.median, median, name);
  }
  for (const bits of [4, 8]) {
    const file = path.resolve(
      __dirname,
      `../examples/quantized-${bits}bit.onnx`,
    );
    const streamed = await loadModelFile(file, "quantized.onnx");
    const stats = await streamed.tensorStatistics("weight");
    assert.equal(stats.dtype, "FLOAT");
    assert.deepEqual(stats.shape, ["8", "4"]);
    assert.equal(stats.count, "32");
    assert.equal(stats.min, -1);
    assert.equal(stats.max, 1);
    assert.equal(stats.mean, -1 / 32);
    assert.equal(stats.median, 0);
    assert.equal(stats.distinctCount, "3");
    assert.equal(stats.rectangleMap.length, 1024);
  }
});

test("tensor statistics preserve nonfinite values and reject unavailable or unsupported data", async () => {
  const raw = Buffer.alloc(12);
  raw.writeFloatLE(-Infinity, 0);
  raw.writeFloatLE(0, 4);
  raw.writeFloatLE(Infinity, 8);
  const model = memoryTestModel([3], {
    initializers: [
      Buffer.concat([
        varintField(1, 3),
        varintField(2, 1),
        bytesField(8, "weight"),
        bytesField(9, raw),
      ]),
    ],
  });
  const stats = await model.tensorStatistics("weight");
  assert.equal(stats.min, "-Infinity");
  assert.equal(stats.max, "Infinity");
  assert.equal(stats.mean, "NaN");
  assert.equal(stats.median, 0);
  assert.equal(stats.rectangleMap.includes("Infinity"), true);
  for (const name of ["x", "y", "absent"])
    await assert.rejects(model.tensorStatistics(name), /No stored tensor data/);
  assert.throws(() => model.tensorStatistics(1), /tensor name/);
  assert.throws(() => model.tensorStatistics(""), /nonempty tensor name/);
  await assert.rejects(model.tensorStatistics("weight", [{ function: 9999 }]));
  const tiny = loadModel(modelBytes("tiny-initializers.onnx"), "tiny.onnx");
  for (const name of ["strings", "precision_complex64", "tiny_sparse"])
    await assert.rejects(tiny.tensorStatistics(name));
  await assert.rejects(
    loadModel(encodedModel(), "affine.onnx").tensorStatistics("weight"),
    /Expected one loaded structured quantization record/,
  );
});

test("tensor statistics restore omitted and external payloads without changing the model", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "tensor-statistics-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = path.join(directory, "source.onnx");
  const raw = Buffer.alloc(256, 63);
  writeFileSync(file, matmulWithWeight(9, raw));
  const streamed = await loadModelFile(file, "source.onnx");
  const original = streamed.graph();
  const name = original.initializers[0].name;
  assert.equal(original.initializers[0].storage.location, null);
  const restored = await streamed.tensorStatistics(name);
  assert.equal(restored.count, "64");
  assert.equal(restored.min, restored.max);
  assert.deepEqual(streamed.graph(), original);
  const constant = memoryTestModel([64], {
    nodes: [
      Buffer.concat([
        bytesField(2, "constant"),
        bytesField(4, "Constant"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "value"),
            varintField(20, 4),
            bytesField(
              5,
              Buffer.concat([
                varintField(1, 64),
                varintField(2, 1),
                bytesField(9, raw),
              ]),
            ),
          ]),
        ),
      ]),
    ],
  });
  writeFileSync(file, await constant.serialize());
  const storedConstant = await loadModelFile(file, "constant.onnx");
  assert.equal((await storedConstant.tensorStatistics("constant")).count, "64");

  const split = await loadModel(
    matmulWithWeight(9, raw),
    "dense.onnx",
  ).serializeFiles(1024, "weights");
  assert.ok(split.weights.length);
  for (const weight of split.weights)
    writeFileSync(path.join(directory, weight.name), weight.bytes);
  writeFileSync(file, split.model);
  const externalDense = await loadModelFile(file, "external-dense.onnx");
  assert.deepEqual(await externalDense.tensorStatistics("weight"), restored);

  writeFileSync(file, encodedModel({ external: "codes.bin" }));
  writeFileSync(
    path.join(directory, "codes.bin"),
    Buffer.from([0, 0xe4, 0xe4]),
  );
  const external = await loadModelFile(file, "external.onnx");
  await assert.rejects(
    external.tensorStatistics("weight"),
    /Expected one loaded structured quantization record/,
  );
  await assert.rejects(
    loadModel(
      encodedModel({ external: "../codes.bin" }),
      "virtual.onnx",
    ).tensorStatistics("weight"),
    /local source model/,
  );
  writeFileSync(file, encodedModel({ external: "../codes.bin" }));
  await assert.rejects(
    (await loadModelFile(file, "unsafe.onnx")).tensorStatistics("weight"),
    /safe relative path/,
  );
});

test("tensor statistics restore omitted function Constants and nested initializers by their original paths", async (t) => {
  const directory = mkdtempSync(path.join(tmpdir(), "function-statistics-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const tensor = (value) => {
    const raw = Buffer.alloc(256);
    for (let index = 0; index < 64; index++) raw.writeFloatLE(value, index * 4);
    return Buffer.concat([
      varintField(1, 64),
      varintField(2, 1),
      bytesField(8, "weight"),
      bytesField(9, raw),
    ]);
  };
  const node = (op, inputs, output, domain = "", attributes = []) =>
    Buffer.concat([
      ...inputs.map((input) => bytesField(1, input)),
      bytesField(2, output),
      bytesField(4, op),
      bytesField(7, domain),
      ...attributes.map((attribute) => bytesField(5, attribute)),
    ]);
  const branch = (name, value) =>
    Buffer.concat([
      bytesField(2, name),
      bytesField(1, node("Identity", ["weight"], "result")),
      ...(value === undefined ? [] : [bytesField(5, tensor(value))]),
      bytesField(12, bytesField(1, "result")),
    ]);
  const functions = [3, 7].map((value, index) =>
    Buffer.concat([
      bytesField(1, `Weights${index}`),
      bytesField(4, "condition"),
      bytesField(5, "output"),
      bytesField(9, varintField(2, 18)),
      bytesField(10, "example"),
      bytesField(
        7,
        node("Constant", [], "weight", "", [
          Buffer.concat([
            bytesField(1, "value"),
            varintField(20, 4),
            bytesField(5, tensor(value)),
          ]),
        ]),
      ),
      bytesField(
        7,
        node("If", ["condition"], "output", "", [
          Buffer.concat([
            bytesField(1, "then_branch"),
            varintField(20, 5),
            bytesField(6, branch("local", value + 2)),
          ]),
          Buffer.concat([
            bytesField(1, "else_branch"),
            varintField(20, 5),
            bytesField(6, branch("captured")),
          ]),
        ]),
      ),
    ]),
  );
  const bytes = Buffer.concat([
    varintField(1, 9),
    bytesField(8, varintField(2, 18)),
    bytesField(8, Buffer.concat([bytesField(1, "example"), varintField(2, 1)])),
    bytesField(
      7,
      Buffer.concat([
        bytesField(2, "Function weights"),
        bytesField(5, tensor(13)),
        ...functions.map((_, index) =>
          bytesField(
            1,
            node(`Weights${index}`, ["condition"], `output${index}`, "example"),
          ),
        ),
        bytesField(11, bytesField(1, "condition")),
      ]),
    ),
    ...functions.map((body) => bytesField(25, body)),
  ]);
  const file = path.join(directory, "functions.onnx");
  writeFileSync(file, bytes);
  for (const model of [
    loadModel(bytes, "functions.onnx"),
    await loadModelFile(file, "functions.onnx"),
  ]) {
    const original = model.graph();
    for (const [index, definition] of original.localFunctions.entries()) {
      for (const scope of [
        definition.path,
        original.nodes[index].function.path,
      ]) {
        const body = model.graph(false, scope);
        const expected = index === 0 ? 3 : 7;
        const direct = await model.tensorStatistics("weight", scope);
        assert.equal(direct.count, "64");
        assert.equal(direct.mean, expected);
        for (const attribute of body.nodes[1].attributes) {
          const nested = await model.tensorStatistics(
            "weight",
            attribute.graphs[0].path,
          );
          assert.equal(nested.count, "64");
          assert.equal(
            nested.mean,
            expected + (attribute.name === "then_branch" ? 2 : 0),
          );
        }
        assert.deepEqual(model.graph(false, scope), body);
      }
    }
    assert.deepEqual(model.graph(), original);
  }
});

test("stored Constant metadata covers external tensors, sparse values, strings and unresolved references", () => {
  const externalTensor = (type = 1) =>
    Buffer.concat([
      varintField(1, 3),
      varintField(2, type),
      bytesField(8, "payload"),
      bytesField(
        13,
        Buffer.concat([
          bytesField(1, "location"),
          bytesField(2, "missing.bin"),
        ]),
      ),
      varintField(14, 1),
    ]);
  for (const [name, type, value, dtype, shape, kind, count, bytes] of [
    [
      "value",
      4,
      bytesField(5, externalTensor()),
      "FLOAT",
      ["3"],
      "dense",
      "3",
      "12",
    ],
    [
      "sparse_value",
      11,
      bytesField(
        22,
        Buffer.concat([
          bytesField(1, externalTensor()),
          bytesField(2, externalTensor(7)),
          varintField(3, 1000000),
        ]),
      ),
      "SPARSE FLOAT",
      ["1000000"],
      "sparse",
      "1000000",
      "4000000",
    ],
    [
      "value_string",
      3,
      bytesField(4, "hello"),
      "STRING",
      [],
      "dense",
      "1",
      null,
    ],
    [
      "value_strings",
      8,
      Buffer.concat([bytesField(9, "a"), bytesField(9, "b")]),
      "STRING",
      ["2"],
      "dense",
      "2",
      null,
    ],
    ["value_floats", 6, bytesField(21, "unresolved")],
  ]) {
    const graph = memoryTestModel([1], {
      nodes: [
        Buffer.concat([
          bytesField(2, "constant"),
          bytesField(4, "Constant"),
          bytesField(
            5,
            Buffer.concat([bytesField(1, name), varintField(20, type), value]),
          ),
        ]),
      ],
    }).graph();
    assert.deepEqual(
      graph.nodes[0].storedOutputs,
      count
        ? [
            {
              name: "constant",
              type: dtype,
              shape,
              distribution: {
                kind,
                elementCount: count,
                logicalSizeBytes: bytes,
              },
            },
          ]
        : [],
      name,
    );
  }
});

test("tensor statistics inspect stored scalar and list Constant attributes", async () => {
  const cases = [
    ["value_int", varintField(3, 7), 2, [], "INT64", 7],
    [
      "value_ints",
      Buffer.concat([varintField(8, 2), varintField(8, 8)]),
      7,
      ["2"],
      "INT64",
      5,
    ],
    [
      "value_float",
      Buffer.concat([varint(2 * 8 + 5), Buffer.from([0, 0, 192, 63])]),
      1,
      [],
      "FLOAT",
      1.5,
    ],
    [
      "value_floats",
      Buffer.concat([
        varint(7 * 8 + 5),
        Buffer.from([0, 0, 128, 63]),
        varint(7 * 8 + 5),
        Buffer.from([0, 0, 64, 64]),
      ]),
      6,
      ["2"],
      "FLOAT",
      2,
    ],
  ];
  for (const [name, value, type, shape, dtype, mean] of cases) {
    const model = memoryTestModel([1], {
      nodes: [
        Buffer.concat([
          bytesField(2, "constant"),
          bytesField(4, "Constant"),
          bytesField(
            5,
            Buffer.concat([bytesField(1, name), varintField(20, type), value]),
          ),
        ]),
      ],
    });
    const count = shape.length ? 2 : 1;
    assert.deepEqual(model.graph().nodes[0].storedOutputs, [
      {
        name: "constant",
        type: dtype,
        shape,
        distribution: {
          kind: "dense",
          elementCount: String(count),
          logicalSizeBytes: String(count * (dtype === "FLOAT" ? 4 : 8)),
        },
      },
    ]);
    const stats = await model.tensorStatistics("constant");
    assert.deepEqual(stats.shape, shape, name);
    assert.equal(stats.dtype, dtype, name);
    assert.equal(stats.mean, mean, name);
    const inspection = await model.tensorStatistics("constant", [], true);
    assert.deepEqual(inspection.shape, shape, name);
    assert.equal(inspection.dtype, dtype, name);
    assert.equal(inspection.mean, undefined, name);
    assert.equal(
      inspection.values,
      {
        value_int: "[7]",
        value_ints: "[2, 8]",
        value_float: "[1.5]",
        value_floats: "[1, 3]",
      }[name],
      name,
    );
  }
  const unresolved = memoryTestModel([1], {
    nodes: [
      Buffer.concat([
        bytesField(2, "constant"),
        bytesField(4, "Constant"),
        bytesField(
          5,
          Buffer.concat([
            bytesField(1, "value_floats"),
            bytesField(21, "values"),
            varintField(20, 6),
          ]),
        ),
      ]),
    ],
  });
  await assert.rejects(
    unresolved.tensorStatistics("constant"),
    /No stored tensor data/,
  );
});

test("tensor statistics resolve captures and prefer subgraph-local initializers", async () => {
  const model = loadModel(modelBytes("subgraphs.onnx"), "subgraphs.onnx");
  const root = model.graph();
  const captured = root.nodes[0].attributes.find(
    ({ name }) => name === "then_branch",
  ).graphs[0].path;
  assert.deepEqual(
    await model.tensorStatistics("bias", captured),
    await model.tensorStatistics("bias"),
  );
  const local = root.nodes[1].attributes[0].graphs[1].path;
  const localStatistics = await model.tensorStatistics("bias", local);
  assert.deepEqual(localStatistics.shape, ["2"]);
  assert.equal(localStatistics.count, "2");
  assert.equal((await model.tensorStatistics("bias")).count, "3");
  assert.equal(localStatistics.min, localStatistics.max);
  assert.equal(
    (await model.tensorStatistics("bias", captured, true)).values,
    (await model.tensorStatistics("bias", [], true)).values,
  );
  assert.equal((await model.tensorStatistics("bias", local, true)).count, "2");
  const functions = loadModel(modelBytes("functions.onnx"), "functions.onnx");
  const definition = functions.graph().localFunctions[0].path;
  await assert.rejects(
    functions.tensorStatistics("x", definition),
    /No stored tensor data/,
  );
});

test("tensor statistics delegate pipeline stage paths", async () => {
  const pipeline = loadModel(modelBytes("tiny.pipe-onnx"), "tiny.pipe-onnx");
  for (const { path: stagePath } of pipeline.graph().pipelineStages) {
    const graph = pipeline.graph(false, stagePath);
    for (const tensor of graph.initializers.slice(0, 1)) {
      const stats = await pipeline.tensorStatistics(tensor.name, stagePath);
      assert.equal(stats.name, tensor.name);
      assert.equal(stats.dtype, tensor.type);
      const inspection = await pipeline.tensorStatistics(
        tensor.name,
        stagePath,
        true,
      );
      if (Number(stats.count) < 32)
        assert.equal(typeof inspection.values, "string");
    }
  }
  assert.throws(
    () => pipeline.tensorStatistics("weight"),
    /Choose a pipeline stage/,
  );
});

test("previews fewer than 16 initializer elements with locale-independent decimals and exact integer precision", async () => {
  const bytes = modelBytes("tiny-initializers.onnx");
  const graph = decodeGraph(bytes, "tiny-initializers.onnx");
  const parameters = Object.fromEntries(
    graph.nodes[0].parameters.map((p) => [p.name, p]),
  );
  const expected = {
    typed_floats: "[0.5, -2, 3]",
    precision_float: "[0.100000001]",
    precision_double: "[0.10000000000000001]",
    precision_complex64: "[(0.100000001, -0.200000003)]",
    precision_complex128: "[(0.10000000000000001, -0.20000000000000001)]",
    raw_fifteen: `[${Array.from({ length: 15 }, (_, index) => index).join(", ")}]`,
    raw_int64: "[1152921504606846977, -1152921504606846979]",
    int64_fifteen: `[${Array.from({ length: 15 }, (_, index) => index).join(", ")}]`,
    uint64_max: "[18446744073709551615]",
    scalar: "[0.125]",
    booleans: "[false, true]",
    strings: '["<img src=x onerror=alert(1)>", "hello"]',
    empty: "[]",
    float16: "[1, -2]",
    bfloat16: "[1, -2]",
    uint4: "[1, 15, 2]",
    int4: "[-8, -1, 7]",
    uint2: "[0, 1, 2, 3, 3]",
    int2: "[0, 1, -2, -1, -1]",
    float4: "[1, -1]",
    float8: "[1, -2]",
    float6: "[1, 2, 3]",
    complex_fifteen: `[${Array(15).fill("(0.5, -1)").join(", ")}]`,
    tiny_sparse: "values: [0.5, 2]; indices: [0, 3]",
    large_sparse: "values: [0.5, 2]; indices: [0, 999999]",
  };
  const streamed = await loadModelFile(
    path.join(__dirname, "models", "tiny-initializers.onnx"),
    "tiny-initializers.onnx",
  );
  for (const snapshot of [
    graph,
    loadModel(bytes, "tiny-initializers.onnx").graph(),
    streamed.graph(),
    ...withCommaLocale((number) => {
      assert.equal(number, "1.234,5");
      return [
        decodeGraph(bytes, "tiny-initializers.onnx"),
        loadModel(bytes, "tiny-initializers.onnx").graph(),
        streamed.graph(),
      ];
    }),
  ]) {
    const values = Object.fromEntries(
      snapshot.nodes[0].parameters.map((p) => [p.name, p.value]),
    );
    for (const [name, value] of Object.entries(expected))
      assert.equal(values[name], value, name);
    assert.equal(values.sixteen, undefined);
    assert.equal(values.external, undefined);
    assert.equal(values.wide_sparse_indices, undefined);
    assert.equal(values.sparse_sixteen, undefined);
  }
  assert.deepEqual(parameters.large_sparse.shape, ["1000000"]);
  assert.equal(parameters.long_string.value, `["${"x".repeat(128)}"...]`);
});

test("identifies malformed string initializer counts in native preview errors", () => {
  const tensor = Buffer.concat([
    varintField(1, 2),
    varintField(2, 8),
    bytesField(8, "broken_labels"),
    bytesField(6, "only one value"),
  ]);
  const bytes = Buffer.concat([
    varintField(1, 9),
    bytesField(7, bytesField(5, tensor)),
  ]);
  for (const graph of [
    () => decodeGraph(bytes, "malformed-strings.onnx"),
    () => loadModel(bytes, "malformed-strings.onnx").graph(),
  ]) {
    assert.throws(
      graph,
      /Initializer 'broken_labels'.*expected 2 elements, got 1/,
    );
  }
});

test("the bundled tiny language model preserves symbolic batch/sequence dimensions through attention inference", () => {
  const bytes = readFileSync(require.resolve("../media/tiny-llm.onnx"));
  const model = loadModel(bytes, "tiny-llm.onnx");
  const before = model.graph();
  assert.deepEqual(before.inputs, [
    "input_ids",
    "position_ids",
    "attention_mask",
  ]);
  assert.deepEqual(
    before.tensors.find(({ name }) => name === "token_vectors").shape,
    ["batch_size", "sequence_length", "16"],
  );
  assert.equal(
    before.tensors.find(({ name }) => name === "feed_forward_expanded").type,
    null,
  );
  const graph = model.graph(true);
  for (const [name, shape] of [
    ["query.heads", ["batch_size", "2", "sequence_length", "8"]],
    [
      "attention_scores",
      ["batch_size", "2", "sequence_length", "sequence_length"],
    ],
    ["attention_context", ["batch_size", "2", "sequence_length", "8"]],
    ["context_merged", ["batch_size", "sequence_length", "16"]],
    ["feed_forward_expanded", ["batch_size", "sequence_length", "32"]],
    ["logits", ["batch_size", "sequence_length", "32"]],
  ]) {
    const tensor = graph.tensors.find((tensor) => tensor.name === name);
    assert.equal(tensor.type, "FLOAT");
    assert.deepEqual(tensor.shape, shape);
  }
  assert.deepEqual(model.graph(), graph);
});

test("uses the model domain and opset to select LightOpSchema documentation and defaults", () => {
  for (const [version, axis] of [
    [11, "1"],
    [13, "-1"],
  ]) {
    const node = decodeGraph(
      modelBytes(`softmax-${version}.onnx`),
      "softmax.onnx",
    ).nodes[0];
    assert.equal(node.opset, String(version));
    assert.equal(node.schema.sinceVersion, version);
    assert.match(node.schema.doc, /normalized exponential/);
    assert.match(node.schema.doc, /Inputs[\s\S]*Outputs[\s\S]*Attributes/);
    assert.deepEqual(
      node.schema.defaults.find((a) => a.name === "axis"),
      {
        name: "axis",
        type: "INT",
        value: axis,
        default: true,
      },
    );
  }
  const custom = decodeGraph(modelBytes("parameters.onnx"), "parameters.onnx")
    .nodes[2];
  assert.equal(custom.opType, "Softmax");
  assert.equal(custom.domain, "example");
  assert.equal(custom.schema, null);
});

test("exposes declared tensor types, scalar/unknown ranks, symbolic/zero dimensions and initializer shapes", () => {
  const tensors = Object.fromEntries(
    decodeGraph(modelBytes("metadata.onnx"), "metadata.onnx").tensors.map(
      (tensor) => [tensor.name, tensor],
    ),
  );
  assert.deepEqual(tensors.scalar, {
    name: "scalar",
    type: "FLOAT",
    shape: [],
  });
  assert.deepEqual(tensors.unknown_rank, {
    name: "unknown_rank",
    type: "FLOAT",
    shape: null,
  });
  assert.deepEqual(tensors.zero.shape, ["0", "N", "?"]);
  assert.match(tensors.sequence.type, /sequence_type/);
  assert.equal(tensors.sequence.shape, undefined);
  const graph = decodeGraph(modelBytes("custom.onnx"), "custom.onnx");
  assert.deepEqual(
    graph.tensors.find((tensor) => tensor.name === "sparse"),
    {
      name: "sparse",
      type: "SPARSE FLOAT",
      shape: ["1"],
    },
  );
});

test("refreshes intermediate shapes and types with onnx-light, including symbolic Reshape with raw constants", () => {
  const bytes = modelBytes("inference.onnx");
  const original = Buffer.from(bytes);
  const before = decodeGraph(bytes, "inference.onnx");
  assert.deepEqual(
    before.tensors.find((tensor) => tensor.name === "hidden"),
    {
      name: "hidden",
      type: null,
      shape: null,
    },
  );
  const inferred = decodeGraph(bytes, "inference.onnx", true);
  const tensors = Object.fromEntries(
    inferred.tensors.map((tensor) => [tensor.name, tensor]),
  );
  assert.deepEqual(tensors.hidden, {
    name: "hidden",
    type: "FLOAT",
    shape: ["N", "3"],
  });
  assert.deepEqual(tensors.reshaped.shape, ["N", "3", "1"]);
  assert.deepEqual(tensors.transposed.shape, ["N", "1", "3"]);
  assert.equal(tensors.transposed.type, "FLOAT");
  assert.equal(tensors.y.type, "INT64");
  assert.deepEqual(bytes, original);
  bytes.fill(0);
  assert.deepEqual(tensors.y.shape, ["N", "1", "3"]);
});

test("infers shapes through custom operators with annotated outputs", () => {
  const inferred = decodeGraph(modelBytes("custom.onnx"), "custom.onnx", true);
  assert.deepEqual(
    inferred.tensors.find(({ name }) => name === "intermediate"),
    { name: "intermediate", type: "FLOAT", shape: ["1"] },
  );
  assert.deepEqual(
    inferred.tensors.find(({ name }) => name === "y"),
    { name: "y", type: "FLOAT", shape: ["1"] },
  );
});

test("persists inferred intermediate value_info in the native model without modifying its source", () => {
  const bytes = modelBytes("inference.onnx");
  const original = Buffer.from(bytes);
  const model = loadModel(bytes, "inference.onnx");
  assert.deepEqual(model.graph(undefined), model.graph());
  assert.throws(() => model.graph("yes"), TypeError);
  assert.equal(
    model.graph().tensors.find(({ name }) => name === "hidden").type,
    null,
  );
  const inferred = model.graph(true);
  assert.deepEqual(
    inferred.tensors.find(({ name }) => name === "hidden"),
    { name: "hidden", type: "FLOAT", shape: ["N", "3"] },
  );
  assert.deepEqual(model.graph(), inferred);
  assert.deepEqual(model.graph(true), inferred);
  inferred.tensors.find(({ name }) => name === "hidden").shape[0] =
    "changed in JS";
  assert.deepEqual(
    model.graph().tensors.find(({ name }) => name === "hidden").shape,
    ["N", "3"],
  );
  assert.deepEqual(bytes, original);
  const unsupported = loadModel(
    modelBytes("custom-unannotated.onnx"),
    "custom-unannotated.onnx",
  );
  const before = unsupported.graph();
  assert.throws(() => unsupported.graph(true), /unsupported domain.*example/);
  assert.deepEqual(unsupported.graph(), before);
});

test("keeps borrowed raw tensor data alive when only the native graph method is retained", () => {
  execFileSync(process.execPath, [
    "--expose-gc",
    "-e",
    `
    const assert = require("node:assert/strict");
    const { readFileSync } = require("node:fs");
    const { loadModel } = require(${JSON.stringify(require.resolve("../dist/graph"))});
    const graph = (() => {
      const bytes = readFileSync(${JSON.stringify(require.resolve("./models/inference.onnx"))});
      const padded = new Uint8Array(bytes.length + 16);
      padded.set(bytes, 8);
      return loadModel(padded.subarray(8, 8 + bytes.length), "inference.onnx").graph;
    })();
    global.gc();
    assert.deepEqual(
      graph(true).tensors.find(({ name }) => name === "reshaped").shape,
      ["N", "3", "1"],
    );
  `,
  ]);
});

test("keeps cloned backing storage alive through detached save and fusion workers", () => {
  execFileSync(process.execPath, [
    "--expose-gc",
    "-e",
    `
    const assert = require("node:assert/strict");
    const { readFileSync } = require("node:fs");
    const { loadModel } = require(${JSON.stringify(require.resolve("../dist/graph"))});
    (async () => {
      let serialize = (() => {
        const bytes = readFileSync(${JSON.stringify(require.resolve("./models/inference.onnx"))});
        const padded = new Uint8Array(bytes.length + 16);
        padded.set(bytes, 8);
        return loadModel(padded.subarray(8, 8 + bytes.length), "inference.onnx").clone().serialize;
      })();
      global.gc();
      const saving = serialize();
      serialize = undefined;
      global.gc();
      assert.deepEqual(
        loadModel(await saving, "saved.onnx").graph(true)
          .tensors.find(({ name }) => name === "reshaped").shape,
        ["N", "3", "1"],
      );

      let previewFusion = (() => {
        const bytes = readFileSync(${JSON.stringify(require.resolve("./models/fusion.onnx"))});
        return loadModel(bytes, "fusion.onnx").clone().previewFusion;
      })();
      global.gc();
      const matching = previewFusion("TransposeTranspose");
      previewFusion = undefined;
      global.gc();
      const preview = await matching;
      assert.deepEqual(preview.matches.map(({ anchor }) => anchor), [0, 2]);
      const fused = await preview.model.applyFusion("TransposeTranspose", [0, 2]);
      assert.deepEqual(
        loadModel(await fused.serialize(), "fused.onnx").graph().nodes.map(node => node.opType),
        ["Identity", "Identity", "MatMul"],
      );
    })();
  `,
  ]);
});

test("keeps native backend case resources alive through garbage collection and later catalog loads", () => {
  execFileSync(process.execPath, [
    "--expose-gc",
    "-e",
    `
    const assert = require("node:assert/strict");
    const { loadBackendTest, listBackendTests } = require(${JSON.stringify(require.resolve("../dist/graph"))});
    const cases = listBackendTests();
    const graph = loadBackendTest(cases.find(test => test.name === "test_cc_constant_node_source").id).graph;
    const before = graph();
    for (let index = 0; index < 3; index++) {
      listBackendTests();
      loadBackendTest(cases.find(test => test.name === "test_cc_relu").id).graph();
      global.gc();
    }
    assert.deepEqual(graph(), before);
    assert.doesNotThrow(() => graph(true));
  `,
  ]);
});
