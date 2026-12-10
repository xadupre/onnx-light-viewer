const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { once } = require("node:events");
const { test } = require("node:test");
const { JSDOM } = require("jsdom");
const { huggingFaceTasks } = require("../dist/huggingFaceTasks");
const { webviewHtml } = require("../dist/webview");

test("compares recorded rewrite graphs, positions, and initializer changes", async (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce"),
    { runScripts: "outside-only" },
  );
  t.after(() => dom.window.close());
  dom.window.structuredClone = structuredClone;
  const { document } = dom.window;
  for (const name of [
    "vendor/dagre.min.js",
    "graph-layout.js",
    "rewriting-impact.js",
  ]) {
    dom.window.eval(readFileSync(require.resolve(`../media/${name}`), "utf8"));
  }
  const byId = (id) => document.getElementById(id);
  const dialog = byId("rewriting-impact-dialog");
  dialog.showModal = () => (dialog.open = true);
  dialog.close = () => (dialog.open = false);
  const { appendImpactDetails } = dom.window.createRewritingImpact(byId);
  const node = (index, opType, inputs, outputs) => ({
    index,
    opType,
    name: "<test>",
    inputs,
    outputs,
  });
  const details = appendImpactDetails(byId("rewriting-steps"), {
    pattern: "Example",
    impact: {
      before: [
        node(0, "Add", ["x", "", "bound"], ["a", ""]),
        node(1, "Relu", ["a"], ["y"]),
      ],
      after: [node(0, "Mul", ["x", "scale"], ["y"])],
      scope: ["branch"],
      removedInitializers: 1,
      addedInitializers: 1,
      addedInitializerNames: ["scale"],
    },
  });
  assert.equal(details.childElementCount, 1);
  const toggled = once(details, "toggle");
  details.open = true;
  await toggled;
  assert.deepEqual(
    [...details.querySelectorAll("li summary")].map((el) => el.textContent),
    ["Add (#0)", "Relu (#1)", "Mul (#0)"],
  );
  assert.match(details.textContent, /Added initializers: scale/);
  assert.match(details.querySelector("pre").textContent, /Name: <test>/);
  assert.equal(details.querySelector("test"), null);
  assert.equal(dialog.querySelector("svg"), null);
  details.querySelector("button").click();
  assert.equal(dialog.open, true);
  assert.match(byId("rewriting-impact-context").textContent, /Scope: branch/);
  const before = dialog.querySelector('[aria-label="Before graph"]');
  const after = dialog.querySelector('[aria-label="After graph"]');
  assert.equal(before.querySelectorAll(".rewriting-operator").length, 2);
  assert.equal(after.querySelectorAll(".rewriting-operator").length, 1);
  const beforeDescription = before.querySelector("desc");
  assert.equal(before.getAttribute("aria-describedby"), beforeDescription.id);
  assert.match(beforeDescription.textContent, /Add \(#0\)/);
  assert.match(
    beforeDescription.textContent,
    /Inputs: 0: x, 1: \(omitted\), 2: bound/,
  );
  assert.match(beforeDescription.textContent, /Outputs: 0: a, 1: \(omitted\)/);
  assert.match(
    beforeDescription.textContent,
    /Tensor "a" connects Add \(#0\) to Relu \(#1\) at input 0/,
  );
  const afterDescription = after.querySelector("desc");
  assert.match(
    afterDescription.textContent,
    /Tensor "scale" connects scale \(Added initializer\) to Mul \(#0\) at input 1/,
  );
  assert.match(
    after.querySelector(".rewriting-initializer").textContent,
    /scale.*Added initializer/s,
  );
  assert.equal(before.querySelector("polyline title").textContent, "a");
  assert.equal(after.querySelector("polyline title").textContent, "scale");
  byId("close-rewriting-impact").click();
  assert.equal(dialog.open, false);

  const folded = appendImpactDetails(
    byId("rewriting-steps"),
    {
      pattern: "ConstantFolding",
      impact: {
        before: [node(1, "Add", ["x"], ["y"])],
        after: [],
        scope: [],
        removedInitializers: 0,
        addedInitializers: 1,
        addedInitializerNames: ["y"],
      },
    },
    true,
  );
  folded.querySelector("button").click();
  assert.match(byId("rewriting-impact-title").textContent, /ConstantFolding/);
  assert.equal(
    dialog.querySelector('[aria-label="After graph"] .rewriting-operator'),
    null,
  );
  assert.match(
    dialog.querySelector('[aria-label="After graph"] .rewriting-initializer')
      .textContent,
    /y.*Added initializer/s,
  );
});

test("rewritings separates sections and steps without affecting other panels", (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce"),
  );
  t.after(() => dom.window.close());
  const { document } = dom.window;
  const stylesheet = document.createElement("style");
  stylesheet.textContent = readFileSync(
    require.resolve("../media/viewer.css"),
    "utf8",
  );
  document.head.append(stylesheet);
  const style = (element) => dom.window.getComputedStyle(element);
  const separator = [...stylesheet.sheet.cssRules].find((rule) =>
    rule.selectorText?.includes("#fusion-panel > .fusion-picker"),
  );
  assert.equal(separator.style.borderTop, "1px solid var(--border)");
  const panel = document.getElementById("fusion-panel");
  assert.equal(style(panel).display, "none");
  panel.hidden = false;
  for (const id of [
    "rewriting-actions",
    "comparison-panel",
    "fusion-pattern-group",
  ]) {
    const section = document.getElementById(id);
    if (section.hidden) {
      assert.equal(style(section).display, "none");
      section.hidden = false;
    }
    assert.ok(section.matches(separator.selectorText), id);
    assert.equal(style(section).marginTop, "16px", id);
    assert.equal(style(section).paddingTop, "12px", id);
  }
  const steps = document.getElementById("rewriting-steps");
  steps.innerHTML = "<li>First rewriting</li><li>Second rewriting</li>";
  const stepSeparator = [...stylesheet.sheet.cssRules].find(
    (rule) => rule.selectorText === "#rewriting-steps > li + li",
  );
  assert.equal(stepSeparator.style.borderTop, "1px solid var(--border)");
  assert.equal(steps.children[0].matches(stepSeparator.selectorText), false);
  assert.equal(style(steps.children[0]).paddingTop, "8px");
  assert.equal(steps.children[1].matches(stepSeparator.selectorText), true);
  assert.equal(
    document
      .getElementById("optimization-pattern-group")
      .matches(separator.selectorText),
    false,
  );
});

test("global transformations keep their completion in the originating panel", (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce"),
    { runScripts: "outside-only" },
  );
  t.after(() => dom.window.close());
  const { window } = dom;
  for (const script of ["rewriting-impact.js", "fusion-panel.js"])
    window.eval(readFileSync(require.resolve(`../media/${script}`), "utf8"));
  const byId = (id) => window.document.getElementById(id);
  const graph = { nodes: [] };
  const requests = [];
  const revealed = [];
  const controller = window.createFusionPanel({
    byId,
    canFuse: () => true,
    canSelectRewriting: () => true,
    selectedNodes: () => [],
    selectedNode: () => undefined,
    fit: () => {},
    revealPanel: (panel) => revealed.push(panel.id),
    requestAction: (type, _label, params) => requests.push({ type, ...params }),
  });
  const toggle = byId("global-rewriting");
  const panel = byId("global-rewriting-panel");
  const apply = byId("apply-global-rewriting");
  const status = byId("global-rewriting-status");
  assert.equal(toggle.disabled, true);
  controller.reset(graph);
  controller.setEnabled(true, true);
  toggle.click();
  assert.equal(panel.hidden, false);
  assert.equal(requests.length, 0);
  apply.click();
  assert.equal(requests.at(-1).type, "remove-identities");
  assert.match(status.textContent, /Removing Identity nodes/);
  assert.equal(apply.disabled, true);
  const { requestId } = requests.at(-1);
  const result = {
    type: "fusion-info",
    requestId,
    operation: "IdentityRemoval",
    changed: false,
    patterns: [],
  };
  controller.reset(graph, requestId);
  controller.handleMessage(result);
  assert.equal(revealed.at(-1), panel.id);
  assert.equal(panel.hidden, false);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(byId("fusion-panel").hidden, true);
  assert.match(status.textContent, /IdentityRemoval: no changes/);
  assert.equal(apply.disabled, false);

  const operation = byId("global-rewriting-operation");
  operation.value = "PartitionGroup";
  operation.dispatchEvent(new window.Event("change"));
  assert.equal(byId("global-rewriting-annotate-field").hidden, false);
  byId("global-rewriting-annotate").click();
  apply.click();
  const partition = requests.at(-1);
  assert.equal(partition.type, "partition-model");
  assert.equal(partition.pattern, "PartitionGroup");
  assert.equal(partition.annotate, true);
  controller.handleMessage({
    type: "fusion-error",
    requestId: partition.requestId,
    error: "Stopped",
  });
  assert.match(status.textContent, /Global transformation failed: Stopped/);
  assert.equal(apply.disabled, false);

  controller.reset(graph);
  controller.handleMessage(result);
  assert.equal(panel.hidden, true);
  assert.equal(status.textContent, "");
});

for (const initiallyOpen of [false, true]) {
  for (const succeeds of [false, true]) {
    test(`global transformations protect ${initiallyOpen ? "open" : "closed"} disclosures until ${succeeds ? "completion" : "failure"}`, (t) => {
      const dom = new JSDOM(
        webviewHtml((name) => name, "test-source", "test-nonce"),
        { runScripts: "outside-only" },
      );
      t.after(() => dom.window.close());
      const { window } = dom;
      for (const script of ["rewriting-impact.js", "fusion-panel.js"])
        window.eval(
          readFileSync(require.resolve(`../media/${script}`), "utf8"),
        );
      const byId = (id) => window.document.getElementById(id);
      const graph = { nodes: [] };
      const messages = [];
      const controller = window.createFusionPanel({
        byId,
        canFuse: () => true,
        canSelectRewriting: () => true,
        selectedNodes: () => [],
        selectedNode: () => undefined,
        fit: () => {},
        revealPanel: () => {},
        postMessage: (message) => messages.push(message),
        requestAction: (type, _label, params) =>
          messages.push({ type, ...params }),
      });
      controller.reset(graph);
      controller.setEnabled(true, true);
      for (const [toggle, panel] of [
        ["fuse-pattern", "fusion-panel"],
        ["optimize-model", "optimization-panel"],
      ]) {
        byId(panel).hidden = !initiallyOpen;
        byId(toggle).setAttribute("aria-expanded", String(initiallyOpen));
      }
      byId("global-rewriting").click();
      byId("apply-global-rewriting").click();
      const request = messages.at(-1);
      assert.equal(request.type, "remove-identities");
      const checkDisclosures = () => {
        const count = messages.length;
        for (const [toggle, panel] of [
          ["fuse-pattern", "fusion-panel"],
          ["optimize-model", "optimization-panel"],
        ]) {
          const hidden = byId(panel).hidden;
          const expanded = byId(toggle).getAttribute("aria-expanded");
          assert.equal(byId(toggle).disabled, false);
          byId(toggle).click();
          assert.equal(byId(panel).hidden, hidden);
          assert.equal(byId(toggle).getAttribute("aria-expanded"), expanded);
        }
        assert.equal(messages.length, count);
      };
      checkDisclosures();
      if (succeeds) {
        controller.reset(graph, request.requestId);
        checkDisclosures();
        controller.handleMessage({
          type: "fusion-info",
          requestId: request.requestId,
          operation: "IdentityRemoval",
          changed: false,
          patterns: [],
        });
        assert.match(byId("global-rewriting-status").textContent, /no changes/);
      } else {
        controller.handleMessage({
          type: "fusion-error",
          requestId: request.requestId,
          error: "Stopped",
        });
        assert.match(byId("global-rewriting-status").textContent, /Stopped/);
      }
      assert.equal(byId("apply-global-rewriting").disabled, false);
      for (const [toggle, panel] of [
        ["fuse-pattern", "fusion-panel"],
        ["optimize-model", "optimization-panel"],
      ]) {
        const hidden = byId(panel).hidden;
        byId(toggle).click();
        assert.equal(byId(panel).hidden, !hidden);
      }
    });
  }
}

for (const initialTab of ["model", "logs"]) {
  test(`keeps controls and model header compact when opening ${initialTab}`, (t) => {
    const dom = new JSDOM(
      webviewHtml(
        (name) => name,
        "test-source",
        "test-nonce",
        "test",
        initialTab,
      ),
    );
    t.after(() => dom.window.close());
    const { document } = dom.window;
    assert.equal(document.getElementById("app-version"), null);
    assert.equal(document.getElementById("onnx-light-version"), null);
    assert.equal(document.querySelector(".feature-group-title"), null);
    assert.equal(
      document.getElementById("graph-navigation").parentElement,
      document.getElementById("rewriting-count").parentElement,
    );
    assert.equal(
      document.getElementById("graph-summary").closest(".graph-stats")
        .parentElement,
      document.getElementById("rewriting-count").parentElement,
    );
    assert.ok(document.getElementById("settings-app-version"));
    assert.ok(document.getElementById("settings-native-version"));
    const groups = (selector) =>
      [...document.querySelectorAll(selector)].map((group) =>
        [...group.querySelectorAll("button")].map((button) => button.id),
      );
    assert.deepEqual(groups(".viewer-tabs > .feature-group"), [
      [
        "model-tab",
        "statistics-tab",
        "memory-tab",
        "tensors-tab",
        "patterns-tab",
        "run-tab",
      ],
      [
        "logs-tab",
        "status-tab",
        "controls-tab",
        "repositories-tab",
        "settings-tab",
      ],
    ]);
    const controls = document.getElementById("graph-panels");
    const buttons = [...controls.querySelectorAll(":scope > button")];
    assert.deepEqual(
      buttons.map((button) => button.id),
      [
        "open-model",
        "save-model",
        "show-find",
        "show-operator",
        "show-metadata",
        "show-symbolic",
        "export-model",
        "optimize-model",
        "global-rewriting",
        "fuse-pattern",
      ],
    );
    for (const button of buttons) {
      const panel = button.nextElementSibling;
      assert.equal(panel.tagName, "SECTION");
      assert.equal(panel.id, button.getAttribute("aria-controls"));
      assert.equal(button.getAttribute("aria-expanded"), String(!panel.hidden));
    }
    assert.equal(controls.querySelector(".feature-group-title"), null);
    assert.equal(
      document.getElementById("model-tab").previousElementSibling.id,
      "repository-link",
    );
    const symbolic = document.getElementById("symbolic-panel");
    for (const id of [
      "refresh-shapes",
      "refresh-metadata",
      "refresh-positions",
      "verify-model",
      "shorten-dimensions",
    ])
      assert.equal(document.getElementById(id).closest("section"), symbolic);
    const tabs = [...document.querySelectorAll('.viewer-tabs [role="tab"]')];
    assert.deepEqual(
      tabs
        .filter((tab) => tab.getAttribute("aria-selected") === "true")
        .map((tab) => tab.id),
      [`${initialTab}-tab`],
    );
    for (const tab of tabs) {
      assert.equal(
        tab.closest('[role="tablist"]').getAttribute("aria-label"),
        "Viewer",
      );
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      assert.equal(panel.hidden, tab.id !== `${initialTab}-tab`);
    }
  });
}

test("tensor statistics shell exposes a labelled dialog and loads its controller before the viewer", (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce", "test"),
  );
  t.after(() => dom.window.close());
  const { document } = dom.window;
  const dialog = document.getElementById("tensor-statistics-dialog");
  assert.equal(dialog.tagName, "DIALOG");
  assert.equal(
    document.getElementById(dialog.getAttribute("aria-labelledby")).textContent,
    "Tensor statistics",
  );
  const tab = document.getElementById("tensors-tab");
  assert.ok(tab.firstElementChild.matches('svg[aria-hidden="true"]'));
  assert.equal(tab.textContent, "Tensors");
  assert.equal(document.getElementById("show-tensor-statistics"), null);
  assert.equal(document.getElementById("all-tensor-statistics"), null);
  assert.equal(
    document.querySelector('label[for="tensor-statistics-name"]').textContent,
    "Tensor name",
  );
  assert.equal(
    document.getElementById("tensor-statistics-status").getAttribute("role"),
    "status",
  );
  const scripts = [...document.querySelectorAll("script[src]")].map((script) =>
    script.getAttribute("src"),
  );
  assert.ok(
    scripts.indexOf("tensor-statistics-panel.js") <
      scripts.indexOf("viewer.js"),
  );
});

test("action buttons use rounded neutral surfaces and distinct typography", (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce", "test"),
  );
  t.after(() => dom.window.close());
  const { document } = dom.window;
  const stylesheet = document.createElement("style");
  stylesheet.textContent = readFileSync(
    require.resolve("../media/viewer.css"),
    "utf8",
  );
  document.head.append(stylesheet);
  const rules = [...stylesheet.sheet.cssRules];
  const normalizeSelector = (selector) =>
    selector
      .split(",")
      .map((part) => part.trim())
      .join(",");
  const rule = (selector) =>
    rules.find(
      (entry) =>
        entry.selectorText &&
        normalizeSelector(entry.selectorText) === normalizeSelector(selector),
    ).style;
  for (const id of [
    "rewriting-next",
    "rewriting-all",
    "run-optimization",
    "preview-fusion",
    "apply-fusion",
    "open-submit",
    "save-submit",
  ]) {
    const button = document.getElementById(id);
    const style = dom.window.getComputedStyle(button);
    assert.equal(style.borderRadius, "10px", id);
    assert.equal(style.fontFamily, "system-ui, sans-serif", id);
    assert.ok(Number(style.fontWeight) >= 600, id);
  }
  assert.equal(rule("button").border, "1px solid var(--muted)");
  assert.equal(rule("button").background, "var(--panel)");
  assert.equal(rule("button").color, "var(--text)");
  assert.equal(rule(".primary").background, "");
  assert.equal(rule(".primary").color, "");
  assert.equal(rule("button:hover:not(:disabled)").background, "var(--border)");
  assert.equal(
    rule("button:focus-visible,\n[tabindex]:focus-visible").outline,
    "2px solid var(--mint)",
  );
  assert.equal(rule("button:disabled").cursor, "default");
  assert.equal(rule("button:disabled").opacity, "0.5");
  assert.equal(
    dom.window.getComputedStyle(document.getElementById("model-tab"))
      .backgroundColor,
    "rgba(0, 0, 0, 0)",
  );
});

test("Settings and exporter fields align labels beside their controls", (t) => {
  const dom = new JSDOM(
    webviewHtml((name) => name, "test-source", "test-nonce", "test"),
  );
  t.after(() => dom.window.close());
  const { document } = dom.window;
  const stylesheet = document.createElement("style");
  stylesheet.textContent = readFileSync(
    require.resolve("../media/viewer.css"),
    "utf8",
  );
  document.head.append(stylesheet);
  const gridTemplateColumns = (element) =>
    dom.window
      .getComputedStyle(element)
      .gridTemplateColumns.replace(/\b0px\b/g, "0")
      .replace(/\b160px\b/g, "10rem");
  for (const id of ["settings-download", "settings-python", "settings-width"]) {
    const control = document.getElementById(id);
    const label = document.querySelector(`label[for="${id}"]`);
    const field = control.closest(".model-suggestion-field") ?? control;
    assert.equal(label.parentElement, field.parentElement, id);
    assert.equal(
      gridTemplateColumns(field.parentElement),
      "minmax(0, 1fr) minmax(0, 2fr)",
      id,
    );
  }
  for (const id of ["export-source-history"]) {
    const list = document.getElementById(id);
    const style = dom.window.getComputedStyle(list);
    assert.equal(style.overflowY, "scroll");
    assert.equal(style.maxHeight, "200px");
    assert.ok(list.size > 1);
  }
  for (const label of document.querySelectorAll("#settings-panels label")) {
    assert.equal(gridTemplateColumns(label), "minmax(0, 1fr) minmax(0, 2fr)");
    const control = label.lastElementChild;
    assert.ok(control.matches("input, select, textarea"));
  }
});

test("keeps Hugging Face task choices and ordering unchanged in the shell", () => {
  const expected = [
    ["", "All tasks"],
    ["feature-extraction", "Feature extraction / embeddings"],
    ["sentence-similarity", "Sentence similarity"],
    ["text-ranking", "Text ranking"],
    ["text-generation", "Text generation"],
    ["text-classification", "Text classification"],
    ["token-classification", "Token classification"],
    ["question-answering", "Question answering"],
    ["summarization", "Summarization"],
    ["translation", "Translation"],
    ["image-classification", "Image classification"],
    ["object-detection", "Object detection"],
    ["image-segmentation", "Image segmentation"],
    ["automatic-speech-recognition", "Speech recognition"],
    ["text-to-speech", "Text to speech"],
  ];
  assert.deepEqual(
    huggingFaceTasks.map(({ value, label }) => [value, label]),
    expected,
  );
  const html = webviewHtml((name) => name, "test-source", "test-nonce", "test");
  const select = html.match(/<select id="hf-task"[^>]*>(.*?)<\/select>/)[1];
  assert.deepEqual(
    [...select.matchAll(/<option value="([^"]*)">([^<]*)<\/option>/g)].map(
      ([, value, label]) => [value, label],
    ),
    expected,
  );
});

test("loads the static shell with only dependency-free task constants", () => {
  const shell = require.cache[require.resolve("../dist/webview")];
  const tasks = require.cache[require.resolve("../dist/huggingFaceTasks")];
  assert.deepEqual(shell.children, [tasks]);
  assert.deepEqual(tasks.children, []);
  assert.equal(
    require.cache[require.resolve("../dist/huggingface")],
    undefined,
  );
});
