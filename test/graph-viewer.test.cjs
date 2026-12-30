const assert = require("node:assert/strict");
const { once } = require("node:events");
const { resolve } = require("node:path");
const { test } = require("node:test");
const { JSDOM } = require("jsdom");

const example = resolve(__dirname, "../examples/graph-viewer.html");

test("the plain HTML example renders and supports selection, pan and zoom", async (t) => {
  const dom = await JSDOM.fromFile(example, {
    resources: "usable",
    runScripts: "dangerously",
    beforeParse(window) {
      window.structuredClone = structuredClone;
    },
  });
  const { window } = dom;
  t.after(() => window.close());
  if (window.document.readyState !== "complete") await once(window, "load");
  const { document } = window;
  const svg = document.querySelector("#graph svg");
  assert.ok(svg);
  assert.deepEqual(
    [...svg.querySelectorAll(".edge title")].map((title) => title.textContent),
    ["x", "y"],
  );
  assert.equal(svg.querySelectorAll(".port").length, 2);
  const node = svg.querySelector('[data-id="node-0"]');
  node.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  assert.equal(
    document.getElementById("selection").textContent,
    "Relu: activation",
  );

  svg.getBoundingClientRect = () => new window.DOMRect(0, 0, 500, 650);
  document.getElementById("reset").click();
  const box = () => svg.getAttribute("viewBox").split(" ").map(Number);
  const fitted = box();
  svg.dispatchEvent(
    new window.WheelEvent("wheel", {
      clientX: 250,
      clientY: 325,
      deltaY: -120,
      cancelable: true,
    }),
  );
  const zoomed = box();
  assert.ok(zoomed[2] < fitted[2]);
  assert.equal(zoomed[0] + zoomed[2] / 2, fitted[0] + fitted[2] / 2);

  const pointer = (type, x) =>
    svg.dispatchEvent(
      new window.PointerEvent(type, {
        button: 0,
        pointerId: 1,
        clientX: x,
        clientY: 325,
      }),
    );
  pointer("pointerdown", 250);
  pointer("pointermove", 300);
  pointer("pointerup", 300);
  assert.ok(box()[0] < zoomed[0]);
  document.getElementById("reset").click();
  assert.deepEqual(box(), fitted);

  // Touch capture lost by a node must not end the SVG drag.
  pointer("pointerdown", 250);
  pointer("pointermove", 300);
  node.dispatchEvent(
    new window.PointerEvent("lostpointercapture", {
      bubbles: true,
      pointerId: 1,
    }),
  );
  pointer("pointermove", 350);
  assert.ok(box()[0] < fitted[0] - 50 * (fitted[2] / 500) * 1.5);
  svg.dispatchEvent(
    new window.PointerEvent("lostpointercapture", { pointerId: 1 }),
  );
  const released = box();
  pointer("pointermove", 400);
  assert.deepEqual(box(), released);
});

test("the standalone SVG supports keyboard zoom, pan and reset", async (t) => {
  const dom = await JSDOM.fromFile(example, {
    resources: "usable",
    runScripts: "dangerously",
    beforeParse(window) {
      window.structuredClone = structuredClone;
    },
  });
  const { window } = dom;
  t.after(() => window.close());
  if (window.document.readyState !== "complete") await once(window, "load");
  const svg = window.document.querySelector("#graph svg");
  assert.equal(svg.getAttribute("tabindex"), "0");
  svg.getBoundingClientRect = () => new window.DOMRect(0, 0, 500, 650);
  window.document.getElementById("reset").click();
  const box = () => svg.getAttribute("viewBox").split(" ").map(Number);
  const key = (k) => {
    const event = new window.KeyboardEvent("keydown", {
      key: k,
      bubbles: true,
      cancelable: true,
    });
    svg.dispatchEvent(event);
    return event.defaultPrevented;
  };
  const fitted = box();
  assert.ok(key("+"));
  const zoomed = box();
  assert.ok(zoomed[2] < fitted[2]);
  assert.equal(zoomed[0] + zoomed[2] / 2, fitted[0] + fitted[2] / 2);
  assert.ok(key("ArrowRight"));
  assert.ok(box()[0] > zoomed[0]);
  assert.ok(key("ArrowUp"));
  assert.ok(box()[1] < zoomed[1]);
  assert.ok(key("0"));
  assert.deepEqual(box(), fitted);
  assert.ok(key("-"));
  assert.ok(box()[2] > fitted[2]);
  assert.equal(key("a"), false);
});

test("ESM exposes complete routes and accepts custom node sizes without a DOM", async (t) => {
  const { layout, graphConnections, connectionPoints, nodePortPositions } =
    await import("@xadupre/onnx-graph-viewer");
  const dom = await JSDOM.fromFile(example);
  t.after(() => dom.window.close());
  const graph = JSON.parse(
    dom.window.document.getElementById("snapshot").textContent,
  );
  const node = graph.nodes[0];
  node.inputs.push("x", "");
  const size = { width: 220, height: 110 };
  const result = layout(graph, { nodeSizes: new Map([[node.id, size]]) });
  const anchors = nodePortPositions(node, result.positions.get(node.id), size);
  const paths = [...graphConnections(graph, result)].map(connectionPoints);
  assert.equal(paths.length, 3);
  assert.deepEqual(paths[0].at(-1), {
    x: anchors.inputs[0].x,
    y: anchors.inputs[0].y,
  });
  assert.deepEqual(paths[1].at(-1), {
    x: anchors.inputs[1].x,
    y: anchors.inputs[1].y,
  });
  assert.deepEqual(paths[2][0], {
    x: anchors.outputs[0].x,
    y: anchors.outputs[0].y,
  });
});
