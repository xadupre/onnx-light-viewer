# ONNX graph viewer

Render an already decoded ONNX `Graph` snapshot as interactive SVG, without VS
Code or a UI framework. The package does not read `.onnx` files or tensor data.

Once published to npm:

```sh
npm install @xadupre/onnx-graph-viewer
```

In an app with an ESM bundler, give the container a height and pass it the
decoded graph:

```ts
import { layout, renderSvg, type Graph } from "@xadupre/onnx-graph-viewer";

function showGraph(container: HTMLElement, graph: Graph) {
  const view = renderSvg(container, graph, layout(graph), {
    onNodeClick: (node) => console.log(node.name),
  });
  return view; // resetView() fits the graph; destroy() removes it and its listeners.
}
```

Wheel to zoom and drag to pan. With the graph focused, `+`/`-` zoom, arrow keys
pan and `0` resets the view; Enter or Space activates a focused node. Pass
`{ interactive: false }` to disable zoom and pan.
`layout()` also works without a DOM: it returns positions, graph I/O positions,
per-input bends, and bounds. `nodePortPositions()` gives operator port anchors;
`graphConnections()` enumerates connected tensors, including direct routes, and
`connectionPoints()` gives their full points.

For a plain HTML page, load `dist/index.umd.js` from the package as a classic
script and use `OnnxGraphViewer.layout` and `OnnxGraphViewer.renderSvg`. From this
checkout, run `npm ci` and `npm run build -w @xadupre/onnx-graph-viewer`, then open
[`examples/graph-viewer.html`](../../examples/graph-viewer.html) in a browser to
see a ReLU node connected to its graph input and output.
