import type { Graph, GraphNode } from "./graph.js";
import {
  graphPathSegments,
  graphPortOffset,
  graphPortSize,
  type Bounds,
  type Layout,
  type Point,
  type Size,
} from "./layout.js";

const svgNS = "http://www.w3.org/2000/svg";
const portHalfSize = {
  width: graphPortSize.width / 2,
  height: graphPortSize.height / 2,
};

export function createSvgElement<K extends keyof SVGElementTagNameMap>(
  document: Document,
  tag: K,
  attributes: Record<string, string | number>,
  text?: string,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes))
    node.setAttribute(name, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

function svgFactory(document: Document) {
  return <K extends keyof SVGElementTagNameMap>(
    tag: K,
    attributes: Record<string, string | number>,
    text?: string,
  ) => createSvgElement(document, tag, attributes, text);
}

export function svgLabel(
  parent: SVGElement,
  x: number,
  y: number,
  text: string,
  className: string,
  anchor = "middle",
) {
  const label = createSvgElement(
    parent.ownerDocument,
    "text",
    { x, y, class: className, "text-anchor": anchor },
    text,
  );
  parent.append(label);
  return label;
}

export function createGraphPort(
  document: Document,
  position: Point,
  name: string,
  output: boolean,
) {
  const element = svgFactory(document);
  const group = element("g", {
    class: `port${output ? " output" : ""}`,
    "aria-label": `${output ? "Output" : "Input"}: ${name}`,
  });
  group.append(
    element("title", {}, name),
    element("rect", {
      x: position.x - portHalfSize.width,
      y: position.y - portHalfSize.height,
      width: portHalfSize.width * 2,
      height: portHalfSize.height * 2,
      rx: 9,
    }),
  );
  svgLabel(group, position.x, position.y - 3, truncate(name, 16), "port-name");
  return group;
}

function truncate(name: string, limit: number) {
  return name.length <= limit ? name : `${name.slice(0, limit - 1)}\u2026`;
}

/** Operator port anchors, in declared order, followed by any implicit inputs. */
export function nodePortPositions(
  node: Pick<GraphNode, "inputs" | "captures" | "outputs">,
  position: Point,
  size: Size,
) {
  const ports = (names: string[], output: boolean) =>
    names.map((name, index) => ({
      name,
      x: position.x + graphPortOffset(size.width, index, names.length),
      y: position.y + ((output ? 1 : -1) * size.height) / 2,
    }));
  return {
    inputs: ports([...node.inputs, ...(node.captures ?? [])], false),
    outputs: ports(node.outputs, true),
  };
}

export function createNodeShape(
  document: Document,
  node: GraphNode,
  position: Point,
  size: Size,
  display: { typeFontSize: number; displayName: string },
) {
  const element = svgFactory(document);
  const top = position.y - size.height / 2;
  const group = element("g", {
    class: `graph-node${/(MatMul|Gemm|Conv|Attention)/.test(node.opType) ? " compute-heavy" : ""}${node.domain && node.domain !== "ai.onnx" ? " custom-domain" : ""}`,
    "aria-label": `${node.opType}: ${node.name}`,
  });
  group.append(
    element("title", {}, `${node.name} (${node.opType})`),
    element("rect", {
      x: position.x - size.width / 2,
      y: top,
      width: size.width,
      height: size.height,
      rx: 12,
    }),
  );
  const ports = nodePortPositions(node, position, size);
  const addPorts = (anchors: typeof ports.inputs, output: boolean) => {
    anchors.forEach(({ name, x, y }, index) => {
      const port = element("path", {
        class: `node-port ${output ? "node-output" : "node-input"}`,
        "data-index": index,
        d: `M${x},${y} v${output ? 12 : -12}`,
      });
      if (name) port.append(element("title", {}, name));
      group.append(port);
    });
  };
  addPorts(ports.inputs, false);
  addPorts(ports.outputs, true);
  const typeLabel = svgLabel(
    group,
    position.x,
    top + 44,
    node.opType,
    "operator-label",
  );
  typeLabel.style.fontSize = `${display.typeFontSize}px`;
  const nameLabel = svgLabel(
    group,
    position.x + size.width / 2 - 12,
    top + 14,
    display.displayName,
    "operator-name",
    "end",
  );
  nameLabel.style.fontSize = "10px";
  nameLabel.setAttribute("aria-label", node.name);
  return group;
}

export interface Connection {
  name: string;
  from: Point;
  to: Point;
  fromHeight: number;
  toHeight: number;
  fromOffset?: number;
  toOffset?: number;
  route?: { points: Point[]; from: Point; to: Point };
}

/** Connected tensors, including direct routes, repeated inputs and graph outputs. */
export function* graphConnections(
  graph: Pick<Graph, "nodes" | "outputs">,
  layout: Layout,
): IterableIterator<Connection> {
  const connect = (
    name: string,
    to: Point,
    height: number,
    offset: number,
    bends?: Point[],
  ) => {
    const producer = layout.producers.get(name);
    const from =
      producer === undefined
        ? layout.inputPositions.get(name)
        : layout.positions.get(producer);
    if (!from) return;
    return {
      name,
      from,
      to,
      fromHeight:
        producer === undefined
          ? portHalfSize.height
          : layout.sizes.get(producer)!.height / 2,
      toHeight: height,
      fromOffset:
        producer === undefined
          ? 0
          : (layout.outputOffsets.get(producer)?.get(name) ?? 0),
      toOffset: offset,
      route: bends?.length
        ? { points: bends, from: { ...from }, to: { ...to } }
        : undefined,
    };
  };
  for (const node of graph.nodes) {
    const to = layout.positions.get(node.id)!;
    const size = layout.sizes.get(node.id)!;
    const inputs = [...node.inputs, ...(node.captures ?? [])];
    for (const [index, name] of inputs.entries()) {
      if (!name) continue;
      const edge = connect(
        name,
        to,
        size.height / 2,
        graphPortOffset(size.width, index, inputs.length),
        layout.portRoutes.get(node.id)?.[index],
      );
      if (edge) yield edge;
    }
  }
  for (const name of graph.outputs) {
    const edge = connect(
      name,
      layout.outputPositions.get(name)!,
      portHalfSize.height,
      0,
      layout.outputRoutes.get(name),
    );
    if (edge) yield edge;
  }
}

export function renderGraphScene(
  graph: Pick<Graph, "nodes" | "inputs" | "outputs">,
  layout: Layout,
  target: {
    port(
      name: string,
      index: number,
      output: boolean,
      position: Point,
      size: Readonly<Size>,
    ): void;
    node(node: GraphNode, position: Point, size: Size): void;
    connection(edge: Connection): void;
  },
) {
  graph.inputs.forEach((name, index) =>
    target.port(
      name,
      index,
      false,
      layout.inputPositions.get(name)!,
      graphPortSize,
    ),
  );
  for (const node of graph.nodes)
    target.node(
      node,
      layout.positions.get(node.id)!,
      layout.sizes.get(node.id)!,
    );
  graph.outputs.forEach((name, index) =>
    target.port(
      name,
      index,
      true,
      layout.outputPositions.get(name)!,
      graphPortSize,
    ),
  );
  for (const edge of graphConnections(graph, layout)) target.connection(edge);
}

export function connectionPoints({
  from,
  to,
  fromHeight,
  toHeight,
  fromOffset = 0,
  toOffset = 0,
  route,
}: Connection): Point[] {
  const start = { x: from.x + fromOffset, y: from.y + fromHeight };
  const end = { x: to.x + toOffset, y: to.y - toHeight };
  if (!route) return [start, end];
  const span = route.to.y - toHeight - route.from.y - fromHeight;
  return [
    start,
    ...route.points.map((point, index) => {
      // Translate the whole route for group drags, blend offsets for one endpoint.
      const fraction = span
        ? (point.y - route.from.y - fromHeight) / span
        : (index + 1) / (route.points.length + 1);
      return {
        x:
          point.x +
          (from.x - route.from.x) * (1 - fraction) +
          (to.x - route.to.x) * fraction,
        y:
          point.y +
          (from.y - route.from.y) * (1 - fraction) +
          (to.y - route.to.y) * fraction,
      };
    }),
    end,
  ];
}

export function connectionPath(
  connection: Connection,
  points = connectionPoints(connection),
) {
  const [start, end] = points;
  if (!connection.route) {
    const middle = (start.y + end.y) / 2;
    return `M${start.x},${start.y} C${start.x},${middle} ${end.x},${middle} ${end.x},${end.y}`;
  }
  let path = `M${start.x},${start.y}`;
  for (const segment of graphPathSegments(points, true)) {
    const end = segment.at(-1)!;
    if (segment.length === 2) path += ` L${end.x},${end.y}`;
    else {
      const control = segment[1];
      path += ` Q${control.x},${control.y} ${end.x},${end.y}`;
    }
  }
  return path;
}

export function fitViewBox(
  bounds: Bounds,
  viewport: Size,
  zoom: number,
  pan: Point,
): Bounds {
  const scale =
    Math.max(bounds.width / viewport.width, bounds.height / viewport.height) /
    zoom;
  const width = viewport.width * scale;
  const height = viewport.height * scale;
  return {
    x: bounds.x + (bounds.width - width) / 2 + pan.x,
    y: bounds.y + (bounds.height - height) / 2 + pan.y,
    width,
    height,
  };
}

export function panAtZoom(
  pan: Point,
  camera: Bounds,
  anchor: Point,
  ratio: number,
) {
  pan.x += (anchor.x - camera.x - camera.width / 2) * ratio;
  pan.y += (anchor.y - camera.y - camera.height / 2) * ratio;
}

export interface RenderOptions {
  /** Enable drag/arrow-key pan and wheel/+/- zoom (default: true). */
  interactive?: boolean;
  onNodeClick?: (node: GraphNode, event: MouseEvent | KeyboardEvent) => void;
}

export interface SvgView {
  svg: SVGSVGElement;
  resetView(): void;
  destroy(): void;
}

/** Mount an SVG in an HTML container without requiring viewer CSS or VS Code APIs. */
export function renderSvg(
  container: HTMLElement,
  graph: Graph,
  layout: Layout,
  options: RenderOptions = {},
): SvgView {
  const document = container.ownerDocument;
  const window = document.defaultView;
  const element = svgFactory(document);
  const svg = element("svg", {
    class: "onnx-graph-viewer",
    width: "100%",
    height: "100%",
    role:
      options.onNodeClick || options.interactive !== false ? "group" : "img",
    "aria-label": graph.name || "ONNX graph",
    "font-family": "system-ui, sans-serif",
  });
  const controller = new (window?.AbortController ?? AbortController)();
  const { signal } = controller;
  const edges = element("g", {
    class: "edges",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 1.5,
  });
  const nodes = element("g", { class: "nodes" });
  svg.append(edges, nodes);
  const styleShape = (group: SVGGElement, fill: string) => {
    const rect = group.querySelector("rect")!;
    rect.setAttribute("fill", fill);
    rect.setAttribute("stroke", "#46638c");
    for (const path of group.querySelectorAll("path"))
      path.setAttribute("stroke", "#46638c");
    for (const text of group.querySelectorAll("text"))
      text.setAttribute("fill", "#193056");
  };
  let suppressClick = false;
  renderGraphScene(graph, layout, {
    port(name, _index, output, position) {
      const port = createGraphPort(document, position, name, output);
      styleShape(port, "#def4eb");
      port.querySelector("text")!.setAttribute("font-size", "12");
      nodes.append(port);
    },
    node(node, position, size) {
      const group = createNodeShape(document, node, position, size, {
        displayName: truncate(
          node.name,
          Math.max(4, Math.floor(size.width / 7)),
        ),
        typeFontSize: Math.min(
          16,
          (size.width - 16) / Math.max(1, node.opType.length) / 0.65,
        ),
      });
      group.setAttribute("data-id", node.id);
      styleShape(group, "#e7effc");
      if (options.onNodeClick) {
        group.setAttribute("role", "button");
        group.setAttribute("tabindex", "0");
        group.style.cursor = "pointer";
        group.addEventListener(
          "click",
          (event) => {
            if (!suppressClick || event.detail === 0)
              options.onNodeClick!(node, event);
          },
          { signal },
        );
        group.addEventListener(
          "keydown",
          (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              options.onNodeClick!(node, event);
            }
          },
          { signal },
        );
      }
      nodes.append(group);
    },
    connection(edge) {
      const path = element("path", { class: "edge", d: connectionPath(edge) });
      path.append(element("title", {}, edge.name));
      edges.append(path);
    },
  });
  container.append(svg);
  let zoom = 1;
  const pan = { x: 0, y: 0 };
  let camera = layout.bounds;
  const redraw = () => {
    const { width, height } = svg.getBoundingClientRect();
    camera = fitViewBox(
      layout.bounds,
      width && height ? { width, height } : layout.bounds,
      zoom,
      pan,
    );
    svg.setAttribute(
      "viewBox",
      `${camera.x} ${camera.y} ${camera.width} ${camera.height}`,
    );
  };
  const resetView = () => {
    zoom = 1;
    pan.x = pan.y = 0;
    redraw();
  };
  redraw();
  const observer = window?.ResizeObserver && new window.ResizeObserver(redraw);
  observer?.observe(svg);

  if (options.interactive !== false) {
    svg.style.touchAction = "none";
    let drag:
      { id: number; start: Point; pan: Point; scale: Point } | undefined;
    const zoomAt = (anchor: Point, zoomIn: boolean) => {
      const next = Math.min(
        32,
        Math.max(0.25, zoom * (zoomIn ? 1.15 : 1 / 1.15)),
      );
      panAtZoom(pan, camera, anchor, 1 - zoom / next);
      zoom = next;
      redraw();
    };
    svg.addEventListener(
      "wheel",
      (event) => {
        const rect = svg.getBoundingClientRect();
        if (!event.deltaY || !rect.width || !rect.height) return;
        event.preventDefault();
        zoomAt(
          {
            x:
              camera.x +
              ((event.clientX - rect.left) * camera.width) / rect.width,
            y:
              camera.y +
              ((event.clientY - rect.top) * camera.height) / rect.height,
          },
          event.deltaY < 0,
        );
      },
      { passive: false, signal },
    );
    svg.setAttribute("tabindex", "0");
    svg.setAttribute(
      "aria-keyshortcuts",
      "+ - 0 ArrowUp ArrowDown ArrowLeft ArrowRight",
    );
    const panSteps: Record<string, Point> = {
      ArrowLeft: { x: -1, y: 0 },
      ArrowRight: { x: 1, y: 0 },
      ArrowUp: { x: 0, y: -1 },
      ArrowDown: { x: 0, y: 1 },
    };
    svg.addEventListener(
      "keydown",
      (event) => {
        if (event.altKey || event.ctrlKey || event.metaKey) return;
        const step = panSteps[event.key];
        if (step) {
          pan.x += step.x * camera.width * 0.1;
          pan.y += step.y * camera.height * 0.1;
          redraw();
        } else if (event.key === "+" || event.key === "=" || event.key === "-")
          zoomAt(
            {
              x: camera.x + camera.width / 2,
              y: camera.y + camera.height / 2,
            },
            event.key !== "-",
          );
        else if (event.key === "0") resetView();
        else return;
        event.preventDefault();
      },
      { signal },
    );
    svg.addEventListener(
      "pointerdown",
      (event) => {
        if (event.button !== 0 || drag) return;
        const rect = svg.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        suppressClick = false;
        drag = {
          id: event.pointerId,
          start: { x: event.clientX, y: event.clientY },
          pan: { ...pan },
          scale: {
            x: camera.width / rect.width,
            y: camera.height / rect.height,
          },
        };
      },
      { signal },
    );
    svg.addEventListener(
      "pointermove",
      (event) => {
        if (event.pointerId !== drag?.id) return;
        const dx = event.clientX - drag.start.x;
        const dy = event.clientY - drag.start.y;
        if (!suppressClick && Math.hypot(dx, dy) < 3) return;
        if (!suppressClick) svg.setPointerCapture?.(event.pointerId);
        suppressClick = true;
        pan.x = drag.pan.x - dx * drag.scale.x;
        pan.y = drag.pan.y - dy * drag.scale.y;
        redraw();
      },
      { signal },
    );
    const endDrag = (event: PointerEvent) => {
      if (event.pointerId === drag?.id) drag = undefined;
    };
    svg.addEventListener("pointerup", endDrag, { signal });
    svg.addEventListener("pointercancel", endDrag, { signal });
    svg.addEventListener(
      "lostpointercapture",
      (event) => {
        // Implicit touch capture on a node bubbles here when it moves to the SVG.
        if (event.target === svg) endDrag(event);
      },
      { signal },
    );
    svg.addEventListener(
      "pointerleave",
      (event) => {
        if (!suppressClick) endDrag(event);
      },
      { signal },
    );
  }
  return {
    svg,
    resetView,
    destroy() {
      observer?.disconnect();
      controller.abort();
      svg.remove();
    },
  };
}
