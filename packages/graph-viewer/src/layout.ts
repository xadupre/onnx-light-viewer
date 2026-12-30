import * as dagre from "@dagrejs/dagre";
import type { Graph, GraphNode } from "./graph.js";

export interface Point {
  x: number;
  y: number;
}

export interface Size {
  width: number;
  height: number;
}

export interface Bounds extends Point, Size {}

type Frame = { left: number; top: number; right: number; bottom: number };
type Id = string | symbol;
type Wiring = Pick<GraphNode, "inputs" | "outputs"> &
  Partial<Pick<GraphNode, "captures">>;
type LayoutNode<K> = Wiring & { id: K; port?: "input" | "output" };
type LayoutGraph<K> = { nodes: LayoutNode<K>[] };
type GraphTopology = Pick<Graph, "inputs" | "outputs"> & LayoutGraph<string>;
type Routes<K, S = K> = Map<K, Map<S, Point[]>>;
type PortRouting<K> = {
  outputOffsets: Map<K, Map<string, number>>;
  portRoutes: Map<K, (Point[] | undefined)[]>;
};
type LayeredLayout<K> = {
  positions: Map<K, Point>;
  producers: Map<string, K>;
  routes: Routes<K>;
  bounds: Bounds;
};

export interface Layout extends LayeredLayout<string>, PortRouting<string> {
  sizes: ReadonlyMap<string, Size>;
  inputPositions: Map<string, Point>;
  outputPositions: Map<string, Point>;
  inputRoutes: Routes<string>;
  outputRoutes: Map<string, Point[]>;
}

export interface LayoutOptions {
  /** Override operator dimensions in graph units; ports are sized separately. */
  nodeSizes?: ReadonlyMap<string, Size>;
}

export function layout(
  graph: GraphTopology,
  options: LayoutOptions = {},
): Layout {
  const sizes = new Map(
    graph.nodes.map((node) => [
      node.id,
      options.nodeSizes?.get(node.id) ?? { width: 140, height: 88 },
    ]),
  );
  return sugiyamaLayout(graph, sizes);
}

const graphRouteRadius = 16;
const graphRouteLaneSpacing = 12;
export const graphPortSize: Readonly<Size> = { width: 120, height: 52 };

export function sugiyamaLayout(
  graph: GraphTopology,
  sizes: ReadonlyMap<string, Size>,
): Layout {
  const dimensions = new Map<Id, Size>(sizes);
  const ports = (names: string[], output: boolean) =>
    names.map((name): LayoutNode<symbol> & { name: string } => {
      const id = Symbol(name);
      dimensions.set(id, graphPortSize);
      return {
        id,
        name,
        port: output ? "output" : "input",
        inputs: output ? [name] : [],
        outputs: output ? [] : [name],
      };
    });
  const inputs = ports(graph.inputs, false);
  const outputs = ports(graph.outputs, true);
  const layoutGraph = {
    ...graph,
    nodes: [...inputs, ...graph.nodes, ...outputs],
  };
  const result = {
    ...layeredGraphLayout(layoutGraph, dimensions),
    outputOffsets: new Map<Id, Map<string, number>>(),
    portRoutes: new Map<Id, (Point[] | undefined)[]>(),
    inputPositions: new Map<string, Point>(),
    outputPositions: new Map<string, Point>(),
    inputRoutes: new Map<string, Map<string, Point[]>>(),
    outputRoutes: new Map<string, Point[]>(),
    sizes,
  };
  shortenGraphRoutes(layoutGraph, dimensions, result);
  routeGraphPorts(layoutGraph, dimensions, result);
  const inputNames = new Map<Id, string>(
    inputs.map(({ id, name }) => [id, name]),
  );
  for (const port of [...inputs, ...outputs]) {
    const positions =
      port.port === "input" ? result.inputPositions : result.outputPositions;
    positions.set(port.name, result.positions.get(port.id)!);
    result.positions.delete(port.id);
    if (result.producers.get(port.name) === port.id)
      result.producers.delete(port.name);
    if (port.port === "output") {
      const route = result.portRoutes.get(port.id)?.[0];
      if (route?.length) result.outputRoutes.set(port.name, route);
      result.routes.delete(port.id);
    }
    result.portRoutes.delete(port.id);
    result.outputOffsets.delete(port.id);
  }
  for (const [target, routes] of result.routes) {
    for (const [source, points] of routes) {
      if (!points.length) {
        routes.delete(source);
        continue;
      }
      const inputName = inputNames.get(source);
      if (inputName === undefined || typeof target !== "string") continue;
      if (!result.inputRoutes.has(target))
        result.inputRoutes.set(target, new Map());
      result.inputRoutes.get(target)!.set(inputName, points);
      routes.delete(source);
    }
    if (!routes.size) result.routes.delete(target);
  }
  // All synthetic (symbol) port IDs have been removed from the public maps.
  return result as Layout;
}

export function graphPortOffset(width: number, index: number, count: number) {
  return width * ((index + 1) / (count + 1) - 0.5);
}

export function routeGraphPorts<K extends Id>(
  graph: LayoutGraph<K>,
  sizes: ReadonlyMap<K, Size>,
  result: LayeredLayout<K> & Partial<PortRouting<K>>,
) {
  result.outputOffsets = new Map();
  result.portRoutes = new Map();
  for (const node of graph.nodes) {
    const offsets = new Map<string, number>();
    node.outputs.forEach((name, index) => {
      if (name && !offsets.has(name))
        offsets.set(
          name,
          graphPortOffset(
            sizes.get(node.id)!.width,
            index,
            node.outputs.length,
          ),
        );
    });
    result.outputOffsets.set(node.id, offsets);
  }
  type Box = ReturnType<typeof graphNodeBoxes<K>>[number];
  type Row = { top: number; bottom: number; index: number };
  let obstacles: ReturnType<typeof graphSpatialIndex<Box>> | undefined;
  let boxes: Box[];
  let rows: Map<number, Row>;
  let leftLane: number;
  let rightLane: number;
  const prepareRows = () => {
    if (rows) return;
    boxes = graphNodeBoxes(graph, sizes, result.positions);
    rows = new Map();
    leftLane = Infinity;
    rightLane = -Infinity;
    for (const { id, bounds } of boxes) {
      const y = result.positions.get(id)!.y;
      const row = rows.get(y) ?? { top: Infinity, bottom: -Infinity, index: 0 };
      row.top = Math.min(row.top, bounds.top);
      row.bottom = Math.max(row.bottom, bounds.bottom);
      rows.set(y, row);
      leftLane = Math.min(leftLane, bounds.left - graphRouteRadius - 1);
      rightLane = Math.max(rightLane, bounds.right + graphRouteRadius + 1);
    }
    [...rows]
      .sort(([a], [b]) => a - b)
      .forEach(([, row], index) => {
        row.index = index;
      });
  };
  const clear = (
    source: K,
    target: K,
    points: Point[],
    routed: boolean,
    budget = { remaining: 256 },
    blockers?: Set<Box>,
  ) => {
    obstacles ??= graphSpatialIndex(boxes);
    const curve = flattenGraphPath(points, routed);
    for (let index = 1; index < curve.length; index++) {
      if (--budget.remaining < 0) return false;
      const start = curve[index - 1];
      const end = curve[index];
      const hit = obstacles.find(
        graphSegmentBounds(start, end, 1),
        (node) =>
          node.id !== source &&
          node.id !== target &&
          graphSegmentHitsBox(start, end, node.bounds, 1),
        budget,
      );
      if (hit) {
        if ("bounds" in hit) blockers?.add(hit);
        return false;
      }
    }
    return true;
  };
  const spaceExteriorRoute = (
    points: Point[],
    span: number,
    exit: Point,
    entry: Point,
  ) => {
    const leftEdge = leftLane + graphRouteRadius + 1;
    const rightEdge = rightLane - graphRouteRadius - 1;
    const exterior = points.find(({ x }) => x < leftEdge || x > rightEdge);
    if (!exterior) return points;
    const offset = Math.max(1, Math.abs(span)) * graphRouteLaneSpacing;
    const x = exterior.x < leftEdge ? leftLane - offset : rightLane + offset;
    const left = Math.min(result.bounds.x, x - 20);
    const right = Math.max(result.bounds.x + result.bounds.width, x + 20);
    result.bounds.x = left;
    result.bounds.width = right - left;
    return [exit, { x, y: exit.y }, { x, y: entry.y }, entry];
  };
  for (const node of graph.nodes) {
    const inputs = [...node.inputs, ...(node.captures ?? [])];
    const routes: (Point[] | undefined)[] = [];
    result.portRoutes.set(node.id, routes);
    inputs.forEach((name, index) => {
      const source = result.producers.get(name);
      if (source === undefined) return;
      const from = result.positions.get(source)!;
      const to = result.positions.get(node.id)!;
      const fromOffset = result.outputOffsets!.get(source)!.get(name)!;
      const toOffset = graphPortOffset(
        sizes.get(node.id)!.width,
        index,
        inputs.length,
      );
      const route = result.routes.get(node.id)?.get(source) ?? [];
      if (!fromOffset && !toOffset && !route.length) {
        routes[index] = route;
        return;
      }
      const start = {
        x: from.x + fromOffset,
        y: from.y + sizes.get(source)!.height / 2,
      };
      const end = {
        x: to.x + toOffset,
        y: to.y - sizes.get(node.id)!.height / 2,
      };
      let points = [
        start,
        ...(route.length && fromOffset
          ? [{ x: start.x, y: start.y + 12 }]
          : []),
        ...route,
        ...(route.length && toOffset ? [{ x: end.x, y: end.y - 12 }] : []),
        end,
      ];
      prepareRows();
      const fromRow = rows.get(from.y)!;
      const toRow = rows.get(to.y)!;
      const span = toRow.index - fromRow.index;
      const exit = {
        x: start.x,
        y: fromRow.bottom + graphRouteRadius + 8,
      };
      const entry = {
        x: end.x,
        y: toRow.top - graphRouteRadius - 8,
      };
      if (span >= 2 && span <= 4) {
        const budget = { remaining: 256 };
        const blockers = new Set<Box>();
        if (clear(source, node.id, [start, end], false, budget, blockers)) {
          routes[index] = [];
          return;
        }
        const lanes = new Set([start.x, end.x, (start.x + end.x) / 2]);
        const tried = new Set<number>();
        const distance = (x: number) =>
          Math.abs(start.x - x) + Math.abs(end.x - x);
        // Discover nearby corridors without searching every node or expanding long edges.
        for (let attempt = 0; attempt < 8 && budget.remaining > 0; attempt++) {
          for (const { bounds } of blockers) {
            lanes.add(bounds.left - graphRouteRadius - 1);
            lanes.add(bounds.right + graphRouteRadius + 1);
          }
          const lane = [...lanes]
            .filter(
              (x) =>
                !tried.has(x) &&
                x >= result.bounds.x &&
                x <= result.bounds.x + result.bounds.width &&
                ![...blockers].some(
                  ({ bounds }) => x >= bounds.left - 1 && x <= bounds.right + 1,
                ),
            )
            .sort((a, b) => distance(a) - distance(b) || a - b)[0];
          if (lane === undefined) break;
          tried.add(lane);
          const local = [
            start,
            exit,
            { x: lane, y: exit.y },
            { x: lane, y: entry.y },
            entry,
            end,
          ];
          // Rounded bends stay in the empty row gaps; only the lane spans operator rows.
          if (
            clear(source, node.id, local.slice(2, 4), false, budget, blockers)
          ) {
            routes[index] = spaceExteriorRoute(
              local.slice(1, -1),
              span,
              exit,
              entry,
            );
            return;
          }
        }
      }
      if (!fromOffset && !toOffset) {
        routes[index] = spaceExteriorRoute(route, span, exit, entry);
        return;
      }
      if (
        toRow.index === fromRow.index + 1 &&
        toRow.top - fromRow.bottom >= (graphRouteRadius + 8) * 2
      ) {
        // Adjacent rows have an empty corridor; shorter boxes need vertical port approaches.
        routes[index] = spaceExteriorRoute(
          start.y === fromRow.bottom &&
            end.y === toRow.top &&
            points.every(({ y }) => y >= start.y && y <= end.y)
            ? points.slice(1, -1)
            : [
                { x: start.x, y: fromRow.bottom + graphRouteRadius + 8 },
                { x: end.x, y: toRow.top - graphRouteRadius - 8 },
              ],
          span,
          exit,
          entry,
        );
        return;
      }
      if (!clear(source, node.id, points, !!route.length)) {
        // Row-gap rails and an exterior lane stay clear even when the query budget expires.
        const lane =
          Math.abs(start.x - leftLane) + Math.abs(end.x - leftLane) <=
          Math.abs(start.x - rightLane) + Math.abs(end.x - rightLane)
            ? leftLane
            : rightLane;
        points = [
          start,
          exit,
          { x: lane, y: exit.y },
          { x: lane, y: entry.y },
          entry,
          end,
        ];
      }
      routes[index] = spaceExteriorRoute(
        points.slice(1, -1),
        span,
        exit,
        entry,
      );
    });
  }
}

export function graphPathSegments(points: Point[], routed: boolean): Point[][] {
  if (!routed) {
    const [start, end] = points;
    const middle = (start.y + end.y) / 2;
    return [[start, { x: start.x, y: middle }, { x: end.x, y: middle }, end]];
  }
  points = points.filter(
    (point, index) =>
      !index ||
      point.x !== points[index - 1].x ||
      point.y !== points[index - 1].y,
  );
  const segments: Point[][] = [];
  let start = points[0];
  for (let index = 1; index < points.length - 1; index++) {
    const previous = points[index - 1];
    const point = points[index];
    const next = points[index + 1];
    const incoming = Math.hypot(point.x - previous.x, point.y - previous.y);
    const outgoing = Math.hypot(next.x - point.x, next.y - point.y);
    const radius = Math.min(graphRouteRadius, incoming / 2, outgoing / 2);
    const before = {
      x: point.x + ((previous.x - point.x) * radius) / incoming,
      y: point.y + ((previous.y - point.y) * radius) / incoming,
    };
    const after = {
      x: point.x + ((next.x - point.x) * radius) / outgoing,
      y: point.y + ((next.y - point.y) * radius) / outgoing,
    };
    segments.push([start, before], [before, point, after]);
    start = after;
  }
  segments.push([start, points.at(-1)!]);
  return segments;
}

export function graphPointDistance(point: Point, start: Point, end: Point) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const length = dx * dx + dy * dy;
  const fraction = length
    ? Math.max(
        0,
        Math.min(
          1,
          ((point.x - start.x) * dx + (point.y - start.y) * dy) / length,
        ),
      )
    : 0;
  return Math.hypot(
    point.x - start.x - fraction * dx,
    point.y - start.y - fraction * dy,
  );
}

export function flattenGraphPath(
  points: Point[],
  routed: boolean,
  tolerance = 0.5,
) {
  const flattened = [points[0]];
  const flatten = (curve: Point[]) => {
    const start = curve[0];
    const end = curve.at(-1)!;
    if (
      curve
        .slice(1, -1)
        .every((point) => graphPointDistance(point, start, end) <= tolerance)
    ) {
      flattened.push(end);
      return;
    }
    const left = [start];
    const right = [end];
    let row = curve;
    while (row.length > 1) {
      row = row.slice(1).map((point, index) => ({
        x: (row[index].x + point.x) / 2,
        y: (row[index].y + point.y) / 2,
      }));
      left.push(row[0]);
      right.push(row.at(-1)!);
    }
    flatten(left);
    flatten(right.reverse());
  };
  for (const curve of graphPathSegments(points, routed)) flatten(curve);
  return flattened;
}

type QueryBudget = { remaining: number };
type IndexNode<T> = {
  parent?: IndexNode<T>;
  bounds: Frame;
} & ({ item: T } | { children: [IndexNode<T>, IndexNode<T>] });

export function graphSpatialIndex<T extends { bounds: Frame }>(items: T[]) {
  const leaves = new WeakMap<T, IndexNode<T>>();
  const boundsOf = (boxes: Frame[]) => {
    const bounds = {
      left: Infinity,
      top: Infinity,
      right: -Infinity,
      bottom: -Infinity,
    };
    for (const box of boxes) {
      bounds.left = Math.min(bounds.left, box.left);
      bounds.top = Math.min(bounds.top, box.top);
      bounds.right = Math.max(bounds.right, box.right);
      bounds.bottom = Math.max(bounds.bottom, box.bottom);
    }
    return bounds;
  };
  const overlaps = (a: Frame, b: Frame) =>
    a.left <= b.right &&
    a.right >= b.left &&
    a.top <= b.bottom &&
    a.bottom >= b.top;
  const bounds = boundsOf(items.map((entry) => entry.bounds));
  const horizontal = bounds.right - bounds.left > bounds.bottom - bounds.top;
  const entries = [...items].sort((a, b) =>
    horizontal
      ? a.bounds.left + a.bounds.right - b.bounds.left - b.bounds.right ||
        a.bounds.top + a.bounds.bottom - b.bounds.top - b.bounds.bottom
      : a.bounds.top + a.bounds.bottom - b.bounds.top - b.bounds.bottom ||
        a.bounds.left + a.bounds.right - b.bounds.left - b.bounds.right,
  );
  const build = (
    start: number,
    end: number,
    parent?: IndexNode<T>,
  ): IndexNode<T> => {
    if (end - start === 1) {
      const item = entries[start];
      const node = { parent, item, bounds: item.bounds };
      leaves.set(item, node);
      return node;
    }
    const middle = Math.floor((start + end) / 2);
    const children: [IndexNode<T>, IndexNode<T>] = [
      build(start, middle),
      build(middle, end),
    ];
    const node = {
      parent,
      children,
      bounds: boundsOf(children.map((child) => child.bounds)),
    };
    for (const child of children) child.parent = node;
    return node;
  };
  const root = entries.length ? build(0, entries.length) : undefined;
  return {
    find(bounds: Frame, predicate: (item: T) => boolean, budget?: QueryBudget) {
      const visit = (
        node?: IndexNode<T>,
      ): T | { limited: true } | undefined => {
        if (!node || !overlaps(bounds, node.bounds)) return;
        if (budget && --budget.remaining < 0) return { limited: true };
        if ("item" in node) return predicate(node.item) ? node.item : undefined;
        return visit(node.children[0]) ?? visit(node.children[1]);
      };
      return visit(root);
    },
    update(item: T) {
      const node = leaves.get(item);
      if (!node) return;
      node.bounds = item.bounds;
      for (let parent = node.parent; parent; parent = parent.parent) {
        if ("children" in parent)
          parent.bounds = boundsOf(
            parent.children.map((child) => child.bounds),
          );
      }
    },
  };
}

function graphSegmentBounds(start: Point, end: Point, margin = 0) {
  return {
    left: Math.min(start.x, end.x) - margin,
    top: Math.min(start.y, end.y) - margin,
    right: Math.max(start.x, end.x) + margin,
    bottom: Math.max(start.y, end.y) + margin,
  };
}

function graphSegmentHitsBox(
  start: Point,
  end: Point,
  box: Frame,
  margin: number,
) {
  let low = 0;
  let high = 1;
  for (const [axis, minimum, maximum] of [
    ["x", box.left - margin, box.right + margin],
    ["y", box.top - margin, box.bottom + margin],
  ] as const) {
    const delta = end[axis] - start[axis];
    if (!delta) {
      if (start[axis] < minimum || start[axis] > maximum) return false;
    } else {
      const first = (minimum - start[axis]) / delta;
      const last = (maximum - start[axis]) / delta;
      low = Math.max(low, Math.min(first, last));
      high = Math.min(high, Math.max(first, last));
    }
  }
  return low <= high;
}

function graphSegmentsCross(a: Point, b: Point, c: Point, d: Point) {
  const side = (p: Point, q: Point, r: Point) =>
    (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
}

function graphNodeBoxes<K extends Id>(
  graph: LayoutGraph<K>,
  sizes: ReadonlyMap<K, Size>,
  positions: Map<K, Point>,
) {
  return graph.nodes.map(({ id }) => {
    const position = positions.get(id)!;
    const size = sizes.get(id)!;
    return {
      id,
      bounds: {
        left: position.x - size.width / 2,
        top: position.y - size.height / 2,
        right: position.x + size.width / 2,
        bottom: position.y + size.height / 2,
      },
    };
  });
}

type RouteGeometry = {
  rawPoints: Point[];
  points: Point[];
  curvePoints?: Point[];
  curveLength?: number;
  bounds: Frame;
  length: number;
  routed: boolean;
};

type RoutedEdge<K> = RouteGeometry & {
  source: K;
  target: K;
  start: Point;
  end: Point;
  route?: Point[];
};

export function shortenGraphRoutes<K extends Id>(
  graph: LayoutGraph<K>,
  sizes: ReadonlyMap<K, Size>,
  result: LayeredLayout<K>,
) {
  if (!result.routes.size) return;
  const shortenable = new Set<Point[]>();
  for (const [target, sources] of result.routes) {
    const end = result.positions.get(target)!.y - sizes.get(target)!.height / 2;
    for (const [source, points] of sources) {
      // Inter-row doglegs already replace an obstructed direct curve.
      if (points.length === 2 && points[0].y === points[1].y) continue;
      const start =
        result.positions.get(source)!.y + sizes.get(source)!.height / 2;
      if (end - start > 144) shortenable.add(points);
    }
  }
  if (!shortenable.size) return;
  const nodes = graphSpatialIndex(
    graphNodeBoxes(graph, sizes, result.positions),
  );
  const edges: RoutedEdge<K>[] = [];
  const geometry = (rawPoints: Point[], routed: boolean): RouteGeometry => {
    const points = routed ? rawPoints : flattenGraphPath(rawPoints, false);
    const bounds = {
      left: Infinity,
      top: Infinity,
      right: -Infinity,
      bottom: -Infinity,
    };
    let length = 0;
    for (let index = 0; index < points.length; index++) {
      const point = points[index];
      bounds.left = Math.min(bounds.left, point.x);
      bounds.top = Math.min(bounds.top, point.y);
      bounds.right = Math.max(bounds.right, point.x);
      bounds.bottom = Math.max(bounds.bottom, point.y);
      if (index)
        length += Math.hypot(
          point.x - points[index - 1].x,
          point.y - points[index - 1].y,
        );
    }
    return {
      rawPoints,
      points,
      routed,
      curvePoints: routed ? undefined : points,
      bounds,
      length,
    };
  };
  for (const node of graph.nodes) {
    const dependencies = new Set<K>();
    for (const input of [...node.inputs, ...(node.captures ?? [])]) {
      const source = result.producers.get(input);
      if (source === undefined || dependencies.has(source)) continue;
      dependencies.add(source);
      const from = result.positions.get(source)!;
      const to = result.positions.get(node.id)!;
      const start = { x: from.x, y: from.y + sizes.get(source)!.height / 2 };
      const end = { x: to.x, y: to.y - sizes.get(node.id)!.height / 2 };
      const route = result.routes.get(node.id)?.get(source);
      edges.push({
        source,
        target: node.id,
        start,
        end,
        route,
        ...geometry([start, ...(route ?? []), end], !!route?.length),
      });
    }
  }
  const arcs = graphSpatialIndex(edges);
  const margin = graphRouteRadius + 8;
  const arcMargin = graphRouteRadius * 2 + 1;
  const nodeHit = (
    edge: RoutedEdge<K>,
    start: Point,
    end: Point,
    budget: QueryBudget,
  ) =>
    nodes.find(
      graphSegmentBounds(start, end, margin),
      (node) =>
        node.id !== edge.source &&
        node.id !== edge.target &&
        graphSegmentHitsBox(start, end, node.bounds, margin),
      budget,
    );
  const clear = (edge: RoutedEdge<K>, points: Point[], budget: QueryBudget) => {
    for (let index = 1; index < points.length; index++) {
      const start = points[index - 1];
      const end = points[index];
      if (nodeHit(edge, start, end, budget)) return false;
      const hit = arcs.find(
        graphSegmentBounds(start, end, arcMargin),
        (other) => {
          if (other === edge) return false;
          const shared =
            other.source === edge.source || other.target === edge.target;
          const points = (other.curvePoints ??= flattenGraphPath(
            other.rawPoints,
            other.routed,
          ));
          for (let index = 1; index < points.length; index++) {
            if (--budget.remaining < 0) return true;
            const a = points[index - 1];
            const b = points[index];
            if (graphSegmentsCross(start, end, a, b)) return true;
            if (
              !shared &&
              Math.min(
                graphPointDistance(start, a, b),
                graphPointDistance(end, a, b),
                graphPointDistance(a, start, end),
                graphPointDistance(b, start, end),
              ) <= arcMargin
            )
              return true;
          }
          return false;
        },
        budget,
      );
      if (hit) return false;
    }
    return true;
  };
  // Shorter branches first let later branches reuse the same unobstructed trunk.
  edges.sort((a, b) => a.end.y - a.start.y - (b.end.y - b.start.y));
  for (const edge of edges) {
    if (!edge.route || !shortenable.has(edge.route)) continue;
    const exit = { x: edge.start.x, y: edge.start.y + 72 };
    const entry = { x: edge.end.x, y: edge.end.y - 72 };
    // Dense overlap must not turn the post-pass into an all-pairs traversal.
    const budget = { remaining: 256 };
    const blocker = nodeHit(edge, exit, entry, budget);
    const lanes = new Set([exit.x, entry.x, (exit.x + entry.x) / 2]);
    if (blocker && "bounds" in blocker) {
      lanes.add(blocker.bounds.left - margin * 2 - 1);
      lanes.add(blocker.bounds.right + margin * 2 + 1);
    }
    const candidates = [
      [edge.start, edge.end],
      [edge.start, exit, entry, edge.end],
      ...[...lanes].map((x) => [
        edge.start,
        exit,
        { x, y: exit.y },
        { x, y: entry.y },
        entry,
        edge.end,
      ]),
    ]
      .filter((points) =>
        points.every(
          ({ x, y }) =>
            x >= 0 &&
            x <= result.bounds.width &&
            y >= 0 &&
            y <= result.bounds.height,
        ),
      )
      .map((routePoints) => {
        let length = 0;
        for (let index = 1; index < routePoints.length; index++)
          length += Math.hypot(
            routePoints[index].x - routePoints[index - 1].x,
            routePoints[index].y - routePoints[index - 1].y,
          );
        return { routePoints, length };
      })
      .sort((a, b) => a.length - b.length);
    for (const candidate of candidates) {
      if (budget.remaining <= 0) break;
      if (
        candidate.length >= edge.length + graphRouteRadius * 4 ||
        !clear(edge, candidate.routePoints, budget)
      )
        continue;
      const routed = candidate.routePoints.length > 2;
      const points = flattenGraphPath(candidate.routePoints, routed);
      candidate.length = 0;
      for (let index = 1; index < points.length; index++)
        candidate.length += Math.hypot(
          points[index].x - points[index - 1].x,
          points[index].y - points[index - 1].y,
        );
      if (edge.curveLength === undefined) {
        const points = (edge.curvePoints ??= flattenGraphPath(
          edge.rawPoints,
          edge.routed,
        ));
        edge.curveLength = 0;
        for (let index = 1; index < points.length; index++)
          edge.curveLength += Math.hypot(
            points[index].x - points[index - 1].x,
            points[index].y - points[index - 1].y,
          );
      }
      if (
        candidate.length >= edge.curveLength - 1 ||
        !clear(edge, points, budget)
      )
        continue;
      const route = candidate.routePoints.slice(1, -1);
      result.routes.get(edge.target)!.set(edge.source, route);
      Object.assign(edge, geometry(candidate.routePoints, routed));
      arcs.update(edge);
      break;
    }
  }
}

export function layeredGraphLayout<K extends Id>(
  graph: LayoutGraph<K>,
  sizes: ReadonlyMap<K, Size>,
): LayeredLayout<K> {
  const rankSeparation = 108;
  const nodeSeparation = 120;
  const count = graph.nodes.length;
  const indices = new Map<K, number>();
  const producers = new Map<string, K>();
  graph.nodes.forEach((node, index) => {
    indices.set(node.id, index);
    for (const output of node.outputs) {
      if (output) producers.set(output, node.id);
    }
  });
  const parents = Array.from({ length: count }, (): number[] => []);
  const children = Array.from({ length: count }, (): number[] => []);
  const remaining = new Uint32Array(count);
  const inputDependent = new Uint8Array(count);
  const initializerDependent = new Uint8Array(count);
  graph.nodes.forEach((node, index) => {
    inputDependent[index] = node.port === "input" ? 1 : 0;
    const dependencies = new Set<number>();
    for (const input of [...node.inputs, ...(node.captures ?? [])]) {
      if (!input) continue;
      const producer = producers.get(input);
      const parent = producer === undefined ? undefined : indices.get(producer);
      if (parent !== undefined) dependencies.add(parent);
      else initializerDependent[index] = 1;
    }
    for (const parent of dependencies) {
      parents[index].push(parent);
      children[parent].push(index);
    }
    remaining[index] = dependencies.size;
  });

  const ranks = new Uint32Array(count);
  const queue = [];
  for (let index = 0; index < count; index++) {
    if (!remaining[index]) queue.push(index);
  }
  let cycleStart = 0;
  let cyclic = false;
  for (let head = 0; head < count; head++) {
    if (head === queue.length) {
      cyclic = true;
      // Break a cyclic dependency deterministically without recursive traversal.
      while (!remaining[cycleStart]) cycleStart++;
      remaining[cycleStart] = 0;
      queue.push(cycleStart);
    }
    const index: number = queue[head];
    for (const child of children[index]) {
      if (!remaining[child]) continue;
      inputDependent[child] |= inputDependent[index];
      initializerDependent[child] |= initializerDependent[index];
      ranks[child] = Math.max(ranks[child], ranks[index] + 1);
      if (--remaining[child] === 0) queue.push(child);
    }
  }

  // Place initializer-only branches just before their earliest consumer.
  if (!cyclic) {
    for (let head = queue.length - 1; head >= 0; head--) {
      const index = queue[head];
      if (
        inputDependent[index] ||
        !initializerDependent[index] ||
        !children[index].length
      )
        continue;
      let rank = Infinity;
      for (const child of children[index]) rank = Math.min(rank, ranks[child]);
      ranks[index] = rank - 1;
    }
  }

  // Inputs share the rank immediately before their earliest consumer.
  for (let index = 0; index < count; index++) {
    if (graph.nodes[index].port !== "input" || !children[index].length)
      continue;
    let rank = Infinity;
    for (const child of children[index]) rank = Math.min(rank, ranks[child]);
    ranks[index] = Math.max(0, rank - 1);
  }

  // Proper crossing reduction needs intermediate ranks for skip connections.
  // Bound expansion and recursive engine depth for very large models.
  let expanded = count;
  let depth = 0;
  for (let index = 0; index < count; index++) {
    depth = Math.max(depth, ranks[index]);
    for (const parent of parents[index]) {
      expanded += 2 * Math.max(1, ranks[index] - ranks[parent]);
    }
  }
  if (
    count > 0 &&
    count <= 2000 &&
    depth < 500 &&
    expanded <= 20_000 &&
    !cyclic
  ) {
    const layered = new dagre.Graph<
      Omit<dagre.GraphLabel, "ranker"> & {
        width?: number;
        height?: number;
        ranker: dagre.RankerFunction;
      },
      dagre.NodeLabel,
      dagre.EdgeLabel
    >();
    layered.setGraph({
      rankdir: "TB",
      ranksep: rankSeparation,
      nodesep: nodeSeparation,
      edgesep: 24,
      marginx: 20,
      // Reuse these ranks so ports stay local and expansion stays within budget.
      ranker: (ranked: Parameters<dagre.RankerFunction>[0]) => {
        for (const id of ranked.nodes()) {
          const rank = ranks[Number(id)];
          ranked.node(id)!.rank = rank === undefined ? -1 : 2 * rank;
        }
      },
    });
    layered.setDefaultEdgeLabel(() => ({}));
    graph.nodes.forEach((node, index) => {
      const { width, height } = sizes.get(node.id)!;
      layered.setNode(String(index), { width, height });
      for (const parent of parents[index])
        layered.setEdge(String(parent), String(index));
    });
    dagre.layout(layered);
    const measured = layered.graph();
    const width = Math.max(500, measured.width!);
    const offset = (width - measured.width!) / 2;
    const positions = new Map(
      graph.nodes.map((node, index) => {
        const position = layered.node(String(index))!;
        return [node.id, { x: position.x! + offset, y: position.y! + 133 }];
      }),
    );
    const routes: Routes<K> = new Map();
    for (const edge of layered.edges()) {
      const points = layered.edge(edge)!.points!;
      if (points.length <= 3) continue;
      const target = graph.nodes[Number(edge.w)].id;
      if (!routes.has(target)) routes.set(target, new Map());
      routes.get(target)!.set(
        graph.nodes[Number(edge.v)].id,
        points.slice(1, -1).map(({ x, y }) => ({ x: x + offset, y: y + 133 })),
      );
    }
    let left = 0;
    let right = width;
    for (const targets of routes.values())
      for (const points of targets.values())
        for (const point of points) {
          left = Math.min(left, point.x - 20);
          right = Math.max(right, point.x + 20);
        }
    if (left < 0) {
      for (const position of positions.values()) position.x -= left;
      for (const targets of routes.values())
        for (const points of targets.values())
          for (const point of points) point.x -= left;
    }
    return {
      positions,
      producers,
      routes,
      bounds: {
        x: 0,
        y: 0,
        width: right - left,
        height: Math.max(650, measured.height! + 286),
      },
    };
  }

  const layers: number[][] = [];
  const dimensions = graph.nodes.map((node) => sizes.get(node.id)!);
  const widths: number[] = [];
  const heights: number[] = [];
  for (let index = 0; index < count; index++) {
    const rank = ranks[index];
    (layers[rank] ??= []).push(index);
    widths[rank] =
      (widths[rank] ?? -nodeSeparation) +
      dimensions[index].width +
      nodeSeparation;
    heights[rank] = Math.max(heights[rank] ?? 0, dimensions[index].height);
  }
  let width = 500;
  for (const layerWidth of widths) width = Math.max(width, layerWidth + 40);
  const centers = new Float64Array(count);
  const pack = (rank: number) => {
    let left = (width - widths[rank]) / 2;
    for (const index of layers[rank]) {
      centers[index] = left + dimensions[index].width / 2;
      left += dimensions[index].width + nodeSeparation;
    }
  };
  layers.forEach((_, rank) => pack(rank));

  const scores = new Float64Array(count);
  // Bound crossing reduction and retain long edges directly, without dummy nodes.
  for (let pass = 0; pass < 4; pass++) {
    const downward = pass % 2 === 0;
    const neighbors = downward ? parents : children;
    for (
      let rank = downward ? 1 : layers.length - 2;
      downward ? rank < layers.length : rank >= 0;
      rank += downward ? 1 : -1
    ) {
      const layer = layers[rank];
      if (layer.length < 2) continue;
      for (const index of layer) {
        let total = 0;
        for (const neighbor of neighbors[index]) total += centers[neighbor];
        scores[index] = neighbors[index].length
          ? total / neighbors[index].length
          : centers[index];
      }
      layer.sort(
        (left, right) =>
          scores[left] - scores[right] || centers[left] - centers[right],
      );
      pack(rank);
    }
  }

  const positions = new Map<K, Point>();
  let top = 133;
  layers.forEach((layer, rank) => {
    for (const index of layer) {
      positions.set(graph.nodes[index].id, {
        x: centers[index],
        y: top + heights[rank] / 2,
      });
    }
    top += heights[rank] + rankSeparation;
  });
  const routes: Routes<K> = new Map();
  let laneMargin = 0;
  let obstacles:
    | ReturnType<
        typeof graphSpatialIndex<ReturnType<typeof graphNodeBoxes<K>>[number]>
      >
    | undefined;
  const obstructed = (source: K, target: K, start: Point, end: Point) => {
    obstacles ??= graphSpatialIndex(graphNodeBoxes(graph, sizes, positions));
    const points = flattenGraphPath([start, end], false);
    for (let index = 1; index < points.length; index++) {
      const start = points[index - 1];
      const end = points[index];
      if (
        obstacles.find(
          graphSegmentBounds(start, end, 1),
          (node) =>
            node.id !== source &&
            node.id !== target &&
            graphSegmentHitsBox(start, end, node.bounds, 1),
        )
      )
        return true;
    }
    return false;
  };
  for (let index = 0; index < count; index++) {
    for (const parent of parents[index]) {
      if (ranks[index] <= ranks[parent]) continue;
      const adjacent = ranks[index] === ranks[parent] + 1;
      if (
        adjacent &&
        dimensions[parent].height === heights[ranks[parent]] &&
        dimensions[index].height === heights[ranks[index]]
      )
        continue;
      const from = positions.get(graph.nodes[parent].id)!;
      const to = positions.get(graph.nodes[index].id)!;
      const y1 = from.y + heights[ranks[parent]] / 2 + rankSeparation / 2;
      const target = graph.nodes[index].id;
      const source = graph.nodes[parent].id;
      let points;
      if (adjacent) {
        if (
          !obstructed(
            source,
            target,
            { x: from.x, y: from.y + dimensions[parent].height / 2 },
            { x: to.x, y: to.y - dimensions[index].height / 2 },
          )
        )
          continue;
        points = [
          { x: from.x, y: y1 },
          { x: to.x, y: y1 },
        ];
      } else {
        const lane = (ranks[index] - ranks[parent]) * graphRouteLaneSpacing;
        laneMargin = Math.max(laneMargin, lane);
        const x = from.x + to.x < width ? -20 - lane : width + 20 + lane;
        const y2 = to.y - heights[ranks[index]] / 2 - rankSeparation / 2;
        points = [
          { x: from.x, y: y1 },
          { x, y: y1 },
          { x, y: y2 },
          { x: to.x, y: y2 },
        ];
      }
      if (!routes.has(target)) routes.set(target, new Map());
      routes.get(target)!.set(source, points);
    }
  }
  if (laneMargin) {
    const margin = 40 + laneMargin;
    for (const position of positions.values()) position.x += margin;
    for (const targets of routes.values())
      for (const points of targets.values())
        for (const point of points) point.x += margin;
    width += margin * 2;
  }
  return {
    positions,
    producers,
    routes,
    bounds: { x: 0, y: 0, width, height: Math.max(650, top + 117) },
  };
}
