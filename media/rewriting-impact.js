/* global OnnxGraphViewer */
function createRewritingImpact(byId) {
  const dialog = byId("rewriting-impact-dialog");
  const graphs = byId("rewriting-impact-graphs");
  function closeImpactGraph() {
    if (dialog.open) dialog.close();
  }
  byId("close-rewriting-impact").addEventListener("click", closeImpactGraph);

  function text(tag, value) {
    const element = document.createElement(tag);
    element.textContent = value;
    return element;
  }

  function operator(node) {
    return node.opType
      ? `${node.domain ? `${node.domain}::` : ""}${node.opType}`
      : "Operator (details unavailable)";
  }

  function position(node) {
    return node.index === undefined
      ? "Position not recorded"
      : `#${node.index}`;
  }

  function ports(label, names) {
    if (!names?.length) return;
    const values = names.some((name) => !name)
      ? names.map((name, index) => `${index}: ${name || "(omitted)"}`)
      : names;
    return `${label}: ${values.join(", ")}`;
  }

  function nodeDetails(node) {
    return [
      node.name && `Name: ${node.name}`,
      ports("Inputs", node.inputs),
      ports("Outputs", node.outputs),
      ...(node.attributes ?? []).map(({ name, value }) => `${name}: ${value}`),
    ].filter(Boolean);
  }

  function drawGraph(title, nodes, initializers) {
    const section = document.createElement("section");
    const heading = text("h3", title);
    section.append(heading);
    const vertices = [
      ...nodes.map((node) => ({
        label: operator(node),
        caption: position(node),
        details: nodeDetails(node),
        inputs: node.inputs ?? [],
        outputs: node.outputs ?? [],
      })),
      ...initializers.map((name) => ({
        label: name,
        caption: "Added initializer",
        details: [],
        inputs: [],
        outputs: [name],
        initializer: true,
      })),
    ].map((node, id) => ({ ...node, id: String(id) }));
    if (!vertices.length) {
      section.append(text("p", "No recorded operators or named initializers."));
      return section;
    }

    const sizes = new Map(
      vertices.map(({ id, label }) => [
        id,
        {
          width: Math.min(440, Math.max(180, label.length * 10 + 24)),
          height: 56,
        },
      ]),
    );
    const { layout, graphPortOffset } = OnnxGraphViewer;
    const { positions, portRoutes, producers, outputOffsets } = layout(
      { nodes: vertices, inputs: [], outputs: [] },
      { nodeSizes: sizes },
    );
    const svgElement = (tag, attributes, value) => {
      const element = document.createElementNS(
        "http://www.w3.org/2000/svg",
        tag,
      );
      for (const [name, content] of Object.entries(attributes))
        element.setAttribute(name, content);
      if (value !== undefined) element.textContent = value;
      return element;
    };
    const svg = svgElement("svg", {
      role: "img",
      "aria-label": `${title} graph`,
      "aria-describedby": `rewriting-${title.toLowerCase()}-graph-description`,
    });
    const connections = [];
    const arrowId = `rewriting-arrow-${title.toLowerCase()}`;
    const marker = svgElement("marker", {
      id: arrowId,
      viewBox: "0 0 8 8",
      refX: 8,
      refY: 4,
      markerWidth: 8,
      markerHeight: 8,
      orient: "auto",
    });
    marker.append(
      svgElement("path", { d: "M0 0 L8 4 L0 8 Z", fill: "currentColor" }),
    );
    const defs = svgElement("defs", {});
    defs.append(marker);
    svg.append(defs);
    let left = Infinity,
      top = Infinity,
      right = -Infinity,
      bottom = -Infinity;
    const include = (x, y) => {
      left = Math.min(left, x - 12);
      top = Math.min(top, y - 12);
      right = Math.max(right, x + 12);
      bottom = Math.max(bottom, y + 12);
    };
    for (const node of vertices) {
      node.inputs.forEach((name, index) => {
        const source = producers.get(name);
        if (source === undefined) return;
        connections.push(
          `Tensor ${JSON.stringify(name)} connects ${vertices[source].label} (${vertices[source].caption}) to ${node.label} (${node.caption}) at input ${index}.`,
        );
        const from = positions.get(source);
        const to = positions.get(node.id);
        const { width, height } = sizes.get(node.id);
        const points = [
          {
            x: from.x + outputOffsets.get(source).get(name),
            y: from.y + sizes.get(source).height / 2,
          },
          ...(portRoutes.get(node.id)?.[index] ?? []),
          {
            x: to.x + graphPortOffset(width, index, node.inputs.length),
            y: to.y - height / 2,
          },
        ];
        const edge = svgElement("polyline", {
          points: points.map(({ x, y }) => `${x},${y}`).join(" "),
          "marker-end": `url(#${arrowId})`,
        });
        edge.append(svgElement("title", {}, name));
        svg.append(edge);
        for (const { x, y } of points) include(x, y);
      });
    }
    const description = [
      ...vertices.map(
        ({ label, caption, details }) =>
          `${label} (${caption})${details.length ? `: ${details.join("; ")}` : ""}.`,
      ),
      connections.length
        ? `Tensor connections: ${connections.join(" ")}`
        : "No tensor connections were recorded.",
    ].join(" ");
    svg.append(
      svgElement(
        "desc",
        { id: `rewriting-${title.toLowerCase()}-graph-description` },
        description,
      ),
    );
    for (const { id, label, caption, details, initializer } of vertices) {
      const { x, y } = positions.get(id);
      const { width, height } = sizes.get(id);
      include(x - width / 2, y - height / 2);
      include(x + width / 2, y + height / 2);
      const group = svgElement("g", {
        class: initializer ? "rewriting-initializer" : "rewriting-operator",
        transform: `translate(${x} ${y})`,
      });
      group.append(
        svgElement("title", {}, [label, caption, ...details].join("\n")),
        svgElement("rect", {
          x: -width / 2,
          y: -height / 2,
          width,
          height,
          rx: 8,
        }),
        svgElement(
          "text",
          { y: -3, class: "operator-label" },
          label.length > 40 ? `${label.slice(0, 39)}…` : label,
        ),
        svgElement("text", { y: 17 }, caption),
      );
      svg.append(group);
    }
    svg.setAttribute(
      "viewBox",
      `${left} ${top} ${right - left} ${bottom - top}`,
    );
    svg.setAttribute("width", right - left);
    svg.setAttribute("height", bottom - top);
    const viewport = document.createElement("div");
    viewport.className = "rewriting-graph-viewport";
    viewport.tabIndex = 0;
    viewport.setAttribute("role", "region");
    viewport.setAttribute("aria-label", `${title} graph viewport`);
    viewport.append(svg);
    section.append(viewport);
    return section;
  }

  function appendImpactDetails(container, match, expanded = false) {
    const { impact, inspectionError } = match;
    if (!impact && !inspectionError) return;
    const details = document.createElement("details");
    details.className = "fusion-impact";
    details.append(text("summary", "Before / after this operation"));
    const populate = () => {
      if (!details.open || details.childElementCount > 1) return;
      if (inspectionError)
        details.append(
          text("p", `Could not inspect this rewriting: ${inspectionError}`),
        );
      if (!impact) return;
      const scope = impact.scope.length
        ? `Scope: ${impact.scope.join(" / ")}`
        : "";
      const initializers =
        impact.addedInitializerNames ?? match.addedInitializers ?? [];
      const changes = [
        impact.removedInitializers &&
          `Removed initializers: ${impact.removedInitializers}`,
        impact.addedInitializers &&
          `Added initializers: ${initializers.length ? initializers.join(", ") : impact.addedInitializers}`,
      ]
        .filter(Boolean)
        .join(" · ");
      if (scope) details.append(text("p", scope));
      if (changes) details.append(text("p", changes));
      const compare = text("button", "Compare graphs");
      compare.type = "button";
      compare.addEventListener("click", () => {
        byId("rewriting-impact-title").textContent =
          match.pattern || "Rewriting";
        byId("rewriting-impact-context").textContent = [
          scope,
          changes,
          "Only recorded changes are shown. # is the zero-based position before or after this step, not in the current model.",
        ]
          .filter(Boolean)
          .join(" · ");
        graphs.replaceChildren(
          drawGraph("Before", impact.before, []),
          drawGraph("After", impact.after, initializers),
        );
        dialog.showModal();
      });
      details.append(compare);
      for (const [title, nodes] of [
        ["Before", impact.before],
        ["After", impact.after],
      ]) {
        details.append(text("h4", title));
        if (!nodes.length) {
          details.append(text("p", "No operators."));
          continue;
        }
        const list = document.createElement("ul");
        for (const node of nodes) {
          const item = document.createElement("li");
          const label = `${operator(node)} (${position(node)})`;
          const lines = nodeDetails(node);
          if (lines.length) {
            const information = document.createElement("details");
            information.append(
              text("summary", label),
              text("pre", lines.join("\n")),
            );
            item.append(information);
          } else item.textContent = label;
          list.append(item);
        }
        details.append(list);
      }
    };
    details.addEventListener("toggle", populate);
    if (expanded) {
      details.open = true;
      populate();
    }
    container.append(details);
    return details;
  }
  return { appendImpactDetails, closeImpactGraph };
}
