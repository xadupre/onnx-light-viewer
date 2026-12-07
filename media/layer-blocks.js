function createLayerBlocks({ byId, element, isBusy }) {
  const toggle = byId("show-layer-blocks");
  const picker = byId("layer-tag-picker");
  const options = byId("layer-tag-options");
  const outlines = element("g", { id: "layer-blocks" });
  const halos = element("g", {
    id: "layer-block-halos",
    "aria-hidden": "true",
  });
  byId("graph").append(outlines, halos);
  let enabled = false;
  let visibilityPreference;
  let active;
  let highlighted = [];
  let blocks = new Map();
  let available = new Map();
  const excluded = new Set();
  const sources = [
    ["nameScopes", "Layers"],
    ["repeatedLayer", "RepeatedLayer"],
    ["partitionGroup", "PartitionGroup"],
  ];

  function memberships(node, source) {
    const names = new Set();
    if (source === "nameScopes") {
      // Exporters store either a JSON or Python-repr list of dotted scope names.
      for (const scope of (node?.nameScopes ?? "").split(/[\s"'[\],]+/u)) {
        const parts = scope.split(".");
        for (let index = 0; index + 1 < parts.length; index++)
          if (parts[index] === "layers" && /^\d+$/u.test(parts[index + 1]))
            names.add(parts.slice(0, index + 2).join("."));
      }
    } else {
      for (const membership of (node?.[source] ?? "").split("|")) {
        if (membership) names.add(membership);
      }
    }
    return names;
  }

  function highlight(block) {
    if (isBusy()) return;
    active = active === block ? undefined : block;
    for (const candidate of blocks.values())
      candidate.outline.setAttribute(
        "aria-pressed",
        String(candidate === active),
      );
    highlighted = (active?.views ?? []).map((view) => {
      const halo = element("rect", {
        class: "layer-block-halo",
        "data-id": view.id,
        rx: 14,
      });
      return { view, halo };
    });
    halos.replaceChildren(...highlighted.map(({ halo }) => halo));
    update();
  }

  function update() {
    if (!enabled) return;
    for (const block of blocks.values()) {
      let left = Infinity,
        top = Infinity,
        right = -Infinity,
        bottom = -Infinity;
      for (const { position, halfWidth, halfHeight } of block.views) {
        left = Math.min(left, position.x - halfWidth);
        top = Math.min(top, position.y - halfHeight);
        right = Math.max(right, position.x + halfWidth);
        bottom = Math.max(bottom, position.y + halfHeight);
      }
      for (const [key, value] of Object.entries({
        x: left - 18,
        y: top - 18,
        width: right - left + 36,
        height: bottom - top + 36,
      }))
        block.outline.setAttribute(key, value);
    }
    for (const { view, halo } of highlighted) {
      const { position, halfWidth, halfHeight } = view;
      for (const [key, value] of Object.entries({
        x: position.x - halfWidth - 5,
        y: position.y - halfHeight - 5,
        width: halfWidth * 2 + 10,
        height: halfHeight * 2 + 10,
      }))
        halo.setAttribute(key, value);
    }
  }

  function render(views) {
    available = new Map();
    for (const view of views) {
      for (const [source] of sources) {
        for (const name of memberships(view.node, source)) {
          const key = JSON.stringify([source, name]);
          if (!available.has(key))
            available.set(key, { name, source, views: [] });
          available.get(key).views.push(view);
        }
      }
    }
    options.replaceChildren();
    for (const [source, label] of sources) {
      const entries = [...available].filter(
        ([, block]) => block.source === source,
      );
      if (!entries.length) continue;
      const section = document.createElement("fieldset");
      const legend = document.createElement("legend");
      const allLabel = document.createElement("label");
      const all = document.createElement("input");
      all.type = "checkbox";
      all.dataset.source = source;
      allLabel.append(all, document.createTextNode(label));
      legend.append(allLabel);
      section.append(legend);
      const inputs = [];
      function sync() {
        const count = entries.filter(([key]) => !excluded.has(key)).length;
        all.checked = count === entries.length;
        all.indeterminate = count > 0 && count < entries.length;
        for (const [key, input] of inputs) input.checked = !excluded.has(key);
      }
      function select(key, checked) {
        if (checked) excluded.delete(key);
        else excluded.add(key);
      }
      for (const [key, block] of entries) {
        const choice = document.createElement("label");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.dataset.tag = block.name;
        input.dataset.source = source;
        choice.append(input, document.createTextNode(block.name));
        section.append(choice);
        inputs.push([key, input]);
        input.addEventListener("change", () => {
          select(key, input.checked);
          sync();
          renderBlocks();
        });
      }
      all.addEventListener("change", () => {
        for (const [key] of entries) select(key, all.checked);
        sync();
        renderBlocks();
      });
      sync();
      options.append(section);
    }
    toggle.hidden = !available.size;
    picker.hidden = !available.size;
    if (picker.hidden) picker.open = false;
    enabled =
      visibilityPreference ??
      [...available.values()].some(({ source }) => source !== "nameScopes");
    renderBlocks();
  }

  function renderBlocks() {
    active = undefined;
    highlighted = [];
    blocks = new Map([...available].filter(([key]) => !excluded.has(key)));
    outlines.replaceChildren();
    halos.replaceChildren();
    for (const block of blocks.values()) {
      const outline = element("rect", {
        class: "layer-block",
        "data-scope": block.name,
        "data-source": block.source,
        role: "button",
        tabindex: "0",
        "aria-label": `Highlight ${sources.find(([source]) => source === block.source)[1]}: ${block.name} (${block.views.length} nodes)`,
        "aria-pressed": "false",
        rx: 18,
      });
      const title = element("title", {});
      title.textContent = outline.getAttribute("aria-label");
      outline.append(title);
      let ignoreClick = false;
      outline.addEventListener("pointerdown", (event) => {
        ignoreClick =
          event.altKey ||
          event.ctrlKey ||
          event.metaKey ||
          event.shiftKey ||
          svgZoomArea();
        if (event.button !== 0 || ignoreClick) return;
        event.stopPropagation();
      });
      outline.addEventListener("click", (event) => {
        const suppressHighlight =
          ignoreClick ||
          event.altKey ||
          event.ctrlKey ||
          event.metaKey ||
          event.shiftKey ||
          svgZoomArea();
        ignoreClick = false;
        if (suppressHighlight) return;
        event.stopPropagation();
        highlight(block);
      });
      outline.addEventListener("dblclick", (event) => event.stopPropagation());
      outline.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        event.stopPropagation();
        highlight(block);
      });
      block.outline = outline;
      outlines.append(outline);
    }
    update();
    show();
  }

  function svgZoomArea() {
    return byId("zoom-area").getAttribute("aria-pressed") === "true";
  }

  function show() {
    outlines.setAttribute("display", enabled ? "inline" : "none");
    halos.setAttribute("display", enabled ? "inline" : "none");
    toggle.setAttribute("aria-pressed", String(enabled));
  }

  toggle.addEventListener("click", () => {
    visibilityPreference = enabled = !enabled;
    update();
    show();
  });
  return { render, update };
}
