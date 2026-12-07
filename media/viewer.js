/* global acquireVsCodeApi, createSidebar, createFilePanels, createInspector,
          createMetadataPanel, createFusionPanel, createComparisonPanel, createSettingsPanel, createExportPanel,
          createMemoryPanel, createRunPanel, createTensorListPanel, createTensorStatisticsPanel, sugiyamaLayout, graphPathSegments,
          flattenGraphPath, graphPointDistance, graphPortOffset, graphSpatialIndex, createLayerBlocks */
const vscode = acquireVsCodeApi();
const svgNS = "http://www.w3.org/2000/svg";
const byId = (id) => document.getElementById(id);
const svg = byId("graph");
const layerBlocks = createLayerBlocks({
  byId,
  element,
  isBusy: () => svg.getAttribute("aria-busy") === "true",
});
let bounds = { x: 0, y: 0, width: 800, height: 350 };
let layoutBounds = bounds;
let zoom = 1;
let pan = { x: 0, y: 0 };
let nodeViews = new Map();
let viewsByPosition = new WeakMap();
let searchQuery;
let searchMatches = [];
let selected = new Set();
let contextMenuNode;
let renderedSelection = new Set();
let connectionsByPosition = new Map();
let connections = [];
let selectedConnection;
let camera;
let panFrame;
let virtualized = false;
let overviewVisible = false;
let overviewDirty = true;
let crossingConnections = new Set();
let readablePending = false;
let gesture;
let zoomAreaMode = false;
let inspectedView;
let tensorInformation = new Map();
let graphValueTags = new Map();
let graphConstantValues;
let graphConstantNodes;
let constantRevision = 0;
let tensorLabels = [];
let metadataVisible = false;
let metadataPending = false;
let graphMetadata;
let nodeMetadata = new Map();
let valueMetadata = new Map();
let connectionsByName = new Map();
let releasedValues = new Set();
let unusedLabels = [];
let inPlaceDecisions = new Map();
let hasModel = false;
let fusionUndoCount = 0;
let displayedGraph;
const graphSwitcherScopes = new Map();
let graphSwitcherTarget;
let graphSwitcherAnchor;
let graphConstants = [];
let constantsByOutput = new Map();
let statisticsRequest = 0;
let replacementPending = false;
let nextAction = 0;
const logSession = crypto.randomUUID();
const logRows = new Map();
const pendingActions = new Map();
const statusLabels = {
  RUNNING: "Running",
  SUCCEEDED: "OK",
  FAILED: "Failed",
  CANCELLED: "Cancelled",
  INVALIDATED: "Reload required",
};
const RefreshStatus = Object.freeze({
  IDLE: "idle",
  PENDING: "pending",
  UPDATED: "updated",
  UNCHANGED: "unchanged",
  FAILED: "failed",
});
const tabs = [
  "model",
  "statistics",
  "memory",
  "tensors",
  "patterns",
  "run",
  "logs",
  "status",
  "controls",
  "repositories",
  "settings",
];

const sidebar = createSidebar({
  byId,
  fit,
  endGesture,
  onMetadataToggle: setMetadataVisible,
  onSettingsChange: (settings) => {
    settingsPanel.restoreViewer(settings);
    vscode.postMessage({ type: "viewer-settings", settings });
  },
});
const settingsPanel = createSettingsPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  onPythonPackages: (packages) => exportPanel.setPythonPackages(packages),
  onViewerSettings: (settings) => {
    sidebar.restoreSettings(settings);
    vscode.postMessage({ type: "viewer-settings", settings });
  },
});
const inspector = createInspector({
  byId,
  tensorDescription,
  subgraphLabel,
  navigate: navigateGraph,
  openTensorStatistics: (name) =>
    openTensorStatistics(tensorListPanel.storedTensorNames(), name),
  hasStoredTensor: (name) => tensorListPanel.hasStoredTensor(name),
  nodeInitializers: (node) => tensorListPanel.nodeInitializers(node),
  constantValue: (name) =>
    valueMetadata.get(name)?.constant ?? graphConstantValues?.has(name),
  constantNode: (node) =>
    nodeMetadata.get(node.id)?.constant ?? graphConstantNodes?.has(node.id),
  postMessage: (message) => vscode.postMessage(message),
  graphPath: () => displayedGraph?.breadcrumbs?.at(-1)?.path ?? [],
});
const tensorStatisticsPanel = createTensorStatisticsPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
});
const runPanel = createRunPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  openStatistics: (names, selectedName, run, tensors) =>
    tensorStatisticsPanel.open(names, [], selectedName, { run, tensors }),
  resetStatistics: () => tensorStatisticsPanel.reset(),
});
const tensorListPanel = createTensorListPanel({
  byId,
  openStatistics: openTensorStatistics,
});

function openTensorStatistics(names, selectedName) {
  if (
    !hasModel ||
    replacementPending ||
    byId("model-view").getAttribute("aria-busy") === "true" ||
    svg.getAttribute("aria-busy") === "true"
  )
    return;
  tensorStatisticsPanel.open(
    names,
    displayedGraph?.breadcrumbs?.at(-1)?.path ?? [],
    selectedName,
  );
}

const metadataPanel = createMetadataPanel({ byId, tensorDescription });
const memoryPanel = createMemoryPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  formatFileSize,
  onProfile: updateInPlaceProfile,
  selectNode: (path, index) => {
    if (replacementPending || svg.getAttribute("aria-busy") === "true") return;
    showTab("model", true);
    const currentPath = displayedGraph.breadcrumbs?.at(-1)?.path ?? [];
    if (JSON.stringify(currentPath) === JSON.stringify(path ?? []))
      focusNodes([index]);
    else navigateGraph(path ?? [], index);
  },
});
const filePanels = createFilePanels({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  requestAction,
  revealPanel: sidebar.revealPanel,
  isReplacing: () => replacementPending,
});
const exportPanel = createExportPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  requestAction,
  revealPanel: sidebar.revealPanel,
});
const fusionPanel = createFusionPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  requestAction,
  revealPanel: sidebar.revealPanel,
  fit,
  canSelectRewriting: canSwitchGraphs,
  canFuse: () =>
    !replacementPending &&
    hasModel &&
    (displayedGraph?.canFuse ?? displayedGraph?.breadcrumbs?.length === 1),
  clearSelection: () => {
    selected = new Set();
    updateSelection();
  },
  selectedNode: () =>
    selected.size === 1 ? nodeViews.get([...selected][0])?.node : undefined,
  selectedNodes: () =>
    [...selected]
      .filter((id) => nodeViews.get(id)?.node)
      .map((id) => Number(id.slice(5))),
  focusNodes,
});
const comparisonPanel = createComparisonPanel({
  byId,
  postMessage: (message) => vscode.postMessage(message),
  requestAction,
  revealPanel: sidebar.revealPanel,
  impactSummary: fusionPanel.impactSummary,
  appendImpactDetails: fusionPanel.appendImpactDetails,
});
const patternPanel = createPatternPanel({
  byId,
  requestAction,
  postMessage: (message) => vscode.postMessage(message),
});

function closeGraphSwitcher(restoreFocus = false) {
  const menu = byId("graph-switcher");
  if (menu.hidden) return;
  menu.hidden = true;
  menu.replaceChildren();
  const anchor = graphSwitcherAnchor;
  graphSwitcherAnchor = undefined;
  anchor?.setAttribute("aria-expanded", "false");
  if (restoreFocus && anchor?.isConnected)
    anchor.focus({ preventScroll: true });
}

function canSwitchGraphs() {
  return (
    hasModel &&
    displayedGraph &&
    !replacementPending &&
    !byId("model-view").hidden &&
    svg.getAttribute("aria-busy") !== "true" &&
    byId("shorten-dimensions").getAttribute("aria-busy") !== "true"
  );
}

function graphSwitcherScope() {
  const graph = displayedGraph;
  const key = JSON.stringify(graph.breadcrumbs.at(-1).path);
  let scope = graphSwitcherScopes.get(key);
  if (!scope) {
    const children = [];
    const functions = graph.localFunctions.length ? graph.localFunctions : [];
    for (const node of graph.nodes) {
      for (const attribute of node.attributes) {
        if (!attribute.graphs) continue;
        for (const [index, link] of attribute.graphs.entries())
          children.push({
            ...link,
            label: `${node.name || node.opType} / ${subgraphLabel(attribute, index)}: ${link.name}`,
          });
      }
      if (!graph.localFunctions.length && node.function)
        functions.push({
          ...node.function,
          label: `${node.function.name} (${node.name || node.opType})`,
        });
    }
    scope = {
      name: graph.breadcrumbs.at(-1).name,
      children,
      functions,
    };
    graphSwitcherScopes.set(key, scope);
  }
  return scope;
}

function showGraphSwitcher(anchor, last = false) {
  if (!canSwitchGraphs()) return;
  const menu = byId("graph-switcher");
  if (!menu.hidden && graphSwitcherAnchor === anchor) {
    closeGraphSwitcher(true);
    return;
  }
  closeGraphContextMenu();
  closeGraphSwitcher();
  const owner = displayedGraph;
  const scope = graphSwitcherScope();
  const breadcrumbs = owner.breadcrumbs;
  const ancestors = breadcrumbs
    .slice(0, -1)
    .map((crumb) => graphSwitcherScopes.get(JSON.stringify(crumb.path)))
    .filter(Boolean);
  const seen = new Set([JSON.stringify(breadcrumbs.at(-1).path)]);
  menu.replaceChildren();
  const group = (label, links) => {
    const entries = links.filter((link) => {
      const key = JSON.stringify(link.path);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    if (!entries.length) return;
    const section = document.createElement("div");
    section.setAttribute("role", "group");
    section.setAttribute("aria-label", label);
    const heading = document.createElement("div");
    heading.className = "graph-switcher-heading";
    heading.textContent = label;
    section.append(heading);
    for (const link of entries) {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "menuitem");
      button.dataset.path = JSON.stringify(link.path);
      button.textContent =
        (link.label ?? link.name) +
        (link.nodeCount === undefined
          ? ""
          : ` (${link.nodeCount} node${link.nodeCount === 1 ? "" : "s"})`);
      button.addEventListener("click", () => {
        if (
          menu.hidden ||
          !menu.contains(button) ||
          displayedGraph !== owner ||
          !canSwitchGraphs()
        )
          return;
        closeGraphSwitcher(true);
        navigateGraph(link.path);
      });
      section.append(button);
    }
    menu.append(section);
  };
  group("Parent graphs", breadcrumbs.slice(0, -1));
  group("Pipeline models", owner.pipelineStages ?? []);
  group("Functions", [
    ...ancestors.flatMap((ancestor) => ancestor.functions),
    ...scope.functions,
  ]);
  const parent = ancestors.at(-1);
  if (parent) group(`Subgraphs in ${parent.name}`, parent.children);
  group(`Subgraphs in ${scope.name}`, scope.children);
  if (!menu.children.length) {
    const empty = document.createElement("p");
    empty.className = "graph-switcher-heading";
    empty.textContent = "No functions or subgraphs in this graph.";
    menu.append(empty);
  }
  graphSwitcherAnchor = anchor;
  anchor.setAttribute("aria-expanded", "true");
  menu.hidden = false;
  menu.scrollTop = 0;
  const bounds = anchor.getBoundingClientRect();
  const { width, height } = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(8, Math.min(bounds.left, window.innerWidth - width - 8))}px`;
  menu.style.top = `${Math.max(8, Math.min(bounds.bottom, window.innerHeight - height - 8))}px`;
  const buttons = [...menu.querySelectorAll('[role="menuitem"]')];
  (last ? buttons.at(-1) : buttons[0])?.focus();
  if (!buttons.length) menu.focus();
}

byId("graph-switcher").addEventListener("keydown", (event) => {
  event.stopPropagation();
  if (event.key === "Escape" || event.key === "Tab") {
    if (event.key === "Escape") event.preventDefault();
    closeGraphSwitcher(true);
  } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    const buttons = [
      ...byId("graph-switcher").querySelectorAll('[role="menuitem"]'),
    ];
    if (!buttons.length) return;
    const index = buttons.indexOf(document.activeElement);
    const next =
      event.key === "Home"
        ? 0
        : event.key === "End"
          ? buttons.length - 1
          : (index + (event.key === "ArrowDown" ? 1 : -1) + buttons.length) %
            buttons.length;
    buttons[next].focus();
  }
});

function closeGraphContextMenu(restoreFocus = false) {
  const menu = byId("graph-context-menu");
  if (menu.hidden) return;
  menu.hidden = true;
  const id = contextMenuNode;
  contextMenuNode = undefined;
  if (restoreFocus) nodeViews.get(id)?.group?.focus({ preventScroll: true });
}

function showGraphContextMenu(event, id) {
  const menu = byId("graph-context-menu");
  contextMenuNode = id;
  menu.hidden = false;
  const anchor = nodeViews.get(id).group.getBoundingClientRect();
  const keyboard = event.clientX === 0 && event.clientY === 0;
  const x = keyboard ? anchor.left : event.clientX;
  const y = keyboard ? anchor.bottom : event.clientY;
  const { width, height } = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(0, Math.min(x, window.innerWidth - width - 8))}px`;
  menu.style.top = `${Math.max(0, Math.min(y, window.innerHeight - height - 8))}px`;
  byId("open-selection-pattern").focus({ preventScroll: true });
}

byId("open-selection-pattern").addEventListener("click", () => {
  closeGraphContextMenu(true);
  fusionPanel.openSelectionPattern();
});
byId("graph-context-menu").addEventListener("keydown", (event) => {
  if (event.key === "Escape" || event.key === "Tab") {
    if (event.key === "Escape") event.preventDefault();
    event.stopPropagation();
    closeGraphContextMenu(true);
  } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    byId("open-selection-pattern").focus();
  }
});
document.addEventListener("pointerdown", (event) => {
  if (!byId("graph-context-menu").contains(event.target))
    closeGraphContextMenu();
  if (
    !byId("graph-switcher").contains(event.target) &&
    !graphSwitcherAnchor?.contains(event.target)
  )
    closeGraphSwitcher();
});
window.addEventListener("resize", () => {
  closeGraphContextMenu();
  closeGraphSwitcher();
});
window.addEventListener("blur", () => {
  closeGraphContextMenu();
  closeGraphSwitcher();
});
svg.addEventListener("wheel", () => closeGraphContextMenu(), { passive: true });

function focusNodes(nodes) {
  const visible = nodes
    .map((index) => `node-${index}`)
    .filter((id) => nodeViews.has(id));
  selected = new Set(visible);
  updateSelection(visible[0]);
  if (visible.length) readableZoom();
}

function activateRun() {
  if (
    hasModel &&
    !replacementPending &&
    !byId("run-view").hidden &&
    byId("model-view").getAttribute("aria-busy") !== "true"
  )
    runPanel.activate();
}

function showTab(name, focus = false) {
  endGesture();
  if (name === "settings" && byId("settings-view").hidden)
    byId("run-session-fields").append(byId("run-logging"));
  else if (name !== "settings")
    byId("run-logging-home").append(byId("run-logging"));
  for (const tab of tabs) {
    const active = tab === name;
    byId(`${tab}-view`).hidden = !active;
    byId(`${tab}-tab`).setAttribute("aria-selected", String(active));
    byId(`${tab}-tab`).tabIndex = active ? 0 : -1;
  }
  if (focus) byId(`${name}-tab`).focus();
  if (name === "model") fit();
  else if (name === "run") activateRun();
  else if (name === "statistics") requestStatistics();
  else if (name === "memory") memoryPanel.open();
  else if (name === "tensors") {
    const names = [...selected].flatMap((id) => {
      const view = nodeViews.get(id);
      return view?.node
        ? [
            ...view.node.inputs,
            ...(view.node.captures ?? []),
            ...view.node.outputs,
          ]
        : view?.port
          ? [view.port.name]
          : [];
    });
    if (selectedConnection) names.push(selectedConnection.name);
    tensorListPanel.open(names);
  } else if (name === "settings" || name === "repositories")
    vscode.postMessage({ type: "get-settings" });
  else if (name === "status") vscode.postMessage({ type: "get-status-info" });
  else if (name === "logs")
    byId("logs-view").scrollTop = byId("logs-view").scrollHeight;
}

function displayLog(entry) {
  const panel = byId("logs-view");
  const follow =
    !panel.hidden &&
    panel.scrollHeight - panel.scrollTop - panel.clientHeight < 32;
  let row = logRows.get(entry.id);
  if (entry.status === "RUNNING" && row && row.entry.status !== "RUNNING")
    return;
  if (!row) {
    const item = document.createElement("li");
    item.className = "log-entry";
    const heading = document.createElement("div");
    heading.className = "log-heading";
    const time = document.createElement("time");
    const status = document.createElement("span");
    status.className = "log-status";
    const action = document.createElement("strong");
    const details = document.createElement("pre");
    heading.append(time, status, action);
    item.append(heading, details);
    byId("log-entries").append(item);
    row = { item, time, status, action, details };
    logRows.set(entry.id, row);
  }
  row.entry = entry;
  row.item.dataset.status = entry.status;
  row.time.dateTime = entry.timestamp;
  row.time.textContent = entry.timestamp;
  row.status.textContent = statusLabels[entry.status];
  row.action.textContent = entry.action;
  row.details.textContent = entry.details ?? "";
  row.details.hidden = !entry.details;
  byId("logs-empty").hidden = true;
  if (follow) panel.scrollTop = panel.scrollHeight;
  if (entry.status !== "RUNNING" && pendingActions.has(entry.id)) {
    const type = pendingActions.get(entry.id);
    pendingActions.delete(entry.id);
    if (type === "open" || type === "export") {
      replacementPending = [...pendingActions.values()].some(
        (pending) => pending === "open" || pending === "export",
      );
      setLoading(replacementPending);
      if (type === "open") {
        filePanels.finishOpening(entry.status);
        if (entry.status === "FAILED")
          showLoadError(
            entry.details || "Opening the model failed. See Logs for details.",
          );
      } else exportPanel.finish(entry.status);
    } else if (type === "save") {
      filePanels.finishSaving(entry.status, replacementPending || !hasModel);
    }
  }
}

function newAction(action) {
  const entry = {
    id: `ui:${logSession}:${++nextAction}`,
    timestamp: new Date().toISOString(),
    action,
    status: "RUNNING",
  };
  displayLog(entry);
  vscode.postMessage({ type: "interaction", entry: { ...entry } });
  return entry;
}

function requestAction(type, action, parameters = {}) {
  closeGraphSwitcher();
  if (type !== "navigate") {
    graphSwitcherTarget = undefined;
  }
  if (
    ["open", "export", "navigate", "undo-fusion", "select-fusion"].includes(
      type,
    )
  )
    fusionPanel.invalidate();
  if (
    [
      "open",
      "export",
      "navigate",
      "undo-fusion",
      "select-fusion",
      "refresh-shapes",
    ].includes(type)
  )
    comparisonPanel.invalidate();
  const entry = newAction(action);
  pendingActions.set(entry.id, type);
  if (type === "open" || type === "export") {
    if (type === "export") exportPanel.start(entry.id);
    replacementPending = true;
    setLoading(true);
  } else if (type === "save") {
    filePanels.startSaving();
  }
  vscode.postMessage({ type, ...parameters, actionId: entry.id });
}

function setLoading(pending, message = "") {
  if (pending) {
    closeGraphSwitcher();
    graphSwitcherScopes.clear();
    graphSwitcherTarget = undefined;
  }
  for (const button of byId("graph-navigation").querySelectorAll(
    '[aria-haspopup="menu"]',
  ))
    button.disabled = pending;
  const wasLoading = byId("model-view").getAttribute("aria-busy") === "true";
  if (pending) {
    symbolicDimensionRequest++;
    showSymbolicDimensions([]);
    tensorStatisticsPanel.reset();
    runPanel.reset();
  }
  tensorListPanel.setBusy(pending);
  if (pending) byId("model-error").hidden = true;
  byId("load-progress").hidden = !pending;
  byId("model-view").setAttribute("aria-busy", String(pending));
  filePanels.setLoading(pending, hasModel);
  exportPanel.setLoading(pending);
  for (const id of [
    "refresh-shapes",
    "refresh-metadata",
    "refresh-positions",
    "verify-model",
    "shorten-dimensions",
  ])
    byId(id).disabled =
      pending || !hasModel || byId(id).getAttribute("aria-busy") === "true";
  updateDimensionEnabled();
  for (const id of ["unfuse-last", "unfuse-all"])
    byId(id).disabled =
      pending ||
      !hasModel ||
      !fusionUndoCount ||
      byId("fuse-pattern").getAttribute("aria-busy") === "true";
  for (const button of byId("unfuse-history").querySelectorAll("button"))
    button.disabled =
      pending ||
      byId("fuse-pattern").getAttribute("aria-busy") === "true" ||
      button.dataset.nodeCount === "0";
  byId("load-status").textContent =
    message || (pending ? "Loading model…" : "");
  fusionPanel.setEnabled(
    !pending &&
      hasModel &&
      (displayedGraph?.canFuse ?? displayedGraph?.breadcrumbs?.length === 1),
    !pending && hasModel && !displayedGraph?.pipeline,
  );
  comparisonPanel.setAvailable(!pending && hasModel);
  if (!pending && wasLoading) {
    requestSymbolicDimensions();
    activateRun();
  }
}

function showLoadError(error) {
  replacementPending = false;
  for (const [id, type] of pendingActions) {
    if (type === "open") pendingActions.delete(id);
  }
  setLoading(false, `Could not open model: ${error}`);
  byId("model-error-details").textContent = error;
  byId("model-error").hidden = false;
  filePanels.showOpenError(error);
}

window.addEventListener("error", (event) => {
  const entry = newAction("Viewer error");
  entry.status = "FAILED";
  entry.details = event.error?.stack ?? event.message;
  displayLog(entry);
  vscode.postMessage({ type: "interaction", entry: { ...entry } });
});
for (const name of tabs) {
  byId(`${name}-tab`).addEventListener("click", () => showTab(name));
  byId(`${name}-tab`).addEventListener("keydown", (event) => {
    let index = tabs.indexOf(name);
    if (event.key === "Home") index = 0;
    else if (event.key === "End") index = tabs.length - 1;
    else if (event.key === "ArrowLeft")
      index = (index + tabs.length - 1) % tabs.length;
    else if (event.key === "ArrowRight") index = (index + 1) % tabs.length;
    else return;
    event.preventDefault();
    const next = tabs[index];
    byId(`${next}-tab`).click();
    byId(`${next}-tab`).focus();
  });
}

function displayStatus(status) {
  byId("status-library").textContent = status.library.loaded
    ? `Loaded — onnx-light ${status.library.version}`
    : "Not loaded";
  byId("status-model").textContent = status.model.name ?? "No model loaded";
  const states = {
    none: "No native model",
    ready: "Ready",
    invalidated: "Discarded after a failed analysis",
  };
  byId("status-handle").textContent = states[status.model.state];
  byId("status-running").textContent = status.running.length
    ? status.running.join("\n")
    : "Idle";
  const recovery = {
    none: "Open a model to create a native handle.",
    ready: "No model recovery pending.",
    invalidated:
      "The next native action recreates the model from its original in-memory bytes or backend case. The previous display is preserved; shapes and metadata may need refreshing.",
  };
  byId("status-recovery").textContent = recovery[status.model.state];
  byId("status-failure").hidden = !status.lastFailure;
  if (status.lastFailure) {
    byId("status-failure-action").textContent = status.lastFailure.action;
    byId("status-failure-time").textContent = status.lastFailure.timestamp;
    byId("status-failure-details").textContent =
      status.lastFailure.details ?? "";
  }
}

function statisticsStatus(message, pending = false) {
  byId("statistics-view").setAttribute("aria-busy", String(pending));
  byId("statistics-empty").textContent = message;
  byId("statistics-empty").hidden = false;
  byId("statistics-content").hidden = true;
}

function requestStatistics() {
  const requestId = ++statisticsRequest;
  statisticsStatus(
    hasModel
      ? "Updating model statistics…"
      : "Open a model to see its statistics.",
    hasModel,
  );
  if (hasModel) vscode.postMessage({ type: "get-statistics", requestId });
}

function statisticsTable(id, columns, rows) {
  const table = byId(id);
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const column of columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = column;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const [index, value] of values.entries()) {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    }
  }
}

function formatFileSize(size) {
  if (!Number.isSafeInteger(size) || size < 0) return "Unavailable";
  if (size < 1024) return `${size.toLocaleString()} bytes`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let value = size;
  let unit = -1;
  do {
    value /= 1024;
    unit++;
  } while (value >= 1024 && unit < units.length - 1);
  return `${value.toFixed(1)} ${units[unit]} (${size.toLocaleString()} bytes)`;
}

function renderStatistics(graph, files) {
  byId("statistics-empty").hidden = Boolean(graph);
  byId("statistics-content").hidden = !graph;
  if (!graph) return;

  const stages = graph.pipeline
    ? graph.nodes.flatMap((node) =>
        node.pipelineModel ? [{ ...node.pipelineModel, name: node.name }] : [],
      )
    : [];
  const pipeline = stages.length > 0;
  const availableStages = stages.filter(
    (stage) => stage.statisticsAvailable !== false,
  );
  const total = (field, fallback) =>
    pipeline
      ? stages.reduce((sum, stage) => sum + (stage[field] ?? 0), 0)
      : fallback;
  const detailedTotal = (field, fallback) => {
    if (!pipeline) return fallback;
    const count = availableStages.reduce(
      (sum, stage) => sum + (stage[field] ?? 0),
      0,
    );
    if (availableStages.length === stages.length) return count;
    return availableStages.length
      ? `Partial: ${count.toLocaleString()}`
      : "Unavailable";
  };
  const summary = byId("statistics-summary");
  summary.replaceChildren();
  const entries = [
    ["Nodes", total("nodeCount", graph.nodeCount ?? graph.nodes.length)],
    ["Initializers", total("initializerCount", graph.initializerCount)],
    [
      "Dense initializers",
      detailedTotal(
        "denseInitializerCount",
        graph.denseInitializerCount ?? graph.initializers?.length ?? 0,
      ),
    ],
    [
      "Sparse initializers",
      detailedTotal(
        "sparseInitializerCount",
        graph.sparseInitializerCount ?? graph.sparseInitializers?.length ?? 0,
      ),
    ],
    [
      "Encoded initializers",
      detailedTotal(
        "encodedInitializerCount",
        graph.encodedInitializerCount ?? graph.encodedInitializers?.length ?? 0,
      ),
    ],
    [
      "Local functions",
      detailedTotal(
        "functionCount",
        graph.functionCount ?? graph.localFunctions?.length ?? 0,
      ),
    ],
    ["Inputs", graph.inputs.length],
    ["Outputs", graph.outputs.length],
  ];
  for (const [key, value] of entries) {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = key;
    description.textContent =
      typeof value === "number" ? value.toLocaleString() : value;
    summary.append(term, description);
  }
  byId("statistics-model-name").textContent = graph.name || "Unnamed model";

  byId("statistics-stages").hidden = !pipeline;
  if (pipeline) {
    statisticsTable(
      "statistics-stage-table",
      ["Stage", "Nodes", "Initializers", "Functions", "Inputs", "Outputs"],
      stages.map((stage) => [
        stage.name,
        Number(stage.nodeCount ?? 0).toLocaleString(),
        Number(stage.initializerCount ?? 0).toLocaleString(),
        stage.statisticsAvailable === false
          ? "Unavailable"
          : Number(stage.functionCount ?? 0).toLocaleString(),
        Number(stage.inputs?.length ?? 0).toLocaleString(),
        Number(stage.outputs?.length ?? 0).toLocaleString(),
      ]),
    );
  }

  const operatorCounts = new Map();
  const addOperator = (domain, opType, count = 1) => {
    const key = JSON.stringify([domain, opType]);
    const current = operatorCounts.get(key);
    if (current) current.count += count;
    else operatorCounts.set(key, { domain, opType, count });
  };
  if (pipeline) {
    for (const stage of availableStages)
      for (const operator of stage.operatorTypes ?? [])
        addOperator(operator.domain, operator.opType, operator.count);
  } else if (graph.operatorTypes) {
    for (const operator of graph.operatorTypes)
      addOperator(operator.domain, operator.opType, operator.count);
  } else {
    for (const node of graph.nodes) addOperator(node.domain, node.opType);
  }
  const operators = [...operatorCounts.values()].sort(
    (left, right) =>
      right.count - left.count ||
      left.domain.localeCompare(right.domain) ||
      left.opType.localeCompare(right.opType),
  );
  statisticsTable(
    "statistics-operators",
    ["Domain", "Operator", "Count"],
    operators.map(({ domain, opType, count }) => [
      domain || "(default)",
      opType,
      count.toLocaleString(),
    ]),
  );
  const partial = availableStages.length < stages.length;
  if (!operators.length || partial) {
    const row = byId("statistics-operators").tBodies[0].insertRow();
    const cell = row.insertCell();
    cell.colSpan = 3;
    cell.textContent = partial
      ? availableStages.length
        ? "Partial operator statistics: some stages are unavailable."
        : "Operator statistics unavailable."
      : "No operators.";
  }

  const fileRows = (files ?? []).map(({ name, size, external, error }) => [
    external ? "External data" : "Model",
    name,
    error ? `Unavailable: ${error}` : formatFileSize(size),
  ]);
  statisticsTable(
    "statistics-files",
    ["File", "Name", "Size"],
    fileRows.length
      ? fileRows
      : [["Source", "No source file available", "Unavailable"]],
  );
}

function element(tag, attributes, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, String(value));
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

function label(parent, x, y, text, className, anchor = "middle") {
  const textNode = element(
    "text",
    { x, y, class: className, "text-anchor": anchor },
    text,
  );
  parent.append(textNode);
  return textNode;
}

// Wrap the row in one tspan so the visible text stays the label's first child.
function parameterText(parameter) {
  const text = parameter.displayDescription ?? parameter.description;
  if (!parameter.nameLength) return document.createTextNode(text);
  const row = element("tspan", {}, text.slice(0, parameter.nameLength));
  row.append(
    element(
      "tspan",
      { class: "node-parameter-value" },
      text.slice(parameter.nameLength),
    ),
  );
  return row;
}

function shortName(value, length = 22, middle = false) {
  if (value.length <= length) return value;
  if (!middle) return `${value.slice(0, length - 1)}…`;
  const start = Math.ceil((length - 1) / 2);
  const end = length - 1 - start;
  return `${value.slice(0, start)}…${end ? value.slice(-end) : ""}`;
}

function subgraphLabel(attribute, index) {
  return `${attribute.name}${attribute.graphs.length > 1 ? ` [${index}]` : ""}`;
}

function bindGraphLink(link, activate) {
  let suppressPointerClick = false;
  link.addEventListener("pointerdown", (event) => {
    suppressPointerClick = zoomAreaMode || event.altKey;
    if (!suppressPointerClick) event.stopPropagation();
  });
  link.addEventListener("click", (event) => {
    event.stopPropagation();
    if (suppressPointerClick) {
      suppressPointerClick = false;
      if (event.detail > 0) return;
    }
    if (svg.getAttribute("aria-busy") !== "true") activate();
  });
  link.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      event.stopPropagation();
      if (svg.getAttribute("aria-busy") !== "true") activate();
    }
  });
}

function isSmallInitializer(parameter) {
  const count = parameter.distribution?.elementCount;
  if (count != null) return BigInt(count) <= 10n;
  return (
    Array.isArray(parameter.shape) &&
    parameter.shape.every((dimension) => /^\d+$/.test(dimension)) &&
    parameter.shape.reduce((size, dimension) => size * BigInt(dimension), 1n) <=
      10n
  );
}

function operatorParameters(node) {
  const attributes = (node.attributes ?? []).filter(
    (attribute) => !attribute.graphs?.length,
  );
  const initializers = node.parameters ?? [];
  const showInitializers =
    initializers.length < 4 && initializers.every(isSmallInitializer);
  const parameters = attributes.map((attribute, index) => ({
    description: `${attribute.name} = ${attribute.value}`,
    nameLength: attribute.name.length,
    className: "node-attribute",
    index,
  }));
  if (initializers.length)
    parameters.push({
      description: `${initializers.length} initializer${initializers.length === 1 ? "" : "s"}`,
      className: "node-parameter-summary",
    });
  if (showInitializers)
    parameters.push(
      ...initializers.map((parameter, index) => {
        const suffix = `: ${parameter.type}${parameter.shape === undefined ? "" : ` [${parameter.shape?.join(", ") ?? "?"}]`}${parameter.value === undefined ? "" : ` = ${parameter.value}`}`;
        const name = shortName(parameter.name, 22, true);
        return {
          description: `${parameter.name}${suffix}`,
          displayDescription: `${name}${suffix}`,
          nameLength: name.length,
          className: "node-initializer",
          index: parameters.length + index,
        };
      }),
    );
  return parameters;
}

function updateOperatorParameters(view) {
  const parameters = operatorParameters(view.node);
  const labels = view.group?.querySelectorAll(".node-parameter");
  // Keep the original bounds, row layout and font sizes; renamed dimensions only get shorter.
  view.parameterRows.forEach((row, index) => {
    if (row.index === undefined) return;
    const parameter = parameters[row.index];
    row.description = parameter.description;
    row.nameLength = parameter.nameLength;
    row.displayDescription = (
      parameter.displayDescription ?? parameter.description
    ).replace(/[\r\n]+/g, " ");
    const text = labels?.[index];
    if (!text) return;
    text.firstChild.replaceWith(parameterText(row));
    text.setAttribute("aria-label", row.description);
    text.querySelector("title").textContent = row.description;
  });
}

function operatorSizes(nodes) {
  const context = document.createElement("canvas").getContext("2d");
  const family = getComputedStyle(svg).fontFamily;
  const widths = new Map();
  context.font = `600 16px ${family}`;
  for (const { opType } of nodes) {
    if (!widths.has(opType)) {
      widths.set(opType, context.measureText(opType).width);
    }
  }
  context.font = `10px ${family}`;
  return new Map(
    nodes.map((node) => {
      const typeWidth = widths.get(node.opType);
      const nameWidth = context.measureText(node.name).width;
      const indexLabel = node.pipelineModel ? "" : `#${node.id.slice(5)}`;
      const indexWidth = context.measureText(indexLabel).width;
      const storedInputs = node.pipelineModel
        ? []
        : tensorListPanel.storedInputs(node);
      const parameters = operatorParameters(node);
      const parameterRows = parameters.map((parameter, index) => {
        const displayDescription = (
          parameter.displayDescription ?? parameter.description
        ).replace(/[\r\n]+/g, " ");
        return {
          ...parameter,
          displayDescription,
          textWidth: context.measureText(displayDescription).width,
          y: 58 + index * 14,
        };
      });
      const subgraphs = (node.attributes ?? []).flatMap((attribute) =>
        (attribute.graphs ?? []).map((graph, index) => {
          const text = subgraphLabel(attribute, index);
          return {
            ...graph,
            label: text,
            textWidth: context.measureText(text).width,
          };
        }),
      );
      if (node.function) {
        const text = "Function";
        subgraphs.push({
          ...node.function,
          label: text,
          textWidth: context.measureText(text).width,
        });
      }
      const width = Math.min(
        280,
        Math.max(
          140,
          Math.ceil(Math.max(typeWidth, nameWidth) + 24),
          ...parameterRows.map((parameter) =>
            Math.ceil(parameter.textWidth + 24),
          ),
          ...subgraphs.map((graph) => Math.ceil(graph.textWidth + 68)),
        ),
      );
      const nameSpace =
        width -
        24 -
        indexWidth -
        (indexLabel ? 6 : 0) -
        (storedInputs.length ? 26 : 0);
      let nameLength = node.name.length;
      if (nameWidth > nameSpace) {
        let low = 1;
        let high = nameLength;
        while (low < high) {
          const length = Math.ceil((low + high) / 2);
          const name = shortName(node.name, length, true);
          if (context.measureText(name).width <= nameSpace) low = length;
          else high = length - 1;
        }
        nameLength = low;
      }
      const parameterHeight = parameterRows.length * 14;
      const outputHeight = node.outputs.length ? 14 : 0;
      return [
        node.id,
        {
          width,
          height: 56 + parameterHeight + outputHeight + subgraphs.length * 20,
          parameterHeight,
          subgraphY: 52 + parameterHeight + outputHeight,
          parameterRows,
          subgraphs,
          indexLabel,
          indexWidth,
          storedInputs,
          displayName: shortName(node.name, nameLength, true),
          typeFontSize: Math.min(16, (16 * (width - 24)) / (typeWidth || 1)),
        },
      ];
    }),
  );
}

function tensorDescription(name) {
  const info = tensorInformation.get(name);
  const type = info?.type ?? "?";
  if (info && info.shape === undefined) return type;
  return `${type} [${info?.shape === null || !info ? "?" : info.shape.join(", ")}]`;
}

function tensorLabel(parent, x, y, name, length, anchor = "middle") {
  const text = label(parent, x, y, "", "tensor-info", anchor);
  const title = element("title", {});
  const value = element("tspan", {});
  text.append(title, value);
  const entry = {
    names: Array.isArray(name) ? name : [name],
    text,
    title,
    value,
    length,
  };
  tensorLabels.push(entry);
  updateTensorLabel(entry);
  return text;
}

function updateTensorLabel({ names, text, title, value, length }) {
  const description = names.map(tensorDescription).join(" | ");
  title.textContent = names
    .map((name) => `${name}: ${tensorDescription(name)}`)
    .join("\n");
  text.setAttribute("aria-label", description);
  value.textContent = shortName(description, length);
}

function countUpdates(previous, current, key) {
  const before = new Map(
    previous.map((item) => [item[key], JSON.stringify(item)]),
  );
  const after = new Map(
    current.map((item) => [item[key], JSON.stringify(item)]),
  );
  return [...new Set([...before.keys(), ...after.keys()])].filter(
    (id) => before.get(id) !== after.get(id),
  ).length;
}

function updateTensorInformation(tensors, preserveView = true) {
  const previousCamera = preserveView ? camera : undefined;
  const updates = countUpdates(
    [...tensorInformation.values()],
    tensors,
    "name",
  );
  tensorInformation = new Map(tensors.map((tensor) => [tensor.name, tensor]));
  tensorListPanel.updateTypes(tensors);
  for (const entry of tensorLabels) updateTensorLabel(entry);
  for (const connection of connections)
    if (connection.title)
      connection.title.textContent = `${connection.name}: ${tensorDescription(connection.name)}`;
  arrangeConnectionLabels();
  reframe();
  if (previousCamera) {
    zoom = Math.max(
      bounds.width / previousCamera.width,
      bounds.height / previousCamera.height,
    );
    pan = {
      x:
        previousCamera.x +
        previousCamera.width / 2 -
        bounds.x -
        bounds.width / 2,
      y:
        previousCamera.y +
        previousCamera.height / 2 -
        bounds.y -
        bounds.height / 2,
    };
  }
  return updates;
}

function refreshPositions() {
  endGesture();
  const positions = new Map();
  for (const [id, view] of nodeViews) {
    positions.set(id, { ...view.initial });
  }
  moveNodes(positions, 0, 0);
  reframe();
  zoom = 1;
  pan = { x: 0, y: 0 };
  fit();
}

function refreshButtonStatus(id, status, message) {
  const button = byId(id);
  button.dataset.defaultTitle ??= button.title;
  button.dataset.refreshStatus = status;
  button.title = message || button.dataset.defaultTitle;
}

function refreshStatus(
  pending,
  message = "",
  status = pending ? RefreshStatus.PENDING : RefreshStatus.IDLE,
) {
  byId("refresh-shapes").disabled = pending;
  byId("refresh-shapes").setAttribute("aria-busy", String(pending));
  refreshButtonStatus("refresh-shapes", status, message);
  byId("shape-status").textContent = message;
  byId("shape-status").title = message;
  // Status changes can wrap the toolbar and resize the canvas.
  if (gesture) gesture.viewport = undefined;
  if (svg.hasAttribute("viewBox")) fit();
}

function verificationStatus(
  pending,
  message = "",
  status = pending ? RefreshStatus.PENDING : RefreshStatus.IDLE,
) {
  byId("verify-model").setAttribute("aria-busy", String(pending));
  byId("verify-model").disabled = pending || replacementPending || !hasModel;
  refreshButtonStatus("verify-model", status, message);
  byId("verify-status").textContent = message;
  if (gesture) gesture.viewport = undefined;
  if (svg.hasAttribute("viewBox")) fit();
}

function dimensionStatus(
  pending,
  message = "",
  status = pending ? RefreshStatus.PENDING : RefreshStatus.IDLE,
) {
  const button = byId("shorten-dimensions");
  button.setAttribute("aria-busy", String(pending));
  if (pending) {
    symbolicDimensionRequest++;
    byId("symbolic-dimensions-status").textContent = "";
  }
  updateDimensionEnabled();
  refreshButtonStatus("shorten-dimensions", status, message);
  byId("dimension-status").textContent = message;
}

function updateDimensionEnabled() {
  const button = byId("shorten-dimensions");
  button.disabled =
    button.getAttribute("aria-busy") === "true" ||
    replacementPending ||
    !hasModel ||
    byId("model-view").getAttribute("aria-busy") === "true" ||
    svg.getAttribute("aria-busy") === "true";
  byId("edit-dimensions").disabled = button.disabled;
  const unchanged = !dimensionEqualities().length;
  byId("merge-dimensions").disabled = button.disabled || unchanged;
  byId("reset-dimensions").disabled = button.disabled || unchanged;
  for (const name of byId("symbolic-dimensions").querySelectorAll("button")) {
    name.disabled = button.disabled;
    name.draggable = !button.disabled;
  }
  for (const zone of byId("symbolic-dimensions").querySelectorAll(
    ".dimension-drop",
  )) {
    zone.setAttribute("aria-disabled", String(button.disabled));
    zone.tabIndex = button.disabled ? -1 : 0;
  }
}

let symbolicDimensionRequest = 0;
const dimensionEquivalences = new Map();
let selectedSymbolicDimension;
let draggedSymbolicDimension;

function showSymbolicDimensions(names) {
  dimensionEquivalences.clear();
  for (const name of names) dimensionEquivalences.set(name, name);
  selectedSymbolicDimension = undefined;
  draggedSymbolicDimension = undefined;
  renderDimensionEquivalences();
  byId("symbolic-dimensions-status").textContent = names.length
    ? `${names.length} distinct symbolic dimension${names.length === 1 ? "" : "s"}.`
    : "No symbolic dimensions.";
}

function dimensionEqualities() {
  return [...dimensionEquivalences]
    .filter(([source, target]) => source !== target)
    .map(([source, target]) => ({ source, target }));
}

function moveSymbolicDimension(source, target) {
  if (
    byId("shorten-dimensions").disabled ||
    !dimensionEquivalences.has(source) ||
    dimensionEquivalences.get(target) !== target ||
    source === target
  )
    return;
  const moveGroup = dimensionEquivalences.get(source) === source;
  for (const [name, canonical] of dimensionEquivalences)
    if (name === source || (moveGroup && canonical === source))
      dimensionEquivalences.set(name, target);
  selectedSymbolicDimension = undefined;
  draggedSymbolicDimension = undefined;
  renderDimensionEquivalences(
    byId("symbolic-dimensions").contains(document.activeElement)
      ? target
      : undefined,
  );
}

function renderDimensionEquivalences(focusTarget) {
  const list = byId("symbolic-dimensions");
  list.replaceChildren();
  let destination;
  const dimensionButton = (name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "dimension-name";
    button.textContent = name;
    button.dataset.dimension = name;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      selectedSymbolicDimension =
        selectedSymbolicDimension === name ? undefined : name;
      for (const other of list.querySelectorAll(".dimension-name"))
        other.setAttribute(
          "aria-pressed",
          String(other.dataset.dimension === selectedSymbolicDimension),
        );
    });
    button.addEventListener("dragstart", (event) => {
      if (button.disabled) {
        event.preventDefault();
        return;
      }
      draggedSymbolicDimension = name;
      event.dataTransfer.setData("text/plain", name);
      event.dataTransfer.effectAllowed = "move";
    });
    button.addEventListener("dragend", () => {
      draggedSymbolicDimension = undefined;
      for (const zone of list.querySelectorAll(".dimension-drop"))
        zone.classList.remove("drop-target");
    });
    return button;
  };
  const aliasesByTarget = new Map();
  for (const [name, target] of dimensionEquivalences) {
    if (name === target) continue;
    if (!aliasesByTarget.has(target)) aliasesByTarget.set(target, []);
    aliasesByTarget.get(target).push(name);
  }
  for (const [name, canonical] of dimensionEquivalences) {
    if (name !== canonical) continue;
    const item = document.createElement("li");
    const equal = document.createElement("span");
    equal.textContent = "=";
    equal.setAttribute("aria-hidden", "true");
    const zone = document.createElement("div");
    if (name === focusTarget) destination = zone;
    zone.className = "dimension-drop";
    zone.setAttribute("role", "group");
    zone.setAttribute("aria-label", `Dimensions equal to ${name}`);
    const place = () => {
      if (selectedSymbolicDimension)
        moveSymbolicDimension(selectedSymbolicDimension, name);
    };
    zone.addEventListener("click", (event) => {
      if (event.target === zone) place();
    });
    zone.addEventListener("keydown", (event) => {
      if (
        event.target === zone &&
        (event.key === "Enter" || event.key === " ")
      ) {
        event.preventDefault();
        place();
      }
    });
    zone.addEventListener("dragover", (event) => {
      if (draggedSymbolicDimension && !byId("shorten-dimensions").disabled) {
        event.preventDefault();
        event.dataTransfer.dropEffect = "move";
        zone.classList.add("drop-target");
      }
    });
    zone.addEventListener("dragleave", () =>
      zone.classList.remove("drop-target"),
    );
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      zone.classList.remove("drop-target");
      moveSymbolicDimension(draggedSymbolicDimension, name);
    });
    for (const alias of aliasesByTarget.get(name) ?? [])
      zone.append(dimensionButton(alias));
    item.append(dimensionButton(name), equal, zone);
    list.append(item);
  }
  updateDimensionEnabled();
  destination?.focus();
}

function requestSymbolicDimensions() {
  if (
    byId("symbolic-panel").hidden ||
    byId("merge-dimensions-form").hidden ||
    !hasModel ||
    replacementPending
  )
    return;
  showSymbolicDimensions([]);
  byId("symbolic-dimensions-status").textContent =
    "Listing symbolic dimensions…";
  vscode.postMessage({
    type: "symbolic-dimensions",
    requestId: ++symbolicDimensionRequest,
  });
}

function updateReleases() {
  const next = new Set(
    metadataVisible
      ? (nodeMetadata.get(inspectedView?.node?.id)?.releaseAfter ?? [])
      : [],
  );
  for (const name of new Set([...releasedValues, ...next])) {
    const released = next.has(name);
    if (released === releasedValues.has(name)) continue;
    for (const connection of connectionsByName.get(name) ?? [])
      markReleased(connection, released);
  }
  releasedValues = next;
  if (virtualized) drawCrossingConnections();
}

function markReleased({ path, text, name }, released) {
  if (!path) return;
  path.classList.toggle("released", released);
  text.classList.toggle("released", released);
  path.setAttribute(
    "aria-label",
    released ? `${name}: releasable after ${inspectedView.node.name}` : name,
  );
}

function connectionTag({ name, to }) {
  const consumer = viewsByPosition.get(to)?.node;
  if (
    consumer?.opType === "Shape" &&
    (!consumer.domain || consumer.domain === "ai.onnx")
  )
    return "shape";
  const tag = valueMetadata.has(name)
    ? valueMetadata.get(name).tag
    : graphValueTags.get(name);
  return tag === "weight" || tag === "shape" ? tag : "";
}

function markConnectionTag(connection) {
  if (!connection.path) return;
  const tag = connectionTag(connection);
  connection.path.classList.toggle("edge-weight", tag === "weight");
  connection.path.classList.toggle("edge-shape", tag === "shape");
}

function inspectMetadata() {
  updateReleases();
  metadataPanel.render(inspectedView, {
    visible: metadataVisible,
    metadata: graphMetadata,
    nodeMetadata,
    valueMetadata,
    scope: inspectionScope(),
  });
}

function metadataStatus(
  pending,
  message = "",
  status = pending ? RefreshStatus.PENDING : RefreshStatus.IDLE,
) {
  metadataPending = pending;
  metadataPanel.setPending(pending);
  byId("refresh-metadata").disabled = pending;
  byId("refresh-metadata").setAttribute("aria-busy", String(pending));
  refreshButtonStatus("refresh-metadata", status, message);
  byId("metadata-status").textContent = message;
  byId("metadata-status").title = message;
  if (gesture) gesture.viewport = undefined;
  if (svg.hasAttribute("viewBox")) fit();
}

function acceptMetadata(metadata) {
  const updates =
    countUpdates(graphMetadata?.model ?? [], metadata.model, "key") +
    countUpdates(graphMetadata?.graph ?? [], metadata.graph, "key") +
    countUpdates(graphMetadata?.nodes ?? [], metadata.nodes, "id") +
    countUpdates(graphMetadata?.values ?? [], metadata.values, "name");
  graphMetadata = metadata;
  nodeMetadata = new Map(metadata.nodes.map((node) => [node.id, node]));
  valueMetadata = new Map(metadata.values.map((value) => [value.name, value]));
  constantRevision++;
  for (const connection of connections) markConnectionTag(connection);
  overviewDirty = true;
  updateConnectionHighlight();
  metadataStatus(
    false,
    `Metadata refreshed: ${updates} update${updates === 1 ? "" : "s"}`,
    updates ? RefreshStatus.UPDATED : RefreshStatus.UNCHANGED,
  );
  metadataPanel.accept(metadata);
  for (const label of unusedLabels) label.remove();
  unusedLabels = [];
  for (const { id, unusedOutputs } of metadata.nodes) {
    addUnusedLabel(nodeViews.get(id), unusedOutputs);
  }
  inspector.inspect(inspectedView, inspectionScope(inspectedView));
  inspectMetadata();
}

function addUnusedLabel(view, unusedOutputs = []) {
  if (!view?.group || !unusedOutputs.length) return;
  const text = label(
    view.group,
    view.initial.x + view.halfWidth - 12,
    view.initial.y - view.halfHeight + 24,
    `Unused: ${unusedOutputs.length}`,
    "unused-label",
    "end",
  );
  text.append(
    element("title", {}, `Unused outputs: ${unusedOutputs.join(", ")}`),
  );
  text.setAttribute("visibility", metadataVisible ? "visible" : "hidden");
  unusedLabels.push(text);
}

function updateInPlaceProfile(profile, path) {
  inPlaceDecisions = new Map();
  if (
    profile &&
    JSON.stringify(path ?? []) ===
      JSON.stringify(displayedGraph?.breadcrumbs?.at(-1)?.path ?? [])
  )
    for (const event of profile.events)
      inPlaceDecisions.set(
        `node-${event.index}`,
        (event.decisions ?? []).filter(({ action }) => action === "inplace"),
      );
  for (const view of nodeViews.values()) addInPlaceLinks(view);
}

function addInPlaceLinks(view) {
  if (!view.group || !view.node) return;
  view.group.querySelector(".node-inplace-links")?.remove();
  const decisions = inPlaceDecisions.get(view.id);
  if (!decisions?.length) return;
  const { node, initial, halfWidth, halfHeight, group } = view;
  const links = element("g", {
    class: "node-inplace-links",
    "aria-hidden": "true",
  });
  for (const { input, output } of decisions) {
    const inputIndex = node.inputs.indexOf(input);
    const outputIndex = node.outputs.indexOf(output);
    if (!input || !output || inputIndex < 0 || outputIndex < 0) continue;
    const x =
      initial.x +
      graphPortOffset(
        halfWidth * 2,
        inputIndex,
        node.inputs.length + (node.captures?.length ?? 0),
      );
    const outputX =
      initial.x +
      graphPortOffset(halfWidth * 2, outputIndex, node.outputs.length);
    links.append(
      element("path", {
        d: `M${x},${initial.y - halfHeight} C${x},${initial.y} ${outputX},${initial.y} ${outputX},${initial.y + halfHeight}`,
      }),
    );
  }
  group.insertBefore(links, group.querySelector("rect").nextSibling);
}

function setMetadataVisible(visible) {
  metadataVisible = visible;
  for (const label of unusedLabels)
    label.setAttribute("visibility", metadataVisible ? "visible" : "hidden");
  inspectMetadata();
  if (metadataVisible && !graphMetadata && hasModel && !replacementPending)
    requestMetadata();
}

function requestMetadata() {
  if (metadataPending) return;
  metadataStatus(true, "Analyzing metadata…");
  byId("metadata-content").hidden = !graphMetadata;
  requestAction("metadata", "Refresh metadata");
}

function setConstantAnalysis(graph) {
  const analysis = graph.constantAnalysis;
  graphConstantValues = analysis ? new Set(analysis.values) : undefined;
  graphConstantNodes = analysis ? new Set(analysis.nodes) : undefined;
  constantRevision++;
}

function inspectionScope(view) {
  if (!displayedGraph) return;
  const step = displayedGraph.breadcrumbs?.at(-1)?.path.at(-1);
  const kind = step
    ? "function" in step
      ? "Function"
      : "pipeline" in step
        ? "Model"
        : "Graph"
    : displayedGraph.pipeline
      ? "Pipeline"
      : "Model";
  return {
    graph: displayedGraph,
    kind,
    name: displayedGraph.name,
    irVersion: displayedGraph.irVersion,
    opsets: displayedGraph.opsets,
    inputs: displayedGraph.inputs,
    outputs: displayedGraph.outputs,
    initializers: displayedGraph.initializers,
    sparseInitializers: displayedGraph.sparseInitializers,
    encodedInitializers: displayedGraph.encodedInitializers,
    localFunctions: displayedGraph.localFunctions,
    constantRevision,
    constants: view
      ? [
          ...new Set(
            (view.node
              ? [...view.node.inputs, ...(view.node.captures ?? [])]
              : [view.port.name]
            )
              .map((name) => constantsByOutput.get(name))
              .filter(Boolean),
          ),
        ]
      : graphConstants,
  };
}

function inspect(view) {
  inspectedView = view;
  inspector.inspect(view, inspectionScope(view));
  inspectMetadata();
}

function updateSelection(activeId, forceInspect = false) {
  closeGraphContextMenu();
  for (const id of new Set([...renderedSelection, ...selected])) {
    const isSelected = selected.has(id);
    if (isSelected === renderedSelection.has(id)) continue;
    updateNodeSelection(nodeViews.get(id), isSelected);
  }
  renderedSelection = new Set(selected);
  const view = nodeViews.get(activeId ?? [...selected].at(-1));
  if (forceInspect || view !== inspectedView) inspect(view);
  fusionPanel.selectionChanged();
}

function updateNodeSelection({ group, node, subgraphs }, isSelected) {
  if (!group) return;
  group.classList.toggle("selected", isSelected);
  if (subgraphs?.length)
    group.setAttribute(
      "aria-label",
      `${isSelected ? "Selected " : ""}${node.opType}: ${node.name}`,
    );
  else group.setAttribute("aria-pressed", String(isSelected));
}

function registerNode(id, view) {
  view.id = id;
  view.initial = { ...view.position };
  view.searchTerms = view.node
    ? [view.node.name.toLowerCase(), view.node.opType.toLowerCase()]
    : [];
  nodeViews.set(id, view);
  viewsByPosition.set(view.position, view);
  if (!virtualized) mountNode(view);
}

function mountNode(view) {
  const { id } = view;
  view.group = view.create(view.initial);
  const { group } = view;
  group.setAttribute("tabindex", "0");
  group.setAttribute("role", view.subgraphs?.length ? "group" : "button");
  if (!view.subgraphs?.length) group.setAttribute("aria-pressed", "false");
  group.setAttribute("data-id", id);
  updateNodeSelection(view, selected.has(id));
  group.setAttribute(
    "transform",
    `translate(${view.position.x - view.initial.x} ${view.position.y - view.initial.y})`,
  );
  group.addEventListener("click", (event) => {
    if (event.detail === 0) {
      selectNode(id, event.ctrlKey || event.metaKey || event.shiftKey);
    }
  });
  group.addEventListener("contextmenu", (event) => {
    if (!view.node || svg.getAttribute("aria-busy") === "true") return;
    if (!selected.has(id)) selectNode(id, false);
    if (!fusionPanel.canOpenSelectionPattern()) return;
    event.preventDefault();
    event.stopPropagation();
    endGesture();
    showGraphContextMenu(event, id);
  });
  group.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectNode(id, event.ctrlKey || event.metaKey || event.shiftKey);
    }
  });
  addUnusedLabel(view, nodeMetadata.get(id)?.unusedOutputs);
  addInPlaceLinks(view);
}

function selectNode(id, additive) {
  endGesture();
  selectConnection(undefined);
  if (additive && selected.has(id)) {
    selected.delete(id);
  } else {
    if (!additive && !selected.has(id)) selected.clear();
    selected.add(id);
  }
  updateSelection(selected.has(id) ? id : undefined);
}

function updateConnection(connection) {
  if (selectedConnection === connection) updateConnectionHighlight();
  if (!connection.group) return;
  const { path, hit, text, information } = connection;
  const { x, y } = connectionLabelPosition(connection);
  const multiline =
    connection.nameLines?.length > 1 || connection.informationLines?.length > 1;
  const labelX = multiline ? x - connection.labelWidth / 2 : x;
  const data = connectionPath(connection);
  path.setAttribute("d", data);
  hit.setAttribute("d", data);
  let baseline = y - (connection.labelHeight ?? 28) / 2 + 10;
  for (const [label, lines] of [
    [text, connection.nameLines ?? [connection.name]],
    [
      information,
      connection.informationLines ?? [tensorDescription(connection.name)],
    ],
  ]) {
    label.setAttribute("x", labelX);
    label.setAttribute("y", baseline);
    label.setAttribute("text-anchor", multiline ? "start" : "middle");
    const value = label === information ? label.querySelector("tspan") : label;
    if (
      value.children.length !== lines.length ||
      lines.some((line, index) => value.children[index].textContent !== line)
    )
      value.replaceChildren(
        ...lines.map((line, index) =>
          element("tspan", { x: labelX, dy: index ? 14 : 0 }, line),
        ),
      );
    for (const line of value.children) line.setAttribute("x", labelX);
    baseline += lines.length * 14;
  }
}

function selectConnection(connection) {
  if (selectedConnection === connection) return;
  selectedConnection?.group?.setAttribute("aria-pressed", "false");
  selectedConnection = connection;
  connection?.group?.setAttribute("aria-pressed", "true");
  updateConnectionHighlight();
}

function updateConnectionHighlight() {
  let highlight = byId("connection-highlight");
  if (!selectedConnection) {
    highlight?.remove();
    return;
  }
  if (!highlight) {
    highlight = element("g", {
      id: "connection-highlight",
      "aria-hidden": "true",
    });
    svg.append(highlight);
  }
  const { from, to } = selectedConnection;
  const tag = connectionTag(selectedConnection);
  highlight.replaceChildren(
    element("path", {
      class: `selected-edge${tag ? ` edge-${tag}` : ""}`,
      d: connectionPath(selectedConnection),
    }),
    ...[...new Set([from, to])].map((position) => {
      const { halfWidth, halfHeight } = viewsByPosition.get(position);
      return element("rect", {
        class: "connected-node",
        x: position.x - halfWidth - 3,
        y: position.y - halfHeight - 3,
        width: halfWidth * 2 + 6,
        height: halfHeight * 2 + 6,
        rx: 12,
      });
    }),
  );
}

function findConnectionAt(point, candidates, viewport) {
  const [, , width] = svg.getAttribute("viewBox").split(" ").map(Number);
  const tolerance = (10 * width) / viewport.width;
  let closest;
  let distance = tolerance;
  for (const connection of candidates) {
    if (
      point.x < connection.left - tolerance ||
      point.x > connection.right + tolerance ||
      point.y < connection.top - tolerance ||
      point.y > connection.bottom + tolerance
    )
      continue;
    const points = flattenGraphPath(
      connectionPoints(connection),
      !!connection.route,
      tolerance / 8,
    );
    for (let index = 1; index < points.length; index++) {
      const next = graphPointDistance(point, points[index - 1], points[index]);
      if (next < distance) {
        closest = connection;
        distance = next;
      }
    }
  }
  return closest;
}

function setVisible(view, group, visible) {
  if (virtualized) visible &&= !overviewVisible;
  if (view.visible === visible) return;
  view.visible = visible;
  if (virtualized) {
    if (visible) {
      if (!view.group) {
        if (view.node || view.port) mountNode(view);
        else view.create();
      }
      if (!view.group.parentNode)
        byId(view.node || view.port ? "nodes" : "edges").append(view.group);
    } else {
      view.group?.remove();
    }
    return;
  }
  group.setAttribute("display", visible ? "inline" : "none");
}

function intersectsCamera(left, top, right, bottom) {
  return (
    !camera ||
    (right >= camera.x - 240 &&
      left <= camera.x + camera.width + 240 &&
      bottom >= camera.y - 80 &&
      top <= camera.y + camera.height + 80)
  );
}

function updateNodeVisibility(view) {
  const { position, halfWidth, halfHeight } = view;
  setVisible(
    view,
    view.group,
    intersectsCamera(
      position.x - halfWidth,
      position.y - halfHeight,
      position.x + halfWidth,
      position.y + halfHeight,
    ),
  );
}

function updateConnectionVisibility(connection) {
  const points = connectionPoints(connection);
  let left = Infinity,
    top = Infinity,
    right = -Infinity,
    bottom = -Infinity;
  for (const { x, y } of points) {
    left = Math.min(left, x);
    top = Math.min(top, y);
    right = Math.max(right, x);
    bottom = Math.max(bottom, y);
  }
  Object.assign(connection, { left, top, right, bottom });
  const label = connectionLabelBounds(connection);
  const visible = intersectsCamera(
    Math.min(left, label.left),
    Math.min(top, label.top),
    Math.max(right, label.right),
    Math.max(bottom, label.bottom),
  );
  const labelsVisible =
    !virtualized ||
    intersectsCamera(label.left, label.top, label.right, label.bottom);
  if (virtualized && !overviewVisible && visible && !labelsVisible)
    crossingConnections.add(connection);
  else crossingConnections.delete(connection);
  setVisible(connection, connection.group, visible && labelsVisible);
}

function drawTaggedConnections(id, connections) {
  const groups = new Map([
    ["", []],
    ["weight", []],
    ["shape", []],
  ]);
  const arrows = [];
  for (const connection of connections) {
    const points = connectionPoints(connection);
    groups
      .get(connectionTag(connection))
      .push(connectionPath(connection, points));
    arrows.push(connectionArrow(connection, points));
  }
  for (const [tag, segments] of groups) {
    const path = byId(tag ? `${id}-${tag}` : id);
    const data = segments.join(" ");
    if (path.getAttribute("d") !== data) path.setAttribute("d", data);
  }
  const path = byId(`${id}-arrows`);
  const data = arrows.join(" ");
  if (path.getAttribute("d") !== data) path.setAttribute("d", data);
}

function drawCrossingConnections() {
  const normal = [];
  const released = [];
  for (const connection of crossingConnections)
    (releasedValues.has(connection.name) ? released : normal).push(connection);
  drawTaggedConnections("crossing-edges", normal);
  drawTaggedConnections("released-crossing-edges", released);
}

function moveNodes(origins, dx, dy) {
  const affected = new Set();
  for (const [id, origin] of origins) {
    const view = nodeViews.get(id);
    if (
      view.position.x === origin.x + dx &&
      view.position.y === origin.y + dy
    ) {
      continue;
    }
    view.position.x = origin.x + dx;
    view.position.y = origin.y + dy;
    view.group?.setAttribute(
      "transform",
      `translate(${view.position.x - view.initial.x} ${view.position.y - view.initial.y})`,
    );
    updateNodeVisibility(view);
    for (const connection of connectionsByPosition.get(view.position) ?? []) {
      affected.add(connection);
    }
  }
  for (const connection of affected) {
    updateConnection(connection);
    updateConnectionVisibility(connection);
  }
  if (origins.size) overviewDirty = true;
  layerBlocks.update();
  if (virtualized) drawCrossingConnections();
}

function endGesture(cancel = false) {
  closeGraphSwitcher();
  setZoomAreaMode(false);
  if (!gesture) return;
  const previous = gesture;
  gesture = undefined;
  previous.rectangle?.remove();
  svg.classList.remove("dragging", "selecting");
  if (previous.panOrigin) {
    if (cancel) {
      pan = previous.panOrigin;
      fit();
    } else if (!previous.moved) {
      selectConnection(undefined);
      selected.clear();
      updateSelection();
    }
  } else if (cancel) {
    if (previous.origins) {
      moveNodes(previous.origins, 0, 0);
    } else if (!previous.zoomArea) {
      selected = previous.originalSelected;
      updateSelection();
    }
  }
  if (svg.hasPointerCapture(previous.pointerId)) {
    svg.releasePointerCapture(previous.pointerId);
  }
}

function graphPoint(event, viewport) {
  if (!viewport.width || !viewport.height) return;
  if (panFrame !== undefined) fit();
  const [x, y, width, height] = svg
    .getAttribute("viewBox")
    .split(" ")
    .map(Number);
  return {
    x: x + ((event.clientX - viewport.left) * width) / viewport.width,
    y: y + ((event.clientY - viewport.top) * height) / viewport.height,
  };
}

function moveGesture(event) {
  if (!gesture || gesture.pointerId !== event.pointerId) return;
  gesture.viewport ??= byId("canvas").getBoundingClientRect();
  if (
    !gesture.moved &&
    Math.hypot(
      event.clientX - gesture.clientX,
      event.clientY - gesture.clientY,
    ) < 3
  ) {
    return;
  }
  if (gesture.panOrigin) {
    gesture.moved = true;
    pan = {
      x:
        gesture.panOrigin.x -
        (event.clientX - gesture.clientX) * gesture.scaleX,
      y:
        gesture.panOrigin.y -
        (event.clientY - gesture.clientY) * gesture.scaleY,
    };
    if (virtualized) schedulePan();
    else fit();
    return;
  }
  const point = graphPoint(event, gesture.viewport);
  if (!point) {
    endGesture(true);
    return;
  }
  gesture.moved = true;
  gesture.end = point;
  const dx = point.x - gesture.start.x;
  const dy = point.y - gesture.start.y;
  if (gesture.origins) {
    moveNodes(gesture.origins, dx, dy);
  } else {
    const x = Math.min(point.x, gesture.start.x);
    const y = Math.min(point.y, gesture.start.y);
    const width = Math.abs(dx);
    const height = Math.abs(dy);
    for (const [key, value] of Object.entries({ x, y, width, height })) {
      gesture.rectangle.setAttribute(key, value);
    }
    if (gesture.zoomArea) return;
    selected = new Set(gesture.baseSelected);
    for (const [id, { position, halfWidth, halfHeight }] of nodeViews) {
      if (
        position.x + halfWidth >= x &&
        position.x - halfWidth <= x + width &&
        position.y + halfHeight >= y &&
        position.y - halfHeight <= y + height
      ) {
        selected.add(id);
      }
    }
    updateSelection();
  }
}

function reframe() {
  let x = layoutBounds.x;
  let y = layoutBounds.y;
  let right = layoutBounds.x + layoutBounds.width;
  let bottom = layoutBounds.y + layoutBounds.height;
  for (const { position, halfWidth, halfHeight } of nodeViews.values()) {
    x = Math.min(x, position.x - halfWidth - 20);
    y = Math.min(y, position.y - halfHeight - 20);
    right = Math.max(right, position.x + halfWidth + 20);
    bottom = Math.max(bottom, position.y + halfHeight + 20);
  }
  for (const connection of connections) {
    if (connection.labelWidth !== undefined) {
      const label = connectionLabelBounds(connection);
      x = Math.min(x, label.left - 8);
      y = Math.min(y, label.top - 8);
      right = Math.max(right, label.right + 8);
      bottom = Math.max(bottom, label.bottom + 8);
    }
    if (!connection.route) continue;
    for (const point of connectionPoints(connection)) {
      x = Math.min(x, point.x - 20);
      y = Math.min(y, point.y - 20);
      right = Math.max(right, point.x + 20);
      bottom = Math.max(bottom, point.y + 20);
    }
  }
  bounds = { x, y, width: right - x, height: bottom - y };
}

function fit() {
  if (panFrame !== undefined) {
    window.cancelAnimationFrame(panFrame);
    panFrame = undefined;
  }
  const viewport = byId("canvas").getBoundingClientRect();
  if (viewport.width === 0 || viewport.height === 0) return;
  if (readablePending) {
    readableZoom();
    return;
  }
  const scale =
    Math.max(bounds.width / viewport.width, bounds.height / viewport.height) /
    zoom;
  const width = viewport.width * scale;
  const height = viewport.height * scale;
  camera = {
    x: bounds.x + (bounds.width - width) / 2 + pan.x,
    y: bounds.y + (bounds.height - height) / 2 + pan.y,
    width,
    height,
  };
  svg.classList.toggle("overview", scale > 2);
  // A non-scaling outline can otherwise cover the fill of a distant node.
  svg.classList.toggle("distant", scale > 20);
  overviewVisible = virtualized && scale > 2;
  byId("graph-overview").setAttribute(
    "display",
    overviewVisible ? "inline" : "none",
  );
  if (overviewVisible && overviewDirty) drawOverview();
  for (const view of nodeViews.values()) updateNodeVisibility(view);
  for (const connection of connections) updateConnectionVisibility(connection);
  drawCrossingConnections();
  svg.setAttribute("viewBox", `${camera.x} ${camera.y} ${width} ${height}`);
}

function schedulePan() {
  if (panFrame !== undefined) return;
  panFrame = window.requestAnimationFrame(() => {
    panFrame = undefined;
    fit();
  });
}

function setZoomAreaMode(active) {
  zoomAreaMode = active;
  byId("zoom-area").setAttribute("aria-pressed", String(active));
  svg.classList.toggle("zoom-area", active);
}

function connectionPoints({
  from,
  to,
  fromHeight,
  toHeight,
  fromOffset = 0,
  toOffset = 0,
  route,
}) {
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

function connectionLabelPosition(connection) {
  const routePoints = connectionPoints(connection);
  const geometry = JSON.stringify([!!connection.route, routePoints]);
  if (connection.labelPathGeometry !== geometry) {
    connection.labelPathPoints = flattenGraphPath(
      routePoints,
      !!connection.route,
    );
    connection.labelPathGeometry = geometry;
  }
  const points = connection.labelPathPoints;
  let length = 0;
  for (let i = 1; i < points.length; i++)
    length += Math.hypot(
      points[i].x - points[i - 1].x,
      points[i].y - points[i - 1].y,
    );
  let remaining = length * (connection.labelFraction ?? 0.5);
  for (let i = 1; i < points.length; i++) {
    const start = points[i - 1],
      end = points[i];
    const segment = Math.hypot(end.x - start.x, end.y - start.y);
    if (remaining <= segment && segment) {
      const fraction = remaining / segment;
      return {
        x:
          start.x +
          (end.x - start.x) * fraction +
          (connection.labelOffset ?? 0),
        y: start.y + (end.y - start.y) * fraction,
      };
    }
    remaining -= segment;
  }
  return {
    x: points[0].x + (connection.labelOffset ?? 0),
    y: points[0].y,
  };
}

function connectionLabelBounds(connection) {
  const { x, y } = connectionLabelPosition(connection);
  const halfWidth = (connection.labelWidth ?? 216) / 2 + 4;
  const halfHeight = (connection.labelHeight ?? 28) / 2 + 4;
  return {
    left: x - halfWidth,
    top: y - halfHeight,
    right: x + halfWidth,
    bottom: y + halfHeight,
  };
}

function wrapConnectionLabel(text, context) {
  if (context.measureText(text).width <= 216) return [text];
  const lines = [];
  let line = "";
  for (const word of text.match(/\S+\s*/gu) ?? []) {
    if (line && context.measureText((line + word).trimEnd()).width > 216) {
      lines.push(line.trimEnd());
      line = "";
    }
    line += word;
  }
  lines.push(line.trimEnd());
  return lines;
}

function arrangeConnectionLabels() {
  const context = document.createElement("canvas").getContext("2d");
  context.font = `10px ${getComputedStyle(svg).fontFamily}`;
  const entries = connections.map((connection) => {
    connection.labelFraction = 0.5;
    connection.labelOffset = 0;
    connection.nameLines = wrapConnectionLabel(connection.name, context);
    connection.informationLines = wrapConnectionLabel(
      tensorDescription(connection.name),
      context,
    );
    const lines = [...connection.nameLines, ...connection.informationLines];
    connection.labelWidth = Math.max(
      ...lines.map((line) => context.measureText(line).width),
    );
    connection.labelHeight = lines.length * 14;
    return {
      connection,
      bounds: connectionLabelBounds(connection),
      placed: false,
    };
  });
  const labels = graphSpatialIndex(entries);
  const nodeBoxes = [...nodeViews.values()].map(
    ({ position, halfWidth, halfHeight }) => ({
      bounds: {
        left: position.x - halfWidth,
        top: position.y - halfHeight,
        right: position.x + halfWidth,
        bottom: position.y + halfHeight,
      },
    }),
  );
  const nodes = graphSpatialIndex(nodeBoxes);
  const bands = new Map();
  const bandHeight = 128;
  const eachBand = (box, visit) => {
    const first = Math.floor(box.top / bandHeight);
    const last = Math.floor(box.bottom / bandHeight);
    for (let band = first; band <= last; band++) visit(band);
  };
  const occupy = (box) =>
    eachBand(box, (band) => {
      const extent = bands.get(band);
      if (extent) {
        extent.left = Math.min(extent.left, box.left);
        extent.right = Math.max(extent.right, box.right);
      } else bands.set(band, { left: box.left, right: box.right });
    });
  for (const { bounds } of nodeBoxes) occupy(bounds);
  for (const entry of entries) {
    const { connection } = entry;
    const budget = { remaining: 256 };
    let placed = false;
    for (const fraction of [0.5, 0.25, 0.75, 0.125, 0.875]) {
      if (budget.remaining <= 0) break;
      connection.labelFraction = fraction;
      const candidates = [0];
      const seen = new Set(candidates);
      for (
        let attempt = 0;
        attempt < 4 && candidates.length && budget.remaining > 0;
        attempt++
      ) {
        candidates.sort((a, b) => Math.abs(a) - Math.abs(b) || a - b);
        const offset = candidates.shift();
        connection.labelOffset = offset;
        const bounds = connectionLabelBounds(connection);
        const blocker =
          labels.find(bounds, (other) => other.placed, budget) ??
          nodes.find(bounds, () => true, budget);
        if (!blocker) {
          entry.bounds = bounds;
          placed = true;
          break;
        }
        if (!blocker.bounds) break;
        for (const next of [
          offset + blocker.bounds.left - bounds.right - 1,
          offset + blocker.bounds.right - bounds.left + 1,
        ]) {
          if (!seen.has(next)) {
            seen.add(next);
            candidates.push(next);
          }
        }
      }
      if (placed) break;
    }
    if (!placed) {
      connection.labelFraction = 0.5;
      connection.labelOffset = 0;
      const original = connectionLabelBounds(connection);
      let left = Infinity;
      let right = -Infinity;
      // Conservative row extents provide a clear fallback when the search budget is spent.
      eachBand(original, (band) => {
        const extent = bands.get(band);
        if (extent) {
          left = Math.min(left, extent.left);
          right = Math.max(right, extent.right);
        }
      });
      if (
        left !== Infinity &&
        original.right >= left &&
        original.left <= right
      ) {
        const before = left - original.right - 1;
        const after = right - original.left + 1;
        connection.labelOffset =
          Math.abs(before) <= Math.abs(after) ? before : after;
      }
      entry.bounds = connectionLabelBounds(connection);
    }
    occupy(entry.bounds);
    entry.placed = true;
    labels.update(entry);
    updateConnection(connection);
    if (camera) updateConnectionVisibility(connection);
  }
  if (camera && virtualized) drawCrossingConnections();
}

function connectionArrow(connection, points) {
  const end = points.at(-1);
  let dx = 0;
  let dy = end.y - points[0].y;
  if (connection.route || !dy) {
    for (let index = points.length - 2; index >= 0; index--) {
      dx = end.x - points[index].x;
      dy = end.y - points[index].y;
      if (dx || dy) break;
    }
  }
  const length = Math.hypot(dx, dy);
  if (!length) return "";
  const size = connectionTag(connection) === "weight" ? 18 : 9;
  const x = end.x - (dx / length) * size;
  const y = end.y - (dy / length) * size;
  const halfX = (dy / length) * size * 0.5;
  const halfY = (dx / length) * size * 0.5;
  return `M${end.x},${end.y} L${x + halfX},${y - halfY} L${x - halfX},${y + halfY}Z`;
}

function connectionPath(connection, points = connectionPoints(connection)) {
  if (connection.route) {
    let path = `M${points[0].x},${points[0].y}`;
    for (const segment of graphPathSegments(points, true)) {
      const end = segment.at(-1);
      if (segment.length === 2) path += ` L${end.x},${end.y}`;
      else {
        const control = segment[1];
        path += ` Q${control.x},${control.y} ${end.x},${end.y}`;
      }
    }
    return path;
  }
  const [start, end] = points;
  const middle = (start.y + end.y) / 2;
  return `M${start.x},${start.y} C${start.x},${middle} ${end.x},${middle} ${end.x},${end.y}`;
}

function drawOverview() {
  drawTaggedConnections("overview-edges", connections);
  const batches = {
    port: [],
    "graph-node": [],
    "compute-heavy": [],
    "custom-domain": [],
  };
  for (const {
    position,
    halfWidth,
    halfHeight,
    overviewCategory,
  } of nodeViews.values())
    batches[overviewCategory ?? "port"].push(
      `M${position.x - halfWidth},${position.y - halfHeight}h${halfWidth * 2}v${halfHeight * 2}h${-halfWidth * 2}Z`,
    );
  for (const path of byId("overview-nodes").children)
    path.setAttribute("d", batches[path.dataset.category].join(" "));
  const labels = byId("overview-labels");
  labels.replaceChildren();
  for (const {
    node,
    position,
    halfHeight,
    typeFontSize,
  } of nodeViews.values()) {
    if (!node) continue;
    const text = label(
      labels,
      position.x,
      position.y - halfHeight + 44,
      node.opType,
      "operator-label",
    );
    text.style.fontSize = `${typeFontSize}px`;
  }
  overviewDirty = false;
}

function resetZoom() {
  endGesture();
  reframe();
  zoom = 1;
  pan = { x: 0, y: 0 };
  fit();
}

function zoomToArea({ start, end, viewport, moved }) {
  if (!moved || !end) return;
  const width = Math.abs(end.x - start.x);
  const height = Math.abs(end.y - start.y);
  if (
    (width * viewport.width) / camera.width < 3 ||
    (height * viewport.height) / camera.height < 3
  )
    return;
  zoom = Math.max(
    0.25,
    Math.max(bounds.width / viewport.width, bounds.height / viewport.height) /
      Math.max(width / viewport.width, height / viewport.height),
  );
  pan = {
    x: (start.x + end.x) / 2 - bounds.x - bounds.width / 2,
    y: (start.y + end.y) / 2 - bounds.y - bounds.height / 2,
  };
  fit();
}

function changeZoom(factor, anchor) {
  endGesture();
  const previousZoom = zoom;
  zoom = Math.max(0.25, zoom * factor);
  if (anchor && camera) {
    const ratio = 1 - previousZoom / zoom;
    pan.x += (anchor.x - camera.x - camera.width / 2) * ratio;
    pan.y += (anchor.y - camera.y - camera.height / 2) * ratio;
  }
  fit();
}

function readableZoom() {
  if (!hasModel) return;
  const viewport = byId("canvas").getBoundingClientRect();
  if (!viewport.width || !viewport.height) {
    readablePending = true;
    return;
  }
  readablePending = false;
  endGesture();
  zoom = Math.max(
    bounds.width / viewport.width,
    bounds.height / viewport.height,
  );
  const position = inspectedView?.position ?? {
    x: bounds.x + bounds.width / 2 + pan.x,
    y: bounds.y + bounds.height / 2 + pan.y,
  };
  pan = {
    x: position.x - bounds.x - bounds.width / 2,
    y: position.y - bounds.y - bounds.height / 2,
  };
  fit();
}

function goToBoundary(bottom) {
  if (!hasModel) return;
  const viewport = byId("canvas").getBoundingClientRect();
  if (!viewport.width || !viewport.height) return;
  endGesture();
  const scale = readablePending
    ? 1
    : Math.max(bounds.width / viewport.width, bounds.height / viewport.height) /
      zoom;
  readablePending = false;
  const width = viewport.width * scale;
  const height = viewport.height * scale;
  reframe();
  zoom = Math.max(bounds.width / width, bounds.height / height);
  pan = {
    x: 0,
    y: (bottom ? 1 : -1) * Math.max(0, (bounds.height - height) / 2),
  };
  fit();
}

function matchingNodes() {
  const query = byId("node-search").value.trim().toLowerCase();
  if (query !== searchQuery) {
    searchQuery = query;
    searchMatches = query
      ? [...nodeViews.values()].filter(({ searchTerms }) =>
          searchTerms.some((term) => term.includes(query)),
        )
      : [];
  }
  return searchMatches;
}

function selectSearchMatch(view, index, count) {
  byId("node-search-suggestions").hidden = true;
  selected = new Set([view.id]);
  updateSelection(view.id);
  readableZoom();
  byId("node-search-result").textContent = `${index + 1} / ${count}`;
}

function suggestNodes() {
  const matches = matchingNodes();
  const suggestions = byId("node-search-suggestions");
  suggestions.replaceChildren();
  suggestions.hidden = !matches.length;
  byId("node-search-result").textContent = !byId("node-search").value.trim()
    ? ""
    : matches.length
      ? `${matches.length} matching nodes${matches.length > 20 ? " (first 20 shown)" : ""}`
      : "No matching node";
  matches.slice(0, 20).forEach((view, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${view.node.name || "(unnamed)"} — ${view.node.opType}`;
    button.addEventListener("click", () =>
      selectSearchMatch(view, index, matches.length),
    );
    item.append(button);
    suggestions.append(item);
  });
}

function findNode(event) {
  event.preventDefault();
  const matches = matchingNodes();
  if (!matches.length) {
    byId("node-search-result").textContent = byId("node-search").value.trim()
      ? "No matching node"
      : "Enter a name or operator";
    return;
  }
  const index = (matches.indexOf(inspectedView) + 1) % matches.length;
  selectSearchMatch(matches[index], index, matches.length);
}

function navigateGraph(path, nodeIndex) {
  if (byId("shorten-dimensions").getAttribute("aria-busy") === "true") return;
  graphSwitcherScope();
  graphSwitcherTarget = JSON.stringify(path);
  tensorStatisticsPanel.reset();
  tensorListPanel.setBusy(true);
  endGesture();
  byId("navigation-status").textContent = "Opening graph…";
  svg.setAttribute("aria-busy", "true");
  updateDimensionEnabled();
  fit();
  requestAction("navigate", "Navigate graph", {
    path,
    ...(nodeIndex === undefined ? {} : { nodeIndex }),
  });
}

function render(graph, metadata) {
  const currentPath = JSON.stringify(graph.breadcrumbs?.at(-1)?.path);
  if (graphSwitcherTarget === undefined || graphSwitcherTarget !== currentPath)
    graphSwitcherScopes.clear();
  graphSwitcherTarget = undefined;
  graphConstants = [];
  constantsByOutput = new Map();
  const operators = [];
  for (const node of graph.nodes) {
    if (
      node.opType === "Constant" &&
      (!node.domain || node.domain === "ai.onnx") &&
      !node.function &&
      !node.pipelineModel
    ) {
      graphConstants.push(node);
      for (const output of node.outputs) constantsByOutput.set(output, node);
    } else operators.push(node);
  }
  graph = { ...graph, nodes: operators };
  byId("model-error").hidden = true;
  hasModel = true;
  byId("go-top").disabled = false;
  byId("go-bottom").disabled = false;
  searchQuery = undefined;
  searchMatches = [];
  byId("node-search-result").textContent = "";
  byId("node-search-suggestions").replaceChildren();
  byId("node-search-suggestions").hidden = true;
  if (!replacementPending) setLoading(false);
  endGesture();
  refreshStatus(false);
  verificationStatus(false);
  svg.setAttribute("aria-busy", "false");
  dimensionStatus(false);
  byId("navigation-status").textContent = "";
  const breadcrumbs = graph.breadcrumbs ?? [];
  const navigation = graph.pipelineStages?.length
    ? [breadcrumbs[0], ...graph.pipelineStages, ...breadcrumbs.slice(2)]
    : breadcrumbs;
  const inlineNavigation =
    navigation.length > 4 ? breadcrumbs.slice(-1) : navigation;
  byId("graph-navigation").hidden = false;
  byId("graph-navigation").replaceChildren(
    ...inlineNavigation.map((crumb) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "icon-button";
      button.textContent = crumb.name;
      button.title = crumb.name;
      if (JSON.stringify(crumb.path) === currentPath) {
        button.disabled = replacementPending;
        button.setAttribute("aria-current", "page");
        button.setAttribute("aria-haspopup", "menu");
        button.setAttribute("aria-controls", "graph-switcher");
        button.setAttribute("aria-expanded", "false");
        button.addEventListener("click", () => showGraphSwitcher(button));
        button.addEventListener("keydown", (event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            event.stopPropagation();
            showGraphSwitcher(button, event.key === "ArrowUp");
          }
        });
      } else {
        button.addEventListener("click", () => navigateGraph(crumb.path));
      }
      return button;
    }),
  );
  inspector.reset();
  inspectedView = undefined;
  tensorLabels = [];
  nodeViews = new Map();
  viewsByPosition = new WeakMap();
  selectConnection(undefined);
  selected = new Set();
  renderedSelection = new Set();
  connectionsByPosition = new Map();
  connections = [];
  camera = undefined;
  virtualized =
    graph.nodes.length + graph.inputs.length + graph.outputs.length >= 250;
  overviewVisible = false;
  overviewDirty = true;
  crossingConnections = new Set();
  readablePending = false;
  byId("graph-overview").setAttribute("display", "none");
  for (const id of [
    "overview-edges",
    "overview-edges-weight",
    "overview-edges-shape",
    "overview-edges-arrows",
  ])
    byId(id).removeAttribute("d");
  for (const path of byId("overview-nodes").children) path.removeAttribute("d");
  byId("overview-labels").replaceChildren();
  graphMetadata = undefined;
  nodeMetadata = new Map();
  valueMetadata = new Map();
  graphValueTags = new Map(
    (graph.valueTags ?? []).map(({ name, tag }) => [name, tag]),
  );
  setConstantAnalysis(graph);
  connectionsByName = new Map();
  releasedValues = new Set();
  unusedLabels = [];
  metadataPanel.reset();
  metadataStatus(false);
  const unit =
    graph.pipeline && graph.breadcrumbs.length === 1 ? "model" : "node";
  byId("graph-summary").textContent =
    `${graph.nodes.length} ${unit}${graph.nodes.length === 1 ? "" : "s"}`;
  byId("initializer-count").textContent =
    `${graph.initializerCount} initializer${graph.initializerCount === 1 ? "" : "s"}`;

  const edges = byId("edges");
  const nodes = byId("nodes");
  edges.replaceChildren();
  nodes.replaceChildren();
  const sizes = operatorSizes(graph.nodes);
  const layout = sugiyamaLayout(graph, sizes);
  const { producers, positions } = layout;
  const outputOffset = (producer, name) =>
    layout.outputOffsets.get(producer)?.get(name) ?? 0;
  bounds = layout.bounds;
  layoutBounds = bounds;
  const addPort = (name, index, output) => {
    const position = (
      output ? layout.outputPositions : layout.inputPositions
    ).get(name);
    const create = (position) => {
      const group = element("g", {
        class: `port${output ? " output" : ""}`,
        "aria-label": `${output ? "Output" : "Input"}: ${name}`,
      });
      group.append(
        element("title", {}, name),
        element("rect", {
          x: position.x - 60,
          y: position.y - 26,
          width: 120,
          height: 52,
          rx: 9,
        }),
      );
      label(
        group,
        position.x,
        position.y - 3,
        shortName(name, 16),
        "port-name",
      );
      tensorLabel(group, position.x, position.y + 15, name, 18);
      return group;
    };
    const id = `${output ? "output" : "input"}-${index}`;
    registerNode(id, {
      port: { name, output },
      create,
      position,
      halfWidth: 60,
      halfHeight: 26,
    });
    if (!virtualized) nodes.append(nodeViews.get(id).group);
    return position;
  };
  const inputPositions = new Map(
    graph.inputs.map((name, index) => [name, addPort(name, index, false)]),
  );
  const connect = (
    from,
    to,
    name,
    fromHeight,
    toHeight,
    points,
    fromOffset = 0,
    toOffset = 0,
  ) => {
    if (!from || !to) return;
    const connection = {
      from,
      to,
      nextEndpoint: from,
      name,
      fromHeight,
      toHeight,
      fromOffset,
      toOffset,
      route: points?.length
        ? { points, from: { ...from }, to: { ...to } }
        : undefined,
      create() {
        const group = element("g", {
          class: "connection",
          role: "button",
          tabindex: "0",
          "aria-label": `Connection: ${name}`,
          "aria-pressed": String(selectedConnection === connection),
        });
        const hit = element("path", { class: "edge-hit" });
        const path = element("path", { class: "edge" });
        const title = element(
          "title",
          {},
          `${name}: ${tensorDescription(name)}`,
        );
        group.append(title, hit, path);
        group.addEventListener("pointerdown", (event) => {
          if (
            event.button !== 0 ||
            zoomAreaMode ||
            event.altKey ||
            svg.getAttribute("aria-busy") === "true"
          )
            return;
          event.preventDefault();
          event.stopPropagation();
          endGesture();
          selectConnection(connection);
          group.focus({ preventScroll: true });
        });
        group.addEventListener("click", (event) => {
          if (event.detail === 0 && !zoomAreaMode && !event.altKey)
            selectConnection(connection);
        });
        group.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectConnection(connection);
          }
        });
        const text = label(group, 0, 0, "", "tensor-label");
        text.setAttribute("aria-label", name);
        const information = tensorLabel(group, 0, 0, name, 68);
        Object.assign(connection, {
          group,
          from,
          to,
          fromHeight,
          toHeight,
          path,
          hit,
          title,
          text,
          information,
        });
        updateConnection(connection);
        markConnectionTag(connection);
        markReleased(connection, releasedValues.has(name));
      },
    };
    if (!virtualized) {
      connection.create();
      edges.append(connection.group);
    }
    connections.push(connection);
    if (!connectionsByName.has(name)) connectionsByName.set(name, []);
    connectionsByName.get(name).push(connection);
    for (const position of new Set([from, to])) {
      if (!connectionsByPosition.has(position)) {
        connectionsByPosition.set(position, new Set());
      }
      connectionsByPosition.get(position).add(connection);
    }
  };
  for (const node of graph.nodes) {
    const position = positions.get(node.id);
    const size = sizes.get(node.id);
    const { storedInputs } = size;
    const computeHeavy = /(MatMul|Gemm|Conv|Attention)/.test(node.opType);
    const customDomain = node.domain && node.domain !== "ai.onnx";
    const overviewCategory = customDomain
      ? "custom-domain"
      : computeHeavy
        ? "compute-heavy"
        : "graph-node";
    const create = (position) => {
      const top = position.y - size.height / 2;
      const group = element("g", {
        class: `graph-node${computeHeavy ? " compute-heavy" : ""}${customDomain ? " custom-domain" : ""}`,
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
      for (const [names, output] of [
        [[...node.inputs, ...(node.captures ?? [])], false],
        [node.outputs, true],
      ]) {
        names.forEach((name, index) => {
          const x =
            position.x + graphPortOffset(size.width, index, names.length);
          const y = output ? top + size.height : top;
          const port = element("path", {
            class: `node-port ${output ? "node-output" : "node-input"}`,
            "data-index": index,
            d: `M${x},${y} v${output ? 12 : -12}`,
          });
          if (name) port.append(element("title", {}, name));
          group.append(port);
        });
      }
      const typeLabel = label(
        group,
        position.x,
        top + 44,
        node.opType,
        "operator-label",
      );
      typeLabel.style.fontSize = `${size.typeFontSize}px`;
      const nameLabel = label(
        group,
        position.x + size.width / 2 - 12,
        top + 14,
        size.displayName,
        "operator-name",
        "end",
      );
      nameLabel.style.fontSize = "10px";
      nameLabel.setAttribute("aria-label", node.name);
      if (size.indexLabel) {
        const index = label(
          group,
          position.x - size.width / 2 + 8 + (storedInputs.length ? 26 : 0),
          top + 14,
          size.indexLabel,
          "operator-index",
          "start",
        );
        index.setAttribute(
          "aria-label",
          `Node position: ${node.id.slice(5)} (zero-based)`,
        );
      }
      if (storedInputs.length) {
        const link = element("g", {
          class: "node-statistics-link",
          role: "button",
          tabindex: "0",
          "aria-label": `Inspect stored tensors for ${node.opType}: ${node.name}`,
        });
        const x = position.x - size.width / 2 + 8;
        const y = top + 3;
        link.append(
          element("title", {}, "Browse tensors and weight statistics"),
          element("rect", { x, y, width: 20, height: 20, rx: 4 }),
        );
        const icon = byId("tensors-tab").querySelector("svg").cloneNode(true);
        icon.setAttribute("class", "node-statistics-icon");
        icon.setAttribute("x", String(x + 1));
        icon.setAttribute("y", String(y + 1));
        link.append(icon);
        link.setAttribute("aria-controls", "tensor-statistics-dialog");
        link.setAttribute("aria-haspopup", "dialog");
        bindGraphLink(link, () => openTensorStatistics(storedInputs));
        group.append(link);
      }
      const namedOutputs = node.outputs.filter(Boolean);
      if (namedOutputs.length) {
        const information = tensorLabel(
          group,
          position.x,
          top + 58 + size.parameterHeight,
          namedOutputs,
          26,
        );
        information.classList.add("node-tensor-info");
      }
      size.parameterRows.forEach((parameter) => {
        const text = label(
          group,
          position.x,
          top + parameter.y,
          "",
          `tensor-info node-parameter ${parameter.className}`,
        );
        text.append(parameterText(parameter));
        text.style.fontSize = `${Math.min(9, (10 * (size.width - 24)) / (parameter.textWidth || 1))}px`;
        text.setAttribute("aria-label", parameter.description);
        text.append(element("title", {}, parameter.description));
      });
      size.subgraphs.forEach((graph, index) => {
        const y = top + size.subgraphY + index * 20;
        const link = element("g", {
          class: "subgraph-link",
          role: "button",
          tabindex: "0",
          "aria-label": `Open ${graph.label}: ${graph.name}`,
        });
        link.append(
          element("title", {}, `${graph.name} (${graph.nodeCount} nodes)`),
          element("rect", {
            x: position.x - size.width / 2 + 3,
            y,
            width: size.width - 6,
            height: 19,
            rx: 4,
          }),
        );
        const icon = element("svg", {
          class: "subgraph-icon",
          x: position.x - size.width / 2 + 10,
          y: y + 2,
          width: 16,
          height: 16,
          viewBox: "0 0 24 24",
          "aria-hidden": "true",
        });
        icon.append(
          element("path", {
            d: "M7 12h3M10 5v14M10 5h5M10 19h5M1 9h6v6H1ZM15 2h7v6h-7ZM15 16h7v6h-7Z",
          }),
        );
        link.append(icon);
        const text = label(
          link,
          position.x - size.width / 2 + 32,
          y + 14,
          graph.label,
          "subgraph-label",
          "start",
        );
        text.style.fontSize = `${Math.min(10, (10 * (size.width - 68)) / (graph.textWidth || 1))}px`;
        label(
          link,
          position.x + size.width / 2 - 12,
          y + 14,
          ">",
          "subgraph-label",
          "end",
        );
        bindGraphLink(link, () => navigateGraph(graph.path));
        group.append(link);
      });
      return group;
    };
    registerNode(node.id, {
      node,
      create,
      position,
      halfWidth: size.width / 2,
      halfHeight: size.height / 2,
      overviewCategory,
      typeFontSize: size.typeFontSize,
      subgraphs: size.subgraphs,
      parameterRows: size.parameterRows,
    });
    if (!virtualized) nodes.append(nodeViews.get(node.id).group);
    const inputs = [...node.inputs, ...(node.captures ?? [])];
    inputs.forEach((input, index) => {
      if (!input) return;
      const producer = producers.get(input);
      connect(
        producer ? positions.get(producer) : inputPositions.get(input),
        position,
        input,
        producer ? sizes.get(producer).height / 2 : 26,
        size.height / 2,
        layout.portRoutes.get(node.id)?.[index],
        outputOffset(producer, input),
        graphPortOffset(size.width, index, inputs.length),
      );
    });
  }
  graph.outputs.forEach((name, index) => {
    const producer = producers.get(name);
    const from = producer ? positions.get(producer) : inputPositions.get(name);
    const to = addPort(name, index, true);
    const fromHeight = producer ? sizes.get(producer).height / 2 : 26;
    connect(
      from,
      to,
      name,
      fromHeight,
      26,
      layout.outputRoutes.get(name),
      outputOffset(producer, name),
    );
  });
  overviewDirty = true;
  layerBlocks.render(nodeViews.values());
  zoom = 1;
  pan = { x: 0, y: 0 };
  if (graph.nodes.length) selected.add(graph.nodes[0].id);
  updateTensorInformation(graph.tensors ?? [], false);
  updateSelection(undefined, true);
  if (virtualized) readableZoom();
  else fit();
  byId("refresh-positions").disabled = false;
  if (metadata) acceptMetadata(metadata);
  else if (metadataVisible) requestMetadata();
  symbolicDimensionRequest++;
  showSymbolicDimensions([]);
  requestSymbolicDimensions();
}

svg.addEventListener("pointerdown", (event) => {
  if (
    event.button !== 0 ||
    gesture ||
    !svg.hasAttribute("viewBox") ||
    svg.getAttribute("aria-busy") === "true"
  )
    return;
  const viewport = byId("canvas").getBoundingClientRect();
  const start = graphPoint(event, viewport);
  if (!start) return;
  const group = event.target.closest(".graph-node, .port");
  const additive = event.ctrlKey || event.metaKey || event.shiftKey;
  if (!zoomAreaMode && !event.altKey && !group && !additive) {
    const connection = findConnectionAt(start, connections, viewport);
    if (connection) {
      event.preventDefault();
      selectConnection(connection);
      svg.focus({ preventScroll: true });
      return;
    }
  }
  const originalSelected = new Set(selected);
  event.preventDefault();
  if (zoomAreaMode || event.altKey) {
    const rectangle = element("rect", { class: "selection-rectangle" });
    svg.append(rectangle);
    gesture = { rectangle, zoomArea: true };
    svg.classList.add("selecting");
    svg.focus({ preventScroll: true });
  } else if (group) {
    selectNode(group.dataset.id, additive);
    group.focus({ preventScroll: true });
    if (!selected.has(group.dataset.id)) return;
    gesture = {
      origins: new Map(
        [...selected].map((id) => [id, { ...nodeViews.get(id).position }]),
      ),
    };
    svg.classList.add("dragging");
  } else if (!additive) {
    gesture = {
      panOrigin: { ...pan },
      scaleX: camera.width / viewport.width,
      scaleY: camera.height / viewport.height,
    };
    svg.classList.add("dragging");
    svg.focus({ preventScroll: true });
  } else {
    selectConnection(undefined);
    selected = additive ? new Set(selected) : new Set();
    updateSelection();
    svg.focus({ preventScroll: true });
    const rectangle = element("rect", { class: "selection-rectangle" });
    svg.append(rectangle);
    gesture = {
      rectangle,
      baseSelected: new Set(selected),
      originalSelected,
    };
    svg.classList.add("selecting");
  }
  Object.assign(gesture, {
    start,
    viewport,
    clientX: event.clientX,
    clientY: event.clientY,
    pointerId: event.pointerId,
  });
  svg.setPointerCapture(event.pointerId);
});
svg.addEventListener("dblclick", (event) => {
  if (
    event.button !== 0 ||
    !svg.hasAttribute("viewBox") ||
    zoomAreaMode ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    event.shiftKey ||
    svg.getAttribute("aria-busy") === "true" ||
    event.target.closest(".graph-node, .port")
  )
    return;
  const viewport = byId("canvas").getBoundingClientRect();
  const point = graphPoint(event, viewport);
  if (!point) return;
  const group = event.target.closest(".connection");
  const connection = group
    ? connections.find((connection) => connection.group === group)
    : findConnectionAt(point, connections, viewport);
  if (!connection) return;
  event.preventDefault();
  const position = connection.nextEndpoint;
  connection.nextEndpoint =
    position === connection.from ? connection.to : connection.from;
  const view = viewsByPosition.get(position);
  selected = new Set([view.id]);
  updateSelection(view.id);
  readableZoom();
  selectConnection(connection);
  view.group?.focus({ preventScroll: true });
});
svg.addEventListener("pointermove", moveGesture);
svg.addEventListener("pointerup", (event) => {
  if (gesture?.pointerId !== event.pointerId) return;
  moveGesture(event);
  const previous = gesture;
  endGesture();
  if (previous?.zoomArea) zoomToArea(previous);
});
svg.addEventListener("pointercancel", (event) => {
  if (gesture?.pointerId === event.pointerId) endGesture(true);
});
svg.addEventListener("lostpointercapture", (event) => {
  if (gesture?.pointerId === event.pointerId) endGesture();
});
svg.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.preventDefault();
    if (gesture || zoomAreaMode) {
      endGesture(true);
    } else {
      selectConnection(undefined);
      selected.clear();
      updateSelection();
    }
  } else if (
    (event.ctrlKey || event.metaKey) &&
    event.key.toLowerCase() === "a"
  ) {
    event.preventDefault();
    endGesture();
    selected = new Set(nodeViews.keys());
    updateSelection();
  }
});
byId("canvas").addEventListener("keydown", (event) => {
  const editable = event.target.closest("[contenteditable]");
  if (
    event.defaultPrevented ||
    event.altKey ||
    event.target.closest("#find-node, input, textarea, select") ||
    (editable &&
      editable.getAttribute("contenteditable").toLowerCase() !== "false") ||
    !hasModel
  )
    return;
  if (event.ctrlKey || event.metaKey) {
    if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      goToBoundary(event.key === "End");
    }
    return;
  }
  switch (event.key.toLowerCase()) {
    case "f":
      resetZoom();
      break;
    case "r":
      readableZoom();
      break;
    case "+":
    case "=":
      changeZoom(1.25);
      break;
    case "-":
      changeZoom(1 / 1.25);
      break;
    default:
      return;
  }
  event.preventDefault();
});
window.addEventListener("blur", () => endGesture(true));
byId("refresh-metadata").addEventListener("click", requestMetadata);
for (const [id, all] of [
  ["unfuse-last", false],
  ["unfuse-all", true],
])
  byId(id).addEventListener("click", () => {
    requestAction("undo-fusion", "Undo fusion", { all, step: !all });
    fusionPanel.setUndoBusy(true);
    setLoading(replacementPending);
    byId("fusion-status").textContent = all
      ? "Unfusing all operations…"
      : "Unfusing the last rewriting…";
  });
byId("verify-model").addEventListener("click", () => {
  verificationStatus(true, "Verifying model…");
  requestAction("verify", "Verify model");
});
byId("refresh-shapes").addEventListener("click", () => {
  refreshStatus(true, "Inferring shapes/types…");
  requestAction("refresh-shapes", "Refresh shapes");
});
byId("shorten-dimensions").addEventListener("click", () => {
  if (svg.getAttribute("aria-busy") === "true") return;
  dimensionStatus(true, "Renaming dynamic dimensions...");
  requestAction("shorten-dimensions", "Shorten dynamic dimension names");
});
byId("show-symbolic").addEventListener("click", requestSymbolicDimensions);
byId("edit-dimensions").addEventListener("click", () => {
  const form = byId("merge-dimensions-form");
  form.hidden = !form.hidden;
  byId("edit-dimensions").setAttribute("aria-expanded", String(!form.hidden));
  if (form.hidden) {
    symbolicDimensionRequest++;
    showSymbolicDimensions([]);
  } else requestSymbolicDimensions();
});
byId("reset-dimensions").addEventListener("click", () => {
  showSymbolicDimensions([...dimensionEquivalences.keys()]);
});
byId("merge-dimensions-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (byId("merge-dimensions").disabled) return;
  const equalities = dimensionEqualities();
  dimensionStatus(true, "Merging symbolic dimensions…");
  requestAction("merge-dimensions", "Merge symbolic dimensions", {
    equalities,
  });
});
byId("refresh-positions").addEventListener("click", () => {
  const entry = newAction("Refresh positions");
  try {
    refreshPositions();
    entry.status = "SUCCEEDED";
  } catch (error) {
    entry.status = "FAILED";
    entry.details =
      error instanceof Error ? (error.stack ?? error.message) : String(error);
  }
  displayLog(entry);
  vscode.postMessage({ type: "interaction", entry: { ...entry } });
});
byId("zoom-in").addEventListener("click", () => {
  changeZoom(1.25);
});
byId("zoom-out").addEventListener("click", () => {
  changeZoom(1 / 1.25);
});
byId("zoom-readable").addEventListener("click", readableZoom);
byId("go-top").addEventListener("click", () => goToBoundary(false));
byId("go-bottom").addEventListener("click", () => goToBoundary(true));
byId("find-node").addEventListener("submit", findNode);
byId("node-search").addEventListener("input", suggestNodes);
byId("node-search").addEventListener("click", suggestNodes);
byId("zoom-fit").addEventListener("click", resetZoom);
byId("zoom-area").addEventListener("click", () => {
  const active = !zoomAreaMode;
  endGesture();
  setZoomAreaMode(active);
  svg.focus({ preventScroll: true });
});
svg.addEventListener(
  "wheel",
  (event) => {
    if (event.ctrlKey) {
      if (event.deltaY === 0) return;
      event.preventDefault();
      const anchor = svg.hasAttribute("viewBox")
        ? graphPoint(event, byId("canvas").getBoundingClientRect())
        : undefined;
      changeZoom(event.deltaY < 0 ? 1.25 : 1 / 1.25, anchor);
      return;
    }
    if ((!event.deltaX && !event.deltaY) || !svg.hasAttribute("viewBox"))
      return;
    const viewport = byId("canvas").getBoundingClientRect();
    if (!viewport.width || !viewport.height) return;
    event.preventDefault();
    endGesture();
    const [, , width, height] = svg
      .getAttribute("viewBox")
      .split(" ")
      .map(Number);
    const unitX =
      event.deltaMode === 2 ? viewport.width : event.deltaMode === 1 ? 16 : 1;
    const unitY =
      event.deltaMode === 2 ? viewport.height : event.deltaMode === 1 ? 16 : 1;
    pan.x +=
      ((event.shiftKey ? event.deltaX || event.deltaY : event.deltaX) *
        unitX *
        width) /
      viewport.width;
    if (!event.shiftKey) {
      pan.y += (event.deltaY * unitY * height) / viewport.height;
    }
    if (virtualized) schedulePan();
    else fit();
  },
  { passive: false },
);
window.addEventListener("message", (event) => {
  if (event.data?.type === "pattern-library")
    fusionPanel.libraryChanged(event.data);
  settingsPanel.receive(event.data);
  if (event.data?.type === "model-progress") {
    if (
      event.data.actionId !== undefined &&
      pendingActions.get(event.data.actionId) !== event.data.target
    )
      return;
    filePanels.setProgress(event.data);
    return;
  }
  if (
    tensorStatisticsPanel.handleMessage(event.data) ||
    inspector.handleMessage(event.data) ||
    runPanel.handleMessage(event.data) ||
    memoryPanel.handleMessage(event.data) ||
    exportPanel.handleMessage(event.data) ||
    filePanels.handleMessage(event.data) ||
    patternPanel.handleMessage(event.data) ||
    comparisonPanel.handleMessage(event.data) ||
    fusionPanel.handleMessage(event.data)
  )
    return;
  if (event.data?.type === "application-status") {
    displayStatus(event.data);
  } else if (event.data?.type === "viewer-settings") {
    sidebar.restoreSettings(event.data.settings);
    settingsPanel.restoreViewer(event.data.settings);
  } else if (
    ["settings-info", "status-info", "python-info", "settings-error"].includes(
      event.data?.type,
    )
  ) {
    if (event.data.type === "settings-info")
      sidebar.restoreSettings(event.data.viewer);
  } else if (event.data?.type === "log-entry") {
    displayLog(event.data.entry);
  } else if (event.data?.type === "log-history") {
    for (const entry of event.data.entries) displayLog(entry);
    const panel = byId("logs-view");
    if (!panel.hidden) panel.scrollTop = panel.scrollHeight;
  } else if (event.data?.type === "show-logs") {
    showTab("logs", true);
  } else if (event.data?.type === "load-state") {
    if (event.data.error) showLoadError(event.data.error);
    else setLoading(event.data.pending);
  } else if (event.data?.type === "load-error") {
    showLoadError(event.data.error);
  } else if (
    event.data?.type === "statistics-info" ||
    event.data?.type === "statistics-error"
  ) {
    if (
      event.data.requestId !== statisticsRequest ||
      byId("statistics-view").hidden
    )
      return;
    if (event.data.type === "statistics-error") {
      statisticsStatus(`Statistics unavailable: ${event.data.error}`);
    } else {
      byId("statistics-view").setAttribute("aria-busy", "false");
      renderStatistics(event.data.statistics, event.data.files);
    }
  } else if (event.data?.type === "graph") {
    fusionUndoCount = event.data.file?.fusionCount ?? 0;
    byId("fuse-pattern").setAttribute("aria-busy", "false");
    byId("unfuse-count").textContent =
      `${fusionUndoCount} fusion operation${fusionUndoCount === 1 ? "" : "s"} available to unfuse.`;
    const history = event.data.file?.fusionHistory ?? [];
    const historyList = byId("unfuse-history");
    historyList.replaceChildren();
    historyList.start = history.length;
    for (const [index, operation] of [...history].reverse().entries()) {
      const item = document.createElement("li");
      const heading = document.createElement("strong");
      heading.textContent = `${index === 0 ? "Last operation" : "Earlier operation"}${operation.stage ? ` (${operation.stage})` : ""}`;
      const list = document.createElement("ul");
      for (const [matchIndex, match] of operation.matches.entries()) {
        const entry = document.createElement("li");
        const button = document.createElement("button");
        button.textContent = `${match.pattern} (match ${matchIndex + 1})`;
        button.disabled = !match.nodes.length;
        button.dataset.nodeCount = String(match.nodes.length);
        button.title = match.nodes.length
          ? "Select the remaining nodes produced by this match."
          : "No nodes remain selectable in this main graph.";
        button.addEventListener("click", () => {
          const path = displayedGraph.breadcrumbs.at(-1)?.path ?? [];
          const sameGraph = operation.stage
            ? path.length === 1 && path[0].pipeline === operation.stage
            : path.length === 0;
          if (sameGraph) {
            focusNodes(match.nodes);
            return;
          }
          requestAction(
            "select-fusion",
            `Select fused pattern: ${match.pattern}`,
            {
              operation: history.length - 1 - index,
              match: matchIndex,
              pattern: match.pattern,
            },
          );
        });
        entry.append(button);
        if (match.impact) {
          const impact = document.createElement("p");
          impact.textContent = fusionPanel.impactSummary(match);
          entry.append(impact);
          fusionPanel.appendImpactDetails(entry, match);
        }
        list.append(entry);
      }
      item.append(heading, list);
      historyList.append(item);
    }
    byId("unfuse-panel").hidden = !fusionUndoCount;
    filePanels.reset();
    displayedGraph = event.data.graph;
    comparisonPanel.setGraph(displayedGraph, event.data.file?.pipeline);
    tensorListPanel.setGraph(displayedGraph);
    runPanel.reset();
    tensorStatisticsPanel.reset();
    memoryPanel.setGraph(displayedGraph, event.data.preserveMemory === true);
    fusionPanel.reset(
      displayedGraph,
      event.data.fusionRequestId,
      event.data.file,
    );
    render(event.data.graph, event.data.metadata);
    activateRun();
    if (!byId("statistics-view").hidden) requestStatistics();
    else {
      statisticsRequest++;
      statisticsStatus("Open Statistics to update model statistics.");
    }
    filePanels.setFile(event.data.file);
    fusionPanel.refresh();
    if (event.data.selectedNodes) focusNodes(event.data.selectedNodes);
  } else if (event.data?.type === "undo-fusion-error") {
    fusionPanel.undoFailed(event.data);
    fusionPanel.setUndoBusy(false);
    byId("fuse-pattern").setAttribute("aria-busy", "false");
    setLoading(replacementPending);
    byId("fusion-status").textContent =
      `Could not undo fusion: ${event.data.error}`;
  } else if (event.data?.type === "navigation-error") {
    graphSwitcherTarget = undefined;
    svg.setAttribute("aria-busy", "false");
    tensorListPanel.setBusy(replacementPending);
    updateDimensionEnabled();
    byId("navigation-status").textContent =
      `Could not open graph: ${event.data.error}`;
    fit();
  } else if (event.data?.type === "verify-info") {
    verificationStatus(
      false,
      displayedGraph.pipeline ? "Pipeline is valid" : "Model is valid",
      RefreshStatus.UNCHANGED,
    );
  } else if (event.data?.type === "verify-error") {
    verificationStatus(
      false,
      `Verification failed: ${event.data.error}`,
      RefreshStatus.FAILED,
    );
  } else if (event.data?.type === "metadata-info") {
    acceptMetadata(event.data.metadata);
  } else if (event.data?.type === "metadata-error") {
    metadataStatus(
      false,
      `Metadata analysis failed: ${event.data.error}`,
      RefreshStatus.FAILED,
    );
  } else if (event.data?.type === "symbolic-dimensions") {
    if (event.data.requestId !== symbolicDimensionRequest) return;
    if (event.data.error) {
      showSymbolicDimensions([]);
      byId("symbolic-dimensions-status").textContent =
        `Could not list symbolic dimensions: ${event.data.error}`;
    } else showSymbolicDimensions(event.data.names);
  } else if (event.data?.type === "dimension-info") {
    if (event.data.graph) {
      displayedGraph = event.data.graph;
      setConstantAnalysis(displayedGraph);
      comparisonPanel.setGraph(displayedGraph);
      updateTensorInformation(displayedGraph.tensors);
      tensorListPanel.setGraph(displayedGraph);
      for (const node of displayedGraph.nodes) {
        const view = nodeViews.get(node.id);
        if (view?.node) {
          view.node = node;
          updateOperatorParameters(view);
        }
      }
      runPanel.reset();
      tensorStatisticsPanel.reset();
      memoryPanel.setGraph(displayedGraph);
      const selection = new Set(selected);
      fusionPanel.setUndoBusy(false);
      fusionPanel.invalidate();
      selected = selection;
      updateSelection([...selected].at(-1));
      fusionPanel.updateGraph(displayedGraph);
      inspect(inspectedView);
      refreshStatus(false);
      verificationStatus(false);
      metadataStatus(false);
      byId("fuse-pattern").setAttribute("aria-busy", "false");
      setLoading(replacementPending);
      activateRun();
      if (!byId("statistics-view").hidden) requestStatistics();
      else {
        statisticsRequest++;
        statisticsStatus("Open Statistics to update model statistics.");
      }
    }
    dimensionStatus(
      false,
      event.data.count
        ? event.data.equalities
          ? `Applied ${event.data.equalities.length} dimension equivalence${event.data.equalities.length === 1 ? "" : "s"}. Save to keep the changes.`
          : event.data.source
            ? `Replaced "${event.data.source}" with "${event.data.target}". Save to keep the changes.`
            : `${event.data.count} dynamic dimension${event.data.count === 1 ? "" : "s"} renamed; removed prefix "${event.data.prefix}". Save to keep the changes.`
        : "No common namespace prefix to remove.",
      event.data.count ? RefreshStatus.UPDATED : RefreshStatus.UNCHANGED,
    );
    if (event.data.names) showSymbolicDimensions(event.data.names);
    else requestSymbolicDimensions();
  } else if (event.data?.type === "dimension-error") {
    dimensionStatus(
      false,
      `Dimension renaming failed: ${event.data.error}`,
      RefreshStatus.FAILED,
    );
  } else if (event.data?.type === "shape-info") {
    requestSymbolicDimensions();
    const updates = updateTensorInformation(event.data.tensors);
    inspect(inspectedView);
    refreshStatus(
      false,
      `Shapes/types refreshed: ${updates} tensor${updates === 1 ? "" : "s"} updated`,
      updates ? RefreshStatus.UPDATED : RefreshStatus.UNCHANGED,
    );
  } else if (event.data?.type === "shape-error") {
    refreshStatus(
      false,
      `Shape/type inference failed: ${event.data.error}`,
      RefreshStatus.FAILED,
    );
  }
});
setLoading(true);
vscode.postMessage({ type: "ready" });
