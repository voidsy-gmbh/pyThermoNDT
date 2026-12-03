import { fetchJson, fetchPreview } from "./api.js";

const THERMAL_DATA_PATH = "/Data/Tdata";
const MAX_VECTOR_POINTS = 20000;
const modeLabels = { heatmap: "Heatmap", line: "Line plot", matrix: "Values table" };
const byId = (id) => document.getElementById(id);
const status = byId("status");
const nodePath = byId("node-path");
const nodeKind = byId("node-kind");
const nodeFacts = byId("node-facts");
const nodeMessage = byId("node-message");
const nodeDetails = byId("node-details");
const plotPanel = byId("plot-panel");
const plot = byId("plot-container");
const matrix = byId("matrix-container");
const plotMessage = byId("plot-message");
const frameControls = byId("frame-controls");
const slider = byId("frame-slider");
const previous = byId("previous-frame");
const next = byId("next-frame");
const mode = byId("view-mode");
const axis = byId("frame-axis");
const axisControl = byId("axis-control");
const previewOptions = byId("preview-options");
const themeSelect = byId("theme");
const systemTheme = matchMedia("(prefers-color-scheme: dark)");
const numberFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 8 });

let selection;
let previewRequest;
let scheduledFrame;
// Plotly operations on the same element must finish in order, even after a fetch is aborted.
let plotUpdate = Promise.resolve();

function plotColors() {
  const styles = getComputedStyle(document.documentElement);
  return {
    text: styles.getPropertyValue("--muted").trim(),
    grid: styles.getPropertyValue("--border").trim(),
    accent: styles.getPropertyValue("--accent").trim(),
  };
}

function applyTheme() {
  document.documentElement.dataset.theme = themeSelect.value === "system"
    ? (systemTheme.matches ? "dark" : "light")
    : themeSelect.value;
  plotUpdate = plotUpdate.then(() => {
    if (!plot.data?.length) return;
    const { text, grid, accent } = plotColors();
    const style = plot.data[0].type === "scatter" ? { "line.color": accent } : {};
    return window.Plotly.update(plot, style, {
      "font.color": text,
      "modebar.color": text,
      "modebar.activecolor": accent,
      "xaxis.gridcolor": grid,
      "yaxis.gridcolor": grid,
      "xaxis.zerolinecolor": grid,
      "yaxis.zerolinecolor": grid,
    });
  }).catch((error) => console.error("Could not update plot theme:", error));
}

function setPlotMessage(text, error = false) {
  plotMessage.textContent = text;
  plotMessage.hidden = !text;
  plotMessage.classList.toggle("error", error);
}

function renderDetails(node) {
  nodeKind.textContent = { dataset: "Dataset", group: "Group", root: "Container root" }[node.node_type];
  nodePath.textContent = node.path;
  nodeFacts.replaceChildren();
  nodeFacts.hidden = node.node_type !== "dataset";
  if (!nodeFacts.hidden) {
    for (const [label, value] of [
      ["Shape", node.shape.join(" × ") || "Scalar"],
      ["Data type", node.dtype.replace(/^torch\./, "")],
      ["Units", node.unit_label || "Unspecified"],
    ]) {
      const fact = document.createElement("div");
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = value;
      fact.append(term, description);
      nodeFacts.append(fact);
    }
  }
  const attributes = Object.entries(node.attributes);
  const attributeList = byId("node-attributes");
  attributeList.replaceChildren();
  for (const [name, value] of attributes) {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = name;
    description.textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2);
    attributeList.append(term, description);
  }
  nodeDetails.hidden = attributes.length === 0;
  nodeDetails.open = false;
}

function setOptions(select, entries, value) {
  select.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
  select.value = String(value);
}

function configurePreview(meta) {
  setOptions(mode, meta.available_modes.map((name) => [name, modeLabels[name]]), meta.default_mode);
  setOptions(axis, meta.frame_axis_options.map((index) => [
    index, `Axis ${index} · ${meta.shape[index]} slices`,
  ]), meta.default_frame_axis);
  previewOptions.open = false;
  previewOptions.hidden = false;
  byId("frame-domain").textContent = "";
  slider.value = 0;
  syncFrameControls();
  plotPanel.hidden = false;
}

function syncFrameControls() {
  const { meta } = selection;
  const showFrames = meta.ndim === 3 && mode.value !== "line" && meta.numel > 0;
  frameControls.hidden = !showFrames;
  axisControl.hidden = !showFrames;
  if (!showFrames) return;

  slider.max = meta.shape[Number(axis.value)] - 1;
  const frame = slider.valueAsNumber;
  byId("frame-label").textContent = `${frame} / ${slider.max}`;
  previous.disabled = frame === 0;
  next.disabled = frame === Number(slider.max);
}

function showRenderedFrame(frameAxis, frameIndex, value) {
  if (frameControls.hidden) return;
  const domain = selection.meta.frame_domain;
  let label = `Showing ${frameIndex}`;
  if (frameAxis !== Number(selection.meta.default_frame_axis)) {
    label += ` on axis ${frameAxis}`;
  }
  if (domain?.axis === frameAxis && Number.isFinite(value)) {
    const coordinate = numberFormat.format(value);
    label += ` · ${domain.quantity || "Domain"}: ${coordinate} ${domain.symbol ?? ""}`;
  }
  byId("frame-domain").textContent = label.trim();
}

function renderMatrix(data) {
  const table = document.createElement("table");
  table.className = "matrix-table";
  const caption = table.createCaption();
  caption.textContent = `Rows ${data.row_start}–${data.row_end - 1} of ${data.shape[0]} · `
    + `Columns ${data.col_start}–${data.col_end - 1} of ${data.shape[1]}`;

  const header = table.createTHead().insertRow();
  for (const value of ["Row / col", ...data.values[0].map((_, index) => data.col_start + index)]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = value;
    header.append(cell);
  }

  const body = table.createTBody();
  data.values.forEach((values, index) => {
    const row = body.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = data.row_start + index;
    row.append(label);
    values.forEach((value) => {
      row.insertCell().textContent = value === null ? "—" : numberFormat.format(value);
    });
  });
  matrix.replaceChildren(table);
  matrix.hidden = false;
  plot.hidden = true;
}

function drawPlot(trace, layout, signal) {
  const update = plotUpdate.then(async () => {
    if (signal.aborted) return;
    const { text, grid, accent } = plotColors();
    const axisColors = { gridcolor: grid, zerolinecolor: grid };
    if (trace.type === "scatter") trace.line.color = accent;
    if (plot.hidden) plot.classList.add("pending");
    plot.hidden = false;
    try {
      await window.Plotly.react(plot, [trace], {
        margin: { l: 50, r: 28, t: 38, b: 46 },
        font: { family: "system-ui, sans-serif", color: text, size: 12 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        modebar: { bgcolor: "transparent", color: text, activecolor: accent },
        ...layout,
        xaxis: { ...layout.xaxis, ...axisColors },
        yaxis: { ...layout.yaxis, ...axisColors },
      }, {
        displaylogo: false,
        responsive: true,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
      });
    } finally {
      if (!signal.aborted) {
        plot.classList.remove("pending");
      }
    }
    if (!signal.aborted) matrix.hidden = true;
  });
  plotUpdate = update.catch(() => {});
  return update;
}

async function renderPreview() {
  cancelPreview();
  const controller = new AbortController();
  const { signal } = controller;
  previewRequest = controller;
  const { path, meta, node } = selection;
  const display = mode.value;
  const frameAxis = meta.ndim === 3 ? Number(axis.value) : -1;
  const frameIndex = meta.ndim === 3 ? slider.valueAsNumber : 0;
  const frameParams = { path, frame_axis: frameAxis, frame_index: frameIndex };
  const unit = (node.unit_label || "Value").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  const layout = { uirevision: JSON.stringify([path, display, frameAxis]) };

  if (meta.numel === 0 || meta.ndim === 0) {
    setPlotMessage(meta.numel === 0 ? "This dataset is empty." : "A scalar dataset has no plot preview.");
    return;
  }
  setPlotMessage(plot.hidden && matrix.hidden ? "Loading preview…" : "");

  try {
    if (display === "matrix") {
      const data = await fetchJson("/plot/matrix", frameParams, signal);
      if (signal.aborted) return;
      renderMatrix(data);
      showRenderedFrame(frameAxis, frameIndex, data.domain_value);
    } else if (display === "heatmap") {
      const { values, shape: [rows, cols], domainValue } = await fetchPreview(
        "/plot/frame.bin", frameParams, 2, signal,
      );
      if (signal.aborted) return;
      const z = Array.from({ length: rows }, (_, row) => Array.from(values.subarray(row * cols, (row + 1) * cols)));
      await drawPlot({
        type: "heatmap",
        z,
        colorscale: "Viridis",
        zsmooth: false,
        colorbar: { title: { text: unit }, thickness: 14 },
        hovertemplate: "Column %{x}<br>Row %{y}<br>Value %{z:.6g}<extra></extra>",
      }, {
        ...layout,
        xaxis: { title: { text: "Column" }, constrain: "domain" },
        yaxis: {
          title: { text: "Row" }, autorange: "reversed", scaleanchor: "x", constrain: "domain",
        },
      }, signal);
      if (signal.aborted) return;
      showRenderedFrame(frameAxis, frameIndex, domainValue);
    } else {
      const stride = Math.max(1, Math.ceil(meta.numel / MAX_VECTOR_POINTS));
      const count = Math.ceil(meta.numel / stride);
      const { values } = await fetchPreview("/plot/vector.bin", { path, count, stride }, 1, signal);
      if (signal.aborted) return;
      await drawPlot({
        type: "scatter",
        mode: values.length === 1 ? "markers" : "lines",
        x: Array.from(values, (_, index) => index * stride),
        y: Array.from(values),
        line: { width: 2 },
      }, {
        ...layout,
        xaxis: { title: { text: meta.ndim === 1 ? "Index" : "Flattened index" } },
        yaxis: { title: { text: unit } },
      }, signal);
      if (signal.aborted) return;
      byId("frame-domain").textContent = "";
      setPlotMessage(stride > 1 ? `Preview shows every ${stride} values.` : "");
      return;
    }
    setPlotMessage("");
  } catch (error) {
    if (!signal.aborted) setPlotMessage(error.message, true);
  }
}

function cancelPreview() {
  previewRequest?.abort();
  if (scheduledFrame !== undefined) {
    cancelAnimationFrame(scheduledFrame);
    scheduledFrame = undefined;
  }
}

function changeFrame() {
  cancelPreview();
  syncFrameControls();
  scheduledFrame = requestAnimationFrame(() => {
    scheduledFrame = undefined;
    void renderPreview();
  });
}

async function selectNode(path, type, button) {
  selection?.controller.abort();
  selection?.button.removeAttribute("aria-current");
  cancelPreview();
  button.setAttribute("aria-current", "true");
  const controller = new AbortController();
  const { signal } = controller;
  selection = { path, button, controller };
  plotPanel.hidden = true;
  plot.hidden = true;
  matrix.hidden = true;
  nodeDetails.hidden = true;
  previewOptions.hidden = true;
  nodeFacts.hidden = true;
  nodeKind.textContent = "Loading…";
  nodePath.textContent = path;
  nodeMessage.hidden = false;
  nodeMessage.textContent = "Loading dataset details…";

  try {
    const [node, meta] = await Promise.all([
      fetchJson("/node", { path }, signal),
      type === "dataset" ? fetchJson("/plot/meta", { path }, signal) : null,
    ]);
    if (signal.aborted) return;
    renderDetails(node);
    if (meta) {
      selection.node = node;
      selection.meta = meta;
      nodeMessage.hidden = true;
      configurePreview(meta);
      await renderPreview();
    } else {
      nodeMessage.textContent = "Select a dataset in the tree to see a preview.";
    }
  } catch (error) {
    if (!signal.aborted) nodeMessage.textContent = error.message;
  }
}

async function loadBranch(path, list) {
  const { children } = await fetchJson("/tree", { path });
  return children.map((node) => addTreeNode(list, node));
}

function addTreeNode(list, node) {
  const item = document.createElement("li");
  const row = document.createElement("div");
  row.className = "tree-row";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "tree-toggle";
  toggle.textContent = node.has_children ? "▸" : "";
  toggle.disabled = !node.has_children;
  toggle.setAttribute("aria-label", `Toggle ${node.path}`);
  const button = document.createElement("button");
  button.type = "button";
  button.className = "tree-label";
  button.dataset.kind = node.node_type;
  button.textContent = node.name;
  button.title = node.path;

  const branch = document.createElement("ul");
  branch.className = "tree-children";
  branch.hidden = true;
  row.append(toggle, button);
  item.append(row, branch);
  list.append(item);

  let children;
  async function expand() {
    children ??= await loadBranch(node.path, branch);
    branch.hidden = false;
    toggle.textContent = "▾";
    toggle.setAttribute("aria-expanded", "true");
    return children;
  }
  if (node.has_children) {
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", async () => {
      if (!branch.hidden) {
        branch.hidden = true;
        toggle.textContent = "▸";
        toggle.setAttribute("aria-expanded", "false");
        return;
      }
      toggle.disabled = true;
      try {
        await expand();
      } catch (error) {
        status.textContent = error.message;
        status.classList.add("error");
      } finally {
        toggle.disabled = false;
      }
    });
  }
  const select = () => selectNode(node.path, node.node_type, button);
  button.addEventListener("click", select);
  return { path: node.path, hasChildren: node.has_children, expand, select };
}

mode.addEventListener("change", () => {
  syncFrameControls();
  void renderPreview();
});
axis.addEventListener("change", () => {
  slider.value = 0;
  changeFrame();
});
slider.addEventListener("input", changeFrame);
previous.addEventListener("click", () => {
  slider.stepDown();
  changeFrame();
});
next.addEventListener("click", () => {
  slider.stepUp();
  changeFrame();
});

async function initialize() {
  try {
    if (!window.Plotly) throw new Error("The plotting library did not load.");
    const tree = document.createElement("ul");
    tree.className = "tree-list";
    byId("tree-root").append(tree);
    const root = addTreeNode(tree, { path: "/", name: "/", node_type: "root", has_children: true });
    const children = await root.expand();
    const data = children.find((node) => node.path === "/Data" && node.hasChildren);
    const datasets = data ? await data.expand() : [];
    const thermal = datasets.find((node) => node.path === THERMAL_DATA_PATH);
    status.textContent = "Connected";
    status.classList.add("connected");
    await (thermal ?? root).select();
  } catch (error) {
    status.textContent = error.message;
    status.classList.add("error");
  }
}

try {
  const savedTheme = localStorage.getItem("pythermondt-viewer-theme");
  if (savedTheme === "light" || savedTheme === "dark") themeSelect.value = savedTheme;
} catch {
  // The viewer still works if browser storage is unavailable.
}
themeSelect.addEventListener("change", () => {
  try {
    localStorage.setItem("pythermondt-viewer-theme", themeSelect.value);
  } catch {
    // Theme changes still apply to this page.
  }
  applyTheme();
});
systemTheme.addEventListener("change", () => {
  if (themeSelect.value === "system") applyTheme();
});
applyTheme();
void initialize();
