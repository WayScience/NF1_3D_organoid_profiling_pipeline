"use strict";

const $ = (id) => document.getElementById(id);
// the colors of the 7b figures
const QC_COLORS = {
  passed: "#1f77b4",
  debris: "#b01e5b",
  "small nucleus": "#f47230",
  "large nucleus": "#00b894",
  "high mass displacement": "#f2a600",
  "more than one filter": "#6a4ce2",
  "missing values": "#ee7fac",
  "no / low-contrast nucleus": "#7f7f7f",
  "speckly channels": "#8c564b",
};
const LABEL_COLORS = { unlabeled: "#c8c8c8", pass: "#1f77b4", fail: "#d62728", unsure: "#f2a600" };
// matplotlib tab20 (dark, then light) and tab20b, in the order of 7b
const PALETTE = (
  "1f77b4 ff7f0e 2ca02c d62728 9467bd 8c564b e377c2 7f7f7f bcbd22 17becf " +
  "aec7e8 ffbb78 98df8a ff9896 c5b0d5 c49c94 f7b6d2 c7c7c7 dbdb8d 9edae5 " +
  "393b79 5254a3 6b6ecf 9c9ede 637939 8ca252 b5cf6b cedb9c 8c6d31 bd9e39 " +
  "e7ba52 e7cb94 843c39 ad494a d6616b e7969c 7b4173 a55194 ce6dbd de9ed6"
)
  .split(" ")
  .map((hex) => "#" + hex);

let cells;
let labels = {}; // cell key -> {label, note}
let queue = []; // indices of the cells that match the filters, in review order
let current = null; // index of the open cell
let ready = false; // true when the crop of the open cell is on screen
let saving = false;
let randomRank;
const colorMaps = { qc: QC_COLORS, label: LABEL_COLORS };
const cropRequests = new Map(); // recent crops, also the ones loaded ahead
const fovRequests = new Map(); // recent whole-FOV images
const SAMPLE_SIZE = 16;
let keyIndex; // cell key -> index
let selection = null; // indices of the cells in the lasso, or null
let reviewSelection = false; // true: the review queue has only the selected cells
let sample = []; // indices of the cells in the gallery
let coords; // the plotted embedding: {umap: [x, y], pca: [x, y], pca_variance}; null for a cell not in it
const embeddingRequests = new Map();
const inEmbedding = (i) => coords.umap[0][i] !== null;

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Server error ${response.status}`);
  return body;
}

const labelOf = (i) => labels[cells.key[i]]?.label || "unlabeled";
const unique = (values) => [...new Set(values)].sort();

function message(text, isError = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", isError);
}

function fillSelect(id, values) {
  $(id).replaceChildren(new Option("all", ""), ...values.map((v) => new Option(v, v)));
}

function matches(i) {
  const qc = $("f-qc").value;
  return (
    inEmbedding(i) &&
    (!reviewSelection || selection.has(i)) &&
    (!$("f-patient").value || cells.patient[i] === $("f-patient").value) &&
    (!$("f-treatment").value || cells.treatment[i] === $("f-treatment").value) &&
    (!$("f-tumor_type").value || cells.tumor_type[i] === $("f-tumor_type").value) &&
    (!$("f-label").value || labelOf(i) === $("f-label").value) &&
    (!qc ||
      (qc === "passed" && cells.flags[i].length === 0) ||
      (qc === "failed" && cells.flags[i].length > 0) ||
      cells.flags[i].includes(qc))
  );
}

function updateQueue() {
  queue = cells.key.map((_, i) => i).filter(matches);
  // the table is already in patient order; group the cells of one FOV
  const fov = (i) => `${cells.patient[i]}|${cells.well_fov[i]}`;
  if ($("order").value === "random") queue.sort((a, b) => randomRank[a] - randomRank[b]);
  else queue.sort((a, b) => (fov(a) < fov(b) ? -1 : fov(a) > fov(b) ? 1 : a - b));
  $("n-shown").textContent = `${queue.length.toLocaleString()} cells shown`;
  if (current !== null && !inEmbedding(current))
    $("n-shown").textContent += " (the open cell is not in this embedding)";
  drawPlot();
  updatePosition();
}

function updatePosition() {
  const at = queue.indexOf(current);
  $("position").textContent = at < 0 ? `${queue.length} cells` : `${at + 1} of ${queue.length}`;
  $("prev").disabled = at <= 0;
  $("next").disabled = queue.length === 0 || at === queue.length - 1;
}

function selectedTrace([x, y]) {
  return {
    type: "scattergl",
    mode: "markers",
    x: current === null || x[current] === null ? [] : [x[current]],
    y: current === null || y[current] === null ? [] : [y[current]],
    marker: { size: 18, symbol: "circle-open", color: "#000", line: { width: 3 } },
    hoverinfo: "skip",
    showlegend: false,
  };
}

function drawPlot() {
  const name = $("embedding").value;
  const [x, y] = coords[name];
  const colorBy = $("color").value;
  const valueOf = colorBy === "label" ? labelOf : (i) => cells[colorBy][i];
  const groups = {};
  for (const i of queue) (groups[valueOf(i)] ||= []).push(i);
  const blind = $("blind").checked;
  // large groups first, so small groups are on top
  const traces = Object.entries(groups)
    .sort((a, b) => b[1].length - a[1].length)
    .map(([value, members]) => ({
      type: "scattergl",
      mode: "markers",
      name: `${value} (${members.length})`,
      x: members.map((i) => x[i]),
      y: members.map((i) => y[i]),
      customdata: members,
      text: members.map(
        (i) =>
          `${cells.patient[i]} (${cells.tumor_type[i]}) ${cells.well_fov[i]} object ${cells.object_id[i]}<br>` +
          cells.treatment[i] +
          (blind ? "" : `<br>${cells.qc[i]}`),
      ),
      hovertemplate: "%{text}<extra></extra>",
      marker: { size: 5, opacity: 0.65, color: colorMaps[colorBy][value] },
    }));
  traces.push(selectedTrace([x, y]));
  const percent = coords.pca_variance.map((v) => `${(100 * v).toFixed(1)}%`);
  const titles =
    name === "umap" ? ["UMAP 1", "UMAP 2"] : [`PC1 (${percent[0]})`, `PC2 (${percent[1]})`];
  const axis = (title) => ({ title: { text: title }, zeroline: false, gridcolor: "#eee" });
  Plotly.react(
    "plot",
    traces,
    {
      margin: { l: 50, r: 10, t: 34, b: 45 },
      xaxis: axis(titles[0]),
      yaxis: axis(titles[1]),
      legend: { itemsizing: "constant" },
      hovermode: "closest",
      dragmode: $("dragmode").value,
      uirevision: name + $("embedding-set").value, // keep the zoom when filters or colors change
    },
    { scrollZoom: true, responsive: true, displaylogo: false },
  );
}

function moveMarker() {
  const [x, y] = coords[$("embedding").value];
  const shown = x[current] !== null;
  Plotly.restyle(
    "plot",
    { x: [shown ? [x[current]] : []], y: [shown ? [y[current]] : []] },
    [$("plot").data.length - 1],
  );
}

async function setEmbedding() {
  const name = $("embedding-set").value;
  if (!name) coords = { umap: cells.umap, pca: cells.pca, pca_variance: cells.pca_variance };
  else {
    if (!embeddingRequests.has(name))
      embeddingRequests.set(name, fetchJson(`/api/embedding?set=${encodeURIComponent(name)}`));
    message("Loading the embedding.");
    try {
      coords = await embeddingRequests.get(name);
      message("");
    } catch (error) {
      embeddingRequests.delete(name);
      message(error.message, true);
      return;
    }
  }
  if (selection) clearSelection();
  updateQueue();
}

function loadCrop(i, cacheFov) {
  const key = cells.key[i];
  if (!cropRequests.has(key) || cacheFov) {
    const request = fetchJson(
      `/api/crop?key=${encodeURIComponent(key)}&cache_fov=${cacheFov ? 1 : 0}`,
    );
    request.catch(() => cropRequests.delete(key));
    cropRequests.set(key, request);
    if (cropRequests.size > 60) cropRequests.delete(cropRequests.keys().next().value);
  }
  return cropRequests.get(key);
}

function showLabel() {
  const saved = labels[cells.key[current]];
  for (const button of document.querySelectorAll("#label-buttons button")) {
    button.classList.toggle("active", !!saved && button.dataset.label === saved.label);
    button.disabled = !ready || saving || (button.dataset.label === "" && !saved);
  }
}

function showInfo(crop) {
  const i = current;
  const um = cells.um_per_pixel[i];
  const size = crop
    ? um
      ? ` · ${(crop.width * um).toFixed(1)} × ${(crop.height * um).toFixed(1)} µm`
      : ` · ${crop.width} × ${crop.height} px`
    : "";
  const qc = cells.flags[i].length ? `failed: ${cells.flags[i].join(", ")}` : "passed";
  $("cell-info").textContent =
    `${cells.patient[i]} (${cells.tumor_type[i]}) · ${cells.well_fov[i]} · object ${cells.object_id[i]} · ` +
    cells.treatment[i] +
    size +
    ($("blind").checked ? "" : ` · automatic QC ${qc}`);
}

async function openCell(i) {
  current = i;
  ready = false;
  $("note").value = labels[cells.key[i]]?.note || "";
  $("images").classList.add("loading");
  showInfo();
  showLabel();
  moveMarker();
  updatePosition();
  message("Loading the crop. The first crop of a FOV can take about 20 seconds.");
  try {
    const crop = await loadCrop(i, true);
    if (current !== i) return; // another cell was opened
    for (const name of ["composite", "dna", "agp"]) $(`img-${name}`).src = crop[name];
    for (const img of document.querySelectorAll("#images .outline")) img.src = crop.outlines;
    for (const name of ["dna", "agp"])
      $(`cap-${name}`).textContent =
        `${name.toUpperCase()}, shown from ${crop.range[name][0]} to ${crop.range[name][1]}`;
    $("images").hidden = false;
    $("images").classList.remove("loading");
    ready = true;
    showInfo(crop);
    showLabel();
    message("");
    const at = queue.indexOf(i);
    if (at >= 0) for (const next of queue.slice(at + 1, at + 3)) loadCrop(next, false).catch(() => {});
  } catch (error) {
    if (current === i) message(error.message, true);
  }
  if ($("show-fov").checked) showFov();
  markGallery();
}

function fovId(i) {
  return `${cells.patient[i]}|${cells.well_fov[i]}`;
}

function loadFov(i) {
  const id = fovId(i);
  if (!fovRequests.has(id)) {
    const request = fetchJson(`/api/fov?key=${encodeURIComponent(cells.key[i])}`);
    request.catch(() => fovRequests.delete(id));
    fovRequests.set(id, request);
    if (fovRequests.size > 6) fovRequests.delete(fovRequests.keys().next().value);
  }
  return fovRequests.get(id);
}

async function showFov() {
  const i = current;
  $("fov").hidden = !$("show-fov").checked || i === null;
  if ($("fov").hidden) return;
  $("fov").classList.add("loading");
  $("cap-fov").textContent =
    "Loading the whole FOV. The first time it reads the full volumes (about 30 seconds).";
  try {
    const fov = await loadFov(i);
    if (current !== i) return;
    $("img-fov").src = fov.image;
    document.querySelector(".fov-image").style.aspectRatio = `${fov.width} / ${fov.height}`;
    const svg = $("fov-boxes");
    svg.setAttribute("viewBox", `0 0 ${fov.width} ${fov.height}`);
    const blind = $("blind").checked;
    const rects = fov.boxes.map(([key, x0, y0, x1, y1]) => {
      const j = keyIndex.get(key);
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      for (const [name, value] of Object.entries({ x: x0, y: y0, width: x1 - x0, height: y1 - y0 }))
        rect.setAttribute(name, value);
      const failed = cells.flags[j].length > 0;
      rect.setAttribute("stroke", blind ? "#ffffff" : failed ? "#ff4d4d" : "#4da3ff");
      if (j === i) rect.classList.add("current");
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent =
        `object ${cells.object_id[j]}` + (blind ? "" : ` · ${failed ? cells.flags[j].join(", ") : "passed"}`);
      rect.append(title);
      rect.addEventListener("click", () => openCell(j));
      return rect;
    });
    // the open cell last, so it is drawn on top
    rects.sort((a, b) => a.classList.contains("current") - b.classList.contains("current"));
    svg.replaceChildren(...rects);
    $("cap-fov").textContent =
      `${cells.patient[i]} ${cells.well_fov[i]}: max projection, DNA grey, AGP magenta. ` +
      (blind
        ? "Boxes: all objects of the FOV, the open cell in yellow. Click a box to open it."
        : "Boxes: passed blue, failed red, the open cell yellow. Click a box to open it.");
    $("fov").classList.remove("loading");
  } catch (error) {
    if (current === i) $("cap-fov").textContent = error.message;
  }
}

function onSelected(event) {
  const points = event?.points || [];
  const indices = points.map((p) => p.customdata).filter((i) => i !== undefined);
  if (!indices.length) return;
  selection = new Set(indices);
  reviewSelection = false;
  newSample();
}

function clearSelection() {
  const wasReviewing = reviewSelection;
  selection = null;
  reviewSelection = false;
  sample = [];
  $("selection").hidden = true;
  $("gallery").replaceChildren();
  if (wasReviewing) updateQueue();
  removeLasso();
}

function removeLasso() {
  // the drawn outline, and the dimming of the points outside it
  const plot = $("plot");
  if (!plot.data) return;
  Plotly.restyle(plot, { selectedpoints: [null] });
  Plotly.relayout(plot, { selections: [] });
}

function updateSelectionBar() {
  $("selection").hidden = !selection;
  if (!selection) return;
  $("sel-count").textContent =
    `${selection.size.toLocaleString()} cells in the lasso · random sample of ${sample.length}`;
  $("sel-review").textContent = reviewSelection ? "Review all cells" : "Review only these";
}

function newSample() {
  if (!selection) return;
  const pool = [...selection];
  for (let k = pool.length - 1; k > 0; k--) {
    const r = Math.floor(Math.random() * (k + 1));
    [pool[k], pool[r]] = [pool[r], pool[k]];
  }
  sample = pool.slice(0, SAMPLE_SIZE);
  updateSelectionBar();
  drawGallery();
}

function drawGallery() {
  const blind = $("blind").checked;
  $("gallery").replaceChildren(
    ...sample.map((i) => {
      const figure = document.createElement("figure");
      figure.dataset.index = i;
      const box = document.createElement("div");
      box.className = "image";
      const img = document.createElement("img");
      const outline = document.createElement("img");
      outline.className = "outline";
      box.append(img, outline);
      const caption = document.createElement("figcaption");
      const qc = cells.flags[i].length ? cells.flags[i].join(", ") : "passed";
      caption.textContent =
        `${cells.patient[i]} ${cells.well_fov[i]} #${cells.object_id[i]}` +
        (blind ? "" : ` · ${qc}`) +
        (labels[cells.key[i]] ? ` · ${labelOf(i)}` : "");
      caption.title = caption.textContent;
      figure.append(box, caption);
      figure.addEventListener("click", () => openCell(i));
      loadCrop(i, false)
        .then((crop) => {
          img.src = crop.composite;
          outline.src = crop.outlines;
        })
        .catch((error) => (caption.textContent = error.message));
      return figure;
    }),
  );
  $("gallery").classList.toggle("hide-outlines", !$("outlines").checked);
  markGallery();
}

function markGallery() {
  for (const figure of $("gallery").children)
    figure.classList.toggle("current", Number(figure.dataset.index) === current);
}

function step(offset) {
  const at = queue.indexOf(current);
  const next = queue[at < 0 ? 0 : at + offset];
  if (next !== undefined) openCell(next);
}

async function saveLabel(label) {
  if (!ready || saving) return;
  const annotator = $("annotator").value.trim();
  if (!annotator) {
    message("Enter your name first.", true);
    $("annotator").focus();
    return;
  }
  const i = current;
  const note = $("note").value.trim();
  saving = true;
  showLabel();
  try {
    await fetchJson("/api/label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: cells.key[i], annotator, label: label || null, note }),
    });
    if (label) labels[cells.key[i]] = { label, note };
    else delete labels[cells.key[i]];
    updateSummary();
    if ($("color").value === "label") drawPlot();
    message("");
    // the queue changes only with the filters, so "previous" goes back to this cell
    if (label && current === i) step(1);
  } catch (error) {
    message(error.message, true);
  } finally {
    saving = false;
    showLabel();
  }
}

function updateSummary() {
  const counts = { passed: {}, failed: {} };
  let total = 0;
  cells.key.forEach((key, i) => {
    const label = labels[key]?.label;
    if (!label) return;
    total += 1;
    const row = counts[cells.flags[i].length ? "failed" : "passed"];
    row[label] = (row[label] || 0) + 1;
  });
  $("progress").textContent =
    `${total.toLocaleString()} of ${cells.key.length.toLocaleString()} cells labeled`;
  $("agreement").tBodies[0].replaceChildren(
    ...Object.entries(counts).map(([name, row]) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = `automatic QC ${name}`;
      tr.append(th);
      for (const label of ["pass", "fail", "unsure"]) tr.insertCell().textContent = row[label] || 0;
      return tr;
    }),
  );
}

async function loadLabels() {
  const annotator = $("annotator").value.trim();
  localStorage.setItem("crop-qc-annotator", annotator);
  labels = annotator
    ? await fetchJson(`/api/labels?annotator=${encodeURIComponent(annotator)}`)
    : {};
  updateSummary();
  updateQueue();
  if (current !== null) {
    $("note").value = labels[cells.key[current]]?.note || "";
    showLabel();
  }
}

function setBlind() {
  const blind = $("blind").checked;
  $("color").querySelector('[value="qc"]').disabled = blind;
  if (blind && $("color").value === "qc") $("color").value = "patient";
  $("agreement").hidden = blind;
  if (current !== null) showInfo();
  drawPlot();
  drawGallery();
  if (current !== null && $("show-fov").checked) showFov();
}

async function start() {
  $("annotator").value = localStorage.getItem("crop-qc-annotator") || "";
  cells = await fetchJson("/api/cells");
  $("warnings").textContent = cells.warnings.join("\n");
  randomRank = cells.key.map(() => Math.random());
  keyIndex = new Map(cells.key.map((key, i) => [key, i]));
  coords = { umap: cells.umap, pca: cells.pca, pca_variance: cells.pca_variance };
  for (const set of cells.embedding_sets)
    $("embedding-set").append(new Option(`${set.label} (${set.n.toLocaleString()})`, set.name));
  for (const name of ["patient", "treatment", "tumor_type"]) {
    const values = unique(cells[name]);
    colorMaps[name] = Object.fromEntries(values.map((v, i) => [v, PALETTE[i] || "#555"]));
    fillSelect(`f-${name}`, values);
  }
  for (const name of unique(cells.qc)) QC_COLORS[name] ||= "#555"; // a filter that is new in 7a
  fillSelect("f-qc", ["passed", "failed", ...unique(cells.flags.flat())]);
  await loadLabels();
  showLabelButtonsDisabled();

  $("plot").on("plotly_click", (event) => {
    const i = event.points.find((p) => p.customdata !== undefined)?.customdata;
    if (i !== undefined) openCell(i);
  });
  for (const id of ["f-patient", "f-treatment", "f-tumor_type", "f-qc", "f-label", "order"])
    $(id).addEventListener("change", updateQueue);
  for (const id of ["embedding", "color"]) $(id).addEventListener("change", drawPlot);
  $("embedding-set").addEventListener("change", setEmbedding);
  $("dragmode").addEventListener("change", () =>
    Plotly.relayout("plot", { dragmode: $("dragmode").value }),
  );
  $("plot").on("plotly_selected", onSelected);
  // a double click on the plot also removes the lasso
  $("plot").on("plotly_deselect", () => {
    if (selection) clearSelection();
  });
  $("sel-sample").addEventListener("click", newSample);
  $("sel-clear").addEventListener("click", clearSelection);
  $("sel-review").addEventListener("click", () => {
    reviewSelection = !reviewSelection;
    updateSelectionBar();
    updateQueue();
    if (reviewSelection && !selection.has(current)) step(0);
  });
  $("show-fov").addEventListener("change", showFov);
  $("blind").addEventListener("change", setBlind);
  $("annotator").addEventListener("change", () =>
    loadLabels().catch((error) => message(error.message, true)),
  );
  $("outlines").addEventListener("change", () => {
    $("images").classList.toggle("hide-outlines", !$("outlines").checked);
    $("gallery").classList.toggle("hide-outlines", !$("outlines").checked);
  });
  $("prev").addEventListener("click", () => step(-1));
  $("next").addEventListener("click", () => step(1));
  for (const button of document.querySelectorAll("#label-buttons button"))
    button.addEventListener("click", () => saveLabel(button.dataset.label));
  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
    if (event.target.matches("select, input:not([type=checkbox])")) return;
    const key = event.key.toLowerCase();
    const keyLabels = { p: "pass", f: "fail", u: "unsure" };
    if (keyLabels[key]) saveLabel(keyLabels[key]);
    else if (key === "arrowright" && !$("next").disabled) step(1);
    else if (key === "arrowleft" && !$("prev").disabled) step(-1);
    else if (key === "o") $("outlines").click();
    else if (key === "w") $("show-fov").click();
    else if (key === "r" && selection) newSample();
    else if (key === "escape" && selection) clearSelection();
    else return;
    event.preventDefault();
  });
}

function showLabelButtonsDisabled() {
  for (const button of document.querySelectorAll("#label-buttons button")) button.disabled = true;
}

start().catch((error) => message(error.message, true));
