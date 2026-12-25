import {
  BLACK,
  DRAW,
  EMPTY,
  MCTS,
  PRESET_CONFIGS,
  WHITE,
  columnLabel,
  createGame,
  valueToBlackWinProb,
} from "./engine.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const ORT_CDN_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const ORT_LOCAL_BASE = new URL("./vendor/ort/", import.meta.url).href;

const dom = {
  app: document.getElementById("app"),
  presetBtns: [...document.querySelectorAll("[data-preset-btn]")],
  turnDot: document.getElementById("turn-dot"),
  statusText: document.getElementById("status-text"),
  presetSummary: document.getElementById("preset-summary"),
  progressFill: document.getElementById("progress-fill"),
  errorBanner: document.getElementById("error-banner"),
  c4PolicyStrip: document.getElementById("c4-policy-strip"),
  boardMount: document.getElementById("board-mount"),
  boardHintText: document.getElementById("board-hint-text"),
  lastMoveBadge: document.getElementById("last-move-badge"),
  evalModeBadge: document.getElementById("eval-mode-badge"),
  p1Label: document.getElementById("p1-label"),
  p2Label: document.getElementById("p2-label"),
  rawValue: document.getElementById("raw-value"),
  winbarMeter: document.getElementById("winbar-meter"),
  winbarP1: document.getElementById("winbar-p1"),
  heatmapToggle: document.getElementById("heatmap-toggle"),
  sourceBtns: [...document.querySelectorAll("[data-source-btn]")],
  candidateList: document.getElementById("candidate-list"),
  sideBtns: [...document.querySelectorAll("[data-side-btn]")],
  sideP1Btn: document.getElementById("side-p1-btn"),
  sideP2Btn: document.getElementById("side-p2-btn"),
  simSelect: document.getElementById("sim-select"),
  newGameBtn: document.getElementById("new-game-btn"),
  undoBtn: document.getElementById("undo-btn"),
  hintBtn: document.getElementById("hint-btn"),
  moveCountBadge: document.getElementById("move-count-badge"),
  metaArch: document.getElementById("meta-arch"),
  metaSize: document.getElementById("meta-size"),
  metaRuntime: document.getElementById("meta-runtime"),
  metaLatency: document.getElementById("meta-latency"),
  moveHistory: document.getElementById("move-history"),
};

let ortPromise = null;
let ortSourceLabel = "WASM (1T)";
let manifestPresets = null;
const sessionCache = new Map();
const sessionLocks = new Map();
const modelByteSizes = new Map();

const ui = {
  presetId: "connect4",
  preset: PRESET_CONFIGS.connect4,
  game: createGame(PRESET_CONFIGS.connect4),
  state: null,
  history: [],
  humanPlayer: BLACK,
  simulations: PRESET_CONFIGS.connect4.defaultSimulations,
  showHeatmap: true,
  heatmapSource: "auto",
  hoveredAction: null,
  hintAction: null,
  busy: false,
  loading: false,
  modelReady: false,
  error: null,
  currentEval: null,
  lastSearchInfo: null,
  mcts: null,
  activeController: null,
  loadToken: 0,
  svgParts: null,
};

function sideNames(preset = ui.preset) {
  if (preset.gameType === "connect4") {
    return { p1: "Red", p2: "Yellow", p1Short: "R", p2Short: "Y" };
  }
  return { p1: "Black", p2: "White", p1Short: "B", p2Short: "W" };
}

function sideColorHex(player, preset = ui.preset) {
  if (preset.gameType === "connect4") {
    return player === BLACK ? "#d63638" : "#eab308";
  }
  return player === BLACK ? "#18181b" : "#d6d3d1";
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "—";
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatSigned(val) {
  const n = Number.isFinite(val) ? val : 0;
  return `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    el.setAttribute(key, String(value));
  }
  return el;
}

async function loadOrt() {
  if (!ortPromise) {
    ortPromise = (async () => {
      let mod;
      let baseUrl = ORT_LOCAL_BASE;
      try {
        mod = await import(`${ORT_LOCAL_BASE}ort.wasm.min.mjs`);
        ortSourceLabel = "WASM (local)";
      } catch {
        baseUrl = ORT_CDN_BASE;
        mod = await import(`${ORT_CDN_BASE}ort.wasm.min.mjs`);
        ortSourceLabel = "WASM (CDN)";
      }
      const ort = mod?.InferenceSession ? mod : mod?.default;
      if (!ort?.InferenceSession) {
        throw new Error("Failed to initialize ONNX Runtime Web module.");
      }
      ort.env.wasm.wasmPaths = baseUrl;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.logLevel = "error";
      return ort;
    })();
  }
  return ortPromise;
}

async function loadManifestOnce() {
  if (manifestPresets !== null) return manifestPresets;
  try {
    const resp = await fetch("./models/manifest.json", { cache: "no-cache" });
    if (resp.ok) {
      const data = await resp.json();
      manifestPresets = data?.presets ?? {};
      for (const [id, entry] of Object.entries(manifestPresets)) {
        if (Number.isFinite(entry?.bytes)) {
          modelByteSizes.set(id, entry.bytes);
        }
      }
      return manifestPresets;
    }
  } catch {
    // Manifest is optional; fall back to PRESET_CONFIGS.
  }
  manifestPresets = {};
  return manifestPresets;
}

async function getSession(presetId) {
  if (sessionCache.has(presetId)) return sessionCache.get(presetId);
  const preset = PRESET_CONFIGS[presetId];
  const manifest = await loadManifestOnce();
  const entry = manifest[presetId] ?? {};
  const modelUrl = `./models/${entry.file ?? preset.file}`;

  const [ort, resp] = await Promise.all([loadOrt(), fetch(modelUrl)]);
  if (!resp.ok) {
    throw new Error(
      `Could not fetch ${modelUrl} (HTTP ${resp.status}). Export models with scripts/export_onnx.py and assemble dist/ with web/build.mjs.`,
    );
  }
  const buffer = await resp.arrayBuffer();
  modelByteSizes.set(presetId, buffer.byteLength);

  const session = await ort.InferenceSession.create(new Uint8Array(buffer), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  sessionCache.set(presetId, { ort, session });
  sessionLocks.set(presetId, Promise.resolve());
  return { ort, session };
}

function makeEvaluator(presetId) {
  return (inputBuf, rows, columns) => {
    const prev = sessionLocks.get(presetId) ?? Promise.resolve();
    const copy = new Float32Array(inputBuf);
    const run = prev.then(async () => {
      const { ort, session } = await getSession(presetId);
      const tensor = new ort.Tensor("float32", copy, [1, 2, rows, columns]);
      const outputs = await session.run({ state: tensor });
      const logitsTensor = outputs.policy_logits ?? Object.values(outputs)[0];
      const valueTensor = outputs.value ?? Object.values(outputs)[1];
      return {
        policyLogits: logitsTensor.data,
        value: Number(valueTensor.data[0]),
      };
    });
    sessionLocks.set(
      presetId,
      run.catch(() => {}),
    );
    return run;
  };
}

function abortActiveSearch() {
  if (ui.activeController) {
    ui.activeController.abort();
    ui.activeController = null;
  }
}

function setProgress(ratio, indeterminate = false) {
  dom.progressFill.classList.toggle("is-indeterminate", indeterminate);
  if (indeterminate) {
    dom.progressFill.classList.add("is-active");
    dom.progressFill.style.width = "";
  } else {
    const pct = Math.max(0, Math.min(100, ratio * 100));
    dom.progressFill.classList.toggle("is-active", pct > 0);
    dom.progressFill.style.width = `${pct}%`;
  }
}

function activePolicyArray() {
  if (!ui.currentEval) return null;
  if (ui.heatmapSource === "prior" || ui.currentEval.mode !== "mcts") {
    return ui.currentEval.priorPolicy;
  }
  return ui.currentEval.policy;
}

function isHumanTurn() {
  return (
    ui.modelReady &&
    !ui.loading &&
    !ui.busy &&
    ui.state !== null &&
    ui.state.winner === null &&
    ui.state.player === ui.humanPlayer
  );
}

function buildConnect4Svg() {
  const { rows, columns } = ui.game;
  const cell = 72;
  const pad = 16;
  const width = columns * cell + pad * 2;
  const height = rows * cell + pad * 2;
  const holeR = 27.5;

  const svg = svgEl("svg", {
    class: "board-svg",
    viewBox: `0 0 ${width} ${height}`,
    role: "grid",
    "aria-label": "Connect4 6 by 7 board",
  });

  const defs = svgEl("defs");
  const frameGrad = svgEl("linearGradient", { id: "c4-frame", x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
  frameGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#2563a8" }),
    svgEl("stop", { offset: "100%", "stop-color": "#163d6e" }),
  );
  const redGrad = svgEl("radialGradient", { id: "c4-red", cx: "35%", cy: "30%", r: "70%" });
  redGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#f87171" }),
    svgEl("stop", { offset: "55%", "stop-color": "#d63638" }),
    svgEl("stop", { offset: "100%", "stop-color": "#991b1b" }),
  );
  const yellowGrad = svgEl("radialGradient", { id: "c4-yellow", cx: "35%", cy: "30%", r: "70%" });
  yellowGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#fef08a" }),
    svgEl("stop", { offset: "55%", "stop-color": "#eab308" }),
    svgEl("stop", { offset: "100%", "stop-color": "#a16207" }),
  );

  const mask = svgEl("mask", { id: "c4-holes-mask" });
  mask.append(svgEl("rect", { x: 0, y: 0, width, height, fill: "#ffffff" }));
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      mask.append(
        svgEl("circle", {
          cx: pad + c * cell + cell / 2,
          cy: pad + r * cell + cell / 2,
          r: holeR,
          fill: "#000000",
        }),
      );
    }
  }
  defs.append(frameGrad, redGrad, yellowGrad, mask);
  svg.append(defs);

  // Recessed hole backdrop
  svg.append(svgEl("rect", { x: 0, y: 0, width, height, rx: 14, fill: "#e7e1d6" }));

  const hoverLayer = svgEl("g");
  const heatLayer = svgEl("g");
  const discLayer = svgEl("g");
  svg.append(hoverLayer, heatLayer, discLayer);

  // Frame overlay with circular cutouts
  svg.append(
    svgEl("rect", {
      x: 0,
      y: 0,
      width,
      height,
      rx: 14,
      fill: "url(#c4-frame)",
      mask: "url(#c4-holes-mask)",
      "pointer-events": "none",
    }),
  );

  // Subtle rim around each slot
  const rimLayer = svgEl("g", { fill: "none", stroke: "rgba(15, 23, 42, 0.25)", "stroke-width": 2, "pointer-events": "none" });
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      rimLayer.append(
        svgEl("circle", {
          cx: pad + c * cell + cell / 2,
          cy: pad + r * cell + cell / 2,
          r: holeR,
        }),
      );
    }
  }
  svg.append(rimLayer);

  const markerLayer = svgEl("g", { "pointer-events": "none" });
  const hitLayer = svgEl("g");
  svg.append(markerLayer, hitLayer);

  const colHits = [];
  for (let c = 0; c < columns; c += 1) {
    const x = pad + c * cell;
    const hit = svgEl("rect", {
      class: "board-cell-hit",
      x,
      y: 0,
      width: cell,
      height,
      fill: "transparent",
      tabindex: 0,
      role: "button",
      "data-col": c,
      "aria-label": `Drop disc in column ${c + 1}`,
    });
    const focusRing = svgEl("rect", {
      class: "cell-focus-ring",
      x: x + 3,
      y: 4,
      width: cell - 6,
      height: height - 8,
      rx: 10,
      fill: "none",
      stroke: "#5eead4",
      "stroke-width": 3,
    });
    hit.addEventListener("mouseenter", () => setHoveredColumn(c));
    hit.addEventListener("mouseleave", () => setHoveredAction(null));
    hit.addEventListener("focus", () => setHoveredColumn(c));
    hit.addEventListener("blur", () => setHoveredAction(null));
    hit.addEventListener("click", () => handleColumnClick(c));
    hit.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        handleColumnClick(c);
      }
    });
    hitLayer.append(hit, focusRing);
    colHits.push(hit);
  }

  dom.boardMount.className = "board-mount board-mount--c4";
  dom.boardMount.replaceChildren(svg);
  dom.c4PolicyStrip.hidden = false;
  dom.c4PolicyStrip.replaceChildren();
  const stripCols = [];
  for (let c = 0; c < columns; c += 1) {
    const item = document.createElement("div");
    item.className = "c4-col-meter";
    const pct = document.createElement("span");
    pct.className = "c4-col-pct";
    pct.textContent = "";
    const wrap = document.createElement("div");
    wrap.className = "c4-col-bar-wrap";
    const bar = document.createElement("div");
    bar.className = "c4-col-bar";
    bar.style.height = "0%";
    wrap.append(bar);
    const num = document.createElement("span");
    num.className = "c4-col-num";
    num.textContent = String(c + 1);
    item.append(pct, wrap, num);
    dom.c4PolicyStrip.append(item);
    stripCols.push({ item, pct, bar });
  }

  ui.svgParts = {
    kind: "connect4",
    cell,
    pad,
    holeR,
    hoverLayer,
    heatLayer,
    discLayer,
    markerLayer,
    colHits,
    stripCols,
  };
}

function buildGomokuSvg() {
  const { rows, columns } = ui.game;
  const size = 600;
  const margin = rows <= 9 ? 46 : 36;
  const span = size - margin * 2;
  const step = span / (rows - 1);
  const stoneR = step * (rows <= 9 ? 0.43 : 0.44);

  const svg = svgEl("svg", {
    class: "board-svg",
    viewBox: `0 0 ${size} ${size}`,
    role: "grid",
    "aria-label": `Gomoku ${rows} by ${columns} board`,
  });

  const defs = svgEl("defs");
  const woodGrad = svgEl("linearGradient", { id: "gmk-wood", x1: "0%", y1: "0%", x2: "100%", y2: "100%" });
  woodGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#f0cf92" }),
    svgEl("stop", { offset: "55%", "stop-color": "#e5bc74" }),
    svgEl("stop", { offset: "100%", "stop-color": "#d6a456" }),
  );
  const blackGrad = svgEl("radialGradient", { id: "gmk-black", cx: "34%", cy: "28%", r: "70%" });
  blackGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#52525b" }),
    svgEl("stop", { offset: "42%", "stop-color": "#18181b" }),
    svgEl("stop", { offset: "100%", "stop-color": "#09090b" }),
  );
  const whiteGrad = svgEl("radialGradient", { id: "gmk-white", cx: "34%", cy: "28%", r: "72%" });
  whiteGrad.append(
    svgEl("stop", { offset: "0%", "stop-color": "#ffffff" }),
    svgEl("stop", { offset: "72%", "stop-color": "#f5f5f4" }),
    svgEl("stop", { offset: "100%", "stop-color": "#d6d3d1" }),
  );
  defs.append(woodGrad, blackGrad, whiteGrad);
  svg.append(defs);

  svg.append(
    svgEl("rect", {
      x: 0,
      y: 0,
      width: size,
      height: size,
      rx: 12,
      fill: "url(#gmk-wood)",
      stroke: "#a17233",
      "stroke-width": 2.5,
    }),
  );

  // Grid lines
  const grid = svgEl("g", { stroke: "#5c401f", "stroke-width": rows <= 9 ? 1.4 : 1.1 });
  for (let i = 0; i < rows; i += 1) {
    const pos = margin + i * step;
    grid.append(
      svgEl("line", { x1: margin, y1: pos, x2: size - margin, y2: pos }),
      svgEl("line", { x1: pos, y1: margin, x2: pos, y2: size - margin }),
    );
  }
  svg.append(grid);

  // Coordinate labels
  const labelSize = rows <= 9 ? 13 : 11;
  const labels = svgEl("g", {
    fill: "#4a3216",
    "font-size": labelSize,
    "font-weight": 600,
    "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
    "text-anchor": "middle",
    "dominant-baseline": "central",
  });
  for (let c = 0; c < columns; c += 1) {
    const x = margin + c * step;
    const lbl = svgEl("text", { x, y: margin * 0.42 });
    lbl.textContent = columnLabel(c);
    labels.append(lbl);
  }
  for (let r = 0; r < rows; r += 1) {
    const y = margin + r * step;
    const lbl = svgEl("text", { x: margin * 0.42, y });
    lbl.textContent = String(r + 1);
    labels.append(lbl);
  }
  svg.append(labels);

  // Star points
  const stars = svgEl("g", { fill: "#4a3216" });
  for (const [r, c] of ui.game.starPoints()) {
    stars.append(
      svgEl("circle", {
        cx: margin + c * step,
        cy: margin + r * step,
        r: rows <= 9 ? 4 : 3.2,
      }),
    );
  }
  svg.append(stars);

  const heatLayer = svgEl("g", { "pointer-events": "none" });
  const hoverLayer = svgEl("g", { "pointer-events": "none" });
  const stoneLayer = svgEl("g", { "pointer-events": "none" });
  const markerLayer = svgEl("g", { "pointer-events": "none" });
  const hitLayer = svgEl("g");
  svg.append(heatLayer, hoverLayer, stoneLayer, markerLayer, hitLayer);

  const cellHits = [];
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const action = r * columns + c;
      const cx = margin + c * step;
      const cy = margin + r * step;
      const hit = svgEl("rect", {
        class: "board-cell-hit",
        x: cx - step / 2,
        y: cy - step / 2,
        width: step,
        height: step,
        fill: "transparent",
        tabindex: action === Math.floor((rows * columns) / 2) ? 0 : -1,
        role: "button",
        "data-action": action,
        "data-row": r,
        "data-col": c,
        "aria-label": `Place stone at ${ui.game.formatAction(action)}`,
      });
      const focusRing = svgEl("circle", {
        class: "cell-focus-ring",
        cx,
        cy,
        r: stoneR * 0.92,
        fill: "none",
        stroke: "#0f766e",
        "stroke-width": 2.5,
      });
      hit.addEventListener("mouseenter", () => setHoveredAction(action));
      hit.addEventListener("mouseleave", () => setHoveredAction(null));
      hit.addEventListener("focus", () => setHoveredAction(action));
      hit.addEventListener("blur", () => setHoveredAction(null));
      hit.addEventListener("click", () => handleCellClick(action));
      hit.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          handleCellClick(action);
        }
      });
      hitLayer.append(hit, focusRing);
      cellHits.push(hit);
    }
  }

  dom.boardMount.className = "board-mount";
  dom.boardMount.replaceChildren(svg);
  dom.c4PolicyStrip.hidden = true;
  dom.c4PolicyStrip.replaceChildren();

  ui.svgParts = {
    kind: "gomoku",
    margin,
    step,
    stoneR,
    heatLayer,
    hoverLayer,
    stoneLayer,
    markerLayer,
    cellHits,
  };
}

function buildBoardSvg() {
  if (ui.game.gameType === "connect4") {
    buildConnect4Svg();
  } else {
    buildGomokuSvg();
  }
}

function renderConnect4Board() {
  const { cell, pad, holeR, hoverLayer, heatLayer, discLayer, markerLayer, colHits, stripCols } =
    ui.svgParts;
  const { rows, columns } = ui.game;
  const { cells, lastAction, winningLine, winner } = ui.state;
  const policy = ui.showHeatmap && winner === null ? activePolicyArray() : null;
  const interactive = isHumanTurn();

  // Compute max legal policy for normalized visual intensity.
  let maxP = 0;
  let bestCol = -1;
  const colDrops = new Array(columns);
  for (let c = 0; c < columns; c += 1) {
    const drop = ui.game.dropActionForColumn(cells, c);
    colDrops[c] = drop;
    if (policy && drop !== null && policy[drop] > maxP) {
      maxP = policy[drop];
      bestCol = c;
    }
  }

  // Hover column tint & ghost disc
  hoverLayer.replaceChildren();
  const hoveredCol = ui.hoveredAction !== null ? ui.hoveredAction % columns : -1;
  if (interactive && hoveredCol >= 0 && colDrops[hoveredCol] !== null) {
    const drop = colDrops[hoveredCol];
    const r = Math.floor(drop / columns);
    hoverLayer.append(
      svgEl("rect", {
        x: pad + hoveredCol * cell,
        y: 0,
        width: cell,
        height: rows * cell + pad * 2,
        fill: "rgba(15, 118, 110, 0.14)",
      }),
      svgEl("circle", {
        cx: pad + hoveredCol * cell + cell / 2,
        cy: pad + r * cell + cell / 2,
        r: holeR - 1,
        fill: ui.humanPlayer === BLACK ? "url(#c4-red)" : "url(#c4-yellow)",
        "fill-opacity": 0.42,
      }),
    );
  }

  // Heatmap overlays in landing slots + top policy strip
  heatLayer.replaceChildren();
  for (let c = 0; c < columns; c += 1) {
    const drop = colDrops[c];
    const p = policy && drop !== null ? policy[drop] : 0;
    const strip = stripCols[c];
    strip.item.classList.toggle("is-hovered", c === hoveredCol);
    strip.item.classList.toggle("is-best", c === bestCol && p > 0);
    if (policy && drop !== null && p >= 0.01) {
      strip.pct.textContent = `${Math.round(p * 100)}%`;
      strip.bar.style.height = `${Math.max(8, Math.round((maxP > 0 ? p / maxP : 0) * 100))}%`;
    } else {
      strip.pct.textContent = "";
      strip.bar.style.height = "0%";
    }

    if (policy && drop !== null && maxP > 0 && p > 0.01) {
      const r = Math.floor(drop / columns);
      const strength = Math.sqrt(p / maxP);
      const cx = pad + c * cell + cell / 2;
      const cy = pad + r * cell + cell / 2;
      heatLayer.append(
        svgEl("circle", {
          class: "heatmap-cell",
          "data-action": drop,
          cx,
          cy,
          r: holeR * (0.48 + 0.42 * strength),
          fill: "#0d9488",
          "fill-opacity": (0.16 + 0.56 * strength).toFixed(2),
        }),
      );
    }

    const disabled = !interactive || drop === null;
    colHits[c].setAttribute("aria-disabled", String(disabled));
    colHits[c].setAttribute("tabindex", disabled ? "-1" : "0");
    colHits[c].setAttribute(
      "data-action",
      drop !== null ? String(drop) : "",
    );
  }

  // Discs
  discLayer.replaceChildren();
  for (let i = 0; i < cells.length; i += 1) {
    const val = cells[i];
    if (val === EMPTY) continue;
    const r = Math.floor(i / columns);
    const c = i % columns;
    const disc = svgEl("circle", {
      cx: pad + c * cell + cell / 2,
      cy: pad + r * cell + cell / 2,
      r: holeR + 0.5,
      fill: val === BLACK ? "url(#c4-red)" : "url(#c4-yellow)",
      class: i === lastAction ? "disc-new" : "",
    });
    discLayer.append(disc);
  }

  // Markers (last move, winning line, hint)
  markerLayer.replaceChildren();
  if (lastAction !== null) {
    const r = Math.floor(lastAction / columns);
    const c = lastAction % columns;
    markerLayer.append(
      svgEl("circle", {
        cx: pad + c * cell + cell / 2,
        cy: pad + r * cell + cell / 2,
        r: 5.5,
        fill: "#ffffff",
        "fill-opacity": 0.9,
      }),
    );
  }
  if (winningLine) {
    for (const idx of winningLine) {
      const r = Math.floor(idx / columns);
      const c = idx % columns;
      markerLayer.append(
        svgEl("circle", {
          cx: pad + c * cell + cell / 2,
          cy: pad + r * cell + cell / 2,
          r: holeR - 4,
          fill: "none",
          stroke: "#ffffff",
          "stroke-width": 4,
        }),
      );
    }
  }
  if (ui.hintAction !== null && winner === null) {
    const r = Math.floor(ui.hintAction / columns);
    const c = ui.hintAction % columns;
    markerLayer.append(
      svgEl("circle", {
        class: "hint-ring",
        cx: pad + c * cell + cell / 2,
        cy: pad + r * cell + cell / 2,
        r: holeR - 3,
        fill: "none",
        stroke: "#2dd4bf",
        "stroke-width": 4,
      }),
    );
  }
}

function renderGomokuBoard() {
  const { margin, step, stoneR, heatLayer, hoverLayer, stoneLayer, markerLayer, cellHits } =
    ui.svgParts;
  const { rows, columns } = ui.game;
  const { cells, lastAction, winningLine, winner } = ui.state;
  const policy = ui.showHeatmap && winner === null ? activePolicyArray() : null;
  const interactive = isHumanTurn();

  let maxP = 0;
  let bestAction = -1;
  if (policy) {
    for (let i = 0; i < policy.length; i += 1) {
      if (cells[i] === EMPTY && policy[i] > maxP) {
        maxP = policy[i];
        bestAction = i;
      }
    }
  }

  // Heatmap overlay
  heatLayer.replaceChildren();
  if (policy && maxP > 0) {
    const minVisible = rows <= 9 ? 0.01 : 0.008;
    const minLabel = rows <= 9 ? 0.04 : 0.06;
    for (let i = 0; i < policy.length; i += 1) {
      if (cells[i] !== EMPTY) continue;
      const p = policy[i];
      if (p < minVisible) continue;
      const strength = Math.sqrt(p / maxP);
      const r = Math.floor(i / columns);
      const c = i % columns;
      const cx = margin + c * step;
      const cy = margin + r * step;
      const radius = stoneR * (0.48 + 0.44 * strength);
      heatLayer.append(
        svgEl("circle", {
          class: "heatmap-cell",
          "data-action": i,
          cx,
          cy,
          r: radius,
          fill: "#0d9488",
          "fill-opacity": (0.16 + 0.66 * strength).toFixed(2),
          stroke: i === bestAction ? "#ccfbf1" : "none",
          "stroke-width": i === bestAction ? 1.8 : 0,
        }),
      );
      if (p >= minLabel) {
        const txt = svgEl("text", {
          x: cx,
          y: cy,
          "text-anchor": "middle",
          "dominant-baseline": "central",
          "font-size": rows <= 9 ? 11.5 : 9,
          "font-weight": 700,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
          fill: strength > 0.62 ? "#ffffff" : "#042f2e",
        });
        txt.textContent = `${Math.round(p * 100)}`;
        heatLayer.append(txt);
      }
    }
  }

  // Hover ghost stone
  hoverLayer.replaceChildren();
  if (
    interactive &&
    ui.hoveredAction !== null &&
    cells[ui.hoveredAction] === EMPTY
  ) {
    const r = Math.floor(ui.hoveredAction / columns);
    const c = ui.hoveredAction % columns;
    hoverLayer.append(
      svgEl("circle", {
        cx: margin + c * step,
        cy: margin + r * step,
        r: stoneR,
        fill: ui.humanPlayer === BLACK ? "url(#gmk-black)" : "url(#gmk-white)",
        "fill-opacity": 0.45,
        stroke: ui.humanPlayer === BLACK ? "#09090b" : "#57534e",
        "stroke-opacity": 0.45,
        "stroke-width": 1,
      }),
    );
  }

  // Stones
  stoneLayer.replaceChildren();
  for (let i = 0; i < cells.length; i += 1) {
    const val = cells[i];
    if (val === EMPTY) continue;
    const r = Math.floor(i / columns);
    const c = i % columns;
    const cx = margin + c * step;
    const cy = margin + r * step;
    stoneLayer.append(
      svgEl("circle", {
        cx: cx + 1.2,
        cy: cy + 1.8,
        r: stoneR,
        fill: "rgba(28, 25, 23, 0.24)",
      }),
      svgEl("circle", {
        cx,
        cy,
        r: stoneR,
        fill: val === BLACK ? "url(#gmk-black)" : "url(#gmk-white)",
        stroke: val === BLACK ? "#09090b" : "#78716c",
        "stroke-width": 0.9,
        class: i === lastAction ? "stone-new" : "",
      }),
    );
  }

  // Markers
  markerLayer.replaceChildren();
  if (lastAction !== null) {
    const r = Math.floor(lastAction / columns);
    const c = lastAction % columns;
    markerLayer.append(
      svgEl("circle", {
        cx: margin + c * step,
        cy: margin + r * step,
        r: Math.max(3, stoneR * 0.24),
        fill: "#dc2626",
      }),
    );
  }
  if (winningLine) {
    for (const idx of winningLine) {
      const r = Math.floor(idx / columns);
      const c = idx % columns;
      markerLayer.append(
        svgEl("circle", {
          cx: margin + c * step,
          cy: margin + r * step,
          r: stoneR * 0.72,
          fill: "none",
          stroke: "#f59e0b",
          "stroke-width": 2.8,
        }),
      );
    }
  }
  if (ui.hintAction !== null && winner === null) {
    const r = Math.floor(ui.hintAction / columns);
    const c = ui.hintAction % columns;
    markerLayer.append(
      svgEl("circle", {
        class: "hint-ring",
        cx: margin + c * step,
        cy: margin + r * step,
        r: stoneR * 0.96,
        fill: "none",
        stroke: "#0f766e",
        "stroke-width": 3,
      }),
    );
  }

  for (let i = 0; i < cellHits.length; i += 1) {
    const disabled = !interactive || cells[i] !== EMPTY;
    cellHits[i].setAttribute("aria-disabled", String(disabled));
  }
}

function renderBoard() {
  if (!ui.svgParts || !ui.state) return;
  if (ui.svgParts.kind === "connect4") {
    renderConnect4Board();
  } else {
    renderGomokuBoard();
  }
}

function renderEvaluation() {
  const names = sideNames();
  const isC4 = ui.preset.gameType === "connect4";
  dom.winbarMeter.className = `winbar-track ${isC4 ? "winbar-track--c4" : "winbar-track--gomoku"}`;

  let p1Prob = 0.5;
  let valueDisplay = "v = —";
  if (ui.state.winner === BLACK) {
    p1Prob = 1;
    valueDisplay = "v = +1.00";
  } else if (ui.state.winner === WHITE) {
    p1Prob = 0;
    valueDisplay = "v = -1.00";
  } else if (ui.state.winner === DRAW) {
    p1Prob = 0.5;
    valueDisplay = "v = 0.00";
  } else if (ui.currentEval) {
    p1Prob = valueToBlackWinProb(ui.currentEval.value, ui.state.player);
    valueDisplay = `v = ${formatSigned(ui.currentEval.value)}`;
  }

  const p1Pct = Math.round(p1Prob * 100);
  const p2Pct = 100 - p1Pct;
  dom.p1Label.textContent = `${names.p1} ${p1Pct}%`;
  dom.p2Label.textContent = `${names.p2} ${p2Pct}%`;
  dom.rawValue.textContent = valueDisplay;
  dom.winbarP1.style.width = `${p1Pct}%`;
  dom.winbarMeter.setAttribute("aria-valuenow", String(p1Pct));

  const usingMcts =
    ui.currentEval?.mode === "mcts" && ui.heatmapSource !== "prior";
  dom.evalModeBadge.textContent = ui.currentEval
    ? usingMcts
      ? `MCTS (${ui.currentEval.sims})`
      : "Prior"
    : "Idle";

  const policy = activePolicyArray();
  dom.candidateList.replaceChildren();
  if (!ui.currentEval || !policy || ui.state.winner !== null) {
    const li = document.createElement("li");
    li.className = "candidate-empty";
    li.textContent =
      ui.state.winner !== null
        ? "Game finished."
        : ui.loading
          ? "Loading ONNX model…"
          : "No candidate moves available.";
    dom.candidateList.append(li);
    return;
  }

  const rows = [];
  for (let i = 0; i < ui.currentEval.actions.length; i += 1) {
    const action = ui.currentEval.actions[i];
    rows.push({
      action,
      prob: policy[action] ?? 0,
      visits: ui.currentEval.visits ? ui.currentEval.visits[i] : 0,
      q: ui.currentEval.qValues ? ui.currentEval.qValues[i] : null,
    });
  }
  rows.sort((a, b) => b.prob - a.prob || b.visits - a.visits);
  const top = rows.slice(0, 5);
  const topProb = top[0]?.prob || 1;
  const canClick = isHumanTurn();

  for (const row of top) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "candidate-btn";
    btn.disabled = !canClick;

    const coord = document.createElement("span");
    coord.className = "cand-coord";
    coord.textContent =
      ui.game.gameType === "connect4"
        ? `Col ${ui.game.formatAction(row.action)}`
        : ui.game.formatAction(row.action);

    const track = document.createElement("span");
    track.className = "cand-bar-track";
    const fill = document.createElement("span");
    fill.className = "cand-bar-fill";
    fill.style.width =
      row.prob > 0 ? `${Math.max(3, Math.round((row.prob / topProb) * 100))}%` : "0%";
    track.append(fill);

    const pct = document.createElement("span");
    pct.className = "cand-pct";
    pct.textContent = `${(row.prob * 100).toFixed(1)}%`;

    const extra = document.createElement("span");
    extra.className = "cand-extra";
    extra.textContent = usingMcts && row.visits > 0 ? `${Math.round(row.visits)}v` : "";

    btn.append(coord, track, pct, extra);
    btn.addEventListener("mouseenter", () => setHoveredAction(row.action));
    btn.addEventListener("mouseleave", () => setHoveredAction(null));
    btn.addEventListener("click", () => handlePlayAction(row.action));
    li.append(btn);
    dom.candidateList.append(li);
  }
}

function renderStatusAndControls() {
  const names = sideNames();
  const isC4 = ui.preset.gameType === "connect4";
  dom.presetSummary.textContent = ui.preset.summary;
  dom.sideP1Btn.textContent = `1st (${names.p1})`;
  dom.sideP2Btn.textContent = `2nd (${names.p2})`;

  for (const btn of dom.presetBtns) {
    const active = btn.dataset.presetBtn === ui.presetId;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const btn of dom.sideBtns) {
    const active = Number(btn.dataset.sideBtn) === ui.humanPlayer;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  for (const btn of dom.sourceBtns) {
    const active = btn.dataset.sourceBtn === ui.heatmapSource;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }

  let statusKey = "ready";
  let statusText = "";
  let dotClass = "turn-dot";

  if (ui.error) {
    statusKey = "error";
    statusText = "Model failed to load";
    dotClass += " turn-dot--p1-c4";
  } else if (ui.loading) {
    statusKey = "loading";
    statusText = `Loading ${ui.preset.shortName} ONNX model…`;
    dotClass += " turn-dot--busy";
  } else if (ui.busy) {
    statusKey = "thinking";
    const info = ui.lastSearchInfo;
    statusText = info
      ? `${info.label} (${info.completed}/${info.total} sims)…`
      : "Thinking…";
    dotClass += " turn-dot--busy";
  } else if (ui.state.winner === DRAW) {
    statusKey = "draw";
    statusText = "Draw game";
    dotClass += isC4 ? " turn-dot--p2-c4" : " turn-dot--p2-gomoku";
  } else if (ui.state.winner !== null) {
    statusKey = "finished";
    const humanWon = ui.state.winner === ui.humanPlayer;
    const winName = ui.state.winner === BLACK ? names.p1 : names.p2;
    statusText = humanWon ? `You win (${winName})` : `AI wins (${winName})`;
    dotClass +=
      ui.state.winner === BLACK
        ? isC4
          ? " turn-dot--p1-c4"
          : " turn-dot--p1-gomoku"
        : isC4
          ? " turn-dot--p2-c4"
          : " turn-dot--p2-gomoku";
  } else {
    const yourTurn = ui.state.player === ui.humanPlayer;
    const activeName = ui.state.player === BLACK ? names.p1 : names.p2;
    statusText = yourTurn
      ? `Your turn · ${activeName}`
      : `AI turn · ${activeName}`;
    dotClass +=
      ui.state.player === BLACK
        ? isC4
          ? " turn-dot--p1-c4"
          : " turn-dot--p1-gomoku"
        : isC4
          ? " turn-dot--p2-c4"
          : " turn-dot--p2-gomoku";
  }

  dom.statusText.textContent = statusText;
  dom.turnDot.className = dotClass;
  dom.app.dataset.status = statusKey;
  dom.app.dataset.preset = ui.presetId;
  dom.app.dataset.moves = String(ui.state.moveCount);
  dom.app.dataset.modelReady = String(ui.modelReady);
  dom.app.dataset.winner =
    ui.state.winner === null ? "" : String(ui.state.winner);

  dom.errorBanner.hidden = !ui.error;
  if (ui.error) dom.errorBanner.textContent = ui.error;

  dom.undoBtn.disabled = ui.history.length === 0 || ui.loading;
  dom.hintBtn.disabled = !isHumanTurn();
  dom.boardHintText.textContent = isC4
    ? "Click any column to drop a disc. Use Hint for an MCTS check."
    : "Click any empty intersection to place a stone. Freestyle 5+ in a row wins.";

  if (ui.state.lastAction !== null) {
    const lastMover = -ui.state.player;
    const moverName = lastMover === BLACK ? names.p1Short : names.p2Short;
    const moveLabel = isC4
      ? `Col ${ui.game.formatAction(ui.state.lastAction)}`
      : ui.game.formatAction(ui.state.lastAction);
    dom.lastMoveBadge.textContent = `Last: ${moverName} ${moveLabel}`;
    dom.lastMoveBadge.hidden = false;
  } else {
    dom.lastMoveBadge.hidden = true;
  }

  const mEntry = manifestPresets?.[ui.presetId];
  const filters = mEntry?.convFilters ?? 64;
  const blocks =
    mEntry?.residualBlocks ?? (ui.presetId === "gomoku_15_15" ? 6 : 4);
  dom.metaArch.textContent = `${filters} ch · ${blocks} res`;
  dom.metaSize.textContent = formatBytes(modelByteSizes.get(ui.presetId));
  dom.metaRuntime.textContent = ortSourceLabel;
  if (ui.currentEval) {
    const ms = ui.currentEval.elapsedMs;
    dom.metaLatency.textContent =
      ui.currentEval.cached || ms < 1 ? "<1 ms (cached)" : `${Math.round(ms)} ms`;
  } else {
    dom.metaLatency.textContent = "—";
  }
  dom.moveCountBadge.textContent = `${ui.state.moveCount} ${ui.state.moveCount === 1 ? "ply" : "plies"}`;

  // Move history
  dom.moveHistory.replaceChildren();
  if (ui.history.length === 0) {
    const empty = document.createElement("span");
    empty.className = "history-empty";
    empty.textContent = "No moves yet.";
    dom.moveHistory.append(empty);
  } else {
    ui.history.forEach((entry, idx) => {
      const chip = document.createElement("span");
      chip.className = "move-chip";
      const dot = document.createElement("span");
      dot.className = "move-chip-dot";
      dot.style.background = sideColorHex(entry.player);
      if (!isC4 && entry.player === WHITE) {
        dot.style.border = "1px solid #78716c";
      }
      const txt = document.createTextNode(
        `${idx + 1}. ${isC4 ? "C" : ""}${ui.game.formatAction(entry.action)}`,
      );
      chip.append(dot, txt);
      dom.moveHistory.append(chip);
    });
    dom.moveHistory.scrollTop = dom.moveHistory.scrollHeight;
  }
}

function renderAll() {
  renderStatusAndControls();
  renderEvaluation();
  renderBoard();
}

function setHoveredAction(action) {
  if (ui.hoveredAction === action) return;
  ui.hoveredAction = action;
  renderBoard();
}

function setHoveredColumn(col) {
  const drop = ui.game.dropActionForColumn(ui.state.cells, col);
  setHoveredAction(drop);
}

function populateSimOptions() {
  dom.simSelect.replaceChildren();
  for (const opt of ui.preset.simOptions) {
    const el = document.createElement("option");
    el.value = String(opt.value);
    el.textContent = opt.label;
    if (opt.value === ui.simulations) el.selected = true;
    dom.simSelect.append(el);
  }
}

async function refreshPriorEval() {
  if (!ui.modelReady || !ui.mcts || ui.state.winner !== null) return;
  abortActiveSearch();
  const controller = new AbortController();
  ui.activeController = controller;
  const started = performance.now();
  try {
    const root = await ui.mcts.evaluateRoot(ui.state, { signal: controller.signal });
    if (controller.signal.aborted) return;
    ui.currentEval = {
      mode: "prior",
      sims: 1,
      policy: root.policy,
      priorPolicy: root.policy,
      actions: root.actions,
      visits: null,
      qValues: null,
      priors: root.priors,
      value: root.value,
      elapsedMs: performance.now() - started,
      cached: root.evaluations === 0,
    };
    renderAll();
  } catch (err) {
    if (err?.name !== "AbortError") {
      ui.error = err?.message ?? String(err);
      renderAll();
    }
  } finally {
    if (ui.activeController === controller) ui.activeController = null;
  }
}

async function runSearch(label, simulations) {
  abortActiveSearch();
  const controller = new AbortController();
  ui.activeController = controller;
  ui.busy = true;
  ui.lastSearchInfo = { label, completed: 0, total: simulations };
  setProgress(0.02, false);
  renderStatusAndControls();

  const started = performance.now();
  try {
    const result = await ui.mcts.search(ui.state, {
      simulations,
      signal: controller.signal,
      yieldEvery: ui.presetId === "gomoku_15_15" ? 1 : 2,
      onProgress: ({ completed, total }) => {
        ui.lastSearchInfo = { label, completed, total };
        setProgress(total > 0 ? completed / total : 1, false);
        const info = ui.lastSearchInfo;
        dom.statusText.textContent = `${info.label} (${info.completed}/${info.total} sims)…`;
      },
    });
    return { result, elapsedMs: performance.now() - started };
  } finally {
    if (ui.activeController === controller) ui.activeController = null;
    ui.busy = false;
    ui.lastSearchInfo = null;
    setProgress(0, false);
  }
}

async function runAiTurn() {
  if (!ui.modelReady || ui.loading || ui.state.winner !== null) return;
  if (ui.state.player === ui.humanPlayer) return;
  try {
    const { result, elapsedMs } = await runSearch("AI thinking", ui.simulations);
    if (result.bestAction === null || ui.state.winner !== null) {
      renderAll();
      return;
    }
    const prevPlayer = ui.state.player;
    ui.history.push({ state: ui.state, action: result.bestAction, player: prevPlayer });
    ui.state = ui.game.applyAction(ui.state, result.bestAction);
    ui.hintAction = null;
    ui.hoveredAction = null;
    ui.currentEval = {
      mode: ui.simulations > 1 ? "mcts" : "prior",
      sims: ui.simulations,
      policy: result.policy,
      priorPolicy: result.priorPolicy,
      actions: result.actions,
      visits: result.visits,
      qValues: result.qValues,
      priors: result.priors,
      value: -result.rootValue,
      elapsedMs,
    };
    renderAll();
    if (ui.state.winner === null) {
      await refreshPriorEval();
    }
  } catch (err) {
    if (err?.name !== "AbortError") {
      ui.error = err?.message ?? String(err);
      renderAll();
    }
  }
}

function handleColumnClick(col) {
  if (!isHumanTurn()) return;
  const drop = ui.game.dropActionForColumn(ui.state.cells, col);
  if (drop !== null) handlePlayAction(drop);
}

function handleCellClick(action) {
  if (!isHumanTurn()) return;
  handlePlayAction(action);
}

function handlePlayAction(action) {
  if (!isHumanTurn()) return;
  if (!ui.game.isLegal(ui.state.cells, action)) return;
  const prevPlayer = ui.state.player;
  ui.history.push({ state: ui.state, action, player: prevPlayer });
  ui.state = ui.game.applyAction(ui.state, action);
  ui.hintAction = null;
  ui.hoveredAction = null;
  ui.currentEval = null;
  renderAll();
  if (ui.state.winner === null) {
    void runAiTurn();
  }
}

async function handleHint() {
  if (!isHumanTurn()) return;
  const sims = Math.max(8, ui.simulations);
  try {
    const { result, elapsedMs } = await runSearch("Searching hint", sims);
    ui.hintAction = result.bestAction;
    ui.currentEval = {
      mode: "mcts",
      sims,
      policy: result.policy,
      priorPolicy: result.priorPolicy,
      actions: result.actions,
      visits: result.visits,
      qValues: result.qValues,
      priors: result.priors,
      value: result.rootValue,
      elapsedMs,
    };
    renderAll();
  } catch (err) {
    if (err?.name !== "AbortError") {
      ui.error = err?.message ?? String(err);
      renderAll();
    }
  }
}

function handleUndo() {
  if (ui.history.length === 0 || ui.loading) return;
  abortActiveSearch();
  ui.busy = false;
  ui.lastSearchInfo = null;
  setProgress(0, false);

  // Revert back to the human's previous turn when playing against AI.
  const last = ui.history.pop();
  ui.state = last.state;
  if (ui.state.player !== ui.humanPlayer && ui.history.length > 0) {
    ui.state = ui.history.pop().state;
  }
  ui.hintAction = null;
  ui.hoveredAction = null;
  ui.currentEval = null;
  renderAll();
  if (ui.state.player === ui.humanPlayer) {
    void refreshPriorEval();
  } else {
    void runAiTurn();
  }
}

function startNewGame() {
  abortActiveSearch();
  ui.busy = false;
  ui.lastSearchInfo = null;
  setProgress(0, false);
  ui.state = ui.game.initialState();
  ui.history = [];
  ui.hintAction = null;
  ui.hoveredAction = null;
  ui.currentEval = null;
  ui.mcts?.clear();
  renderAll();
  if (!ui.modelReady || ui.loading) return;
  if (ui.state.player === ui.humanPlayer) {
    void refreshPriorEval();
  } else {
    void runAiTurn();
  }
}

async function selectPreset(presetId) {
  if (!PRESET_CONFIGS[presetId]) return;
  abortActiveSearch();
  ui.loadToken += 1;
  const token = ui.loadToken;

  ui.presetId = presetId;
  ui.preset = PRESET_CONFIGS[presetId];
  ui.game = createGame(ui.preset);
  ui.simulations = ui.preset.defaultSimulations;
  ui.state = ui.game.initialState();
  ui.history = [];
  ui.hintAction = null;
  ui.hoveredAction = null;
  ui.currentEval = null;
  ui.error = null;
  ui.busy = false;
  ui.loading = true;
  ui.modelReady = false;
  ui.mcts = null;

  populateSimOptions();
  buildBoardSvg();
  setProgress(0, true);
  renderAll();

  try {
    await getSession(presetId);
    if (token !== ui.loadToken) return;
    ui.mcts = new MCTS(ui.game, makeEvaluator(presetId), {
      cPuct: ui.preset.cPuct,
    });
    ui.modelReady = true;
    ui.loading = false;
    setProgress(0, false);
    renderAll();

    if (ui.state.player === ui.humanPlayer) {
      await refreshPriorEval();
    } else {
      await runAiTurn();
    }
  } catch (err) {
    if (token !== ui.loadToken) return;
    ui.loading = false;
    ui.modelReady = false;
    ui.error = err?.message ?? String(err);
    setProgress(0, false);
    renderAll();
  }
}

function wireEvents() {
  for (const btn of dom.presetBtns) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.presetBtn;
      if (id && id !== ui.presetId) void selectPreset(id);
    });
  }
  for (const btn of dom.sideBtns) {
    btn.addEventListener("click", () => {
      const nextSide = Number(btn.dataset.sideBtn);
      if (nextSide === BLACK || nextSide === WHITE) {
        if (ui.humanPlayer !== nextSide) {
          ui.humanPlayer = nextSide;
          startNewGame();
        }
      }
    });
  }
  dom.heatmapToggle.addEventListener("change", () => {
    ui.showHeatmap = dom.heatmapToggle.checked;
    renderBoard();
  });
  for (const btn of dom.sourceBtns) {
    btn.addEventListener("click", () => {
      ui.heatmapSource = btn.dataset.sourceBtn === "prior" ? "prior" : "auto";
      renderAll();
    });
  }
  dom.simSelect.addEventListener("change", () => {
    const parsed = Number(dom.simSelect.value);
    if (Number.isFinite(parsed) && parsed >= 1) {
      ui.simulations = parsed;
    }
  });
  dom.newGameBtn.addEventListener("click", () => startNewGame());
  dom.undoBtn.addEventListener("click", () => handleUndo());
  dom.hintBtn.addEventListener("click", () => void handleHint());
}

function init() {
  wireEvents();
  const params = new URLSearchParams(window.location.search);
  const requested = params.get("preset");
  const initialPreset =
    requested && PRESET_CONFIGS[requested] ? requested : "connect4";
  void selectPreset(initialPreset);
}

init();
