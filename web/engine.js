/**
 * Pure game rules, canonical board encoding, and PUCT MCTS for the browser demo.
 * Zero DOM dependencies so it runs directly in browsers and under `node --test`.
 */

export const BLACK = 1;
export const WHITE = -1;
export const EMPTY = 0;
export const DRAW = "draw";

const DIRECTIONS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

const COLUMN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

export const PRESET_CONFIGS = Object.freeze({
  connect4: Object.freeze({
    id: "connect4",
    name: "Connect4 (6×7)",
    shortName: "Connect4",
    gameType: "connect4",
    rows: 6,
    columns: 7,
    nInRow: 4,
    cPuct: 1.5,
    defaultSimulations: 48,
    simOptions: [
      { label: "Instant (1)", value: 1 },
      { label: "Fast (24)", value: 24 },
      { label: "Balanced (48)", value: 48 },
      { label: "Strong (96)", value: 96 },
    ],
    file: "connect4.onnx",
    summary: "6×7 gravity grid · 4 in a row · 4-block ResNet (64 ch)",
  }),
  gomoku_9_9: Object.freeze({
    id: "gomoku_9_9",
    name: "Gomoku 9×9",
    shortName: "Gomoku 9×9",
    gameType: "gomoku",
    rows: 9,
    columns: 9,
    nInRow: 5,
    cPuct: 1.5,
    defaultSimulations: 32,
    simOptions: [
      { label: "Instant (1)", value: 1 },
      { label: "Fast (16)", value: 16 },
      { label: "Balanced (32)", value: 32 },
      { label: "Strong (64)", value: 64 },
    ],
    file: "gomoku_9_9.onnx",
    summary: "9×9 board · freestyle 5+ in a row · 4-block ResNet (64 ch)",
  }),
  gomoku_15_15: Object.freeze({
    id: "gomoku_15_15",
    name: "Gomoku 15×15",
    shortName: "Gomoku 15×15",
    gameType: "gomoku",
    rows: 15,
    columns: 15,
    nInRow: 5,
    cPuct: 1.5,
    defaultSimulations: 16,
    simOptions: [
      { label: "Instant (1)", value: 1 },
      { label: "Fast (8)", value: 8 },
      { label: "Balanced (16)", value: 16 },
      { label: "Strong (32)", value: 32 },
    ],
    file: "gomoku_15_15.onnx",
    summary: "15×15 board · freestyle 5+ in a row · 6-block ResNet (64 ch)",
  }),
});

export function columnLabel(col) {
  return COLUMN_LABELS[col] ?? String(col + 1);
}

export function createGame(config) {
  const { id, name, gameType, rows, columns, nInRow } = config;
  const actionSpaceSize = rows * columns;

  function initialState() {
    return {
      cells: new Int8Array(actionSpaceSize),
      player: BLACK,
      moveCount: 0,
      lastAction: null,
      winner: null,
      winningLine: null,
    };
  }

  function dropActionForColumn(cells, col) {
    if (col < 0 || col >= columns) return null;
    for (let row = rows - 1; row >= 0; row -= 1) {
      const idx = row * columns + col;
      if (cells[idx] === EMPTY) return idx;
    }
    return null;
  }

  function availableActions(cells) {
    const actions = [];
    if (gameType === "connect4") {
      for (let col = 0; col < columns; col += 1) {
        const idx = dropActionForColumn(cells, col);
        if (idx !== null) actions.push(idx);
      }
      return actions;
    }
    for (let idx = 0; idx < actionSpaceSize; idx += 1) {
      if (cells[idx] === EMPTY) actions.push(idx);
    }
    return actions;
  }

  function isLegal(cells, action) {
    if (!Number.isInteger(action) || action < 0 || action >= actionSpaceSize) {
      return false;
    }
    if (cells[action] !== EMPTY) return false;
    if (gameType === "connect4") {
      return dropActionForColumn(cells, action % columns) === action;
    }
    return true;
  }

  function findWinningLine(cells, action, player) {
    const startRow = Math.floor(action / columns);
    const startCol = action % columns;
    for (const [dr, dc] of DIRECTIONS) {
      const line = [action];
      let r = startRow + dr;
      let c = startCol + dc;
      while (r >= 0 && r < rows && c >= 0 && c < columns && cells[r * columns + c] === player) {
        line.push(r * columns + c);
        r += dr;
        c += dc;
      }
      r = startRow - dr;
      c = startCol - dc;
      while (r >= 0 && r < rows && c >= 0 && c < columns && cells[r * columns + c] === player) {
        line.push(r * columns + c);
        r -= dr;
        c -= dc;
      }
      if (line.length >= nInRow) {
        line.sort((a, b) => a - b);
        return line;
      }
    }
    return null;
  }

  function applyAction(state, action) {
    if (state.winner !== null) {
      throw new Error("Cannot apply action to a terminal state");
    }
    if (!isLegal(state.cells, action)) {
      throw new Error(`Illegal action ${action} for ${id}`);
    }
    const cells = new Int8Array(state.cells);
    cells[action] = state.player;
    const moveCount = state.moveCount + 1;
    const winningLine = findWinningLine(cells, action, state.player);
    let winner = null;
    if (winningLine !== null) {
      winner = state.player;
    } else if (moveCount === actionSpaceSize) {
      winner = DRAW;
    }
    return {
      cells,
      player: -state.player,
      moveCount,
      lastAction: action,
      winner,
      winningLine,
    };
  }

  function encodeCanonical(cells, player, out = null) {
    const buffer = out ?? new Float32Array(2 * actionSpaceSize);
    const opponent = -player;
    for (let i = 0; i < actionSpaceSize; i += 1) {
      const cell = cells[i];
      buffer[i] = cell === player ? 1 : 0;
      buffer[actionSpaceSize + i] = cell === opponent ? 1 : 0;
    }
    return buffer;
  }

  function stateKey(cells, player) {
    let key = player === BLACK ? "B" : "W";
    for (let i = 0; i < actionSpaceSize; i += 1) {
      const v = cells[i];
      key += v === BLACK ? "1" : v === WHITE ? "2" : "0";
    }
    return key;
  }

  function formatAction(action) {
    const row = Math.floor(action / columns);
    const col = action % columns;
    if (gameType === "connect4") {
      return String(col + 1);
    }
    return `${columnLabel(col)}${row + 1}`;
  }

  function starPoints() {
    if (gameType !== "gomoku") return [];
    if (rows === 9 && columns === 9) {
      return [
        [2, 2],
        [2, 6],
        [4, 4],
        [6, 2],
        [6, 6],
      ];
    }
    if (rows === 15 && columns === 15) {
      return [
        [3, 3],
        [3, 7],
        [3, 11],
        [7, 3],
        [7, 7],
        [7, 11],
        [11, 3],
        [11, 7],
        [11, 11],
      ];
    }
    return [];
  }

  return {
    id,
    name,
    gameType,
    rows,
    columns,
    nInRow,
    actionSpaceSize,
    initialState,
    dropActionForColumn,
    availableActions,
    isLegal,
    findWinningLine,
    applyAction,
    encodeCanonical,
    stateKey,
    formatAction,
    starPoints,
  };
}

export function softmax(logits) {
  const n = logits.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i += 1) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  if (sum > 0 && Number.isFinite(sum)) {
    for (let i = 0; i < n; i += 1) {
      out[i] /= sum;
    }
  } else {
    const uniform = 1 / n;
    out.fill(uniform);
  }
  return out;
}

export function maskAndNormalize(probs, legalActions) {
  const count = legalActions.length;
  const out = new Float64Array(count);
  if (count === 0) return out;
  let sum = 0;
  for (let i = 0; i < count; i += 1) {
    const p = probs[legalActions[i]];
    const valid = Number.isFinite(p) && p > 0 ? p : 0;
    out[i] = valid;
    sum += valid;
  }
  if (sum > 0) {
    for (let i = 0; i < count; i += 1) {
      out[i] /= sum;
    }
  } else {
    out.fill(1 / count);
  }
  return out;
}

export function valueToBlackWinProb(value, player) {
  const fromBlack = player === BLACK ? value : -value;
  const prob = (fromBlack + 1) / 2;
  return Math.max(0, Math.min(1, Number.isFinite(prob) ? prob : 0.5));
}

function makeAbortError() {
  const err = new Error("Search aborted");
  err.name = "AbortError";
  return err;
}

function yieldToEventLoop() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export class MCTS {
  constructor(game, evaluateFn, { cPuct = 1.5 } = {}) {
    this.game = game;
    this.evaluateFn = evaluateFn;
    this.cPuct = cPuct;
    this.nodes = new Map();
    this._inputBuf = new Float32Array(2 * game.actionSpaceSize);
  }

  clear() {
    this.nodes.clear();
  }

  async _expand(cells, player, key) {
    this.game.encodeCanonical(cells, player, this._inputBuf);
    const { policyLogits, value } = await this.evaluateFn(
      this._inputBuf,
      this.game.rows,
      this.game.columns,
    );
    const probs = softmax(policyLogits);
    const actions = this.game.availableActions(cells);
    const priors = maskAndNormalize(probs, actions);
    const scalarValue = Number.isFinite(value) ? Number(value) : 0;
    const node = {
      actions,
      priors,
      visits: new Float64Array(actions.length),
      qValues: new Float64Array(actions.length),
      totalVisits: 1,
      rawValue: scalarValue,
    };
    this.nodes.set(key, node);
    return { node, evaluated: true };
  }

  _selectIndex(node) {
    const sqrtTotal = Math.sqrt(node.totalVisits);
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < node.actions.length; i += 1) {
      const u = (this.cPuct * node.priors[i] * sqrtTotal) / (1 + node.visits[i]);
      const score = node.qValues[i] + u;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  async _simulateOnce(rootCells, rootPlayer, rootMoveCount, signal) {
    const path = [];
    const cells = new Int8Array(rootCells);
    let player = rootPlayer;
    let moveCount = rootMoveCount;
    let leafValue = 0;
    let evaluations = 0;

    while (true) {
      if (signal?.aborted) throw makeAbortError();
      const key = this.game.stateKey(cells, player);
      const node = this.nodes.get(key);
      if (!node) {
        const expanded = await this._expand(cells, player, key);
        evaluations += 1;
        leafValue = expanded.node.rawValue;
        break;
      }
      if (node.actions.length === 0) {
        leafValue = node.rawValue;
        break;
      }
      const index = this._selectIndex(node);
      const action = node.actions[index];
      path.push({ node, index });

      cells[action] = player;
      moveCount += 1;
      const winLine = this.game.findWinningLine(cells, action, player);
      if (winLine !== null) {
        // From the next player's perspective, the player who just moved won.
        leafValue = -1;
        break;
      }
      if (moveCount === this.game.actionSpaceSize) {
        leafValue = 0;
        break;
      }
      player = -player;
    }

    // Backup from leaf up to root; at each step flip sign into the parent's perspective.
    let value = -leafValue;
    for (let i = path.length - 1; i >= 0; i -= 1) {
      const { node, index } = path[i];
      const prevN = node.visits[index];
      node.qValues[index] = (node.qValues[index] * prevN + value) / (prevN + 1);
      node.visits[index] = prevN + 1;
      node.totalVisits += 1;
      value = -value;
    }
    return evaluations;
  }

  async evaluateRoot(state, { signal } = {}) {
    if (signal?.aborted) throw makeAbortError();
    const key = this.game.stateKey(state.cells, state.player);
    let node = this.nodes.get(key);
    let evaluations = 0;
    if (!node) {
      const expanded = await this._expand(state.cells, state.player, key);
      node = expanded.node;
      evaluations = 1;
    }
    const policy = new Float64Array(this.game.actionSpaceSize);
    for (let i = 0; i < node.actions.length; i += 1) {
      policy[node.actions[i]] = node.priors[i];
    }
    return {
      actions: node.actions,
      priors: node.priors,
      policy,
      value: node.rawValue,
      evaluations,
    };
  }

  async search(state, { simulations = 16, signal, onProgress, yieldEvery = 4 } = {}) {
    if (signal?.aborted) throw makeAbortError();
    if (state.winner !== null) {
      return {
        bestAction: null,
        actions: [],
        visits: new Float64Array(0),
        qValues: new Float64Array(0),
        priors: new Float64Array(0),
        policy: new Float64Array(this.game.actionSpaceSize),
        priorPolicy: new Float64Array(this.game.actionSpaceSize),
        rootValue: 0,
        rawValue: 0,
        evaluations: 0,
      };
    }

    const sims = Math.max(1, Math.floor(simulations));
    let evaluations = 0;

    if (sims === 1) {
      const root = await this.evaluateRoot(state, { signal });
      evaluations += root.evaluations;
      let bestAction = root.actions[0] ?? null;
      let bestPrior = -Infinity;
      for (let i = 0; i < root.actions.length; i += 1) {
        if (root.priors[i] > bestPrior) {
          bestPrior = root.priors[i];
          bestAction = root.actions[i];
        }
      }
      onProgress?.({ completed: 1, total: 1 });
      return {
        bestAction,
        actions: root.actions,
        visits: new Float64Array(root.actions.length),
        qValues: new Float64Array(root.actions.length),
        priors: root.priors,
        policy: root.policy,
        priorPolicy: root.policy,
        rootValue: root.value,
        rawValue: root.value,
        evaluations,
      };
    }

    const rootKey = this.game.stateKey(state.cells, state.player);
    for (let i = 0; i < sims; i += 1) {
      if (signal?.aborted) throw makeAbortError();
      evaluations += await this._simulateOnce(
        state.cells,
        state.player,
        state.moveCount,
        signal,
      );
      if (yieldEvery > 0 && (i + 1) % yieldEvery === 0 && i + 1 < sims) {
        onProgress?.({ completed: i + 1, total: sims });
        await yieldToEventLoop();
      }
    }

    const rootNode = this.nodes.get(rootKey);
    const policy = new Float64Array(this.game.actionSpaceSize);
    const priorPolicy = new Float64Array(this.game.actionSpaceSize);
    let visitSum = 0;
    let weightedQ = 0;
    let bestAction = rootNode.actions[0] ?? null;
    let bestVisits = -1;
    let bestPriorTie = -Infinity;

    for (let i = 0; i < rootNode.actions.length; i += 1) {
      const n = rootNode.visits[i];
      const p = rootNode.priors[i];
      visitSum += n;
      weightedQ += n * rootNode.qValues[i];
      priorPolicy[rootNode.actions[i]] = p;
      if (n > bestVisits || (n === bestVisits && p > bestPriorTie)) {
        bestVisits = n;
        bestPriorTie = p;
        bestAction = rootNode.actions[i];
      }
    }

    if (visitSum > 0) {
      for (let i = 0; i < rootNode.actions.length; i += 1) {
        policy[rootNode.actions[i]] = rootNode.visits[i] / visitSum;
      }
    } else {
      policy.set(priorPolicy);
    }

    onProgress?.({ completed: sims, total: sims });
    return {
      bestAction,
      actions: rootNode.actions,
      visits: Float64Array.from(rootNode.visits),
      qValues: Float64Array.from(rootNode.qValues),
      priors: Float64Array.from(rootNode.priors),
      policy,
      priorPolicy,
      rootValue: visitSum > 0 ? weightedQ / visitSum : rootNode.rawValue,
      rawValue: rootNode.rawValue,
      evaluations,
    };
  }
}
