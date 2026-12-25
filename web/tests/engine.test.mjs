import test from "node:test";
import assert from "node:assert/strict";

import {
  BLACK,
  DRAW,
  MCTS,
  PRESET_CONFIGS,
  WHITE,
  createGame,
  maskAndNormalize,
  softmax,
  valueToBlackWinProb,
} from "../engine.js";

test("PRESET_CONFIGS matches repository game dimensions", () => {
  assert.deepEqual(Object.keys(PRESET_CONFIGS).sort(), [
    "connect4",
    "gomoku_15_15",
    "gomoku_9_9",
  ]);
  assert.equal(PRESET_CONFIGS.connect4.rows, 6);
  assert.equal(PRESET_CONFIGS.connect4.columns, 7);
  assert.equal(PRESET_CONFIGS.connect4.nInRow, 4);
  assert.equal(PRESET_CONFIGS.gomoku_9_9.rows, 9);
  assert.equal(PRESET_CONFIGS.gomoku_9_9.columns, 9);
  assert.equal(PRESET_CONFIGS.gomoku_15_15.rows, 15);
  assert.equal(PRESET_CONFIGS.gomoku_15_15.columns, 15);
});

test("Connect4 applies gravity, drops onto lowest open row, and rejects illegal moves", () => {
  const game = createGame(PRESET_CONFIGS.connect4);
  let state = game.initialState();
  assert.equal(state.player, BLACK);
  assert.deepEqual(game.availableActions(state.cells), [35, 36, 37, 38, 39, 40, 41]);

  // Column 3 (0-indexed) drops to row 5 (action 38), then row 4 (action 31).
  assert.equal(game.dropActionForColumn(state.cells, 3), 38);
  state = game.applyAction(state, 38);
  assert.equal(state.cells[38], BLACK);
  assert.equal(state.player, WHITE);
  assert.equal(game.dropActionForColumn(state.cells, 3), 31);

  assert.throws(() => game.applyAction(state, 3), /illegal/i);
  assert.throws(() => game.applyAction(state, 38), /illegal/i);
  assert.equal(game.formatAction(38), "4");

  // Fill column 3 completely.
  for (let i = 0; i < 5; i += 1) {
    const a = game.dropActionForColumn(state.cells, 3);
    assert.notEqual(a, null);
    state = game.applyAction(state, a);
  }
  assert.equal(game.dropActionForColumn(state.cells, 3), null);
  assert.equal(game.availableActions(state.cells).length, 6);
});

test("Connect4 detects diagonal win and returns winning line", () => {
  const game = createGame(PRESET_CONFIGS.connect4);
  let state = game.initialState();
  const cols = [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3];
  // B:(5,0), W:(5,1), B:(4,1), W:(5,2), B:(4,2), W:(5,3), B:(3,2), W:(4,3), B:(3,3), W:(5,6), B:(2,3)
  for (const col of cols) {
    assert.equal(state.winner, null);
    state = game.applyAction(state, game.dropActionForColumn(state.cells, col));
  }
  assert.equal(state.winner, BLACK);
  assert.deepEqual(state.winningLine, [17, 23, 29, 35]);
});

test("Gomoku 9x9 detects freestyle 6-in-a-row win, coordinates, and canonical encoding", () => {
  const game = createGame(PRESET_CONFIGS.gomoku_9_9);
  let state = game.initialState();
  assert.equal(game.availableActions(state.cells).length, 81);
  assert.equal(game.formatAction(0), "A1");
  assert.equal(game.formatAction(40), "E5");
  assert.equal(game.starPoints().length, 5);

  // Place B on (0,0),(0,1),(0,2),(0,4),(0,5) then bridge (0,3) for 6 in a row.
  // Scatter White stones so White does not complete 5 in a row first.
  const bCols = [0, 1, 2, 4, 5, 3];
  const wCells = [9, 11, 13, 15, 19];
  for (let i = 0; i < bCols.length; i += 1) {
    state = game.applyAction(state, bCols[i]);
    if (i < bCols.length - 1) {
      assert.equal(state.winner, null);
      state = game.applyAction(state, wCells[i]);
    }
  }
  assert.equal(state.winner, BLACK);
  assert.equal(state.winningLine.length, 6);

  // Canonical encoding from White's perspective swaps channel 0 and channel 1.
  const encodedW = game.encodeCanonical(state.cells, WHITE);
  assert.equal(encodedW.length, 2 * 81);
  assert.equal(encodedW[9], 1); // White stone in channel 0
  assert.equal(encodedW[0], 0); // Black stone not in channel 0
  assert.equal(encodedW[81 + 0], 1); // Black stone in channel 1
  assert.equal(encodedW[81 + 9], 0); // White stone not in channel 1
});

test("Gomoku 15x15 coordinates and draw detection on small board", () => {
  const g15 = createGame(PRESET_CONFIGS.gomoku_15_15);
  assert.equal(g15.formatAction(14 * 15 + 14), "O15");
  assert.equal(g15.starPoints().length, 9);

  // Minimal 2x2 board with nInRow=3 must end in draw when filled.
  const tiny = createGame({
    id: "tiny",
    name: "Tiny",
    gameType: "gomoku",
    rows: 2,
    columns: 2,
    nInRow: 3,
    cPuct: 1.5,
  });
  let state = tiny.initialState();
  for (const a of [0, 1, 2, 3]) {
    state = tiny.applyAction(state, a);
  }
  assert.equal(state.winner, DRAW);
  assert.deepEqual(tiny.availableActions(state.cells), []);
});

test("softmax and maskAndNormalize handle extreme logits and zero-mass fallback", () => {
  const probs = softmax(new Float32Array([1000, 1001, 999]));
  assert.ok(probs.every((p) => Number.isFinite(p) && p > 0));
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
  assert.ok(probs[1] > probs[0] && probs[0] > probs[2]);

  const masked = maskAndNormalize(new Float64Array([0.9, 0.0, 0.0, 0.1]), [1, 2]);
  assert.deepEqual([...masked], [0.5, 0.5]);
});

test("MCTS finds immediate winning move even with poor uniform prior", async () => {
  const game = createGame({
    id: "ttt",
    name: "TTT",
    gameType: "gomoku",
    rows: 3,
    columns: 3,
    nInRow: 3,
    cPuct: 1.5,
  });
  // Black: (0,0), (0,1); White: (1,0), (1,1). Black to move, winning move is (0,2)=2.
  let state = game.initialState();
  state = game.applyAction(state, 0);
  state = game.applyAction(state, 3);
  state = game.applyAction(state, 1);
  state = game.applyAction(state, 4);

  const uniformEval = async () => ({
    policyLogits: new Float32Array(9), // all zeros -> uniform
    value: 0,
  });
  const mcts = new MCTS(game, uniformEval, { cPuct: 1.5 });
  const result = await mcts.search(state, { simulations: 40, yieldEvery: 0 });

  assert.equal(result.bestAction, 2);
  assert.equal(result.policy.length, 9);
  const illegalSum = [0, 1, 3, 4].reduce((acc, idx) => acc + result.policy[idx], 0);
  assert.equal(illegalSum, 0);
  const policySum = result.policy.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(policySum - 1) < 1e-6);
  assert.ok(result.rootValue > 0.2);
});

test("MCTS blocks opponent immediate winning threat via negamax backup", async () => {
  const game = createGame({
    id: "ttt",
    name: "TTT",
    gameType: "gomoku",
    rows: 3,
    columns: 3,
    nInRow: 3,
    cPuct: 1.5,
  });
  // Black: (0,0), (0,1); White: (1,1). White to move must block (0,2)=2.
  let state = game.initialState();
  state = game.applyAction(state, 0);
  state = game.applyAction(state, 4);
  state = game.applyAction(state, 1);

  const uniformEval = async () => ({
    policyLogits: new Float32Array(9),
    value: 0,
  });
  const mcts = new MCTS(game, uniformEval, { cPuct: 1.5 });
  const result = await mcts.search(state, { simulations: 120, yieldEvery: 0 });
  assert.equal(result.bestAction, 2);
});

test("MCTS supports policy-only mode (1 eval) and AbortSignal cancellation", async () => {
  const game = createGame(PRESET_CONFIGS.connect4);
  const state = game.initialState();
  const logits = new Float32Array(42);
  logits[0] = 100; // illegal (top row, not dropped)
  logits[38] = 5; // legal (center column bottom)

  let calls = 0;
  const mcts = new MCTS(game, async () => {
    calls += 1;
    return { policyLogits: logits, value: 0.4 };
  });

  const fast = await mcts.search(state, { simulations: 1, yieldEvery: 0 });
  assert.equal(fast.bestAction, 38);
  assert.equal(fast.policy[0], 0);
  assert.ok(fast.policy[38] > 0.9);
  assert.equal(calls, 1);

  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    () => mcts.search(state, { simulations: 10, signal: controller.signal, yieldEvery: 0 }),
    (err) => err.name === "AbortError",
  );
});

test("valueToBlackWinProb maps side-to-move value into [0, 1] for Black", () => {
  assert.equal(valueToBlackWinProb(0, BLACK), 0.5);
  assert.equal(valueToBlackWinProb(1, BLACK), 1);
  assert.equal(valueToBlackWinProb(1, WHITE), 0);
  assert.ok(Math.abs(valueToBlackWinProb(-0.5, WHITE) - 0.75) < 1e-9);
});
