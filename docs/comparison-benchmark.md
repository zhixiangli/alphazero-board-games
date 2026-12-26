# Pretrained Gomoku Comparison Benchmark

Reproducible head-to-head strength evaluation of the shipped pretrained Gomoku checkpoints across the repositories in [README.md](../README.md#comparison) under freestyle 5-in-a-row rules (`>= 5` consecutive stones wins).

Only three of the five repositories ship pretrained Gomoku checkpoints:

- `alphazero-board-games` (this repo): 15×15 (`gomoku_15_15/data/model.1772181133366.pt`) and 9×9 (`gomoku_9_9/data/model.1771199700735.pt`)
- [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero): 13×13 (`training_steps_219000.ckpt`, plus earlier 140k/170k/200k checkpoints)
- [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku): 8×8 (`best_policy_8_8_5.model` and `best_policy_8_8_5.model2`)
- [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general): **N/A** (includes `gobang/` code but ships no pretrained Gobang weights)
- [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch): **N/A** (TicTacToe and ConnectFour only)

## Reproduce

```bash
# Fast smoke test (~15s)
uv run python scripts/bench_comparison.py --preset quick --workers 4

# Full 13-matchup suite (downloads & SHA-256-verifies upstream checkpoints into /tmp/alphazero-bench-cache)
uv run python scripts/bench_comparison.py --preset full --workers 28 --format markdown

# Re-run offline using previously cached checkpoints
uv run python scripts/bench_comparison.py --preset full --workers 28 --no-download --cache-dir /tmp/alphazero-bench-cache
```

## Environment & pinned artifacts

- **Run timestamp:** `2026-12-26T00:52:45Z` (produced by script commit `2e5cfe4`; later CLI/cache-hygiene fixes did not change gameplay, search, or adapter logic)
- **Software:** Python `3.12.14`, PyTorch `2.15.0+cpu`, NumPy `2.4.4`
- **Hardware:** AMD EPYC 7B13 (`x86_64`, 64 vCPUs, CPU-only, `--workers 28`, 1 thread per worker)

| Checkpoint | Source (pinned commit) | SHA-256 |
|---|---|---|
| `az_15x15` | `gomoku_15_15/data/model.1772181133366.pt` (this repo) | `59b5ef555dd24efc4f39dc03709308a2b4f5b4a76508863720ab3472e58f8e70` |
| `az_9x9` | `gomoku_9_9/data/model.1771199700735.pt` (this repo) | `3d156129e252b4bf7704e9154116476771c265a99a8c47162cb29f8229262734` |
| `michaelnny_219k` | `michaelnny/alpha_zero` @ `41ec8d65b3db3ef94949e006f25475c0a4624bb0` | `5235f14f02e2ca02885a2f5acd41f0d721f09218deec451ac994987318a776eb` |
| `michaelnny_200k` | `michaelnny/alpha_zero` @ `41ec8d65b3db3ef94949e006f25475c0a4624bb0` | `e214c310d3b0a5025f4ff9876f556534abd17db13a896fb9e002d2273e4b5859` |
| `michaelnny_170k` | `michaelnny/alpha_zero` @ `41ec8d65b3db3ef94949e006f25475c0a4624bb0` | `1664504d692082ffb9c3acab5a7a7a19273476eee546429e25271c841ab988fc` |
| `michaelnny_140k` | `michaelnny/alpha_zero` @ `41ec8d65b3db3ef94949e006f25475c0a4624bb0` | `48a7daea5f2ca6c43702ff2e68c35ab9fef8c6b6c24167958de709e9a30b60bc` |
| `junxiaosong_m1` | `junxiaosong/AlphaZero_Gomoku` @ `0b4917ccd84ea2771706701015eb26182c1159f4` | `c089392ec7aa62d34c4cc9c710603d84263388d35901e5cac81ebb3eb3fa996d` |
| `junxiaosong_m2` | `junxiaosong/AlphaZero_Gomoku` @ `0b4917ccd84ea2771706701015eb26182c1159f4` | `260441024f211c005692200da772dc63217967cb2dadfa7cc46b85a9c02a82db` |

## Methodology

- **Board-size embedding:** Every model has fully connected policy/value heads fixed to its trained board size (8×8, 9×9, 13×13, 15×15). Each matchup plays on `min(N_A, N_B)` with the larger model's outer cells masked as illegal at the stated offset (`off_a` / `off_b`).
- **Adapter fidelity:** Each adapter preserves its repo's native observation encoding, coordinate orientation, PUCT exploration constant, and prior-renormalization rule (`az`: `c_puct=1.5`, renorm on; `michaelnny`: `c_puct_init=1.25`, `c_puct_base=19652`, 17-plane 8-frame history + color plane, `padding=3`, renorm off matching `mcts_v2.py`; `junxiaosong`: `c_puct=5.0`, 4-plane row-flipped input, 180°-rotated Theano conv kernels, renorm off matching `policy_value_net_numpy.py`).
- **Search budget & tree reuse:** Every player runs `+sims` additional single-leaf PUCT simulations per move with tree reuse enabled across turns (slightly more generous to both external repos than their native code: `michaelnny`'s `mcts_v2.py` stops at total `root.N == num_simulations`, and `junxiaosong`'s `MCTSPlayer` resets its tree in play mode).
- **Paired openings & statistics:** Slot 0 is the empty board (`[]`); the remaining slots are distinct central 3-ply openings, each played twice with Black and White swapped. `Score A = (W + 0.5 * D) / Games`, `±SE` is the paired-opening standard error, `Sign p` is the exact two-sided binomial sign-test p-value on non-tied opening pairs, and `ΔElo = -400 * log10(1/Score - 1)`. `Border (A/B)` counts wins whose 5-in-a-row touches the arena edge; `Raw edge A (A/B)` counts wins touching Player A's native board edge (`row/col 0` or `N_A - 1`).

## Results

### Cross-repo head-to-head (matched sims, corner-aligned, and equal-time proxies)

| Matchup | Arena | Offset A/B | Sims A/B | W-D-L (A) | A (B/W) | Pairs (W-D-L) | Score A | Sign `p` | ΔElo | Border (A/B) | Raw edge A (A/B) | Avg ms/mv (A/B) |
|---|---:|---|---:|---|---|---|---:|---:|---:|---|---|---|
| `az15_400_vs_mny219_400_center1` *(matched sims, centered)* | 13×13 | 1/0 | 400/400 | **23-2-3** | 13/10 | **11-3-0** | **85.7% ±5.7%** | **0.00098** | **+311** | 7/1 | 0/0 | 1,936 / 2,118 |
| `az15_400_vs_mny219_400_corner0` *(matched sims, 2 raw edges exposed)* | 13×13 | 0/0 | 400/400 | **16-2-10** | 9/7 | 7-4-3 | **60.7% ±10.4%** | 0.34 | +76 | 4/1 | 1/0 | 1,821 / 1,943 |
| `az15_400_vs_mny219_600_center1` *(equal-CPU-time proxy for `batch=8`)* | 13×13 | 1/0 | 400/600 | **22-2-4** | 12/10 | **10-3-1** | **82.1% ±8.5%** | **0.012** | **+265** | 7/2 | 0/0 | 1,872 / 2,983 |
| `az9_400_vs_jxs_m1_400` *(matched sims, 50 pairs)* | 8×8 | 0/0 | 400/400 | **35-54-11** | 29/6 | **29-13-8** | **62.0% ±3.0%** | **0.00075** | +85 | 22/5 | 12/3 | 668 / 285 |
| `az9_400_vs_jxs_m1_1000` *(equal wall-clock CPU time)* | 8×8 | 0/0 | 400/1000 | **24-39-17** | 18/6 | 16-13-11 | **54.4% ±3.9%** | 0.44 | +30 | 10/7 | 3/5 | 698 / 699 |
| `az15_400_vs_jxs_m1_400` *(matched sims, 15×15 embedded in 8×8)* | 8×8 | 3/0 | 400/400 | 17-25-14 | 11/6 | 10-8-10 | 52.7% ±4.9% | 1.0 | +19 | 13/7 | 0/0 | 1,606 / 285 |
| `az9_400_vs_jxs_m2_400` *(matched sims vs `model2`)* | 8×8 | 0/0 | 400/400 | 14-5-5 | 7/7 | 8-2-2 | 68.8% ±9.3% | 0.11 | +137 | 11/3 | 1/1 | 611 / 275 |
| `mny219_400_vs_jxs_m1_400` *(matched sims, 13×13 embedded in 8×8)* | 8×8 | 2/0 | 400/400 | 4-7-13 | 3/1 | 1-4-7 | 31.2% ±7.0% | 0.070 | −137 | 3/8 | 0/0 | 1,476 / 255 |

### Repo-default simulation budget (not equal-budget)

`gomoku_15_15` defaults to `900` simulations per move while `michaelnny`'s `eval_agent_gomoku.py` defaults to `400`. Reported separately because `az_15x15` uses 2.25× more search and ~2× more wall-clock time here:

| Matchup | Arena | Offset A/B | Sims A/B | W-D-L (A) | A (B/W) | Pairs (W-D-L) | Score A | Sign `p` | ΔElo | Avg ms/mv (A/B) |
|---|---:|---|---:|---|---|---|---:|---:|---:|---|
| `az15_900_vs_mny219_400_center1` | 13×13 | 1/0 | 900/400 | 17-0-3 | 9/8 | 8-1-1 | 85.0% ±10.7% | 0.039 | +301 | 3,534 / 1,793 |

### Internal & checkpoint-selection sanity checks

| Matchup | Arena | Offset A/B | Sims A/B | W-D-L (A) | A (B/W) | Pairs (W-D-L) | Score A | Sign `p` | ΔElo | Avg ms/mv (A/B) |
|---|---:|---|---:|---|---|---|---:|---:|---:|---|
| `az15_400_vs_az9_400` *(internal 9×9)* | 9×9 | 3/0 | 400/400 | 1-7-16 | 0/1 | 0-2-10 | 18.8% ±5.4% | 0.0020 | −255 | 1,494 / 611 |
| `mny_219k_vs_200k_200` | 13×13 | 0/0 | 200/200 | 7-2-11 | 6/1 | 2-4-4 | 40.0% ±10.7% | 0.69 | −70 | 934 / 918 |
| `mny_219k_vs_170k_200` | 13×13 | 0/0 | 200/200 | 12-0-12 | 10/2 | 2-8-2 | 50.0% ±8.7% | 1.0 | +0 | 1,756 / 1,759 |
| `mny_219k_vs_140k_200` | 13×13 | 0/0 | 200/200 | 15-0-9 | 10/5 | 4-7-1 | 62.5% ±9.0% | 0.38 | +89 | 1,806 / 1,771 |

## Caveats & Limitations

1. **`az_15x15` outer-ring edge-tactic weakness:** Like other `padding=1` Gomoku ResNets, `az_15x15` struggles on threats directly along its outer ring (`row/col 0` and `14`). Centered `[1:14, 1:14]` embedding (`off_a=1`) shields that ring, so we also tested corner-aligned `[0:13, 0:13]` (`off_a=0`, exposing two raw edges): `az_15x15` still won `16-2-10` (`60.7% ±10.4%`, with `0` losses on its exposed raw edges), though the margin narrowed and was not individually significant at `N=14` pairs.
2. **Embedded sub-board geometry:** Masking a larger board down to a smaller arena shifts border features for the larger model (as seen when `az_9x9` beats embedded `az_15x15` `16-7-1` on 9×9, and `junxiaosong_m1` beats embedded `michaelnny_219k` `13-7-4` on 8×8). Results apply to the shipped checkpoints on these embedded arenas, not to retraining all repos on one shared board size.
3. **Sequential PUCT vs. batched MCTS & speed:** This harness uses sequential single-leaf PUCT (`num_parallel=1`). On a single CPU thread, `michaelnny`'s `num_parallel=8` batched network evaluation is ~1.38× faster per evaluation than batch 1 (`2.84` vs `3.91 ms/eval`), which would correspond to ~550 sims in the wall-clock time of `az_15x15`'s 400 sims (before virtual-loss overhead). Giving `michaelnny` a generous 600 sequential sims (`2,983` vs `1,872 ms/move`) still yielded `22-2-4` (`p = 0.012`) for `az_15x15`. For `junxiaosong_m1`, its smaller 3-conv CNN is ~2.4× faster per move than `az_9x9`; at matched wall-clock time (`698` vs `699 ms/move`, `400` vs `1,000` sims), `az_9x9` remained slightly ahead (`24-39-17`, `p = 0.44`). Note also that `junxiaosong`'s `MCTSPlayer` class defaults to `n_playout=2000` while `human_play.py` uses `400`.
4. **Shipped checkpoints, not algorithm efficiency:** Each checkpoint reflects its author's training compute and self-play dynamics (for example, `michaelnny`'s published 13×13 training plot reports ~80% of self-play games ending in `< 15` moves with ~90% Black wins, whereas these 13×13 H2H games averaged ~58–62 plies).
5. **External strong engines:** This benchmark compares sibling AlphaZero educational repositories, not specialized C++ Gomoku engines such as Rapfi or Piskvork/Gomocup entrants.
