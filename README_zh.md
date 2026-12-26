# AlphaZero Board Games

[![CI](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhixiangli/alphazero-board-games/blob/master/notebooks/quickstart.ipynb)

[English](README.md) | 中文

`alphazero-board-games` 是一个基于 Apache-2.0 协议的 PyTorch AlphaZero 实现（MCTS + 残差策略/价值网络），支持五子棋（9×9、15×15）和四子棋（Connect4），[`alphazero/`](alphazero/) 核心仅约 **860 行有效代码**（9 个文件共 1,113 行）。三个棋类均内置预训练 `.pt` 权重，并在与同类自带预训练权重的开源 AlphaZero 五子棋仓库的成对换先对弈中排名 **#1**。

<p align="center">
  <img src="gomoku_15_15/assets/self_play.svg" alt="15×15 五子棋自对弈回放" width="420" />
</p>

## 对比

| 仓库 | 协议 | 技术栈 / Python 年代 | 棋类 | 预训练权重 | 核心结构 |
| --- | --- | --- | --- | --- | --- |
| **`alphazero-board-games`**（本仓库） | Apache-2.0 | PyTorch 2.x、Python 3.12+、`uv` | 五子棋（9×9、15×15）、四子棋、井字棋模板 | 有（3 个预设均为 `.pt`） | `alphazero/` 9 个文件（约 860 行代码，单框架） |
| [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | MIT | 锁定 PyTorch 1.11、Keras 2.9、TF 2.9 | 黑白棋、四子棋、五子棋、井字棋等 | 部分棋类（无五子棋权重） | 紧凑核心 + 大量按棋类与框架拆分的包装代码 |
| [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) | MIT | 默认 Theano/Lasagne；可选 PyTorch/TF/Keras（Python >=2.7，2018） | 五子棋（默认 6×6、8×8） | 有（6×6 四连、8×8 五连，Theano/NumPy 格式） | 扁平单棋类脚本 |
| [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | 未指定协议 | PyTorch、Jupyter Notebook（2023） | 井字棋、四子棋 | 有（井字棋、四子棋 `.pt`） | 10 份教学 Notebook（非打包库） |
| [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero) | MIT | PyTorch 2.0、Gym 0.25、Python 3.10（2023-2024） | 围棋、无禁手五子棋 | 有（9×9 围棋、13×13 五子棋 `.ckpt`） | 多模块流水线（MCTS v1/v2、评分、SGF 评测） |

### 预训练五子棋棋力评测

在 3 个自带预训练五子棋权重的仓库之间进行成对开局、黑白换先的无禁手（`>= 5`）对弈（双方统一每步 400 次 MCTS 模拟，各自保持原仓库特征编码与 PUCT 常数，大棋盘通过掩码嵌入小棋盘）。完整数据表、锁定 commit SHA、权重 SHA-256 与方法学见 [docs/comparison-benchmark.md](docs/comparison-benchmark.md)。

| 排名 | 仓库（权重） | 原生棋盘 | 同预算 400-sim 对阵本仓库 | 等 CPU 时间近似对照 |
| ---: | --- | --- | --- | --- |
| **1** | **`alphazero-board-games`**（`15×15` / `9×9`） | **15×15**、**9×9** | *（唯一自带 15×15 与 9×9 预训练权重）* | - |
| -\* | [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero)（`training_steps_219000.ckpt`） | 13×13 | 居中嵌入负于 `15×15` **3-2-23**（`14.3%`，`p = 0.00098`，`-311 ΔElo`）；贴角嵌入负 **10-2-16**（`39.3%`，`p = 0.34`） | 负于 `15×15` **4-2-22**（`600` vs. `400` sims，`p = 0.012`） |
| -\* | [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku)（`best_policy_8_8_5.model`） | 8×8 | 负于 `9×9` **11-54-35**（`38.0%`，`p = 0.00075`，`-85 ΔElo`）；对阵 `15×15` **14-25-17**（`47.3%`，`p = 1.0`） | 负于 `9×9` **17-39-24**（`1000` vs. `400` sims，`699` vs. `698 ms/mv`，`p = 0.44`） |
| N/A | [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | 15×15 代码 | 未附带预训练五子棋权重 | - |
| N/A | [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | 无 | 未实现五子棋 | - |

*\*`michaelnny/alpha_zero`（13×13）与 `junxiaosong/AlphaZero_Gomoku`（8×8）原生棋盘尺寸不同，不互相排序（在 8×8 嵌入对弈中 `junxiaosong_m1` 以 `13-7-4` 胜 `michaelnny_219k`，`p = 0.070`）。*

公平性说明：

- **嵌入棋盘与 `15×15` 外圈弱点：** 固定尺寸网络需将大棋盘掩码至小棋盘（仓库内部在 9×9 上 `az_9x9` 以 `16-7-1` 胜嵌入后的 `az_15x15`）。由于 `az_15x15`（`padding=1`）在最外圈（第 `0`/`14` 行列）防守较弱，上表同时报告了居中 `[1:14, 1:14]` 与暴露两条原边的贴角 `[0:13, 0:13]`（`az_15x15` 仍以 `16-2-10` 获胜，且在暴露原边上 `0` 负）。
- **等时间与默认预算：** 评测脚本采用单叶节点 PUCT（`num_parallel=1`），因此在等 CPU 时间对照中给予 `michaelnny` 600 次模拟（覆盖其 `batch=8` 约 1.38× 加速）及给予 `junxiaosong` 1,000 次模拟（与本仓库每步耗时持平）。在各自默认模拟数（`900` vs. `400`）下，`az_15x15` 以 `17-0-3`（`85.0%`，`p = 0.039`）获胜。
- **仅测预训练权重：** 排名反映各仓库自带权重棋力，而非等算力从零重训的算法效率。

本地复现（自动下载并校验上游权重 SHA-256 至 `/tmp/alphazero-bench-cache`）：

```bash
uv run python scripts/bench_comparison.py --preset full
```

## 快速开始

环境要求：Python `3.12+` 与 [uv](https://docs.astral.sh/uv/)。Linux 与 Windows 上 `uv sync` 默认安装 CPU 版 PyTorch。

```bash
git clone --depth 1 https://github.com/zhixiangli/alphazero-board-games.git && cd alphazero-board-games
uv sync

uv run play-gomoku9       # 对弈 9x9 五子棋预训练模型
uv run play-gomoku15      # 对弈 15x15 五子棋预训练模型
uv run play-connect4      # 对弈四子棋预训练模型
```

操作与参数：

- **落子格式：** 五子棋输入 `E5` 或 `E 5`（9×9 为 `A1`-`I9`，15×15 为 `A1`-`O15`），四子棋输入列号 `1`-`7`，井字棋输入 `A1`-`C3`；命令支持 `help`（`h`、`?`）与 `quit`（`exit`、`q`）。
- **常用参数：** `--human-color B|W`（默认 `B` 先行）、`--simulation-num N`、`--checkpoint-path PATH_PREFIX`。示例：`uv run play-connect4 --human-color W --simulation-num 400`。
- **Colab 演示：** 打开 [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) 在 CPU 上完成训练、导出纯权重、评测与 MCTS 检查。

## 训练与导出

```bash
uv run train-gomoku9
uv run train-gomoku15
uv run train-connect4
uv run train-tictactoe --max-iterations 50   # 3x3 冒烟测试（无预训练权重），随后可运行 uv run play-tictactoe
```

训练器同时输出到标准输出与 `<game>/data/<game>.log`，运行至 `Ctrl+C` 或 `--max-iterations N`。支持 `--quiet`（`-q`）关闭终端输出、`--log-path` 指定日志路径以及 `--<field-name>` 覆盖任意配置字段：

```bash
uv run train-gomoku15 --simulation-num 1200 --train-interval 20 --max-iterations 40 --log-path ./run.log
```

**纯权重导出：** 训练默认保存包含优化器状态的完整权重以便断点续训；推理或分发可调用 `AlphaZeroNNet.save_checkpoint(..., weights_only=True)` 或 `alphazero.nnet.create_weights_only_checkpoint(src, dst)`，体积缩小约 3× 且向后兼容 `load_checkpoint`。

**浏览器 ONNX 演示（`web/`）：** 仓库已内置 ONNX 导出脚本（[`scripts/export_onnx.py`](scripts/export_onnx.py)）与基于 ONNX Runtime Web 的浏览器客户端（[`web/`](web/)），支持四子棋、9×9 与 15×15 五子棋（可通过 [`.github/workflows/pages.yml`](.github/workflows/pages.yml) 手动部署至 GitHub Pages，当前未上线托管）。本地导出与数值一致性校验：

```bash
uv run --no-sync --with onnx --with onnxscript --with onnxruntime \
  python scripts/export_onnx.py --preset all --output-dir dist/models --verify
```

## 基线评测

`scripts/eval.py` 将内置权重与均匀随机策略（`random`）及随机模拟 UCT（`pure-mcts`，`c = sqrt(2)`）交替先后手对弈（`PyTorch 2.15.0+cpu`、`--threads 2`、`--seed 42`，各 50 局）：

| 棋类 | 对手 | 局数 | AZ 模拟 | 对手模拟 | 胜 / 和 / 负 | 得分 | 耗时 (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `connect4` | `random` | 50 | 50 | - | 50 / 0 / 0 | 100.0% | 21.42 |
| `connect4` | `pure-mcts` | 50 | 50 | 50 | 49 / 0 / 1 | 98.0% | 46.60 |
| `gomoku_9_9` | `random` | 50 | 50 | - | 50 / 0 / 0 | 100.0% | 15.08 |
| `gomoku_9_9` | `pure-mcts` | 50 | 50 | 50 | 50 / 0 / 0 | 100.0% | 37.55 |
| `gomoku_15_15` | `random` | 50 | 25 | - | 50 / 0 / 0 | 100.0% | 14.50 |
| `gomoku_15_15` | `pure-mcts` | 50 | 25 | 25 | 50 / 0 / 0 | 100.0% | 56.96 |

```bash
uv run python scripts/eval.py --game connect4 --opponent both --games 50 --simulation-num 50 --pure-mcts-sims 50 --seed 42
```

## 目录与测试

```text
alphazero/                   共享核心（9 个文件，约 860 行有效代码 / 共 1,113 行：Game、MCTS、ResNet、RL、训练器、终端对弈）
gomoku_9_9/ gomoku_15_15/    五子棋配置、训练与对弈脚本及预训练 .pt 权重
connect4/ tictactoe/         四子棋（含预训练 .pt）与 3x3 井字棋模板（无预训练权重）
scripts/                     eval.py、bench_comparison.py、export_onnx.py
web/                         浏览器 MCTS + ONNX Runtime Web 客户端及单元测试
notebooks/quickstart.ipynb   Colab CPU 快速体验 Notebook
docs/                        add-a-game.md、comparison-benchmark.md
```

运行代码检查与测试（与 CI 一致）：

```bash
uv sync --dev
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## 当前限制

- **仅支持 CPU：** 尚未实现 CUDA 与 MPS 加速。
- **单叶节点 MCTS 评估：** 每次模拟单独推理一个叶节点，暂未支持批量叶节点评估。
- **15×15 外圈边路防守偏弱：** 内置 `gomoku_15_15` 权重（`padding=1`）可能漏防直接落在第 `0` 或 `14` 行/列的战术威胁。
- **无专业 C++ 引擎天梯评测：** 基准覆盖随机、Pure MCTS 与同类 AlphaZero 仓库，不包含 Rapfi 或 Gomocup 等专业 C++ 引擎。

## 相关链接与协议

- **配套对战平台：** [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle)（跨语言 JavaFX + 无界面 Elo 五子棋对战平台，内置 AlphaZero 与 Alpha-Beta 适配器）
- **源码解析文章：** [How I Built a Readable AlphaZero From Scratch](https://dev.to/zhixiangli/how-i-built-a-readable-alphazero-from-scratch-a-deep-dive-into-the-code-4dn)（英文，DEV Community）
- **文档：** [新增棋类指南](docs/add-a-game.md) · [五子棋对比基准](docs/comparison-benchmark.md) · [贡献指南](CONTRIBUTING.md)
- **论文：** [AlphaGo](https://deepmind.google/research/alphago/) · [AlphaGo Zero](https://deepmind.google/blog/alphago-zero-starting-from-scratch/) · [AlphaZero](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)
- **开源协议：** [Apache-2.0](LICENSE) · [作者更多项目 @zhixiangli](https://github.com/zhixiangli)
