# AlphaZero Board Games

[![CI](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

[English](README.md) | 中文

AlphaZero Board Games 是一个基于 Apache-2.0 协议、核心约 1,000 行代码的 PyTorch AlphaZero 实现（MCTS + 残差策略/价值网络），内置五子棋（9×9、15×15）和四子棋（Connect4）三个棋类及预训练权重，方便在一个下午通读核心代码并立即开玩。

<p align="center">
  <img src="gomoku_15_15/assets/self_play.svg" alt="15×15 五子棋自对弈回放" width="420" />
</p>

## 快速开始

### 环境要求

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

### 克隆并安装

```bash
git clone --depth 1 https://github.com/zhixiangli/alphazero-board-games.git && cd alphazero-board-games
uv sync
```

在 Linux 和 Windows 上，`uv sync` 默认安装 CPU 版 PyTorch。

### 在终端对弈

```bash
uv run python -m gomoku_9_9.stdio_play
uv run python -m gomoku_15_15.stdio_play
uv run python -m connect4.stdio_play
```

启动后会自动加载对应 `data/` 目录下的预训练权重，打印 ASCII 棋盘并提示落子（默认执黑先行）。

## 操作与常用参数

- **五子棋落子格式：** `E5` 或 `E 5`（9×9 为 `A1`–`I9`，15×15 为 `A1`–`O15`）
- **四子棋落子格式：** 列号 `1`–`7`（例如 `4`）
- **常用命令：** `help`（`h`、`?`）、`quit`（`exit`、`q`）

常用 CLI 参数：

- `--human-color B|W`（选择执黑/执白，默认 `B` 先手）
- `--simulation-num N`（覆盖每步 AI 的 MCTS 模拟次数）
- `--checkpoint-path PATH_PREFIX`（指定权重路径前缀）

示例：

```bash
uv run python -m connect4.stdio_play --human-color W --simulation-num 400
```

## 目录结构

```text
alphazero/      共享核心（9 个文件约 1,000 行：Game 接口、MCTS、网络、RL 训练循环、训练器、终端对弈）
gomoku_9_9/     9×9 五子棋配置、训练脚本、终端对弈与预训练权重
gomoku_15_15/   15×15 五子棋配置、训练脚本、终端对弈与预训练权重
connect4/       四子棋（Connect4）配置、训练脚本、终端对弈与预训练权重
```

## 模型训练

```bash
uv run python -m gomoku_9_9.trainer
uv run python -m gomoku_15_15.trainer
uv run python -m connect4.trainer
```

训练器默认将日志写入 `./gomoku_9_9/data/gomoku.log`、`./gomoku_15_15/data/gomoku.log` 或 `./connect4/data/connect4.log`，而非输出到标准输出，并会持续运行直到手动中断（`Ctrl+C`）。可通过 `-logpath` 修改日志路径，并通过 `-<字段名>` 覆盖配置参数：

```bash
uv run python -m gomoku_15_15.trainer -simulation_num 1200 -train_interval 20 -logpath ./run.log
```

## 测试与持续集成

GitHub Actions 会在每次 Pull Request 以及推送到 `master` 分支时执行以下检查（Python 3.12 + `uv`）：

```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

也可按标记拆分测试：`uv run pytest -m "not slow"` 或 `uv run pytest -m slow`（支持 `unit`、`integration`、`slow`）。

## 当前限制

- **仅支持 CPU：** 训练与推理目前均在 CPU 上运行，尚未支持 CUDA 或 MPS。
- **尚未支持批量 MCTS 叶节点评估：** 每次模拟单独评估一个叶节点，大棋盘吞吐受限。
- **暂无 Elo / 胜率评测表：** 仓库尚未发布预训练权重的量化棋力数据（在 Issues 中跟踪）。
- **暂无图形界面或网页版演示：** 目前仅提供终端 ASCII 对弈。

## 相关链接与协议

- **棋类对战平台：** [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle)（跨语言五子棋 AI 对战平台，支持本仓库 AlphaZero 与 Alpha-Beta 等引擎通过 stdio JSON 对弈）
- **源码解析文章：** [How I Built a Readable AlphaZero From Scratch — A Deep Dive Into the Code](https://dev.to/zhixiangli/how-i-built-a-readable-alphazero-from-scratch-a-deep-dive-into-the-code-4dn)（英文，DEV Community）
- **参与贡献：** 详见 [CONTRIBUTING.md](CONTRIBUTING.md)
- **更多项目：** [github.com/zhixiangli](https://github.com/zhixiangli)
- **开源协议：** [Apache-2.0](LICENSE)
