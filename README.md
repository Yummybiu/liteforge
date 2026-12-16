# LiteForge

[![tests](https://github.com/Yummybiu/liteforge/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/liteforge/actions/workflows/tests.yml) · [实验记录](results/) · [算法实现](liteforge/) · [运行示例](examples/) · [English overview](#english-overview)

**同样把权重量化到 4 位，误差补偿能挽回多少语言建模质量？** LiteForge 用 PyTorch 实现剪枝、量化和困惑度评测，在相同的输入窗口上比较压缩方法。

在 Qwen2.5-3B 上，4 位 RTN 的困惑度为 **9.00**，GPTQ 为 **8.34**，原模型为 **8.01**。GPTQ 在量化一列后，用校准数据估计该误差对输出的影响，再更新还没有量化的权重。

## Qwen2.5 对照实验

每个数字都链接到对应的 JSON。困惑度（PPL）越低越好。两列量化实验均按 128 个权重分组，两列剪枝实验均为 50% 非结构化剪枝。

| 模型 | 原模型 | RTN W4 | GPTQ W4 | Wanda | OBC 动态掩码 |
|:--|--:|--:|--:|--:|--:|
| 0.5B | [13.21](results/20260903_011442_dense.json) | [15.69](results/20260903_011818_rtn_w4.json) | [14.13](results/20260903_022916_gptq_scratch.json) | [25.52](results/20260903_011651_prune_wanda.json) | [17.52](results/20260903_233326_prune_obc.json) |
| 1.5B | [9.26](results/20260903_013237_dense.json) | [10.37](results/20260903_013514_rtn_w4.json) | [9.91](results/20260903_055219_gptq_scratch.json) | [13.34](results/20260903_013427_prune_wanda.json) | [11.67](results/20260903_235142_prune_obc.json) |
| 3B | [8.01](results/20260903_014830_dense.json) | [9.00](results/20260903_015035_rtn_w4.json) | [8.34](results/20260904_043334_gptq_scratch.json) | [10.89](results/20260903_014952_prune_wanda.json) | [9.81](results/20260904_030015_prune_obc.json) |

WikiText-2 测试集，32 个互不重叠的 2,048 token 窗口，每窗预测 2,047 个 token，共计 65,504 次预测。硬件为单卡 RTX A5000。剪枝在稠密权重上置零，量化后反量化回浮点进行评估。上述指标衡量语言建模质量，部署显存和吞吐需要另行实测。

![不同模型规模下的剪枝与量化对照](docs/assets/fig_scale.png)

## 先在 CPU 上检查

只需 Python 3.10+ 即可读取原始记录，检查表中 15 个结果的模型、方法、压缩参数、预测数量与 PPL。此命令不下载模型。

```bash
git clone https://github.com/Yummybiu/liteforge.git
cd liteforge
python scripts/check_results.py
```

安装依赖后可以用微型模型运行离线单元测试。

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

## 运行一次对照

以下命令需要下载 Qwen2.5-0.5B 和 WikiText-2。先用两个窗口检查流程。要与上表比较，将两条命令的 `--max-blocks` 都改为 32。实际结果可能受模型版本与计算精度影响。

```bash
python -m pip install -e ".[eval,plot]"
python -m liteforge.cli eval-ppl --model Qwen/Qwen2.5-0.5B --batch-size 1 --max-blocks 2
python -m liteforge.cli quant-rtn --model Qwen/Qwen2.5-0.5B --bits 4 --group-size 128 --batch-size 1 --max-blocks 2 --eval
```

[RTN 与 GPTQ 示例](examples/03_quantization_gptq.py)展示如何在校准后比较量化方法。[剪枝示例](examples/02_pruning_wanda.py)比较 Wanda 与幅度剪枝。

## 值得复查的两次实验

- **何时决定删掉哪些权重？** 在 0.5B 上，先固定整层掩码再逐列补偿，PPL 为 [54.16](results/20260903_023627_prune_obc.json)。每处理一块就根据已补偿的权重重新打分，PPL 为 [17.52](results/20260903_233326_prune_obc.json)。见 [OBC 实现](liteforge/prune/obc.py)和[批处理配置](scripts/run_deep_batch.sh)。
- **投机解码的输出是否一致？** 同一组草稿与目标模型在 k=4 时，[一次 BF16 运行](results/spec_qwen15b_k4.json)与逐步贪心输出有差异，[FP32 运行](results/spec_qwen15b_k4_fp32.json)一致。当前实现没有使用 KV 缓存，这些单次计时不能代表服务吞吐。

## 代码导览

| 任务 | 实现 |
|---|---|
| 剪枝与权重量化 | [Wanda](liteforge/prune/wanda.py) · [OBC](liteforge/prune/obc.py) · [RTN](liteforge/quant/rtn.py) · [GPTQ](liteforge/quant/gptq.py) |
| 校准与位宽预算 | [Hessian 统计](liteforge/utils/hessian.py) · [逐层损失](liteforge/lossmeter.py) · [动态规划](liteforge/allocate.py) |
| 评估与解码 | [PPL](liteforge/eval/perplexity.py) · [MMLU 子集](liteforge/eval/mmlu.py) · [投机解码](liteforge/speculative.py) |
| 更多说明 | [架构](docs/ARCHITECTURE.md) · [设计记录](docs/decision_log.md) · [参考工作](docs/papers.md) · [贡献指南](CONTRIBUTING.md) |

## English overview

LiteForge compares post-training weight quantization and pruning on Qwen2.5. Each table entry links to a run record. Run `python scripts/check_results.py` to verify the reported comparisons offline. The table measures token-level perplexity with simulated compression. Serving latency and memory usage require separate benchmarks.

[MIT License](LICENSE)
