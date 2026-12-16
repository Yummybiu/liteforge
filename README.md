# LiteForge

[![tests](https://github.com/Yummybiu/liteforge/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/liteforge/actions/workflows/tests.yml)

这组实验在 Qwen2.5 上比较了两种剪枝方法（Wanda、OBC）和两种 4 bit 量化方法（RTN、GPTQ）。四种方法都用 PyTorch 实现，评测时共用同一套[困惑度计算代码](liteforge/eval/perplexity.py)。

## 跑一次 4 bit 量化

需要 Python 3.10 或更高版本。第一次运行会下载 Qwen2.5-0.5B 和 WikiText-2。

```bash
git clone https://github.com/Yummybiu/liteforge.git
cd liteforge
python -m pip install -e ".[eval]"
python -m liteforge.cli eval-ppl --model Qwen/Qwen2.5-0.5B --batch-size 1 --max-blocks 2
python -m liteforge.cli quant-rtn --model Qwen/Qwen2.5-0.5B --bits 4 --group-size 128 --batch-size 1 --max-blocks 2 --eval
```

`eval-ppl` 跑原模型，`quant-rtn` 用 [RTN](liteforge/quant/rtn.py) 量化权重后再评测。这里先取两个窗口，想和下表对照就把两处 `--max-blocks` 都改成 `32`。

[GPTQ](examples/03_quantization_gptq.py) 和 [Wanda](examples/02_pruning_wanda.py) 还要用到校准数据，两个例子都放在 [examples](examples/) 里。

## Qwen2.5 对照实验

表里是 WikiText-2 测试集上的困惑度（PPL），越低越好。点数值可以看这次运行的参数和完整结果。

| 模型 | 原模型 | RTN W4 | GPTQ W4 | Wanda | OBC 动态掩码 |
|:--|--:|--:|--:|--:|--:|
| 0.5B | [13.21](results/20260903_011442_dense.json) | [15.69](results/20260903_011818_rtn_w4.json) | [14.13](results/20260903_022916_gptq_scratch.json) | [25.52](results/20260903_011651_prune_wanda.json) | [17.52](results/20260903_233326_prune_obc.json) |
| 1.5B | [9.26](results/20260903_013237_dense.json) | [10.37](results/20260903_013514_rtn_w4.json) | [9.91](results/20260903_055219_gptq_scratch.json) | [13.34](results/20260903_013427_prune_wanda.json) | [11.67](results/20260903_235142_prune_obc.json) |
| 3B | [8.01](results/20260903_014830_dense.json) | [9.00](results/20260903_015035_rtn_w4.json) | [8.34](results/20260904_043334_gptq_scratch.json) | [10.89](results/20260903_014952_prune_wanda.json) | [9.81](results/20260904_030015_prune_obc.json) |

每次评测都在一张 RTX A5000 上跑了 32 个互不重叠的窗口，每窗 2,048 个 token，共计 65,504 次预测。RTN 和 GPTQ 都按 128 个权重一组做 4 bit 量化。Wanda 和 OBC 都剪掉 50% 的权重，采用非结构化稀疏。

这里量化后会还原成浮点权重，剪枝也只在稠密张量里置零。显存占用和推理速度需要用实际的推理后端另测。

![Qwen2.5 三种规模的剪枝与量化结果](docs/assets/fig_scale.png)

### 关于 OBC 的两份记录

[results](results/) 里有两次 0.5B 的 OBC 实验，区别在于什么时候选掩码。先固定整层掩码再补偿时，PPL 是 [54.16](results/20260903_023627_prune_obc.json)。改成每处理一块都用更新后的权重重新打分，得到表里的 [17.52](results/20260903_233326_prune_obc.json)。可以对照[掩码更新代码](liteforge/prune/obc.py)和[运行参数](scripts/run_deep_batch.sh)看这两次的区别。

要把同一规模的运行记录放在一起看，可以直接从本地 JSON 生成一份报告。

```bash
python -m liteforge.cli report-card --model-key 0.5B --out report-0.5B.md
```

## 测试

`python scripts/check_results.py` 只用标准库就能核对表格和 JSON 记录，不会下载模型。单元测试使用小模型。

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

<details>
<summary>其他实验和实现笔记</summary>

- [Hessian 统计](liteforge/utils/hessian.py)、[逐层损失估计](liteforge/lossmeter.py)和[位宽分配](liteforge/allocate.py)。
- [MMLU 子集评测](liteforge/eval/mmlu.py)和[投机解码](liteforge/speculative.py)。在 `k=4` 的两次记录里，[BF16](results/spec_qwen15b_k4.json) 的输出和贪心解码有差异，[FP32](results/spec_qwen15b_k4_fp32.json) 的输出一致。该实现还没用 KV 缓存。
- [架构](docs/ARCHITECTURE.md)、[设计记录](docs/decision_log.md)、[参考论文](docs/papers.md)和[贡献指南](CONTRIBUTING.md)。

</details>

[MIT License](LICENSE)
