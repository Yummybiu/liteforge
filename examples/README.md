# Examples

安装 `python -m pip install -e ".[eval,plot]"` 后，在项目根目录运行示例。首次运行需下载所选模型与数据。

| # | 脚本 | 内容 | 算力 |
|---|---|---|---|
| 01 | [quickstart_ppl.py](01_quickstart_ppl.py) | 困惑度口径与结果记录 | CPU 可跑（慢） |
| 02 | [pruning_wanda.py](02_pruning_wanda.py) | Wanda vs Magnitude，激活感知的价值 | 单卡 |
| 03 | [quantization_gptq.py](03_quantization_gptq.py) | RTN → GPTQ，误差反馈的收益 | 单卡 |
| 04 | [budget_allocation.py](04_budget_allocation.py) | V2：统一损失 → 精确 DP 预算分配 | 单卡（loss 步 ~1h/0.5B） |
| 05 | [smoothquant_alpha.py](05_smoothquant_alpha.py) | W8A8 激活量化，α 跷跷板搜索 | 单卡 |
| 06 | [speculative_decoding.py](06_speculative_decoding.py) | 投机解码：检查接受率、耗时与贪心输出一致性 | 单卡 |


部分示例直接打印结果。需要保存 JSON 时可使用[命令行入口](../liteforge/cli.py)。
