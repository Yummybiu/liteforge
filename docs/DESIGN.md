# 设计说明

## 方法接口

[BasePruner](../liteforge/prune/base.py)提供层遍历与掩码操作。接入新方法时先检查输出头是否被排除，再在微型模型上验证实际稀疏度与前向输出。

[RTN](../liteforge/quant/rtn.py)通过分组比例和零点映射权重。GPTQ 参考实现复用这些量化参数，并增加校准和误差反馈。可选的[第三方接口](../liteforge/quant/wrappers.py)单独处理外部库。

## 如何比较实验

记录的主要字段为 `task`、`model`、`method`、`params`、`metrics` 与 `env`。优先检查模型版本、数据分割、分词和预测位置数。老记录没有保存所有选项，例如 OBC 的掩码模式，需要结合当时的运行脚本判断。不要混用按词和按 token 归一化的困惑度。

## 测试分工

[测试目录](../tests/)包含微型 Llama、GPT-NeoX、Mistral 等离线用例。真实模型的困惑度变化、设备计时和服务负载需分别测量。更多细节见[架构说明](ARCHITECTURE.md)。
