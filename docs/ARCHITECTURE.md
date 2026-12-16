# LiteForge 的实验流程

[命令行入口](../liteforge/cli.py)分别处理模型加载、校准和评测。不同压缩方案共享[数据读取](../liteforge/data/text.py)与[困惑度计算](../liteforge/eval/perplexity.py)，每次运行单独写入 JSON。

## 从权重到分数

1. [模型加载](../liteforge/models.py)处理设备、权重精度和分词器。校准使用训练文本，评估使用测试文本。
2. [Wanda](../liteforge/prune/wanda.py)用输入激活大小修正幅度分数。[OBC](../liteforge/prune/obc.py)和 [GPTQ](../liteforge/quant/gptq.py)共用输入的二阶统计量，在删减或量化一列后补偿剩余权重。
3. 评测按窗口切分序列。每个窗口用前一个位置的输出预测下一个 token。先把所有被预测位置的负对数似然求平均，再取指数。
4. [结果汇总](../liteforge/report/collect.py)将实验记录转成表格。[首页核对脚本](../scripts/check_results.py)只读取首页链接的固定记录，因此新增运行不会改变已报告的数据。

## 预算分配

[损失估计](../liteforge/lossmeter.py)在校准激活上估算不同压缩选项造成的线性层输出误差。[分配器](../liteforge/allocate.py)按层参数量和位宽计入预算，提供动态规划、贪心和统一配置。组合方案仍要放回模型实测 PPL。跨层误差会累积，局部损失不能直接换算为端到端质量。

## 计算边界

[投机解码](../liteforge/speculative.py)单独记录草稿接受率、运行时间与输出一致性。[vLLM 测量脚本](../liteforge/deploy/vllm_bench.py)需要独立服务。仅凭伪量化位宽或稀疏度无法推算真实部署速度。

[回到实验结果](../README.md) · [设计说明](DESIGN.md) · [实验记录](decision_log.md)
