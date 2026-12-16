# 贡献指南

提交改动前请阅读[架构说明](docs/ARCHITECTURE.md)。算法变动应包含小模型离线测试，结果变动需保留模型、数据划分与指标口径。请将质量评测和部署基准分开报告。

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest tests -q
python scripts/check_results.py
```

请勿提交本机缓存、访问凭据、权重或未获授权的样本。
