# mnn2onnx

[English](README.md) | 简体中文

把 MNN 模型转换至 ONNX 模型。

> 实验性工具，请自行验证转换结果。欢迎提交 PR。

## 兼容版本

- **MNN**：基于 MNN 2.8.0 Schema，兼容 MNN 3.x 扩展（已在 MNN 3.6.x 验证）
- **导出 ONNX**：ONNX Opset 17（IR Version 8，FP32）

## 精度与性能

- **推理速度**：相比原模型推理耗时约 `0.94× – 1.04×`（CPU）/ `0.96× – 1.03×`（GPU）
- **输出误差**：常规模型最大绝对误差 `0 – 1e-4`（余弦相似度 `0.9995 – 1.0000`）；少数受算子近似或精度转换影响的模型在 `1e-3 – 1e-1`（`cos >= 0.997`）

## 使用方式

告诉你的 agent：

```text
使用 https://github.com/stnaw/mnn2onnx 把 MNN 模型转换为 ONNX
```
