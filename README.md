# mnn2onnx

English | [简体中文](README.zh-CN.md)

Convert MNN models to ONNX models.

> Experimental tool — please validate converted outputs before use. PRs welcome.

## Compatibility

- **MNN**: Based on the MNN 2.8.0 schema with MNN 3.x extensions (verified on MNN 3.6.x)
- **Exported ONNX**: ONNX Opset 17 (IR Version 8, FP32)

## Accuracy & Performance

- **Inference Speed**: Steady-state latency is roughly `0.94× – 1.04×` (CPU) / `0.96× – 1.03×` (GPU) compared to the original model
- **Output Error**: Typical max absolute error is `0 – 1e-4` (cosine similarity `0.9995 – 1.0000`); a few models affected by operator approximations or precision conversion fall within `1e-3 – 1e-1` (`cos >= 0.997`)

## Usage

Tell your agent:

```text
Use https://github.com/stnaw/mnn2onnx to convert MNN models to ONNX.
```
