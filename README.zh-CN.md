# linalg

纯 Lin（`[pure]`）、零依赖的线性代数与数值计算库（向量、矩阵、LU/Cholesky/QR/对称特征分解、Softmax），热路径使用 `core.simd` `F64x2`/`F64x4`（Apple M6 实测 `Dot16k` **`45.3 GB/s`**）。

## 特性

- **零外部依赖、零 FFI**。
- **SIMD 硬件加速**：`Dot16k`、`NormL2`、`MatVec`、`MatMul`、`Transpose` 全部按 `core.cpu.Has(...)` 动态分派，15/15 基准较 `0.20.2` 全面反超（最高 `17.43×`）。
- **模块化结构**：已从单文件 `3,615L` 拆分为 8 个语义命名、`<= 580L` 的模块文件，且全部 `unsafe` 块均附有 `// SAFETY:` 说明。
- **结构化错误（`0.3.0`）**：所有可失败公共 API 均返回 `! LinalgError`（含 `LinalgErrorKind` 与 `message`，实现 `Eq` 与 `ToString`），不再使用裸 `! String`。

## 安装与验证

```bash
lin add lin-community/linalg
lin fmt --check . && lin check --deny-warnings . && lin test --no-cache -v .
```

## 许可证

Apache-2.0，详见 [LICENSE](LICENSE)。
