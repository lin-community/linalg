# linalg

[English](README.md) | 简体中文

纯 Lin 零依赖稠密向量（`Vector`）、矩阵（`Matrix`）与 N 维张量（`Tensor`）线性代数库，面向 [Lin](https://github.com/linlang-dev/lin) 编程语言。要求 Lin `>=0.22.0`。

## 特性

- **稠密向量 `Vector`**：`Zeros`、`Ones`、`Full`、`Linspace`、`Arange`、`Len`、`Dot`、`NormL1`、`NormL2`（防溢出/下溢）、`NormInf`、`Normalize`、`Add`、`Sub`、`Scale`、`Hadamard`、`Sum`、`Mean`、`Variance`、`ArgMax`、`CosineSimilarity`、`Softmax`、`ReLU`。
- **稠密行主序矩阵 `Matrix`**：
  - 构造与视图：`Zeros`、`Ones`、`Full`、`Eye`、`Diag`、`FromRows`、`FromFlat`、`Get`、`Set`、`Row`、`Col`、`Slice`、`Transpose`、`Trace`、`FrobeniusNorm`、`ApproxEq`。
  - 运算：`Add`、`Sub`、`Scale`、`Hadamard`、`MatMul`、`MatVec`。
- **矩阵分解与求解器**：
  - **部分主元 LU 分解**：`Lu`（`P * A = L * U`）、`Det`、`Solve`、`SolveMatrix`、`Inverse`（尺度无关奇异性判定）。
  - **Cholesky 分解**：`Cholesky`（`A = L * L^T`），自动拒绝非对称或非正定输入。
  - **Householder QR 与最小二乘**：`Qr`（瘦矩阵 `Q^T * Q = I`）、`QrFull`、`LstSq`（`min ||A x - b||_2`）。
  - **对称特征值求解**：基于循环 Jacobi 旋转的 `EigenSymmetric`，返回升序特征值与正交特征向量（`A * V = V * Diag(lambda)`）。
- **结构化错误（`0.3.0+`）**：所有可失败公共 API 均返回 `! LinalgError`（含 `LinalgErrorKind` 与 `message`，实现 `Eq` 与 `ToString`），不再使用裸 `! String`。
- **N 维张量 `Tensor` 与 AI/ML 辅助**：`Zeros`、`Ones`、`FromData`、`Ndim`、`Numel`、`Reshape`（支持 `-1` 自动推导维度）、`Get`、`Set`、NumPy 风格广播（`BroadcastAdd`、`BroadcastMul`）、按轴归约（`SumAxis`、`MeanAxis`）、`Softmax` 与 `ReLU`。

## 性能

核心数值内核（`Dot`、`Axpy`、`MatMul`、`MatVec`、`Transpose`、`LU`、`Cholesky`、`QR`、`Add`、`Sub`、`Hadamard`、`Scale`、`ReLU`、`Softmax`、`L2` 范数）均标注 `@NoGC`，在内部使用带边界检查的 `fixed + unsafe` 指针内核（公共 API 零 `unsafe`），并基于 `core.cpu.Has(...)` 动态分派到 `core.simd.F64x4`（x86_64 AVX2/FMA3）、`core.simd.F64x2`（x86_64 SSE4.2 / AArch64 ASIMD/NEON）或便携标量回退。`MatMul` 采用 32×32 分块加 2×4 SIMD 微内核，`Transpose` 采用 16×16 缓存分块，QR/最小二乘采用行主序 SIMD Householder 因子计算。要求 Lin `>=0.22.0`。

## 安装

```toml
[dependencies]
"lin-community/linalg" = "0.3.1"
```

```bash
lin fetch
```

## 使用示例

```lin
import linalg

pub fun Main() -> I64 {
	// 1. 使用部分主元 LU 求解线性方程组 A * x = b
	let a = match linalg.Matrix.FromRows([
		[4.0, 2.0, 1.0],
		[2.0, 5.0, 3.0],
		[1.0, 3.0, 6.0]
	]) {
		.Ok(m) => m
		.Err(_) => return 1
	}
	let b = linalg.Vector.New([7.0, 10.0, 10.0])
	let x = match linalg.Solve(a, b) {
		.Ok(sol) => sol
		.Err(_) => return 1
	}
	// x == [1.0, 1.0, 1.0]

	// 2. 对称特征分解 A * V = V * Diag(lambda)
	let eig = match linalg.EigenSymmetric(a, 100, 1e-12) {
		.Ok(pair) => pair
		.Err(_) => return 1
	}
	let eigenvalues = eig.0

	// 3. 三维张量广播：(2, 1, 3) + (1, 4, 1) -> (2, 4, 3)
	let t1 = linalg.Tensor.Ones([2, 1, 3])
	let t2 = linalg.Tensor.Ones([1, 4, 1]).Scale(2.0)
	let out = match linalg.BroadcastAdd(t1, t2) {
		.Ok(t) => t
		.Err(_) => return 1
	}

	// 4. Softmax 与 ReLU
	let probs = linalg.Softmax(linalg.Vector.New([1.0, 2.0, 3.0]))
	Println("top class = " + probs.ArgMax().ToString() + ", numel = " + out.Numel().ToString() + ", n_eigs = " + eigenvalues.Len().ToString())
	0
}
```

## 许可证

Apache-2.0，详见 [LICENSE](LICENSE)。
