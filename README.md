# linalg

English | [简体中文](README.zh-CN.md)

Pure-Lin dense `Vector`, `Matrix`, and N-dimensional `Tensor` linear algebra library for the [Lin](https://github.com/linlang-dev/lin) programming language — zero external dependencies.

## Features

- **Dense `Vector`**: `Zeros`, `Ones`, `Full`, `Linspace`, `Arange`, `Len`, `Dot`, `NormL1`, `NormL2` (overflow/underflow-safe), `NormInf`, `Normalize`, `Add`, `Sub`, `Scale`, `Hadamard`, `Sum`, `Mean`, `Variance`, `ArgMax`, `CosineSimilarity`, `Softmax`, and `ReLU`.
- **Dense Row-Major `Matrix`**:
  - Constructors & views: `Zeros`, `Ones`, `Full`, `Eye`, `Diag`, `FromRows`, `FromFlat`, `Get`, `Set`, `Row`, `Col`, `Slice`, `Transpose`, `Trace`, `FrobeniusNorm`, `ApproxEq`.
  - Arithmetic: `Add`, `Sub`, `Scale`, `Hadamard`, `MatMul`, `MatVec`.
- **Decompositions & Solvers**:
  - **LU with Partial Pivoting**: `Lu` (`P * A = L * U`), `Det`, `Solve`, `SolveMatrix`, and `Inverse` with scale-invariant singularity detection.
  - **Cholesky Decomposition**: `Cholesky` (`A = L * L^T`) for symmetric positive-definite matrices, rejecting asymmetric or non-SPD inputs.
  - **Householder QR & Linear Least Squares**: `Qr` (thin `Q^T * Q = I`), `QrFull`, and `LstSq` (`min ||A x - b||_2`).
  - **Symmetric Eigensolver**: `EigenSymmetric` via cyclic Jacobi rotations returning sorted ascending eigenvalues and orthonormal eigenvectors (`A * V = V * Diag(lambda)`).
- **Structured Errors (`0.3.0`)**: All fallible public APIs return `! LinalgError` (`LinalgErrorKind` + `message`, implementing `Eq` and `ToString`) instead of bare `! String`.
- **N-Dimensional `Tensor` & AI/ML Helpers**: `Zeros`, `Ones`, `FromData`, `Ndim`, `Numel`, `Reshape` (including `-1` dimension inference), `Get`, `Set`, NumPy-style broadcasting (`BroadcastAdd`, `BroadcastMul`), axis reductions (`SumAxis`, `MeanAxis`), `Softmax`, and `ReLU`.

## Performance

Hot numeric inner kernels (`Dot`, `Axpy`, `MatMul`, `MatVec`, `Transpose`, `LU`, `Cholesky`, `QR`, `Add`, `Sub`, `Hadamard`, `Scale`, `ReLU`, `Softmax`, and `L2` norms) are annotated `@NoGC`, use private bounds-checked `fixed + unsafe` pointer kernels (zero `unsafe` in any public API), and dispatch dynamically via `core.cpu.Has(...)` to `core.simd.F64x4` (AVX2/FMA3 on x86_64), `core.simd.F64x2` (SSE4.2 on x86_64, ASIMD/NEON on AArch64), or portable scalar fallbacks. Matrix products use a 2x4 SIMD micro-kernel over 32x32 cache-blocked tiles, `Transpose` uses 16x16 cache-blocked tiles, and QR/least squares use row-major SIMD Householder factors. Requires Lin `>=0.22.0`.

## Installation

```toml
[dependencies]
"lin-community/linalg" = "0.3.1"
```

```bash
lin fetch
```

## Usage

```lin
import linalg

pub fun Main() -> I64 {
	// 1. Solve a square linear system A * x = b via partial-pivoting LU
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

	// 2. Symmetric eigendecomposition A * V = V * Diag(lambda)
	let eig = match linalg.EigenSymmetric(a, 100, 1e-12) {
		.Ok(pair) => pair
		.Err(_) => return 1
	}
	let eigenvalues = eig.0

	// 3. 3D NumPy-style Tensor broadcasting: (2, 1, 3) + (1, 4, 1) -> (2, 4, 3)
	let t1 = linalg.Tensor.Ones([2, 1, 3])
	let t2 = linalg.Tensor.Ones([1, 4, 1]).Scale(2.0)
	let out = match linalg.BroadcastAdd(t1, t2) {
		.Ok(t) => t
		.Err(_) => return 1
	}

	// 4. Softmax & ReLU
	let probs = linalg.Softmax(linalg.Vector.New([1.0, 2.0, 3.0]))
	Println("top class = " + I64ToString(probs.ArgMax()) + ", numel = " + I64ToString(out.Numel()) + ", n_eigs = " + I64ToString(eigenvalues.Len()))
	0
}
```

## License

Apache-2.0
