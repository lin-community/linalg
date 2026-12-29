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

- **Zero-Allocation `*Into` APIs (`0.4.0`)**: `AxpyInto`, `VectorAddInto`, `VectorSubInto`, `VectorScaleInto`, `VectorHadamardInto`, `MatVecInto`, `MatMulInto`, and `TransposeInto` (with alias checks on non-in-place matrix ops).

## Performance

Hot numeric inner kernels (`Dot`, `Axpy`, `MatMul`, `MatVec`, `Transpose`, `LU`, `Cholesky`, `QR`, `Add`, `Sub`, `Hadamard`, `Scale`, `ReLU`, `Softmax`, and `L2` norms) are annotated `@NoGC`, use private bounds-checked `fixed + unsafe` pointer kernels (zero `unsafe` in any public API), and dispatch dynamically via `core.cpu.Has(...)` to `core.simd.F64x4` (AVX2/FMA3 on x86_64), `core.simd.F64x2` (SSE4.2 on x86_64, ASIMD/NEON on AArch64), or portable scalar fallbacks. `MatMul` uses a packed `4x4` `F64x2` FMA micro-kernel over `64x64x64` cache-blocked panels, `MatVec` / `LU` / `Cholesky` / `QR` use 4-row SIMD panel kernels, and thin `Qr` builds `Q` in row-major contiguous SIMD passes. Requires Lin `>=0.22.0-rc.1`.

### Benchmarks (Apple M6, `Lin 0.22.0-rc.1 --opt speed`, single-threaded)

| Benchmark | v0.3.2 | v0.4.0 | v0.4.0 (`*Into`) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `QR` thin `256x128` | 16.04 ms | 1.37 ms | — | **11.7x** |
| `QR` thin `128x64` | 2.28 ms | 0.234 ms | — | **9.7x** |
| `LU` `128x128` | 0.584 ms | 0.169 ms | — | **3.5x** |
| `Solve` `128x128` | 0.569 ms | 0.185 ms | — | **3.1x** |
| `Cholesky` `128x128` | 0.148 ms | 0.065 ms | — | **2.3x** |
| `MatMul` `256x256` | 3.19 ms | 1.99 ms | 1.77 ms | **1.6x / 1.8x** |
| `Vector.Add` `256K` | 0.335 ms | 0.247 ms | 0.077 ms | **1.4x / 4.4x** |
| `MatVec` `512x512` | 0.043 ms | 0.035 ms | 0.033 ms | **1.3x** |
| `Dot` `256K` | 0.075 ms | 0.071 ms | — | **1.1x** |

## Installation

```toml
[dependencies]
"lin-community/linalg" = "0.4.1"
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
