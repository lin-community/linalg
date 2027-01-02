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

Hot numeric inner kernels (`Dot`, `Axpy`, `MatMul`, `MatVec`, `Transpose`, `LU`, `Cholesky`, `QR`, `Add`, `Sub`, `Hadamard`, `Scale`, `ReLU`, `Softmax`, and `L2` norms) are annotated `@NoGC`, use private bounds-checked `fixed + unsafe` pointer kernels (zero `unsafe` in any public API), and dispatch dynamically via `core.cpu.Has(...)` to `core.simd.F64x4` (AVX2/FMA3 on x86_64), `core.simd.F64x2` (SSE4.2 on x86_64, ASIMD/NEON on AArch64), or portable scalar fallbacks. `MatMul` uses a packed `4x4` `F64x2` FMA micro-kernel over `64x64x64` cache-blocked panels, `MatVec` / `LU` / `Cholesky` / `QR` use 4-row SIMD panel kernels, and thin `Qr` builds `Q` in row-major contiguous SIMD passes. Requires Lin `>=0.22.0`.

### Benchmarks (`v0.4.3`, `aarch64-macos`, `Lin 0.22.0`, `lin bench --opt speed --time 100ms --samples 3 .`)

| Benchmark | Median | Throughput | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: |
| `BenchVectorDot16k` | 2.1 us | 114.13 GB/s | 0 B | 0 |
| `BenchVectorNormL2_16k` | 4.6 us | 26.50 GB/s | 0 B | 0 |
| `BenchMatVec128` | 1.8 us | 132.80 GB/s | 1.0 KB | 2 |
| `BenchMatMul48` | 20.3 us | 81.18 GB/s | 54.1 KB | 6 |
| `BenchMatMul64` | 41.9 us | 746.0 MB/s | 96.1 KB | 6 |
| `BenchMatMul128` | 290.9 us | 429.8 MB/s | 192.1 KB | 6 |
| `BenchTranspose128` | 19.4 us | 6.28 GB/s | 128.0 KB | 2 |
| `BenchTranspose512` | 155.7 us | 6.27 GB/s | 1.0 MB | 2 |
| `BenchLu64` | 35.3 us | 884.7 MB/s | 64.6 KB | 6 |
| `BenchSolve32` | 15.6 us | 1001.0 MB/s | 17.0 KB | 10 |
| `BenchCholesky32` | 4.8 us | 1.59 GB/s | 8.0 KB | 2 |
| `BenchCholesky64` | 16.1 us | 1.90 GB/s | 32.0 KB | 2 |
| `BenchQr64x32` | 62.9 us | 248.5 MB/s | 41.8 KB | 19 |
| `BenchEigenSymmetric16` | 167.6 us | 11.7 MB/s | 7.0 KB | 38 |
| `BenchSoftmax4k` | 114.6 us | 272.6 MB/s | 32.0 KB | 2 |

## Installation

```toml
[dependencies]
"lin-community/linalg" = "0.4.3"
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
	Println("top class = " + probs.ArgMax().ToString() + ", numel = " + out.Numel().ToString() + ", n_eigs = " + eigenvalues.Len().ToString())
	0
}
```

## License

Apache-2.0
