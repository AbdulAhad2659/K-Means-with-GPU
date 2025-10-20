# K-Means CPU vs GPU (Blockwise Reduction) — README

**Filenames:** `kmeans_gpu.py` and `kmeans_gpu.ipynb`  
**Purpose:** interactive benchmark and educational implementation of K‑Means clustering with three implementations:
- CPU (NumPy vectorized)
- GPU (CuPy vectorized)
- GPU (Numba CUDA kernels with blockwise reduction)

This README explains every part of the code in detail and gives background on CuPy vs Numba, how the GPU kernels map to hardware, performance considerations, debugging tips, and step-by-step instructions to run, reproduce, and extend the project. Use it as lecture notes, a handout, or developer documentation.

---

# Table of contents
1. Overview & quick start
2. The K‑Means algorithm (math & steps)
3. High-level mapping to CPU and GPU
4. Line-by-line explanation of the script (sections and important code blocks)
5. Deep dive: the Numba CUDA kernels (what they do and why)
6. Blockwise reduction: motivation, memory footprint, and correctness
7. CuPy vs Numba — comparison (detailed)
8. Performance measurement: warmups, fairness, and instrumentation
9. How to run (Colab / local), installation notes, and troubleshooting (PTX mismatch and pynvjitlink)
10. Tuning and optimization checklist (practical advice)
11. Advanced extensions and next steps
12. References & further reading

---

## 1. Overview & quick start

This script interactively prompts you for parameters (number of points `n`, dimensionality `d`, number of clusters `k`, iterations, methods to run), generates synthetic clustered data, and runs K‑Means using the requested implementations. After benchmarking it prints average runtimes and optionally saves two PNGs:
- `kmeans_runtime_n{n}_d{d}_k{k}.png` — runtime bar chart
- `kmeans_speedup_n{n}_d{d}_k{k}.png` — speedup (relative to CPU) bar chart

Quick start (one-line, assuming dependencies installed):
```bash
python kmeans_cpu_gpu_interactive_blockreduce.py
# then follow prompts
```

---

## 2. The K‑Means algorithm (math & steps)

K‑Means (Lloyd’s algorithm) partitions `n` points \(X = \{x_i\in\mathbb{R}^d\}\) into `k` clusters by iterating two steps until convergence:

1. **Assignment step:** assign each point to the nearest centroid (Euclidean distance):
   \[ label_i = \arg\min_{j \in [0,k)} \|x_i - c_j\|^2. \]
   To compute efficiently we use the identity:
   \[ \|x - c\|^2 = \|x\|^2 + \|c\|^2 - 2 x^\top c. \]
   That lets us compute pairwise distances using one matrix multiply \(X C^\top\) plus vector broadcasts of squared norms.

2. **Update step:** compute new centroids as the mean of points in each cluster:
   \[ c_j = \frac{1}{n_j} \sum_{i:label_i=j} x_i, \quad n_j = \#\{i: label_i=j\}. \]

Repeat until centroid shifts are below a tolerance or a max iteration count. Complexity per iteration: \(O(n k d)\) arithmetic operations (dominant cost).

---

## 3. High-level mapping to CPU and GPU

- **CPU implementation (NumPy):** uses vectorized linear algebra to compute distances (broadcasting + matrix multiply) and then computes centroids on CPU using boolean masks and `mean`. Easy to read and accurate baseline but limited by CPU memory bandwidth and single-machine CPU cores.

- **CuPy implementation (GPU vectorized):** keeps `X` on GPU and computes `dists` via the norms trick with `X.dot(C.T)` (which calls cuBLAS). For centroid updates the script performs a `bincount` per dimension to compute sums per cluster. Advantage: leverages cuBLAS for the expensive matrix multiplication. Disadvantage: the `bincount` per dimension costs `d` kernel launches and extra global memory traffic; this may be inefficient for moderate `d`.

- **Numba CUDA implementation (blockwise reduction):** provides explicit GPU kernels:
  - `assign_kernel`: each thread computes the nearest centroid for one point (no host transfers).
  - `accumulate_per_block_kernel`: each block accumulates its assigned points into a per-block `(k, d)` slice using atomic adds inside that slice. This limits atomic contention to inside a block rather than across the whole device.
  - After kernels finish, host reduces the per-block slices (small arrays) to produce global centroid sums and counts, computes new centroids on host, and pushes centroids back to device for the next iteration.
  This pattern reduces global atomic contention while keeping most work on GPU. It balances complexity and performance and often beats a naive atomic-global approach and naive per-dimension `bincount` approach in practice.

---

## 4. Line-by-line explanation of the script (sections and important code blocks)

Below we walk through each section of the file and explain what's happening and why.

### Top-level imports & flags
The script imports `numpy` and `matplotlib` for plotting, and optionally `cupy` if available. It also sets environment flags for `pynvjitlink` to mitigate PTX linking issues on environments like Colab (this is safe to keep but optional).

### Utilities (`make_data`, `choose_initial_centroids`)
- `make_data(n, d, clusters, spread, seed)` creates `clusters` Gaussian blobs (float32) and shuffles them.
- `choose_initial_centroids(X, k, seed)` chooses `k` random points as initial centroids. Use `kmeans++` for better convergence if desired.

### CPU K‑Means (`kmeans_cpu`)
Key steps:
1. Precompute squared norms for `X` and `centroids` each iteration and compute full `dists` matrix: `dists = x_norm2 + c_norm2 - 2.0 * (X @ centroids.T)`
2. `new_labels = argmin(dists, axis=1)`
3. For each `j` in `k` compute mask and `mean`. If cluster empty, reinit centroid randomly.

Notes:
- This uses a full `(n, k)` distance matrix. This is fine if `k` is small and `n` fits in memory; memory cost scales with `n * k`.

### CuPy K‑Means (`kmeans_cupy`)
Key points:
- Moves `X` to GPU with `X_gpu = xp.array(X)` and keeps it on device for the whole run.
- Computes `dists` using `X_gpu.dot(centroids.T)` which calls cuBLAS.
- For centroid update, loops over dimensions and uses `xp.bincount(labels, weights=vals, minlength=k)` to compute sums per cluster for each dimension.
- Handles empty clusters by sampling random points from `X_gpu`.

Tradeoffs:
- `bincount` per dimension is simple but results in `d` kernel launches and extra global memory reads/writes; replacing it with a single scatter-add kernel is better for performance-critical applications.

### Numba CUDA kernels (blockwise per-block accumulators)
This is the most complex part and where correctness/performance trade-offs live.

#### `assign_kernel` (per-thread nearest-centroid)
Each CUDA thread handles one point `i`: compute distances to all centroids and write `labels[i]`. This kernel is memory-access focused (reads from `X` and `centroids`) and is very parallel.

#### `accumulate_per_block_kernel` (per-block accumulator slices)
Instead of all threads atomically accumulating into one global `(k,d)` array, each block has its own `(k,d)` slice (`per_block_sums[b, :, :]`). Threads in block `b` atomic-add into that slice. After the kernel completes, the host reduces across the `B` block slices to get global sums and counts, then computes new centroids. This reduces cross-block atomic contention.

### Zeroing device arrays
Numba `DeviceNDArray` doesn’t support `.fill()`. The script zeroes device accumulators by pre-allocating host-zero buffers and copying them to device each iteration using `per_block_sums.copy_to_device(zeros_sums_host)` and `per_block_counts.copy_to_device(zeros_counts_host)`.

### Warmup & compilation
Numba compiles kernels at first invocation. The script runs a short warmup before timing to avoid counting JIT compile time in your benchmarks.

---

## 5. Deep dive: the Numba CUDA kernels (what they do and why)

### Kernel mapping and GPU execution model
- GPU threads are grouped into blocks and warps (NVIDIA warp = 32 threads). Blocks are scheduled onto SMs (streaming multiprocessors).
- We launch `blocks = ceil(n / threads)` blocks and `threads` threads per block (256 default). `assign_kernel` launches `n` threads to process `n` points.

### Why avoid global atomics? (benefit of per-block slices)
- If every thread atomically updates the same global memory address, serialization kills performance. Splitting accumulators by block reduces contention massively and converts a global hot spot into many small hotspots localized per block.

### Correctness & empty clusters
- Empty clusters are reinitialized by sampling random points. In production you might use `kmeans++` or more sophisticated handling.

---

## 6. Blockwise reduction: motivation, memory, and correctness

**How it works (summary):**
1. Allocate device arrays `per_block_sums` shape `(B, k, d)` and `per_block_counts` shape `(B, k)` where `B = num_blocks`.
2. `accumulate_per_block_kernel` atomically updates the per-block slices.
3. Copy the per-block arrays to CPU and sum across blocks to get `total_sums` and `total_counts` and compute centroids on host.

**Why it's faster than global atomic accumulation:**
- Reduces cross-block atomic contention. Host reduction cost is small if `B*k*d` is small enough to copy comfortably each iteration.

**Memory footprint example:**
- For `n=2e6`, `threads=256` → `B ≈ 7813`. With `k=16, d=10`: about 5–6 MB of per-block accumulators — small relative to modern GPU memory sizes. Always compute `B*k*d*4 bytes` to estimate bytes needed and ensure it fits your GPU.

---

## 7. CuPy vs Numba — in-depth comparison

### CuPy
- NumPy-compatible API for GPU arrays.
- Uses optimized libraries under the hood (cuBLAS, cuFFT, Thrust).
- Excellent for rapid development and operations that map to library calls (GEMM, FFT).
- Less control for custom reductions and fused ops.

### Numba
- JIT compiler that lets you write CUDA kernels in Python via `@cuda.jit`.
- Fine-grained control over threads/blocks/shared memory/atomics.
- More complex but more power for custom, irregular kernels.
- May require toolchain attention (PTX vs driver compatibility) — Colab workaround shown in this script.

**Which to use?**
- CuPy for shorter development time and code that maps to BLAS-style operations.
- Numba when you need custom kernels or want to experiment with hardware-aware optimizations (shared memory tiling, warp intrinsics, block reductions).

---

## 8. Performance measurement: warmups, fairness, and instrumentation

**Warmup**: run one or two warmup iterations to trigger driver/context initialization and JIT compile. Exclude warmup in measured timings.

**Measure per-stage times**: instrument the code to measure:
- assignment (distance computation + argmin)
- accumulation (writing into per-block arrays)
- copy+reduce (copy per-block arrays to host and sum them)
- centroid update (host compute)

Use `cuda.synchronize()` before/after timed sections to ensure accurate GPU timings.

**Profilers**: use `nsys` (Nsight Systems) for timeline, and `ncu` (Nsight Compute) for kernel metrics (occupancy, FLOPS, memory throughput).

---

## 9. How to run (Colab / local), installation, and troubleshooting

### Installed packages (example)
```bash
pip install numpy matplotlib
pip install cupy-cuda12x   # match your CUDA runtime (12.4/12.5/etc)
pip install numba
# Colab workaround if needed:
pip install pynvjitlink-cu12
```

### Colab notes
- Enable GPU runtime (Runtime -> Change runtime type -> GPU).
- If you see PTX linking errors like `Unsupported .version 8.5`, install `pynvjitlink-cu12` and restart runtime; set `NUMBA_CUDA_ENABLE_PYNVJITLINK=1` before importing `numba.cuda` as done in the script.

### Troubleshooting
- `ModuleNotFoundError: No module named 'cupy'` → install appropriate CuPy wheel for your CUDA.
- PTX linking errors → try `pynvjitlink` or ensure `numba` and the CUDA toolkit/driver versions match.
- Out-of-memory on GPU → reduce `n` or `d`, or adjust `threads` to reduce blocks (tradeoff).

---

## 10. Tuning and optimization checklist (practical advice)

1. Warmup & exclude first-run JIT overhead.
2. Keep `X` resident on device across iterations (`X_gpu`).
3. Use cuBLAS (GEMM) for assignments and avoid per-dimension `bincount` loops.
4. Replace CPU host-side reductions with device-side reductions where possible if copying per-block arrays is a bottleneck.
5. Tune block size (threads) for occupancy; try 128/256/512 and profile.
6. Consider mixed precision (FP16) and Tensor Cores for GEMM if your GPU supports them.
7. For production use RAPIDS cuML or optimized GPU libraries unless you need custom kernels.

---

## 11. Advanced extensions and next steps

- Implement a full device-resident KMeans (device-side final reduction kernel) to avoid host copy each iteration.
- Implement fused assignment + accumulation inside a single kernel with shared-memory tiling.
- Use hierarchical device-side reductions (per-warp → per-block → per-grid).
- Replace random initialization with KMeans++.
- Explore mini-batch KMeans for massive datasets.

---

## 12. References & further reading

- CUDA C Programming Guide — NVIDIA.  
- Numba CUDA docs — https://numba.readthedocs.io/en/stable/cuda/index.html  
- CuPy docs — https://docs.cupy.dev/en/stable/  
- RAPIDS cuML — GPU-accelerated ML algorithms.  
- NVIDIA Nsight Systems / Nsight Compute — profiling tools for CUDA.

---

**End of README**
