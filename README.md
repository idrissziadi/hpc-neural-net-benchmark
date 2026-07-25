# HPC Neural Network Benchmark

A from-scratch feedforward neural network trained on synthetic regression data, implemented three times — **sequential**, **multithreaded (Pthreads + OpenMP)**, and **CUDA** — to measure and compare the speedups achievable through progressively deeper parallelization on the same workload.

This project was built as a High-Performance Computing (HPC) case study: same architecture, same training loop, three execution models, one question — how much faster can we go?

## Overview

The network is a simple 2-layer MLP (`Input -> Hidden -> Output`) trained with mini-batch SGD on Mean Squared Error, on a synthetic convex regression task. Each implementation shares the same hyperparameters so runtimes are directly comparable:

| Parameter       | Value |
|-----------------|-------|
| Input size      | 32    |
| Hidden size     | 256   |
| Output size     | 1     |
| Epochs          | 100   |
| Batch size      | 256   |
| Learning rate   | 0.002 |

## Implementations

| File               | Description                                                                 |
|--------------------|-------------------------------------------------------------------------------|
| `nn.c`             | Baseline sequential implementation (single-threaded matrix ops).             |
| `nn_pthreads.c`    | Matrix multiplication parallelized across threads with POSIX Threads.        |
| `nn_cuda.cu`        | Forward/backward pass offloaded to the GPU via CUDA kernels.                 |
| `optimization.cu`  | Optimized CUDA version: persistent device buffers, fused matmul+ReLU kernel, GPU-resident forward pass (no redundant host↔device copies). |
| `fares/nn_cuda_step3.cu` | CUDA variant using shared-memory tiling for matrix multiplication.     |

## Benchmark results

Measured on an NVIDIA GeForce GTX 1650 (Compute Capability 7.5, 14 SMs).

**Sequential baseline** (time in seconds):

| Dataset | Samples | Time (s) |
|---------|---------|----------|
| Small   | 256     | 1.50     |
| Medium  | 2,560   | 14.11    |
| Large   | 25,600  | 136.26   |

**Pthreads — time (s) vs. thread count:**

| Dataset | 2 threads | 4 threads | 8 threads | 16 threads | 32 threads |
|---------|-----------|-----------|-----------|------------|------------|
| Small   | 1.24      | 0.86      | 0.83      | 0.87       | 1.00       |
| Medium  | 11.51     | 7.44      | 7.53      | 7.75       | 8.57       |
| Large   | 117.93    | 74.00     | 74.80     | 75.62      | 81.34      |

**CUDA — time (s) vs. block configuration:**

| Dataset | 2         | 4         | 8         | 16         | 32         |
|---------|-----------|-----------|-----------|------------|------------|
| Small   | 0.50      | 0.49      | 0.45      | 0.46       | 0.45       |
| Medium  | 2.86      | 2.69      | 2.69      | 2.59       | 2.65       |
| Large   | 25.75     | 23.02     | 23.20     | 22.22      | 22.31      |

On the large dataset, CUDA delivers roughly a **6x speedup over the best Pthreads configuration** and a **~6.1x speedup over the sequential baseline**.

## Repository layout

```
.
├── nn.c                        # Sequential implementation
├── nn_pthreads.c                # Pthreads + OpenMP implementation
├── nn_cuda.cu                   # CUDA implementation
├── optimization.cu              # Optimized CUDA implementation
├── optimization.sh              # Build & run script for optimization.cu
├── run.sh / run_pthreads.sh / run_cuda.sh   # Build & run scripts per variant
├── test_cuda.cu / test_cuda.sh  # CUDA device query / sanity check
├── fares/nn_cuda_step3.cu       # CUDA variant with shared-memory tiling
├── data/                        # Synthetic datasets (small / medium / large)
├── results/                     # Benchmark CSVs (timings, GPU info, params)
├── log/                         # Training loss log + plot
└── playground/
    ├── generate_synthetic_data.py  # Synthetic dataset generator
    └── plot_training.py            # Training loss plotting utility
```

## Building & running

Each variant has its own build/run script.

**Sequential:**
```bash
./run.sh
# gcc -o nn nn.c -lm -pg -fopenmp
```

**Pthreads:**
```bash
./run_pthreads.sh
# gcc -o nn_pthreads nn_pthreads.c -lm -pthread -pg -fopenmp
```

**CUDA:**
```bash
./run_cuda.sh
# nvcc -o nn_cuda nn_cuda.cu -Xcompiler -fopenmp
```

**Optimized CUDA:**
```bash
./optimization.sh
# nvcc -o optimization optimization.cu -Xcompiler -fopenmp
```

Each script runs against `data/synthetic_convex_large.csv` by default — edit the script to point at the small/medium dataset instead.

### Generating datasets

```bash
python3 playground/generate_synthetic_data.py
```

### Plotting training loss

```bash
python3 playground/plot_training.py
```

Reads `log/history.txt` and writes `log/training.png`.

## Requirements

- GCC with OpenMP support
- POSIX Threads (pthreads)
- NVIDIA CUDA Toolkit (`nvcc`) + a CUDA-capable GPU, for the CUDA variants
- Python 3 with `numpy`, `pandas`, `matplotlib` for the dataset/plotting utilities

## License

Released under the [MIT License](LICENSE).
