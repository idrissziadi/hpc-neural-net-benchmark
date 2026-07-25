<div align="center">

# ⚡ HPC Neural Net Benchmark

**One neural network. Three execution models. One question: how much faster can we go?**

A feedforward neural network built from scratch in C/CUDA and benchmarked across **Sequential**, **Pthreads + OpenMP**, and **CUDA** implementations — a hands-on High-Performance Computing case study in parallelization and GPU optimization.

[![License: MIT](https://img.shields.io/github/license/idrissziadi/hpc-neural-net-benchmark?color=blue)](LICENSE)
[![Top Language](https://img.shields.io/github/languages/top/idrissziadi/hpc-neural-net-benchmark)](.)
[![Made with CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](.)
[![OpenMP](https://img.shields.io/badge/parallel-OpenMP%20%2B%20Pthreads-orange)](.)
[![Last Commit](https://img.shields.io/github/last-commit/idrissziadi/hpc-neural-net-benchmark)](.)
[![Repo Size](https://img.shields.io/github/repo-size/idrissziadi/hpc-neural-net-benchmark)](.)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#️-architecture)
- [Implementations](#-implementations)
- [Benchmark Results](#-benchmark-results)
- [Repository Layout](#-repository-layout)
- [Getting Started](#-getting-started)
- [Requirements](#-requirements)
- [License](#-license)

## 🚀 Overview

The network is a simple 2-layer MLP (`Input → Hidden → Output`) trained with mini-batch SGD on Mean Squared Error, on a synthetic convex regression task. **The exact same architecture and hyperparameters are reused across every implementation**, so runtimes are directly comparable — only the execution strategy changes.

<div align="center">

| Parameter       | Value |
|:----------------:|:-----:|
| Input size      | 32    |
| Hidden size     | 256   |
| Output size     | 1     |
| Epochs          | 100   |
| Batch size      | 256   |
| Learning rate   | 0.002 |

</div>

## 🏗️ Architecture

```mermaid
flowchart LR
    A["📄 Synthetic Dataset\n(data/*.csv)"] --> B{Execution Model}
    B -->|"single core"| C["🧵 Sequential\nnn.c"]
    B -->|"thread pool"| D["🧵🧵🧵 Pthreads + OpenMP\nnn_pthreads.c"]
    B -->|"device offload"| E["🎮 CUDA\nnn_cuda.cu"]
    E --> F["⚙️ Optimized CUDA\noptimization.cu\npersistent buffers · fused kernels"]
    C --> G["📊 Benchmark CSVs\nresults/"]
    D --> G
    E --> G
    F --> G
    G --> H["📈 Training Loss Plot\nlog/training.png"]
```

## 🧩 Implementations

| File | Description |
|------|--------------|
| `nn.c` | 🧵 Baseline **sequential** implementation (single-threaded matrix ops). |
| `nn_pthreads.c` | 🧵🧵🧵 Matrix multiplication parallelized across threads with **POSIX Threads**. |
| `nn_cuda.cu` | 🎮 Forward/backward pass offloaded to the GPU via **CUDA** kernels. |
| `optimization.cu` | ⚙️ **Optimized CUDA** — persistent device buffers, fused matmul+ReLU kernel, GPU-resident forward pass (no redundant host↔device copies). |
| `fares/nn_cuda_step3.cu` | 🧱 CUDA variant using **shared-memory tiling** for matrix multiplication. |

## 📊 Benchmark Results

> Measured on an **NVIDIA GeForce GTX 1650** (Compute Capability 7.5, 14 SMs).

<div align="center">

### 🧵 Sequential baseline

| Dataset | Samples | Time (s) |
|:-------:|:-------:|:--------:|
| Small   | 256     | 1.50     |
| Medium  | 2,560   | 14.11    |
| Large   | 25,600  | 136.26   |

### 🧵🧵🧵 Pthreads — time (s) vs. thread count

| Dataset | 2 | 4 | 8 | 16 | 32 |
|:-------:|:-:|:-:|:-:|:--:|:--:|
| Small   | 1.24   | 0.86  | 0.83  | 0.87  | 1.00  |
| Medium  | 11.51  | 7.44  | 7.53  | 7.75  | 8.57  |
| Large   | 117.93 | 74.00 | 74.80 | 75.62 | 81.34 |

### 🎮 CUDA — time (s) vs. block configuration

| Dataset | 2 | 4 | 8 | 16 | 32 |
|:-------:|:-:|:-:|:-:|:--:|:--:|
| Small   | 0.50  | 0.49  | 0.45  | 0.46  | 0.45  |
| Medium  | 2.86  | 2.69  | 2.69  | 2.59  | 2.65  |
| Large   | 25.75 | 23.02 | 23.20 | 22.22 | 22.31 |

</div>

> [!TIP]
> On the **large** dataset, CUDA delivers roughly a **6x speedup over the best Pthreads configuration** and a **~6.1x speedup over the sequential baseline**.

<details>
<summary>📈 Training loss curve</summary>
<br>

<div align="center">
<img src="log/training.png" alt="Training loss curve" width="600">
</div>

</details>

## 📁 Repository Layout

```
.
├── nn.c                          # Sequential implementation
├── nn_pthreads.c                 # Pthreads + OpenMP implementation
├── nn_cuda.cu                    # CUDA implementation
├── optimization.cu               # Optimized CUDA implementation
├── optimization.sh               # Build & run script for optimization.cu
├── run.sh / run_pthreads.sh      # Build & run scripts (sequential / pthreads)
├── run_cuda.sh                   # Build & run script (CUDA)
├── test_cuda.cu / test_cuda.sh   # CUDA device query / sanity check
├── fares/nn_cuda_step3.cu        # CUDA variant with shared-memory tiling
├── data/                         # Synthetic datasets (small / medium / large)
├── results/                      # Benchmark CSVs (timings, GPU info, params)
├── log/                          # Training loss log + plot
└── playground/
    ├── generate_synthetic_data.py   # Synthetic dataset generator
    └── plot_training.py             # Training loss plotting utility
```

## 🛠️ Getting Started

Each variant has its own build/run script — all default to `data/synthetic_convex_large.csv` (edit the script to target the small/medium dataset instead).

<table>
<tr><th>Variant</th><th>Run</th><th>Build command</th></tr>
<tr>
<td>🧵 Sequential</td>
<td><code>./run.sh</code></td>
<td><code>gcc -o nn nn.c -lm -pg -fopenmp</code></td>
</tr>
<tr>
<td>🧵🧵🧵 Pthreads</td>
<td><code>./run_pthreads.sh</code></td>
<td><code>gcc -o nn_pthreads nn_pthreads.c -lm -pthread -pg -fopenmp</code></td>
</tr>
<tr>
<td>🎮 CUDA</td>
<td><code>./run_cuda.sh</code></td>
<td><code>nvcc -o nn_cuda nn_cuda.cu -Xcompiler -fopenmp</code></td>
</tr>
<tr>
<td>⚙️ Optimized CUDA</td>
<td><code>./optimization.sh</code></td>
<td><code>nvcc -o optimization optimization.cu -Xcompiler -fopenmp</code></td>
</tr>
</table>

### Generate a dataset

```bash
python3 playground/generate_synthetic_data.py
```

### Plot the training loss

```bash
python3 playground/plot_training.py
# reads log/history.txt → writes log/training.png
```

## 📦 Requirements

- GCC with OpenMP support
- POSIX Threads (pthreads)
- NVIDIA CUDA Toolkit (`nvcc`) + a CUDA-capable GPU, for the CUDA variants
- Python 3 with `numpy`, `pandas`, `matplotlib` for the dataset/plotting utilities

## 📄 License

Released under the [MIT License](LICENSE).

---

<div align="center">
<sub>Built as an HPC / parallel computing case study.</sub>
</div>
