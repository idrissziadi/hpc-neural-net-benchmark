// =============================================================================
// GPU-Optimized Neural Network Training
// =============================================================================
// 2-layer network (Input -> Hidden -> Output) with SGD on MSE loss.
//
// OPTIMIZATIONS:
//   1. GPUWorkspace: reusable GPU buffers (no per-call malloc/free)
//   2. Persistent weights on GPU (W1, W2 stay on device)
//   3. Fused matmul+ReLU kernel (apply_relu flag, branchless with fmaxf)
//   4. GPU-resident forward pass (Z1 never copied D→H→D between ops)
// =============================================================================

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// CUDA error checking macro: wraps calls and exits on error
// Usage: CUDA_CHECK( cudaMalloc(&ptr, size) );
#define CUDA_CHECK(call)                                          \
    do                                                            \
    {                                                             \
        cudaError_t err = (call);                                 \
        if (err != cudaSuccess)                                   \
        {                                                         \
            fprintf(stderr, "CUDA Error at %s:%d — %s\n",         \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                   \
        }                                                         \
    } while (0)

// Network hyperparameters
#define INPUT_SIZE 32        // Number of input features per sample
#define HIDDEN_SIZE 256      // Number of neurons in the single hidden layer
#define OUTPUT_SIZE 1        // Number of output neurons (regression → 1)
#define EPOCHS 100           // Total training epochs
#define LOG_EVERY_EPOCH 1    // (unused currently, but kept for future logging)
#define LEARNING_RATE 0.002f // SGD learning rate
#define BATCH_SIZE 256       // Mini-batch size for SGD
#define THREADS_PER_BLOCK 16 // Threads per dimension in 2D CUDA blocks

// Host-side matrix (row-major)
typedef struct
{
    int rows;    // Number of rows
    int cols;    // Number of columns
    float *data; // Row-major contiguous array of size rows*cols
} Matrix;

// GPUWorkspace: persistent GPU buffers (allocated once, reused)
typedef struct
{
    // Scratch buffers for backprop matmuls
    float *d_A, *d_B, *d_C;
    size_t capA, capB, capC;

    // Persistent weights on GPU
    float *d_W1, *d_W2;
    size_t bytesW1, bytesW2;
    int weights_on_device;

    // Forward pass buffers (GPU-resident)
    // Double buffering: arrays of size 2 for X and Y
    float *d_Xbatch[2];
    float *d_Ybatch[2];
    size_t capXbatch[2];
    size_t capYbatch[2];

    // Compute buffers (Z1, Ypred, gradients) don't need double buffering
    // because Compute is serialized strictly. Only Input buffers need overlap.
    float *d_Z1;    // hidden activations (post-ReLU)
    float *d_Ypred; // predictions
    size_t capZ1, capYpred;

    // Backprop buffers (all on GPU)
    float *d_dZ2; // output gradient
    float *d_dZ1; // hidden gradient
    float *d_dW2; // gradient for W2
    float *d_dW1; // gradient for W1
    size_t capDZ2, capDZ1, capDW2, capDW1;
} GPUWorkspace;

// Initialize workspace (all pointers NULL, capacities 0)
void gpu_ws_init(GPUWorkspace *ws)
{
    ws->d_A = ws->d_B = ws->d_C = NULL;
    ws->capA = ws->capB = ws->capC = 0;
    ws->d_W1 = ws->d_W2 = NULL;
    ws->bytesW1 = ws->bytesW2 = 0;
    ws->weights_on_device = 0;

    ws->d_Xbatch[0] = ws->d_Xbatch[1] = NULL;
    ws->d_Ybatch[0] = ws->d_Ybatch[1] = NULL;
    ws->capXbatch[0] = ws->capXbatch[1] = 0;
    ws->capYbatch[0] = ws->capYbatch[1] = 0;

    ws->d_Z1 = ws->d_Ypred = NULL;
    ws->capZ1 = ws->capYpred = 0;

    ws->d_dZ2 = ws->d_dZ1 = ws->d_dW2 = ws->d_dW1 = NULL;
    ws->capDZ2 = ws->capDZ1 = ws->capDW2 = ws->capDW1 = 0;
}

// Free all GPU memory in workspace
void gpu_ws_free(GPUWorkspace *ws)
{
    if (ws->d_A)
        CUDA_CHECK(cudaFree(ws->d_A));
    if (ws->d_B)
        CUDA_CHECK(cudaFree(ws->d_B));
    if (ws->d_C)
        CUDA_CHECK(cudaFree(ws->d_C));
    if (ws->d_W1)
        CUDA_CHECK(cudaFree(ws->d_W1));
    if (ws->d_W2)
        CUDA_CHECK(cudaFree(ws->d_W2));

    if (ws->d_Xbatch[0])
        CUDA_CHECK(cudaFree(ws->d_Xbatch[0]));
    if (ws->d_Xbatch[1])
        CUDA_CHECK(cudaFree(ws->d_Xbatch[1]));
    if (ws->d_Ybatch[0])
        CUDA_CHECK(cudaFree(ws->d_Ybatch[0]));
    if (ws->d_Ybatch[1])
        CUDA_CHECK(cudaFree(ws->d_Ybatch[1]));

    if (ws->d_Z1)
        CUDA_CHECK(cudaFree(ws->d_Z1));
    if (ws->d_Ypred)
        CUDA_CHECK(cudaFree(ws->d_Ypred));

    if (ws->d_dZ2)
        CUDA_CHECK(cudaFree(ws->d_dZ2));
    if (ws->d_dZ1)
        CUDA_CHECK(cudaFree(ws->d_dZ1));
    if (ws->d_dW2)
        CUDA_CHECK(cudaFree(ws->d_dW2));
    if (ws->d_dW1)
        CUDA_CHECK(cudaFree(ws->d_dW1));
}

// Grow buffer if needed (lazy allocation, no-op if already large enough)
void ensure_capacity(float **d_ptr, size_t *cap_bytes, size_t needed_bytes)
{
    if (*cap_bytes >= needed_bytes)
        return;
    if (*d_ptr)
        CUDA_CHECK(cudaFree(*d_ptr));
    CUDA_CHECK(cudaMalloc((void **)d_ptr, needed_bytes));
    *cap_bytes = needed_bytes;
}

// Host matrix allocation/deallocation (Pinned Memory for Async Transfers)
Matrix *allocate_matrix(int rows, int cols)
{
    Matrix *m = (Matrix *)malloc(sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    // Use cudaMallocHost (Pinned Memory) instead of malloc for async GPU transfers
    CUDA_CHECK(cudaMallocHost((void **)&m->data, rows * cols * sizeof(float)));
    return m;
}

void free_matrix(Matrix *m)
{
    // Free pinned memory
    CUDA_CHECK(cudaFreeHost(m->data));
    free(m);
}

// Random initialization
void random_init(Matrix *m)
{
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            m->data[i * m->cols + j] = (float)rand() / RAND_MAX;
}

// Transpose kernel: B = A^T
// Uses shared memory tiling to ensure coalesced memory access for BOTH read and write
__global__ void transpose_kernel(float *A, float *B, int rows, int cols)
{
    // Shared memory tile (size equal to block dimensions)
    __shared__ float tile[THREADS_PER_BLOCK][THREADS_PER_BLOCK + 1]; // +1 to avoid bank conflicts

    // Input coordinates (reading from A)
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data from A into shared memory (Coalesced Read)
    if (x < cols && y < rows)
    {
        tile[threadIdx.y][threadIdx.x] = A[y * cols + x];
    }

    __syncthreads(); // Wait for tile to be loaded

    // Output coordinates (writing to B)
    // We swap block indices (x/y) but keep thread indices consistent for coalesced writing
    x = blockIdx.y * blockDim.y + threadIdx.x;
    y = blockIdx.x * blockDim.x + threadIdx.y;

    // Write data from shared memory to B (Coalesced Write)
    if (x < rows && y < cols)
    {
        B[y * rows + x] = tile[threadIdx.x][threadIdx.y];
    }
}

// Element-wise subtraction: C = A - B
__global__ void element_wise_sub_kernel(float *A, float *B, float *C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
        C[idx] = A[idx] - B[idx];
}

// Fused Output Gradient Kernel: dZ2 = (Y_pred - Y_batch) * scalar
// Replaces the simplified sub + scalar_mult sequence
__global__ void compute_output_gradient_kernel(float *Y_pred, float *Y_batch, float *dZ2,
                                               float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        // Fused operation: subtraction then scaling
        dZ2[idx] = (Y_pred[idx] - Y_batch[idx]) * scalar;
    }
}

// Element-wise multiplication by scalar: A = A * scalar
__global__ void element_wise_scalar_mult_kernel(float *A, float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
        A[idx] *= scalar;
}

// ReLU derivative applied as Hadamard product: C = A * (Z > 0 ? 1 : 0)
// Z is the pre-ReLU activation (d_Z1_preact or similar)
__global__ void relu_derivative_hadamard_kernel(float *A, float *Z, float *C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
        C[idx] = A[idx] * (Z[idx] > 0.0f ? 1.0f : 0.0f);
}

// Fused matmul+ReLU kernel: C = A×B or C = ReLU(A×B)
// uses Shared Memory Tiling to reduce Global Memory bandwidth
__global__ void mat_mult_kernel(float *A, float *B, float *C,
                                int A_rows, int A_cols, int B_cols,
                                int apply_relu)
{
    // Shared memory for tiles (size must match THREADS_PER_BLOCK)
    __shared__ float tile_A[THREADS_PER_BLOCK][THREADS_PER_BLOCK];
    __shared__ float tile_B[THREADS_PER_BLOCK][THREADS_PER_BLOCK];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float input_val = 0.0f;

    // Loop over the matrix with a stride of the block dimension
    for (int k = 0; k < A_cols; k += THREADS_PER_BLOCK)
    {
        // Load tile from A into shared memory
        // Check bounds carefully: A uses (row, k+tx)
        if (row < A_rows && (k + threadIdx.x) < A_cols)
            tile_A[threadIdx.y][threadIdx.x] = A[row * A_cols + (k + threadIdx.x)];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        // Load tile from B into shared memory
        // Check bounds carefully: B uses (k+ty, col)
        if ((k + threadIdx.y) < A_cols && col < B_cols)
            tile_B[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * B_cols + col];
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads(); // Wait for all threads to load tiles

// Compute partial product for this tile
#pragma unroll
        for (int i = 0; i < THREADS_PER_BLOCK; i++)
        {
            input_val += tile_A[threadIdx.y][i] * tile_B[i][threadIdx.x];
        }

        __syncthreads(); // Wait for computation before loading next tile
    }

    // Write result
    if (row < A_rows && col < B_cols)
    {
        if (apply_relu)
            input_val = fmaxf(0.0f, input_val);
        C[row * B_cols + col] = input_val;
    }
}

// Device-only matmul (no memcpy): C = A×B or C = ReLU(A×B)
void mat_mult_device(const float *d_A, const float *d_B, float *d_C,
                     int A_rows, int A_cols, int B_cols, int apply_relu, cudaStream_t stream)
{
    // Configure 2D grid of 2D thread blocks
    dim3 threadsPerBlock(THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 numBlocks(
        (B_cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (A_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Launch the fused kernel — cast away const (kernel signature uses float*)
    mat_mult_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
        (float *)d_A, (float *)d_B, d_C,
        A_rows, A_cols, B_cols, apply_relu);

    CUDA_CHECK(cudaGetLastError());
}

// Host→GPU matmul using workspace scratch buffers (for backprop)
Matrix *mat_mult(Matrix *A, Matrix *B, GPUWorkspace *ws)
{
    if (A->cols != B->rows)
    {
        printf("Incompatible matrices\n");
        exit(1);
    }
    Matrix *C = allocate_matrix(A->rows, B->cols);
    size_t bytesA = A->rows * A->cols * sizeof(float);
    size_t bytesB = B->rows * B->cols * sizeof(float);
    size_t bytesC = C->rows * C->cols * sizeof(float);

    ensure_capacity(&ws->d_A, &ws->capA, bytesA);
    ensure_capacity(&ws->d_B, &ws->capB, bytesB);
    ensure_capacity(&ws->d_C, &ws->capC, bytesC);

    CUDA_CHECK(cudaMemcpy(ws->d_A, A->data, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws->d_B, B->data, bytesB, cudaMemcpyHostToDevice));

    dim3 block(THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 grid((B->cols + block.x - 1) / block.x, (A->rows + block.y - 1) / block.y);
    mat_mult_kernel<<<grid, block>>>(ws->d_A, ws->d_B, ws->d_C,
                                     A->rows, A->cols, B->cols, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(C->data, ws->d_C, bytesC, cudaMemcpyDeviceToHost));

    return C;
}

// // =============================================================================
// Host matrix operations (CPU-side)

// Matrix subtraction: C = A - B  (element-wise)
Matrix *mat_sub(Matrix *A, Matrix *B)
{
    if (A->rows != B->rows || A->cols != B->cols)
    {
        printf("Incompatible matrices for subtraction.\n");
        exit(1);
    }
    Matrix *C = allocate_matrix(A->rows, A->cols);
    for (int i = 0; i < A->rows; i++)
        for (int j = 0; j < A->cols; j++)
            C->data[i * A->cols + j] =
                A->data[i * A->cols + j] - B->data[i * A->cols + j];
    return C;
}

// In-place scalar multiplication: A = A * scalar
void mat_scalar_mult(Matrix *A, float scalar)
{
    for (int i = 0; i < A->rows; i++)
        for (int j = 0; j < A->cols; j++)
            A->data[i * A->cols + j] *= scalar;
}

// =============================================================================
// Activation Functions (unchanged)
// =============================================================================

// Apply ReLU activation in-place: m[i][j] = max(0, m[i][j])
void relu(Matrix *m)
{
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            m->data[i * m->cols + j] = fmaxf(0, m->data[i * m->cols + j]);
}

// Compute element-wise ReLU derivative: 1 if x>0, else 0
Matrix *relu_derivative(Matrix *m)
{
    Matrix *derivative = allocate_matrix(m->rows, m->cols);
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            derivative->data[i * m->cols + j] =
                (m->data[i * m->cols + j] > 0) ? 1.0f : 0.0f;
    return derivative;
}

// =============================================================================
// Loss Function (unchanged)
// =============================================================================

// Compute Mean Squared Error: (1/N) * Σ (Y_pred - Y_true)²
float mean_squared_error(Matrix *Y_pred, Matrix *Y_true)
{
    float mse = 0.0f;
    for (int i = 0; i < Y_pred->rows; i++)
        for (int j = 0; j < Y_pred->cols; j++)
            mse += powf(Y_pred->data[i * Y_pred->cols + j] -
                            Y_true->data[i * Y_true->cols + j],
                        2);
    return mse / Y_pred->rows;
}

// =============================================================================
// Weight Update (unchanged)
// =============================================================================

// SGD update: W = W - learning_rate * grad
void update_weights(Matrix *W, Matrix *grad, float learning_rate)
{
    for (int i = 0; i < W->rows; i++)
        for (int j = 0; j < W->cols; j++)
            W->data[i * W->cols + j] -=
                learning_rate * grad->data[i * grad->cols + j];
}

// Kernel to update weights on GPU: W = W - lr * dW
__global__ void update_weights_kernel(float *W, float *dW, float learning_rate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        W[idx] -= learning_rate * dW[idx];
    }
}

// Entire backprop computed on GPU.
// Performs dW1/dW2 calculation AND applies the update to d_W1/d_W2.
// NOW supports streams for concurrency
void backpropagation_gpu_full(GPUWorkspace *ws, int buf_idx, int batch_size,
                              float learning_rate, cudaStream_t stream)
{
    float *d_Xbatch = ws->d_Xbatch[buf_idx]; // Use double-buffered input
    float *d_Ybatch = ws->d_Ybatch[buf_idx]; // Use double-buffered target

    size_t elemsDZ2 = (size_t)batch_size * OUTPUT_SIZE;
    size_t bytesXbatch = (size_t)batch_size * INPUT_SIZE * sizeof(float);
    // size_t bytesYbatch = (size_t)batch_size * OUTPUT_SIZE * sizeof(float); // Removed unused variable
    size_t bytesZ1 = (size_t)batch_size * HIDDEN_SIZE * sizeof(float);
    size_t bytesDZ2 = elemsDZ2 * sizeof(float);
    size_t bytesDZ1 = (size_t)batch_size * HIDDEN_SIZE * sizeof(float);
    size_t bytesDW2 = (size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float);
    size_t bytesDW1 = (size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float);
    int elemsDW2 = HIDDEN_SIZE * OUTPUT_SIZE;
    int elemsDW1 = INPUT_SIZE * HIDDEN_SIZE;

    // --- Forward Pass (Re-integrated here to run on same stream) ---
    // Z1 = ReLU(X_batch × W1) on GPU
    ensure_capacity(&ws->d_Z1, &ws->capZ1, bytesZ1);
    mat_mult_device(d_Xbatch, ws->d_W1, ws->d_Z1,
                    batch_size, INPUT_SIZE, HIDDEN_SIZE, 1, stream);

    // Y_pred = Z1 × W2 on GPU
    size_t bytesYpred = (size_t)batch_size * OUTPUT_SIZE * sizeof(float);
    ensure_capacity(&ws->d_Ypred, &ws->capYpred, bytesYpred);
    mat_mult_device(ws->d_Z1, ws->d_W2, ws->d_Ypred,
                    batch_size, HIDDEN_SIZE, OUTPUT_SIZE, 0, stream);
    // ---------------------------------------------------------------

    // Step 2 & 3: Compute dZ2 = (Y_pred - Y_batch) * 2/N on GPU (Fused)
    ensure_capacity(&ws->d_dZ2, &ws->capDZ2, bytesDZ2);
    int threads = 256;
    int blocks = (elemsDZ2 + threads - 1) / threads;

    // Fused Kernel Launch (Replaces sub + scalar_mult)
    compute_output_gradient_kernel<<<blocks, threads, 0, stream>>>(
        ws->d_Ypred, d_Ybatch, ws->d_dZ2, 2.0f / batch_size, elemsDZ2);

    CUDA_CHECK(cudaGetLastError());

    // Step 4: Compute dW2 = Z1^T × dZ2 on GPU
    ensure_capacity(&ws->d_A, &ws->capA, bytesZ1); // Reuse d_A for Z1^T
    dim3 block(THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 grid((batch_size + block.x - 1) / block.x,
              (HIDDEN_SIZE + block.y - 1) / block.y);
    transpose_kernel<<<grid, block, 0, stream>>>(ws->d_Z1, ws->d_A, batch_size, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());

    ensure_capacity(&ws->d_dW2, &ws->capDW2, bytesDW2);
    mat_mult_device(ws->d_A, ws->d_dZ2, ws->d_dW2,
                    HIDDEN_SIZE, batch_size, OUTPUT_SIZE, 0, stream);

    // Step 5: Compute dZ1 = dZ2 × W2^T on GPU, then apply ReLU derivative
    // First: transpose W2 (reuse d_A buffer)
    ensure_capacity(&ws->d_B, &ws->capB, (size_t)OUTPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    grid = dim3((HIDDEN_SIZE + block.x - 1) / block.x,
                (OUTPUT_SIZE + block.y - 1) / block.y);
    transpose_kernel<<<grid, block, 0, stream>>>(ws->d_W2, ws->d_B, OUTPUT_SIZE, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());

    // Multiply: dZ1_temp = dZ2 × W2^T
    ensure_capacity(&ws->d_C, &ws->capC, bytesDZ1); // Temporary result
    mat_mult_device(ws->d_dZ2, ws->d_B, ws->d_C,
                    batch_size, OUTPUT_SIZE, HIDDEN_SIZE, 0, stream);

    // Apply ReLU derivative: dZ1 = dZ1_temp * (Z1 > 0 ? 1 : 0)
    // Z1 is post-ReLU, so (Z1 > 0) is the derivative indicator
    ensure_capacity(&ws->d_dZ1, &ws->capDZ1, bytesDZ1);
    int elemsDZ1 = batch_size * HIDDEN_SIZE;
    blocks = (elemsDZ1 + threads - 1) / threads;
    relu_derivative_hadamard_kernel<<<blocks, threads, 0, stream>>>(ws->d_C, ws->d_Z1,
                                                                    ws->d_dZ1, elemsDZ1);
    CUDA_CHECK(cudaGetLastError());

    // Step 6: Compute dW1 = X^T × dZ1 on GPU
    // Transpose X_batch
    ensure_capacity(&ws->d_A, &ws->capA, bytesXbatch);
    grid = dim3((batch_size + block.x - 1) / block.x,
                (INPUT_SIZE + block.y - 1) / block.y);
    transpose_kernel<<<grid, block, 0, stream>>>(d_Xbatch, ws->d_A, batch_size, INPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());

    // Multiply: dW1 = X^T × dZ1
    ensure_capacity(&ws->d_dW1, &ws->capDW1, bytesDW1);
    mat_mult_device(ws->d_A, ws->d_dZ1, ws->d_dW1,
                    INPUT_SIZE, batch_size, HIDDEN_SIZE, 0, stream);

    // Step 7: Apply Weight Updates on GPU
    // Update W2
    blocks = (elemsDW2 + threads - 1) / threads;
    update_weights_kernel<<<blocks, threads, 0, stream>>>(ws->d_W2, ws->d_dW2, learning_rate, elemsDW2);
    CUDA_CHECK(cudaGetLastError());

    // Update W1
    blocks = (elemsDW1 + threads - 1) / threads;
    update_weights_kernel<<<blocks, threads, 0, stream>>>(ws->d_W1, ws->d_dW1, learning_rate, elemsDW1);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// GPU-accelerated dW2 computation
// =============================================================================

// Compute dW2 = Z1^T × dZ2 on GPU (Z1 already on device as d_Z1)
void compute_dW2_on_gpu(Matrix *Y_pred, Matrix *Y_batch, Matrix *dW2_host,
                        int batch_size, GPUWorkspace *ws)
{
    // Compute dZ2 = Y_pred - Y_batch on CPU, then copy to GPU
    Matrix *dZ2 = mat_sub(Y_pred, Y_batch);
    mat_scalar_mult(dZ2, 2.0f / batch_size);

    size_t bytesDZ2 = (size_t)batch_size * OUTPUT_SIZE * sizeof(float);
    ensure_capacity(&ws->d_dZ2, &ws->capDZ2, bytesDZ2);
    CUDA_CHECK(cudaMemcpy(ws->d_dZ2, dZ2->data, bytesDZ2, cudaMemcpyHostToDevice));
    free_matrix(dZ2);

    // Allocate buffer for Z1^T on GPU (HIDDEN_SIZE × batch_size)
    size_t bytesZ1T = (size_t)HIDDEN_SIZE * batch_size * sizeof(float);
    ensure_capacity(&ws->d_A, &ws->capA, bytesZ1T);

    // Transpose Z1 on GPU: d_A = d_Z1^T
    dim3 block(THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 grid((batch_size + block.x - 1) / block.x,
              (HIDDEN_SIZE + block.y - 1) / block.y);
    transpose_kernel<<<grid, block>>>(ws->d_Z1, ws->d_A, batch_size, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());

    // Compute dW2 = Z1^T × dZ2 on GPU
    size_t bytesDW2 = (size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float);
    ensure_capacity(&ws->d_dW2, &ws->capDW2, bytesDW2);
    mat_mult_device(ws->d_A, ws->d_dZ2, ws->d_dW2,
                    HIDDEN_SIZE, batch_size, OUTPUT_SIZE, 0, 0); // Use default stream 0

    // Copy dW2 back to host
    CUDA_CHECK(cudaMemcpy(dW2_host->data, ws->d_dW2, bytesDW2, cudaMemcpyDeviceToHost));
}

// =============================================================================
// Backpropagation implementation removed
// The training loop now calls backpropagation_gpu_full directly.
// =============================================================================
/*
   Legacy wrapper removed to avoid signature mismatch.
   Logic moved to main().
*/

// Extract mini-batch from dataset

// Extract a mini-batch from the full dataset X, Y starting at batch_start
void get_batch(Matrix *X, Matrix *Y, Matrix *X_batch, Matrix *Y_batch,
               int batch_start, int batch_size)
{
    for (int i = 0; i < batch_size; i++)
    {
        for (int j = 0; j < INPUT_SIZE; j++)
            X_batch->data[i * INPUT_SIZE + j] =
                X->data[(batch_start + i) * INPUT_SIZE + j];
        Y_batch->data[i * OUTPUT_SIZE] =
            Y->data[(batch_start + i) * OUTPUT_SIZE];
    }
}

// Load CSV data (last column is Y, other columns are X)

// Load a CSV file where the last column is Y, all preceding columns are X.
// Counts rows in a first pass, then reads data in a second pass.
int load_csv(const char *filename, Matrix **X, Matrix **Y, int *num_samples)
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Failed to open file: %s\n", filename);
        return -1;
    }
    char line[1024];
    int count = 0;
    // First pass: count lines (= number of samples)
    while (fgets(line, sizeof(line), file))
        count++;
    *num_samples = count;
    rewind(file);

    // Allocate full X and Y matrices
    *X = allocate_matrix(count, INPUT_SIZE);
    *Y = allocate_matrix(count, OUTPUT_SIZE);

    // Second pass: parse CSV values
    int i = 0;
    while (fgets(line, sizeof(line), file))
    {
        char *token = strtok(line, ",");
        int j = 0;
        while (token)
        {
            if (j < INPUT_SIZE)
                (*X)->data[i * INPUT_SIZE + j] = atof(token);
            else
                (*Y)->data[i * OUTPUT_SIZE] = atof(token);
            j++;
            token = strtok(NULL, ",");
        }
        i++;
    }
    fclose(file);
    return 0;
}

// Main training loop
int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        printf("Usage: %s <data.csv>\n", argv[0]);
        return -1;
    }

    double start_time, end_time;

    // Load dataset
    Matrix *X, *Y;
    int num_samples;
    if (load_csv(argv[1], &X, &Y, &num_samples) != 0)
        return -1;

    // Initialize weights with random values
    Matrix *W1 = allocate_matrix(INPUT_SIZE, HIDDEN_SIZE);  // 32 × 256
    Matrix *W2 = allocate_matrix(HIDDEN_SIZE, OUTPUT_SIZE); // 256 × 1
    random_init(W1);
    random_init(W2);

    // Initialize GPU workspace
    GPUWorkspace ws;
    gpu_ws_init(&ws);

    // Copy weights to GPU (persistent, stay on device)
    ws.bytesW1 = (size_t)W1->rows * W1->cols * sizeof(float);
    ws.bytesW2 = (size_t)W2->rows * W2->cols * sizeof(float);
    CUDA_CHECK(cudaMalloc((void **)&ws.d_W1, ws.bytesW1));
    CUDA_CHECK(cudaMemcpy(ws.d_W1, W1->data, ws.bytesW1, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void **)&ws.d_W2, ws.bytesW2));
    CUDA_CHECK(cudaMemcpy(ws.d_W2, W2->data, ws.bytesW2, cudaMemcpyHostToDevice));
    ws.weights_on_device = 1;

    start_time = omp_get_wtime();

    // Create streams and events
    cudaStream_t streams[2];
    cudaEvent_t computeDone[2];
    CUDA_CHECK(cudaStreamCreate(&streams[0]));
    CUDA_CHECK(cudaStreamCreate(&streams[1]));
    CUDA_CHECK(cudaEventCreate(&computeDone[0]));
    CUDA_CHECK(cudaEventCreate(&computeDone[1]));

    // Training loop
    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        // Reset events for new epoch (optional, but good practice)

        int batch_count = 0;

        for (int batch_start = 0; batch_start < num_samples;
             batch_start += BATCH_SIZE)
        {
            // --- Determine actual batch size (last batch may be smaller) ---
            int batch_end = fmin(batch_start + BATCH_SIZE, num_samples);
            int batch_size = batch_end - batch_start;

            // Stream index / Buffer index (0 or 1)
            int sid = batch_count % 2;
            int prev_sid = (batch_count + 1) % 2;
            cudaStream_t stream = streams[sid];

            // 1. ASYNC COPY: Kick off H2D copy for THIS batch
            //    (Overlaps with Previous Batch Compute)
            size_t bytesXbatch = (size_t)batch_size * INPUT_SIZE * sizeof(float);
            size_t bytesYbatch = (size_t)batch_size * OUTPUT_SIZE * sizeof(float);

            ensure_capacity(&ws.d_Xbatch[sid], &ws.capXbatch[sid], bytesXbatch);
            ensure_capacity(&ws.d_Ybatch[sid], &ws.capYbatch[sid], bytesYbatch);

            // We must copy from specific locations in the pinned X/Y matrices
            float *h_X_ptr = &X->data[batch_start * INPUT_SIZE];
            float *h_Y_ptr = &Y->data[batch_start * OUTPUT_SIZE];

            CUDA_CHECK(cudaMemcpyAsync(ws.d_Xbatch[sid], h_X_ptr, bytesXbatch,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_Ybatch[sid], h_Y_ptr, bytesYbatch,
                                       cudaMemcpyHostToDevice, stream));

            // 2. WAIT FOR PREVIOUS COMPUTE:
            //    Before we can Compute this batch, we must ensure the Previous Batch (sid^1)
            //    has finished modifying the weights.
            //    Exception: First batch has no previous batch.
            if (batch_count > 0)
            {
                CUDA_CHECK(cudaStreamWaitEvent(stream, computeDone[prev_sid], 0));
            }

            // 3. COMPUTE: Launch all kernels on this stream
            //    (Forward + Backward + Update)
            backpropagation_gpu_full(&ws, sid, batch_size, LEARNING_RATE, stream);

            // 4. RECORD EVENT: Signal that this compute is done
            CUDA_CHECK(cudaEventRecord(computeDone[sid], stream));

            batch_count++;
        }
    }

    // Cleanup Streams/Events
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamDestroy(streams[0]));
    CUDA_CHECK(cudaStreamDestroy(streams[1]));
    CUDA_CHECK(cudaEventDestroy(computeDone[0]));
    CUDA_CHECK(cudaEventDestroy(computeDone[1]));

    end_time = omp_get_wtime();
    printf("Training time: %.4f seconds\n", end_time - start_time);

    // Cleanup
    gpu_ws_free(&ws);
    free_matrix(W1);
    free_matrix(W2);
    free_matrix(X);
    free_matrix(Y);

    return 0;
}
