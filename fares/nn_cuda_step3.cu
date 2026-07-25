// Parallel matrix multiplication using CUDA
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// ! Network Parameters
#define INPUT_SIZE      32      // Number of input features
#define HIDDEN_SIZE     256     // Number of neurons in the hidden layer
#define OUTPUT_SIZE     1      // Number of output neurons
#define EPOCHS          100   // Number of training epochs
#define LOG_EVERY_EPOCH 1     // Log loss every n epochs
#define LEARNING_RATE   0.002
#define BATCH_SIZE      256     // Batch size for SGD
#define TILE_SIZE 16  // Size of tiles for shared memory optimization

// ! Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ! Data Structures
// Structure for matrix
typedef struct {
    int rows;
    int cols;
    float *data;
} Matrix;

// GPU matrix structure - stores device pointer
typedef struct {
    int rows;
    int cols;
    float *d_data;  // Device pointer (on GPU)
} GPUMatrix;

// ! Memory Management
// Function to allocate a matrix (contiguous memory allocation)
Matrix* allocate_matrix(int rows, int cols) {
    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    m->data = (float*)malloc(rows * cols * sizeof(float));  // Contiguous memory
    return m;
}

// Function to free a matrix
void free_matrix(Matrix *m) {
    free(m->data);  // Free contiguous memory
    free(m);
}

// ! Matrix Operations
// Function to initialize matrix with random values using He initialization
void random_init(Matrix *m) {
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            // Initialize with random values between 0 and 1
            m->data[i * m->cols + j] = (float)rand() / RAND_MAX;
        }
    }
}

// ! GPU Memory Management
// Allocate GPU matrix
GPUMatrix* allocate_gpu_matrix(int rows, int cols) {
    GPUMatrix *m = (GPUMatrix*)malloc(sizeof(GPUMatrix));
    m->rows = rows;
    m->cols = cols;
    CUDA_CHECK(cudaMalloc((void**)&m->d_data, rows * cols * sizeof(float)));
    return m;
}

// Free GPU matrix
void free_gpu_matrix(GPUMatrix *m) {
    CUDA_CHECK(cudaFree(m->d_data));
    free(m);
}

// Copy CPU matrix to GPU
void copy_to_gpu(GPUMatrix *gpu_m, Matrix *cpu_m) {
    CUDA_CHECK(cudaMemcpy(gpu_m->d_data, cpu_m->data, 
                          cpu_m->rows * cpu_m->cols * sizeof(float), 
                          cudaMemcpyHostToDevice));
}

// Copy GPU matrix to CPU
void copy_to_cpu(Matrix *cpu_m, GPUMatrix *gpu_m) {
    CUDA_CHECK(cudaMemcpy(cpu_m->data, gpu_m->d_data, 
                          gpu_m->rows * gpu_m->cols * sizeof(float), 
                          cudaMemcpyDeviceToHost));
}

// ! Matrix Operations (GPU version)
// Optimized matrix multiplication using shared memory tiling with coalesced access
__global__ void mat_mult_kernel(float *A, float *B, float *C, int A_rows, int A_cols, int B_cols) {
    // Allocate shared memory for tiles with padding to avoid bank conflicts
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE + 1];  // +1 padding to avoid bank conflicts
    
    // Calculate global row and column for this thread
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    // Local thread indices within the tile
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    
    float value = 0.0f;
    
    // Loop over tiles along the K dimension
    int num_tiles = (A_cols + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // ====================================================================
        // Load tile from matrix A into shared memory (coalesced access)
        // ====================================================================
        int a_row = row;
        int a_col = t * TILE_SIZE + tx;
        
        if (a_row < A_rows && a_col < A_cols) {
            tile_A[ty][tx] = A[a_row * A_cols + a_col];
        } else {
            tile_A[ty][tx] = 0.0f;  // Padding for boundary tiles
        }
        
        // ====================================================================
        // Load tile from matrix B with TRANSPOSE-ON-LOAD (coalesced access!)
        // ====================================================================
        // Key optimization: Load row-wise (coalesced), store transposed
        int b_row = t * TILE_SIZE + ty;
        int b_col = blockIdx.x * TILE_SIZE + tx;
        
        if (b_row < A_cols && b_col < B_cols) {
            // Load B in coalesced pattern and transpose during store
            tile_B[tx][ty] = B[b_row * B_cols + b_col];
            //     ^^^ ^^^ Note: Swapped indices for transpose!
            //     Now threads read consecutive memory addresses (coalesced!)
        } else {
            tile_B[tx][ty] = 0.0f;  // Padding for boundary tiles
        }
        
        // Synchronize to ensure tiles are loaded before computation
        __syncthreads();
        
        // ====================================================================
        // Compute partial dot product using shared memory
        // ====================================================================
        // tile_B is already transposed, so we access it normally
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            value += tile_A[ty][k] * tile_B[k][tx];
        }
        
        // Synchronize before loading next tile
        __syncthreads();
    }
    
    // Write result to global memory
    if (row < A_rows && col < B_cols) {
        C[row * B_cols + col] = value;
    }
}

// GPU matrix multiplication (no allocation, matrices already on GPU)
void gpu_mat_mult(GPUMatrix *A, GPUMatrix *B, GPUMatrix *C) {
    if (A->cols != B->rows) {
        printf("Incompatible matrices for multiplication.\n");
        exit(1);
    }

    // Set up grid and block dimensions
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 numBlocks((B->cols + TILE_SIZE - 1) / TILE_SIZE,
                   (A->rows + TILE_SIZE - 1) / TILE_SIZE);

    // Launch the kernel (using device pointers directly)
    mat_mult_kernel<<<numBlocks, threadsPerBlock>>>(
        A->d_data, B->d_data, C->d_data, A->rows, A->cols, B->cols);

    // Check for kernel launch errors
    CUDA_CHECK(cudaGetLastError());
}

// CPU matrix multiplication (temporary - for backpropagation that's still on CPU)
Matrix* mat_mult(Matrix *A, Matrix *B) {
    if (A->cols != B->rows) {
        printf("Incompatible matrices for multiplication.\n");
        exit(1);
    }

    Matrix *C = allocate_matrix(A->rows, B->cols);

    float *d_A, *d_B, *d_C;
    size_t sizeA = A->rows * A->cols * sizeof(float);
    size_t sizeB = B->rows * B->cols * sizeof(float);
    size_t sizeC = C->rows * C->cols * sizeof(float);

    // Allocate device memory
    CUDA_CHECK(cudaMalloc((void **)&d_A, sizeA));
    CUDA_CHECK(cudaMalloc((void **)&d_B, sizeB));
    CUDA_CHECK(cudaMalloc((void **)&d_C, sizeC));

    // Copy data from host to device
    CUDA_CHECK(cudaMemcpy(d_A, A->data, sizeA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B->data, sizeB, cudaMemcpyHostToDevice));

    // Set up grid and block dimensions
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 numBlocks((B->cols + TILE_SIZE - 1) / TILE_SIZE,
                   (A->rows + TILE_SIZE - 1) / TILE_SIZE);

    // Launch the kernel
    mat_mult_kernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, A->rows, A->cols, B->cols);

    // Check for kernel launch errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy the result from device to host
    CUDA_CHECK(cudaMemcpy(C->data, d_C, sizeC, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return C;
}

// Matrix subtraction: C = A - B
Matrix* mat_sub(Matrix *A, Matrix *B) {
    if(A->rows != B->rows || A->cols != B->cols) {
        printf("Incompatible matrices for subtraction.\n");
        exit(1);
    }
    Matrix *C = allocate_matrix(A->rows, A->cols);
    for(int i = 0; i < A->rows; i++)
        for(int j = 0; j < A->cols; j++)
            C->data[i * A->cols + j] = A->data[i * A->cols + j] - B->data[i * A->cols + j];
    return C;
}

// Matrix scalar multiplication: A = A * scalar
void mat_scalar_mult(Matrix *A, float scalar) {
    for(int i = 0; i < A->rows; i++)
        for(int j = 0; j < A->cols; j++)
            A->data[i * A->cols + j] *= scalar;
}

// ! Activation Functions
// Function to apply ReLU activation
void relu(Matrix *m) {
    for(int i = 0; i < m->rows; i++)
        for(int j = 0; j < m->cols; j++)
            m->data[i * m->cols + j] = fmaxf(0, m->data[i * m->cols + j]);
}

// Function to compute derivative of ReLU
Matrix* relu_derivative(Matrix *m) {
    Matrix *derivative = allocate_matrix(m->rows, m->cols);
    for(int i = 0; i < m->rows; i++)
        for(int j = 0; j < m->cols; j++)
            derivative->data[i * m->cols + j] = (m->data[i * m->cols + j] > 0) ? 1 : 0;
    return derivative;
}

// ! Loss Functions
// Function to compute Mean Squared Error
float mean_squared_error(Matrix *Y_pred, Matrix *Y_true) {
    float mse = 0.0f;
    for(int i = 0; i < Y_pred->rows; i++)
        for(int j = 0; j < Y_pred->cols; j++)
            mse += pow(Y_pred->data[i * Y_pred->cols + j] - Y_true->data[i * Y_true->cols + j], 2);
    return mse / Y_pred->rows;
}

// ! Optimization
// Function to update weights: W = W - learning_rate * grad
void update_weights(Matrix *W, Matrix *grad, float learning_rate) {
    for(int i = 0; i < W->rows; i++)
        for(int j = 0; j < W->cols; j++)
            W->data[i * W->cols + j] -= learning_rate * grad->data[i * grad->cols + j];
}

// Function to perform backpropagation and update weights
void backpropagation(Matrix *X_batch, Matrix *Y_batch, Matrix *Z1, Matrix *Y_pred, Matrix *W1, Matrix *W2, int batch_size) {
    // Compute dZ2 = Y_pred - Y_batch
    Matrix *dZ2 = mat_sub(Y_pred, Y_batch);
    mat_scalar_mult(dZ2, 2.0f / batch_size);

    // Compute dW2 = Z1^T * dZ2
    Matrix *Z1_T = allocate_matrix(Z1->cols, Z1->rows);
    for(int i = 0; i < Z1->rows; i++) {
        for(int j = 0; j < Z1->cols; j++) {
            Z1_T->data[j * Z1->rows + i] = Z1->data[i * Z1->cols + j];
        }
    }
    Matrix *dW2 = mat_mult(Z1_T, dZ2);
    update_weights(W2, dW2, LEARNING_RATE);
    free_matrix(dW2);
    free_matrix(Z1_T);

    // Compute dZ1 = dZ2 * W2^T
    Matrix *W2_T = allocate_matrix(W2->cols, W2->rows);
    for(int i = 0; i < W2->rows; i++) {
        for(int j = 0; j < W2->cols; j++) {
            W2_T->data[j * W2->rows + i] = W2->data[i * W2->cols + j];
        }
    }
    Matrix *dZ1 = mat_mult(dZ2, W2_T);

    // Apply ReLU derivative
    Matrix *dZ1_derivative = relu_derivative(Z1);
    for(int i = 0; i < dZ1->rows; i++) {
        for(int j = 0; j < dZ1->cols; j++) {
            dZ1->data[i * dZ1->cols + j] *= dZ1_derivative->data[i * dZ1_derivative->cols + j];
        }
    }
    free_matrix(dZ1_derivative);
    free_matrix(W2_T);

    // Compute dW1 = X_batch^T * dZ1
    Matrix *X_batch_T = allocate_matrix(X_batch->cols, X_batch->rows);
    for(int i = 0; i < X_batch->rows; i++) {
        for(int j = 0; j < X_batch->cols; j++) {
            X_batch_T->data[j * X_batch->rows + i] = X_batch->data[i * X_batch->cols + j];
        }
    }
    Matrix *dW1 = mat_mult(X_batch_T, dZ1);
    update_weights(W1, dW1, LEARNING_RATE);
    free_matrix(dW1);
    free_matrix(X_batch_T);

    // Free allocated matrices
    free_matrix(dZ2);
    free_matrix(dZ1);
}

// ! Batch Processing
// Function to get a batch from the dataset (GPU to GPU copy)
void get_batch_gpu(GPUMatrix *X_full, GPUMatrix *Y_full, 
                   GPUMatrix *X_batch, GPUMatrix *Y_batch,
                   int batch_start, int batch_size) {
    // Calculate offsets in the full dataset
    size_t x_offset = batch_start * INPUT_SIZE;
    size_t y_offset = batch_start * OUTPUT_SIZE;
    
    // GPU-to-GPU copy (no CPU involvement!)
    CUDA_CHECK(cudaMemcpy(X_batch->d_data, X_full->d_data + x_offset,
                          batch_size * INPUT_SIZE * sizeof(float),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(Y_batch->d_data, Y_full->d_data + y_offset,
                          batch_size * OUTPUT_SIZE * sizeof(float),
                          cudaMemcpyDeviceToDevice));
}

// Function to get a batch from the dataset
void get_batch(Matrix *X, Matrix *Y, Matrix *X_batch, Matrix *Y_batch, int batch_start, int batch_size) {
    for(int i = 0; i < batch_size; i++) {
        for(int j = 0; j < INPUT_SIZE; j++)
            X_batch->data[i * INPUT_SIZE + j] = X->data[(batch_start + i) * INPUT_SIZE + j];
        Y_batch->data[i * OUTPUT_SIZE] = Y->data[(batch_start + i) * OUTPUT_SIZE];
    }
}

// ! Data Loading
// Function to load CSV and populate X and Y, Assuming the last column is Y
int load_csv(const char *filename, Matrix **X, Matrix **Y, int *num_samples) {
    FILE *file = fopen(filename, "r");
    if(!file) {
        printf("Failed to open file.\n");
        return -1;
    }
    char line[1024];
    int count = 0;
    // First pass to count samples
    while(fgets(line, sizeof(line), file)) count++;
    *num_samples = count;
    rewind(file);
    // Allocate X and Y
    *X = allocate_matrix(count, INPUT_SIZE);
    *Y = allocate_matrix(count, OUTPUT_SIZE);
    int i = 0;
    while(fgets(line, sizeof(line), file)) {
        char *token = strtok(line, ",");
        int j = 0;
        while(token) {
            if(j < INPUT_SIZE) {
                (*X)->data[i * INPUT_SIZE + j] = atof(token);
            } else {
                (*Y)->data[i * OUTPUT_SIZE] = atof(token);
            }
            j++;
            token = strtok(NULL, ",");
        }
        i++;
    }
    fclose(file);
    return 0;
}

// Main function
int main(int argc, char *argv[]) {
    if(argc != 2) {
        printf("Usage: %s <data.csv>\n", argv[0]);
        return -1;
    }

    double start_time, end_time;

    Matrix *X, *Y;
    int num_samples;
    if(load_csv(argv[1], &X, &Y, &num_samples) != 0)
        return -1;

    // ========================================================================
    // PRE-ALLOCATE GPU MATRICES (once at startup!)
    // ========================================================================
    printf("Allocating GPU memory...\n");
    
    // Full dataset on GPU
    GPUMatrix *X_gpu = allocate_gpu_matrix(num_samples, INPUT_SIZE);
    GPUMatrix *Y_gpu = allocate_gpu_matrix(num_samples, OUTPUT_SIZE);
    
    // Copy dataset to GPU once
    copy_to_gpu(X_gpu, X);
    copy_to_gpu(Y_gpu, Y);
    
    // Allocate and initialize weights on CPU
    Matrix *W1_cpu = allocate_matrix(INPUT_SIZE, HIDDEN_SIZE);
    Matrix *W2_cpu = allocate_matrix(HIDDEN_SIZE, OUTPUT_SIZE);
    random_init(W1_cpu);
    random_init(W2_cpu);

    // Weights on GPU (persistent)
    GPUMatrix *W1 = allocate_gpu_matrix(INPUT_SIZE, HIDDEN_SIZE);
    GPUMatrix *W2 = allocate_gpu_matrix(HIDDEN_SIZE, OUTPUT_SIZE);
    copy_to_gpu(W1, W1_cpu);
    copy_to_gpu(W2, W2_cpu);
    
    // Batch matrices on GPU (reused each batch)
    GPUMatrix *X_batch = allocate_gpu_matrix(BATCH_SIZE, INPUT_SIZE);
    GPUMatrix *Y_batch = allocate_gpu_matrix(BATCH_SIZE, OUTPUT_SIZE);
    
    // Forward pass matrices on GPU
    GPUMatrix *Z1 = allocate_gpu_matrix(BATCH_SIZE, HIDDEN_SIZE);
    GPUMatrix *Y_pred = allocate_gpu_matrix(BATCH_SIZE, OUTPUT_SIZE);
    
    // Temporary matrices for backward pass (allocate max size needed)
    GPUMatrix *dZ2 = allocate_gpu_matrix(BATCH_SIZE, OUTPUT_SIZE);
    GPUMatrix *Z1_T = allocate_gpu_matrix(HIDDEN_SIZE, BATCH_SIZE);
    GPUMatrix *dW2 = allocate_gpu_matrix(HIDDEN_SIZE, OUTPUT_SIZE);
    GPUMatrix *W2_T = allocate_gpu_matrix(OUTPUT_SIZE, HIDDEN_SIZE);
    GPUMatrix *dZ1 = allocate_gpu_matrix(BATCH_SIZE, HIDDEN_SIZE);
    GPUMatrix *dZ1_derivative = allocate_gpu_matrix(BATCH_SIZE, HIDDEN_SIZE);
    GPUMatrix *X_batch_T = allocate_gpu_matrix(INPUT_SIZE, BATCH_SIZE);
    GPUMatrix *dW1 = allocate_gpu_matrix(INPUT_SIZE, HIDDEN_SIZE);
    
    printf("GPU memory allocated successfully!\n");

    // Start measuring time
    start_time = omp_get_wtime();

    // ========================================================================
    // TRAINING LOOP - NO ALLOCATIONS!
    // ========================================================================
    for(int epoch = 0; epoch < EPOCHS; epoch++) {
        for(int batch_start = 0; batch_start < num_samples; batch_start += BATCH_SIZE) {
            int batch_end = fmin(batch_start + BATCH_SIZE, num_samples);
            int batch_size = batch_end - batch_start;

            // Extract batch from GPU dataset (GPU-to-GPU copy, very fast!)
            get_batch_gpu(X_gpu, Y_gpu, X_batch, Y_batch, batch_start, batch_size);

            // Forward pass: All operations stay on GPU!
            gpu_mat_mult(X_batch, W1, Z1);
            
            // ReLU activation (still on CPU for now, will optimize later)
            // For Step 3, we'll copy to CPU for ReLU, then back
            // This is temporary - Step 4 will move ReLU to GPU
            Matrix *Z1_cpu = allocate_matrix(batch_size, HIDDEN_SIZE);
            copy_to_cpu(Z1_cpu, Z1);
            relu(Z1_cpu);
            copy_to_gpu(Z1, Z1_cpu);
            free_matrix(Z1_cpu);
            
            gpu_mat_mult(Z1, W2, Y_pred);

            // Compute loss (copy Y_pred to CPU temporarily)
            Matrix *Y_pred_cpu = allocate_matrix(batch_size, OUTPUT_SIZE);
            Matrix *Y_batch_cpu = allocate_matrix(batch_size, OUTPUT_SIZE);
            copy_to_cpu(Y_pred_cpu, Y_pred);
            copy_to_cpu(Y_batch_cpu, Y_batch);
            
            float loss = mean_squared_error(Y_pred_cpu, Y_batch_cpu);
            if((batch_start == 0) && ((epoch % LOG_EVERY_EPOCH == 0 && epoch != 0) || epoch == 1 || epoch == EPOCHS - 1))
                printf("Epoch %d, MSE: %f\n", epoch, loss);
            
            free_matrix(Y_pred_cpu);
            free_matrix(Y_batch_cpu);

            // Backward pass (using CPU functions temporarily)
            // NOTE: This still uses CPU versions of backprop operations
            // We'll optimize this in future steps
            Matrix *X_batch_cpu = allocate_matrix(batch_size, INPUT_SIZE);
            Matrix *Y_batch_cpu2 = allocate_matrix(batch_size, OUTPUT_SIZE);
            Matrix *Z1_cpu2 = allocate_matrix(batch_size, HIDDEN_SIZE);
            Matrix *Y_pred_cpu2 = allocate_matrix(batch_size, OUTPUT_SIZE);
            Matrix *W1_cpu2 = allocate_matrix(INPUT_SIZE, HIDDEN_SIZE);
            Matrix *W2_cpu2 = allocate_matrix(HIDDEN_SIZE, OUTPUT_SIZE);
            
            copy_to_cpu(X_batch_cpu, X_batch);
            copy_to_cpu(Y_batch_cpu2, Y_batch);
            copy_to_cpu(Z1_cpu2, Z1);
            copy_to_cpu(Y_pred_cpu2, Y_pred);
            copy_to_cpu(W1_cpu2, W1);
            copy_to_cpu(W2_cpu2, W2);
            
            backpropagation(X_batch_cpu, Y_batch_cpu2, Z1_cpu2, Y_pred_cpu2, W1_cpu2, W2_cpu2, batch_size);
            
            copy_to_gpu(W1, W1_cpu2);
            copy_to_gpu(W2, W2_cpu2);
            
            free_matrix(X_batch_cpu);
            free_matrix(Y_batch_cpu2);
            free_matrix(Z1_cpu2);
            free_matrix(Y_pred_cpu2);
            free_matrix(W1_cpu2);
            free_matrix(W2_cpu2);
        }
    }

    // Synchronize to ensure all GPU work is complete
    CUDA_CHECK(cudaDeviceSynchronize());

    // Stop measuring time
    end_time = omp_get_wtime();

    printf("Training time: %.4f seconds\n", end_time - start_time);

    // ========================================================================
    // CLEANUP - FREE ONCE AT THE END
    // ========================================================================
    free_gpu_matrix(W1);
    free_gpu_matrix(W2);
    free_gpu_matrix(X_gpu);
    free_gpu_matrix(Y_gpu);
    free_gpu_matrix(X_batch);
    free_gpu_matrix(Y_batch);
    free_gpu_matrix(Z1);
    free_gpu_matrix(Y_pred);
    free_gpu_matrix(dZ2);
    free_gpu_matrix(Z1_T);
    free_gpu_matrix(dW2);
    free_gpu_matrix(W2_T);
    free_gpu_matrix(dZ1);
    free_gpu_matrix(dZ1_derivative);
    free_gpu_matrix(X_batch_T);
    free_gpu_matrix(dW1);
    
    free_matrix(W1_cpu);
    free_matrix(W2_cpu);
    free_matrix(X);
    free_matrix(Y);

    return 0;
}
