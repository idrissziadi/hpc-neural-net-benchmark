nvcc -o optimization optimization.cu -Xcompiler -fopenmp

# ./optimization ./data/synthetic_convex_small.csv
# ./optimization ./data/synthetic_convex_medium.csv
./optimization ./data/synthetic_convex_large.csv