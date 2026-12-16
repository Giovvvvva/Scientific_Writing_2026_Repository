import sys
import time
import numpy as np
from pathlib import Path

# Tests correctness of matrix mutliplication

def tiled_matmul(A, B, C, M, N, threads):
    nb = M // N
    for ii in range(nb):
        for kk in range(nb):
            for jj in range(nb):
                for i in range(ii * N, (ii + 1) * N):
                    for k in range(kk * N, (kk + 1) * N):
                        a = A[i, k]
                        for j in range(jj * N, (jj + 1) * N):
                            C[i, j] += a * B[k, j]

if __name__ == "__main__":
    start = time.time()
    matrix_A = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ])

    matrix_B = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ])

    matrix_C = np.zeros((3, 3))

    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
    
    print("------------------")

    print("Printing Matrix A:")
    print(matrix_A)

    print("------------------")

    print("Printing Matrix B:")
    print(matrix_B)

    print("------------------")

    print("Printing Matrix C:")
    print(matrix_C)

    matrix_A = np.array([
        [1,0,0],
        [0,1,0],
        [0,0,1]
    ])

    matrix_B = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ])

    matrix_C = np.zeros((3, 3))

    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
        
    print("------------------")
    print("------------------")

    print("Printing Matrix A:")
    print(matrix_A)

    print("------------------")

    print("Printing Matrix B:")
    print(matrix_B)

    print("------------------")

    print("Printing Matrix C:")
    print(matrix_C)

    matrix_A = np.array([
        [1,2,3],
        [4,5,6],
        [7,8,9]
    ])

    matrix_B = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ])

    matrix_C = np.zeros((3, 3))

    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
        
    print("------------------")
    print("------------------")

    print("Printing Matrix A:")
    print(matrix_A)

    print("------------------")

    print("Printing Matrix B:")
    print(matrix_B)

    print("------------------")

    print("Printing Matrix C:")
    print(matrix_C)
    end = time.time()
    print("E2E Time: ", end - start)