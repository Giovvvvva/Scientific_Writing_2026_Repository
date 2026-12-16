import sys
import time
import numpy as np
from pathlib import Path
from numba.openmp import njit
from numba.openmp import openmp_context as openmp
from numba.openmp.omp_runtime import omp_get_wtime, omp_set_num_threads, omp_get_thread_num, omp_get_num_threads

@njit
def tiled_matmul(A, B, C, M, N, threads):
    omp_set_num_threads(threads)
    nb = M // N
    with openmp("parallel for"):
        for ii in range(nb):
            print("Thread", omp_get_thread_num(), "of", omp_get_num_threads(), "running")
            print("Printing ii: ", ii)
            # debug print:
            # print("Thread working: ", omp_get_thread_num(),"of", omp_get_num_threads())
            for kk in range(nb):
                for jj in range(nb):
                    for i in range(ii * N, (ii + 1) * N):
                        for k in range(kk * N, (kk + 1) * N):
                            a = A[i, k]
                            for j in range(jj * N, (jj + 1) * N):
                                C[i, j] += a * B[k, j]

if __name__ == "__main__":
    # this does not change the compile time of the next tiled_matmul call and the SECOND does
    start_setup = omp_get_wtime()
    tiled_matmul(np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ]),np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ]),np.array([
        [0,0,0],
        [0,0,0],
        [0,0,0]
    ]),3,1,1)



    end_setup = omp_get_wtime()


    start = omp_get_wtime()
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
    matmul0_start = omp_get_wtime()
    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
    matmul0_end = omp_get_wtime()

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
    matmul1_start = omp_get_wtime()
    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
    matmul1_end = omp_get_wtime()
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
    matmul2_start = omp_get_wtime()
    tiled_matmul(matrix_A, matrix_B, matrix_C, 3, 1, 1)
    matmul2_end = omp_get_wtime()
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
    end = omp_get_wtime()
    print("E2E Time: ", end - start)
    '''
    Times arround 0.233 seconds here
    In the non-omp code 0.00156
    
    Assumption: In this case the njit slows the process down by a lot, since it does compile the function everytime it is called
    '''
    print("=================")
    print("Print setup run")
    print("Print setup MATMUL: ", end_setup - start_setup)
    print("Print single runs of different matmuls")
    print("Print FIRST MATMUL TIMES: ", matmul0_end - matmul0_start)
    print("Print SECOND MATMUL TIMES: ", matmul1_end - matmul1_start)
    print("Print THIRD MATMUL TIMES: ", matmul2_end - matmul2_start)
    print("=================")
    '''
    =================
    Print setup run
    Print setup MATMUL:  0.5890548229217529
    Print single runs of different matmuls
    Print FIRST MATMUL TIMES:  0.2762610912322998
    Print SECOND MATMUL TIMES:  3.3855438232421875e-05
    Print THIRD MATMUL TIMES:  2.6941299438476562e-05
    =================
    Decreases dramatically after running it the second time.
    '''