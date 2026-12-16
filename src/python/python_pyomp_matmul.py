import sys
import numpy as np
from pathlib import Path
from numba.openmp import njit
from numba.openmp import openmp_context as openmp
from numba.openmp.omp_runtime import omp_get_wtime, omp_set_num_threads, omp_get_thread_num, omp_get_num_threads

# run individually as e.g.:
# python src/python/python_pyomp_matmul.py ./resultsPyOmp 32 4 4 1

# default values
M = 2048
N = 64

def matrix_generator(seed, M):
    rng = np.random.default_rng(seed)
    # equivalent data type as in C++ float
    return rng.random((M, M), dtype=np.float32)

# matrix multiplication needs to be a function because only then it is compiled by numba and translated accordingly to the correct openmp directives to be used in the back ground
@njit
def tiled_matmul(A, B, C, M, N, threads):
    nb = M // N
    omp_set_num_threads(threads)
    with openmp("parallel for"):
        for ii in range(nb):
            for kk in range(nb):
                for jj in range(nb):
                    for i in range(ii * N, (ii + 1) * N):
                        for k in range(kk * N, (kk + 1) * N):
                            a = A[i, k]
                            for j in range(jj * N, (jj + 1) * N):
                                C[i, j] += a * B[k, j]

if __name__ == "__main__":
    print("PyOmp matmul")

    # arguments from input line:
    if (len(sys.argv) == 6):
        OUTPUT_DIR = sys.argv[1]
        M = int(sys.argv[2])
        N = int(sys.argv[3])
        THREADS = int(sys.argv[4])
        REP = int(sys.argv[5])
    else:
        print("Not enough args. ERROR")
        sys.exit(1)

    print(f"REP:{REP}, M:{M}, N:{N}, THREADS:{THREADS}")

    # precompilation step
    matrix_A0 = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ], dtype=np.float32)

    matrix_B0 = np.array([
        [1,1,1],
        [1,1,1],
        [1,1,1]
    ], dtype=np.float32)
    matrix_C0 = np.zeros((3, 3), dtype=np.float32)
    tiled_matmul(matrix_A0, matrix_B0, matrix_C0, 3, 1, 1)


    # real start of end to end computation
    E2E_start = omp_get_wtime()

    if (M<N or M % N != 0):
        print("M is smaller than N, or M modulo N is not 0 for M, N: ", M, N)
        sys.exit(1)
    
    start_create_A = omp_get_wtime()
    matrix_A = matrix_generator(16, M)
    end_create_A = omp_get_wtime()
    elapsed_seconds_A = (end_create_A - start_create_A)
    print("Time for gen. A: ", elapsed_seconds_A)

    start_create_B = omp_get_wtime()
    matrix_B = matrix_generator(44, M)
    end_create_B = omp_get_wtime()
    elapsed_seconds_B = (end_create_B - start_create_B)
    print("Time for gen. B: ", elapsed_seconds_B)

    start_create_C = omp_get_wtime()
    matrix_C = np.zeros((M, M), dtype=np.float32)
    end_create_C = omp_get_wtime()
    elapsed_seconds_C = (end_create_C - start_create_C)
    print("Time for gen. C: ", elapsed_seconds_C)

    computation_start = omp_get_wtime()
    init_matrix = (computation_start-E2E_start)

    tiled_matmul(matrix_A, matrix_B, matrix_C, M, N, THREADS)

    E2E = omp_get_wtime() - E2E_start

    # for curiosity can be deleted
    computation_time = E2E - init_matrix

    # checksum for consistency reasons to check
    checksum = 0
    for i in range(0,M):
        checksum = checksum + matrix_C[i,i]
    print(checksum)

    #save results to file
    print("Writing file")
    results_dir = Path("./resultsPyOmp")
    results_dir.mkdir(exist_ok=True)

    filename = f"pyomp_openmp_R{REP}_M{M}_N{N}_T{THREADS}.benchmark"

    with open(results_dir / filename, "w") as fresults:
        fresults.write(f"Repetition={REP}\n")
        fresults.write(f"Dimension={M}\n")
        fresults.write(f"BlockDimension={N}\n")
        fresults.write(f"Threads={THREADS}\n")
        fresults.write(f"Initialization={init_matrix}\n")
        fresults.write(f"E2E={E2E}\n")