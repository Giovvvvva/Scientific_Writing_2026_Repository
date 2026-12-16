#include <cstdlib>
#include <iostream>
#include <sys/stat.h>
#include <bits/stdc++.h>
#include <chrono>
/*

g++ -std=c++17 -O3 -fopenmp openmp_matmul.cpp -o matmul

// Example for a single run use after compiling
./matmul ./results 64 4 4 1

*/

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

using namespace std;

int M = 2048;
int N = 64;


int THREADS = 1;
int REP = 1;
int writeMatrixToFile = 0; 
string OUTPUT_DIR = "results";


void matrixGenerator(int seed, float *mat) {
    srand(seed);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) {
            float randomNum = rand();
            mat[i * M + j] = randomNum*0.000000001;
        }
    }
}


void writeMatrix(float *mat, const char *filename) {
    struct stat st;
    if (stat("results", &st) != 0) {
        mkdir("results", 0755);
    }
    FILE *f = fopen(filename, "w");
    for (int y = 0; y < M; y++) {
        for (int x = 0; x < M; x++) {
            fprintf(f, "%f ", mat[y * M + x]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

void initZeroMatrix(float *mat) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) {
            mat[i * M + j] = 0;
        }
    }
}

int main(int argc, char* argv[]){
    if (argc == 6) {
        OUTPUT_DIR = argv[1];
        M = std::atoi(argv[2]);
        N = std::atoi(argv[3]);
        THREADS = std::atoi(argv[4]);
        REP = std::atoi(argv[5]);
    } else {
        std::cout << "Arg. read failed\n";
        return 1;
    }
    printf("REP:%d, M:%d, N:%d, THREADS:%d \n", REP, M, N, THREADS);
    // set the thread number to be used
    omp_set_num_threads(THREADS);
    auto E2E_start = omp_get_wtime();
    bool conceptualTest = 0;

    if (M<N || M % N  != 0) {
        cout << "M is smaller than N, or M modulo N is not 0 for M, N: " << M << ", " << N << "Done" << endl;
        return 1;
    }

    float* matrixA = new float[M * M];
    float* matrixB = new float[M * M];
    float* matrixC = new float[M * M];

    float* blockA = new float[N * N];
    float* blockB = new float[N * N];
    float* blockC = new float[N * N];


    auto startCreateA = omp_get_wtime();
    matrixGenerator(16, matrixA);
    auto endCreateA = omp_get_wtime();
    auto elapsed_secondsA = (endCreateA - startCreateA);
    cout << "Time for gen. A: " << elapsed_secondsA << endl;

    auto startCreateB = omp_get_wtime();
    matrixGenerator(44, matrixB);        
    auto endCreateB = omp_get_wtime();
    auto elapsed_secondsB = (endCreateB-startCreateB);
    cout << "Time for gen. B: " << elapsed_secondsB << endl;
    
    auto startCreateC = omp_get_wtime();
    initZeroMatrix(matrixC);
    auto endCreateC = omp_get_wtime();
    auto elapsed_secondsC = (endCreateC-startCreateC);
    cout << "Time for gen. C: " << elapsed_secondsC << endl;

    auto computationStart = omp_get_wtime();
    auto init_matrix = (computationStart-E2E_start);


    #pragma omp parallel for
    for (int ii = 0; ii < M; ii += N) {
        for (int kk = 0; kk < M; kk += N) {
            for (int jj = 0; jj < M; jj += N) {
                for (int i = ii; i < ii + N; ++i) {
                    for (int k = kk; k < kk + N; ++k) {
                        const float a = matrixA[i * M + k];
                        for (int j = jj; j < jj + N; ++j) {
                            matrixC[i * M + j] += a * matrixB[k * M + j];
                        }
                    }
                }
            }
        }
    }
    
    // move here to make equivalent to python code
    auto E2E_End = omp_get_wtime();
    
    double checksum = 0;
    for (int i = 0; i < M; ++i) checksum += matrixC[i * M + i];
    cout << "checksum: " << checksum << endl;

    delete[] blockA;
    delete[] blockB;
    delete[] blockC;

    delete[] matrixA;
    delete[] matrixB;
    delete[] matrixC;

    
    cout << "End" << endl;

    auto E2E = (E2E_End-E2E_start);
    std::cout << "Writing file" << std::endl;
    if (!std::filesystem::exists(OUTPUT_DIR)) {
        std::filesystem::create_directory(OUTPUT_DIR);
    }
        std::ofstream fresults(OUTPUT_DIR + "/v0_openmp_R" + std::to_string(REP) + "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_T" + std::to_string(THREADS) + ".benchmark");
        fresults << "Repetition=" << REP << "\n";
        fresults << "Dimension=" << M << "\n";
        fresults << "BlockDimension=" << N << "\n";
        fresults << "Threads="  << THREADS << "\n";
        fresults << "Initialization=" << init_matrix << "\n";
        fresults << "E2E=" << E2E << "\n"; 
        fresults.close();

}
