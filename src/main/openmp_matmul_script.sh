#!/bin/bash


mkdir -p resultsCppOpenmp

rm -f resultsCppOpenmp/*

g++ -std=c++17 -O3 -fopenmp openmp_matmul.cpp -o openmp_matmul

BLOCK_SIZES=(
    1024
    512
    256
    128 
    64 
    32
    16
    8
    4
    2
    1
)


M=(
    1024
    512
)

THREAD_COUNTS=(
    1
    2
    4
    8
    16
    32
    64
    128
)



REPS=5

for m in "${M[@]}"    
    do
    for N in "${BLOCK_SIZES[@]}"
    do
        for T in "${THREAD_COUNTS[@]}"
        do
            for REP in $(seq 1 $REPS)
            do
                echo "Submitting C++ N=${N}, REP=${REP}"
                ./openmp_matmul ./resultsCppOpenmp $m $N $T $REP
            done
        done
    done
done
