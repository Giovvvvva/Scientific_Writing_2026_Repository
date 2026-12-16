#!/bin/bash

mkdir -p resultsCppSeq

rm -f resultsCppSeq/*

g++ -std=c++17 -O3 cpp_seq_matmul.cpp -o seq_matmul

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


MS=(
    1024
    512
)


REPS=5

for M in "${MS[@]}"
do
    for N in "${BLOCK_SIZES[@]}"
    do
        for REP in $(seq 1 $REPS)
        do
            echo "Submitting C++ N=${N}, REP=${REP}"
            ./seq_matmul ./resultsCppSeq $M $N 1 $REP
        done
    done
done
