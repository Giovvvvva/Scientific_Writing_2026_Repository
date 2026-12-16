#!/bin/bash

mkdir -p resultsPyOmp

rm -f resultsPyOmp/*

source src/.venv/bin/activate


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

for M in "${MS[@]}"    
do
    for N in "${BLOCK_SIZES[@]}"    
    do
        for T in "${THREAD_COUNTS[@]}"
        do
            for REP in $(seq 1 $REPS)
            do
                echo "Submitting N=${N}, REP=${REP}"
                python python_pyomp_matmul.py resultsPyOmp $M $N $T $REP
            done
        done
    done
done
