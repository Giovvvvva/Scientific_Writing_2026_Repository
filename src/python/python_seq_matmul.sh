#!/bin/bash

mkdir -p resultsPythonSeq

rm -f resultsPythonSeq/*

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




REPS=5

for M in "${MS[@]}"    
do
    for N in "${BLOCK_SIZES[@]}"
    do
        for REP in $(seq 1 $REPS)
        do
            echo "Submitting N=${N}, REP=${REP}"
            python python_seq_matmul.py resultsPythonSeq $M $N 1 $REP
        done
    done
done
