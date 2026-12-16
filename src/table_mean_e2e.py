#!/usr/bin/env python3
# Run as follows
# python3.12 mean_e2e.py results --csv table.csv

# Takes the benchmark files and creates the tables for the e2e evaluation with the dimensions, block sizes, thread number and iterations.
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("directory")
parser.add_argument("--csv", help="also save the table to this CSV file")
args = parser.parse_args()

rows = []
for f in sorted(Path(args.directory).glob("*.benchmark")):
    values = dict(line.split("=", 1) for line in f.read_text().split() if "=" in line)
    rows.append({k: float(v) for k, v in values.items()})

df = pd.DataFrame(rows)
for col in ["Dimension", "BlockDimension", "Threads"]:
    df[col] = df[col].astype(int)

means = (df.groupby(["Dimension", "BlockDimension", "Threads"])["E2E"]
           .agg(mean_E2E="mean", std_E2E="std", runs="count")
           .reset_index())

print(means.to_string(index=False))
if args.csv:
    means.to_csv(args.csv, index=False)
    print(f"Wrote {args.csv}")
