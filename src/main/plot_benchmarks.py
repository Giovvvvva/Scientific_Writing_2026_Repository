#!/usr/bin/env python3
# Run as follows:

# python plot_benchmarks.py <directory_of_desired_benchmark_files>

# Plots from benchmark files the results to compare the runtimes across block sizes. Needs to be run in current directory after creating the benchmark files by running the C++/Python shell scripts for the experiments.
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_file(path: Path) -> dict:
    data = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = float(value.strip())
    data["file"] = path.name
    return data


def load(directory: Path) -> pd.DataFrame:
    files = sorted(directory.glob("*.benchmark"))
    if not files:
        sys.exit(f"No .benchmark files found in {directory}")
    rows = []
    for f in files:
        try:
            rows.append(parse_file(f))
        except ValueError as e:
            print(f"Skipping {f.name}: {e}")
    df = pd.DataFrame(rows)
    for col in ["Repetition", "Dimension", "BlockDimension", "Threads"]:
        df[col] = df[col].astype(int)
    return df


def plot(df: pd.DataFrame, out_dir: Path, show: bool):
    out_dir.mkdir(exist_ok=True)

    # average over repetitions
    agg = (
        df.groupby(["Dimension", "BlockDimension", "Threads"])["E2E"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0)

    for dim, d in agg.groupby("Dimension"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for threads, t in d.groupby("Threads"):
            t = t.sort_values("BlockDimension")
            ax.errorbar(
                t["BlockDimension"], t["mean"], yerr=t["std"],
                marker="o", capsize=3, label=f"{threads} thread(s)",
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Block dimension")
        ax.set_ylabel("E2E time [s]")
        ax.set_title(f"Matrix dimension {dim}: runtime vs. block size")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"e2e_vs_blocksize_M{dim}.pdf")

    print(f"Saved plots to {out_dir}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default="resultsPython")
    parser.add_argument("--show", action="store_true", help="show plots interactively")
    args = parser.parse_args()

    directory = Path(args.directory)
    df = load(directory)
    print(df.groupby(["Dimension", "BlockDimension", "Threads"]).size().to_string())
    plot(df, directory / "plots", args.show)


if __name__ == "__main__":
    main()