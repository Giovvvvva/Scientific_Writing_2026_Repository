#!/usr/bin/env python3
# Run as follows
# python3.12 plot_compare_blocksize.py python/resultsPythonSeq main/resultsCppSeq --labels Python C++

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
    return data


def load(directory: Path, label: str) -> pd.DataFrame:
    rows = []
    for f in sorted(directory.glob("*.benchmark")):
        try:
            d = parse_file(f)
            d["Implementation"] = label
            rows.append(d)
        except ValueError as e:
            print(f"Skipping {f.name}: {e}")
    if not rows:
        sys.exit(f"No .benchmark files found in {directory}")
    df = pd.DataFrame(rows)
    for col in ["Repetition", "Dimension", "BlockDimension", "Threads"]:
        df[col] = df[col].astype(int)
    return df


def finish(ax, ylabel, title):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Block dimension")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+")
    parser.add_argument("--labels", nargs="+", help="labels, same order as directories")
    parser.add_argument("--threads", type=int, default=1, help="thread count to use (default 1)")
    parser.add_argument("--out", default="plots")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    dirs = [Path(d) for d in args.directories]
    labels = args.labels or [d.name for d in dirs]
    if len(labels) != len(dirs):
        sys.exit("--labels must have the same number of entries as directories")

    df = pd.concat([load(d, l) for d, l in zip(dirs, labels)], ignore_index=True)
    df = df[df["Threads"] == args.threads]
    if df.empty:
        sys.exit(f"No runs with Threads={args.threads}")

    agg = (
        df.groupby(["Implementation", "Dimension", "BlockDimension"])["E2E"]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0)

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    for dim, d in agg.groupby("Dimension"):
        fig_a, ax_a = plt.subplots(figsize=(8, 5))
        fig_r, ax_r = plt.subplots(figsize=(8, 5))

        for impl, g in d.groupby("Implementation"):
            g = g.sort_values("BlockDimension")
            ax_a.errorbar(g["BlockDimension"], g["mean"], yerr=g["std"],
                          marker="o", capsize=3, label=impl)
            best = g["mean"].min()
            ax_r.errorbar(g["BlockDimension"], g["mean"] / best,
                          yerr=g["std"] / best, marker="o", capsize=3, label=impl)

        finish(ax_a, "E2E time [s]",
               f"M={dim}, {args.threads} thread(s): runtime vs. block size")
        finish(ax_r, "Time relative to own best block size",
               f"M={dim}, {args.threads} thread(s): relative runtime vs. block size")
        for fig, name in [(fig_a, "absolute"), (fig_r, "relative")]:
            fig.tight_layout()
            fig.savefig(out / f"compare_{name}_M{dim}_T{args.threads}.pdf")

    print(f"Saved plots to {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
