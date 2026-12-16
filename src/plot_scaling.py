# Run as follows, using the fastest block sizes 32, 64, 128 for cpp and python respectively

# python3.12 plot_scaling.py python/resultsPyOmp main/resultsCppOpenmp --block 32
# python3.12 plot_scaling.py python/resultsPyOmp main/resultsCppOpenmp --block 64
# python3.12 plot_scaling.py python/resultsPyOmp main/resultsCppOpenmp --block 128

# Plots the e2e times for a given block size across all the benchmark files.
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


def style(ax, xlabel, ylabel, title, cores):
    ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    if cores:
        ax.axvline(cores, color="gray", linestyle=":", label=f"{cores} cores")
    ax.legend()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", help="one directory per implementation")
    parser.add_argument("--block", type=int, default=64, help="fixed block dimension (default 64)")
    parser.add_argument("--labels", nargs="+", help="labels for the directories (same order)")
    parser.add_argument("--cores", type=int, help="draw a line at this physical core count")
    parser.add_argument("--out", default="plots", help="output directory")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    dirs = [Path(d) for d in args.directories]
    labels = args.labels or [d.name for d in dirs]
    if len(labels) != len(dirs):
        sys.exit("--labels must have the same number of entries as directories")

    df = pd.concat([load(d, l) for d, l in zip(dirs, labels)], ignore_index=True)

    available = sorted(df["BlockDimension"].unique())
    sub = df[df["BlockDimension"] == args.block]
    if sub.empty:
        sys.exit(f"No data for block size {args.block}. Available: {available}")

    agg = (
        sub.groupby(["Implementation", "Dimension", "Threads"])["E2E"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0)

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    for dim, d in agg.groupby("Dimension"):
        fig_t, ax_t = plt.subplots(figsize=(8, 5))
        fig_s, ax_s = plt.subplots(figsize=(8, 5))
        fig_e, ax_e = plt.subplots(figsize=(8, 5))
        max_threads = d["Threads"].max()

        for impl, g in d.groupby("Implementation"):
            g = g.sort_values("Threads")
            base_threads = g["Threads"].iloc[0]
            base = g["mean"].iloc[0]
            if base_threads != 1:
                print(f"Warning: {impl}, M={dim}: no 1-thread run, "
                      f"using {base_threads} threads as baseline")
            speedup = base / g["mean"] * base_threads
            efficiency = speedup / g["Threads"]
            speedup_err = speedup * (g["std"] / g["mean"])

            ax_t.errorbar(g["Threads"], g["mean"], yerr=g["std"],
                          marker="o", capsize=3, label=impl)
            ax_s.errorbar(g["Threads"], speedup, yerr=speedup_err,
                          marker="o", capsize=3, label=impl)
            ax_e.plot(g["Threads"], efficiency, marker="o", label=impl)

        ax_t.set_yscale("log")
        style(ax_t, "Threads", "E2E time [s]",
              f"M={dim}, block={args.block}: runtime vs. threads", args.cores)

        ax_s.plot([1, max_threads], [1, max_threads], "k--", label="ideal")
        ax_s.set_yscale("log", base=2)
        style(ax_s, "Threads", "Speedup",
              f"M={dim}, block={args.block}: speedup vs. threads", args.cores)

        ax_e.axhline(1.0, color="k", linestyle="--", label="ideal")
        style(ax_e, "Threads", "Parallel efficiency (speedup / threads)",
              f"M={dim}, block={args.block}: efficiency vs. threads", args.cores)

        for fig, name in [(fig_t, "runtime"), (fig_s, "speedup"), (fig_e, "efficiency")]:
            fig.tight_layout()
            fig.savefig(out / f"scaling_{name}_M{dim}_N{args.block}.pdf")

        chunks = dim // args.block
        if chunks < max_threads:
            print(f"Note: M={dim}, block={args.block} gives only {chunks} parallel "
                  f"chunks, fewer than {max_threads} threads. Expect no scaling beyond "
                  f"{chunks} threads; consider a smaller block size.")

    print(f"Saved plots to {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
