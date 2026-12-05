#!/usr/bin/env python3
"""Compares two sets of Unity Performance Testing runs (folders of NUnit XML result files) and writes one CSV row per test and sample group.

    python3 Tools/PerfCompare/multi_compare_perf.py baseline_folder candidate_folder -o comparison.csv [--threshold 5]

Like compare_perf.py, but each side is a folder with the result files (*.xml) of several runs of the same suite. For every test and sample group, each field
(median, average, sum, min, max, standard deviation) is the median over the runs of that field, and the sample count is the median (the lower one when
the number of runs is even, so it stays a whole number) of the counts. The comparison, the CSV columns, the verdicts and the console output are those of
compare_perf.py, applied to these medians, so one run of noise does not move a result. A folder with a single file gives the same result as compare_perf.py.

Frame time charts: for every test and every time group with more than one sample (the "Step, ..." groups hold one sample per frame) a PNG is written to
--charts-dir (default: the CSV's name without .csv plus "_charts"; --no-charts turns it off). x = frame number (the sample's index in the group), y = frame time;
baseline and candidate are two colors in the same chart, each point is the median over the runs of that frame's sample, and the bar through it runs from the
smallest to the largest sample of that frame over the runs. The charts need matplotlib (the only non-standard dependency, imported only for the charts; without it
the script says so and writes the CSV as before).

A test or group that some runs of a folder lack is aggregated over the runs that have it (a warning on stderr says so). The status columns hold the status
of the test in the runs; when the runs disagree they list them all, for example 'Failed/Passed'. The folder is not searched recursively.
Python 3 standard library only.
"""
import argparse
import os
import re
import statistics
import sys

import compare_perf as cp


def result_files(folder):
    """The XML files directly in the folder, sorted by name. A single file is accepted as a folder of one run."""
    if os.path.isfile(folder):
        return [folder]
    if not os.path.isdir(folder):
        sys.exit(folder + ": not a folder")
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".xml") and os.path.isfile(os.path.join(folder, f)))
    if not files:
        sys.exit(folder + ": no .xml result files in the folder")
    return files


def median_group(groups):
    """One SampleGroup dict whose fields are the medians of the fields of the given ones (all of the same test and group, one per run).

    The values are converted to the unit of the first group, in case the runs were written in different units of the same kind."""
    first = groups[0]
    unit, kind, scale = cp.unit_info(first["Unit"])
    values = {key: [] for key in ("Median", "Average", "Sum", "Min", "Max", "StandardDeviation")}
    for g in groups:
        u = cp.unit_info(g["Unit"])
        if u[1] != kind:
            sys.exit("%s: the units of the runs differ (%s, %s)" % (first["Name"], unit, u[0]))
        for key in values:
            values[key].append(g[key] if u[2] == scale else g[key] * u[2] / scale)  # unchanged values keep their type, so one run prints as in compare_perf.py
    merged = {"Name": first["Name"], "Unit": first["Unit"], "IncreaseIsBetter": first.get("IncreaseIsBetter", False)}
    for key, v in values.items():
        merged[key] = statistics.median(v)
    merged["SampleCount"] = statistics.median_low([cp.sample_count(g) for g in groups])
    return merged


def merge_runs(runs, label):
    """Combines the runs (each as returned by compare_perf.read_run) into one in the same form, with the median of every field."""
    names = []
    for run in runs:
        names += [n for n in run if n not in names]
    merged = {}
    for test in names:
        have = [run[test] for run in runs if test in run]
        if len(have) < len(runs):
            print("warning: %s: %s is in %d of %d runs" % (label, test, len(have), len(runs)), file=sys.stderr)
        order = []
        for r in have:
            order += [g for g in r["order"] if g not in order]
        groups = {}
        for group in order:
            present = [r["groups"][group] for r in have if group in r["groups"]]
            if len(present) < len(have):
                print("warning: %s: %s / %s is in %d of %d runs" % (label, test, group, len(present), len(have)), file=sys.stderr)
            groups[group] = median_group(present)
        statuses = []
        for r in have:
            if r["status"] not in statuses:
                statuses.append(r["status"])
        merged[test] = {"status": "/".join(sorted(statuses)), "groups": groups, "order": order}
    return merged


def read_folder(folder):
    """Returns (the merged runs, the number of runs, the runs as read)."""
    files = result_files(folder)
    runs = [cp.read_run(f) for f in files]
    return merge_runs(runs, folder), len(files), runs


def frame_stats(runs, test, group, scale):
    """Per frame (index of the sample in the group) over the runs that have the group: (median, min, max), the samples converted by `scale` (the unit's size
    divided by the unit of the chart). The runs may have different numbers of samples: a frame is aggregated over the runs that have it."""
    series = []
    for run in runs:
        g = run.get(test, {}).get("groups", {}).get(group)
        if g and g.get("Samples"):
            series.append([x * cp.unit_info(g["Unit"])[2] / scale for x in g["Samples"]])
    frames = max((len(x) for x in series), default=0)
    stats = []
    for i in range(frames):
        v = [x[i] for x in series if i < len(x)]
        stats.append((statistics.median(v), min(v), max(v)))
    return stats


def chartable_groups(base_runs, cand_runs):
    """[(test, group)] of the time groups that have more than one sample in some run of either side, in file order."""
    found = []
    for runs in (base_runs, cand_runs):
        for run in runs:
            for test, t in run.items():
                for group in t["order"]:
                    g = t["groups"][group]
                    if cp.unit_info(g["Unit"])[1] == "time" and len(g.get("Samples", [])) > 1 and (test, group) not in found:
                        found.append((test, group))
    return found


def chart_file_name(test, group):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", test + " " + group).strip("_") + ".png"


def write_charts(base_runs, cand_runs, folder):
    """Writes one PNG per (test, group) of chartable_groups into `folder`. Returns the number written, or None if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no frame time charts written (pip install matplotlib)", file=sys.stderr)
        return None
    groups = chartable_groups(base_runs, cand_runs)
    if not groups:
        return 0
    os.makedirs(folder, exist_ok=True)
    for test, group in groups:
        unit_code = next(g["Unit"] for runs in (base_runs, cand_runs) for run in runs for g in [run.get(test, {}).get("groups", {}).get(group)] if g)
        unit, _, scale = cp.unit_info(unit_code)
        fig, ax = plt.subplots(figsize=(11, 5))
        for label, runs, color in (("baseline", base_runs, "tab:blue"), ("candidate", cand_runs, "tab:orange")):
            stats = frame_stats(runs, test, group, scale)
            if not stats:
                continue
            x = [i + 1 for i in range(len(stats))]
            med = [m for m, _, _ in stats]
            ax.errorbar(x, med, yerr=[[m - lo for m, lo, _ in stats], [hi - m for m, _, hi in stats]], color=color, ecolor=color, elinewidth=0.8, capsize=1.5,
                        marker="o", markersize=2.5, linewidth=1.0, alpha=0.85, label="%s (median of %d run%s, bars min to max)" % (label, len(runs), "" if len(runs) == 1 else "s"))
        ax.set_xlabel("frame")
        ax.set_ylabel("frame time (%s)" % unit)
        ax.set_title("%s\n%s" % (test, group), fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(folder, chart_file_name(test, group)), dpi=120)
        plt.close(fig)
    return len(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("baseline", help="folder with the NUnit XML result files of the baseline runs")
    p.add_argument("candidate", help="folder with the NUnit XML result files of the runs to compare")
    p.add_argument("-o", "--output", default="perf_comparison.csv", help="CSV file to write (default: perf_comparison.csv)")
    p.add_argument("--threshold", type=float, default=5.0, help="percent change of the median below which a group is 'same' (default 5)")
    p.add_argument("--charts-dir", help="folder for the frame time charts (default: the output file's name without .csv, plus _charts)")
    p.add_argument("--no-charts", action="store_true", help="do not write the frame time charts")
    args = p.parse_args()

    baseline, base_runs, base_raw = read_folder(args.baseline)
    candidate, cand_runs, cand_raw = read_folder(args.candidate)
    header, rows = cp.compare(baseline, candidate, args.threshold)
    cp.write_csv(args.output, header, rows)
    print("median of %d baseline run%s and %d candidate run%s" % (base_runs, "" if base_runs == 1 else "s", cand_runs, "" if cand_runs == 1 else "s"))
    cp.print_summary(rows, args.output, args.threshold)
    if not args.no_charts:
        folder = args.charts_dir or re.sub(r"\.csv$", "", args.output, flags=re.I) + "_charts"
        count = write_charts(base_raw, cand_raw, folder)
        if count:
            print("%d frame time chart%s in %s" % (count, "" if count == 1 else "s", folder))


if __name__ == "__main__":
    main()
