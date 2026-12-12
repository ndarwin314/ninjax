"""Report the device kernels immediately preceding staged ROCm predicate reads."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
from pathlib import Path


def read_trace(directory, kind):
    """Stream the single expected trace domain in one native capture."""
    paths = tuple(directory.rglob(f"*_{kind}_trace.csv"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one {kind} trace in {directory}, found {len(paths)}")
    with paths[0].open(newline="") as stream:
        yield from csv.DictReader(stream)


def bounds(row):
    """Return a ROCm trace interval in nanoseconds."""
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def summarize(directory, variant, stage):
    """Match each read to its correlated copy and preceding same-stream kernel."""
    markers = tuple(read_trace(directory, "marker_api"))
    window, = [bounds(row) for row in markers
               if row["Function"] == f"ninjax.warmed_invocation.{variant}"]
    start, end = window
    passes = sorted(bounds(row) for row in markers if row["Function"] == f"ninjax.stage.{stage}"
                    and start <= bounds(row)[0] < end)
    if not passes:
        raise ValueError(f"No {stage} stage in {variant}")
    streams = {}
    for row in read_trace(directory, "kernel"):
        at, _ = bounds(row)
        if start <= at < end:
            streams.setdefault((row["Agent_Id"], row["Stream_Id"]), []).append(row)
    by_correlation = {}
    for ordered in streams.values():
        ordered.sort(key=lambda row: bounds(row)[0])
        for index, row in enumerate(ordered):
            preceding = ordered[index - 1]["Kernel_Name"] if index else None
            by_correlation[row["Correlation_Id"]] = (row["Kernel_Name"], preceding)

    try:
        apis = [row for row in read_trace(directory, "hip_runtime_api")
                if start <= bounds(row)[0] < end]
    except FileNotFoundError:
        apis = [row for row in read_trace(directory, "hip_api")
                if start <= bounds(row)[0] < end]
    ends = [end for _, end in passes]
    results = [Counter() for _ in passes]
    for call in apis:
        if call["Function"] not in ("hipMemcpyDtoH", "hipMemcpyDtoHAsync"):
            continue
        timestamp = bounds(call)[0]
        index = bisect_left(ends, timestamp)
        if index == len(passes) or timestamp < passes[index][0]:
            continue
        copy, preceding = by_correlation.get(call["Correlation_Id"], (None, None))
        results[index][preceding if copy and preceding else "unattributed"] += 1
    return results


def main():
    """Print predecessor counts separately for each stage occurrence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("variant", help="Warmed window name such as mixed.combined")
    parser.add_argument("stage")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.variant, args.stage), indent=2))


if __name__ == "__main__":
    main()
