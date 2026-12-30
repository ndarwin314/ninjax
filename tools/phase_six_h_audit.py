"""Attribute Phase 6G Perfetto operations by CPU launch, never GPU wall overlap."""
import argparse
import bisect
import collections
import csv
import gzip
import json
import math
from pathlib import Path
import re
from tools.phase_six_h_hlo import export


def events(path):
    """Stream the JAX Perfetto export without holding both traces in memory."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt") as stream:
        tail = ""
        prefix = '{"displayTimeUnit": "ns", "traceEvents": [{"ph": '
        if stream.read(len(prefix)) != prefix:
            raise ValueError('Expected Phase 6G Perfetto export')
        while block := stream.read(2_000_000):
            parts = (tail + block).split(', {"ph": ')
            tail = parts.pop()
            for part in parts:
                if '"correlation_id"' in part or 'ninjax.stage.' in part or '"pid": 1,' in part:
                    yield json.loads('{"ph": ' + part)
        if '"correlation_id"' in tail or '"pid": 1,' in tail:
            yield decoder.raw_decode('{"ph": ' + tail)[0]


def attribute(root):
    """Group GPU work using the launch thread and enclosing annotated stage."""
    path, = root.rglob("perfetto_trace.json.gz")
    spans = collections.defaultdict(list)
    launches = {}
    for e in events(path):
        if e["pid"] == 1 or e["ph"] != "X":
            continue
        if e["name"].startswith("ninjax.stage."):
            spans[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"][13:]))
        key = e.get("args", {}).get("correlation_id")
        if key is not None:
            launches[key] = e["tid"], e["ts"]
    for values in spans.values():
        values.sort()
    totals = collections.defaultdict(lambda: [0, 0.0, 0])
    for e in events(path):
        if e["pid"] != 1 or e["ph"] != "X":
            continue
        op = e["name"]
        if op != "MemcpyD2D" and "select" not in op:
            continue
        args = e.get("args", {})
        thread, ts = launches.get(args.get("correlation_id"), (None, -1))
        values = spans[thread]
        i = bisect.bisect_right(values, (ts, math.inf)) - 1
        stage = "unmatched" if thread is None else "outside"
        if i >= 0 and ts < values[i][1]:
            stage = values[i][2]
        size = 0
        if op == "MemcpyD2D":
            size = int(re.search(r"size:(\d+)", args["memcpy_details"])[1])
        key = stage, args.get("hlo_module", ""), op, size, args.get("hlo_op", "")
        row = totals[key]
        row[0] += 1
        row[1] += e["dur"] / 1000
        row[2] += size
    verify(totals, json.loads((root / "trace-summary.json").read_text()))
    return totals


def verify(totals, summary):
    """Reject incomplete decoding or double counting against independent summaries."""
    for copy in (True, False):
        rows = [v for k, v in totals.items() if (k[2] == "MemcpyD2D") == copy]
        refs = ([summary["transfers"]["D2D"]] if copy else
                [v for k, v in summary["kernels_by_name"].items() if "select" in k])
        if (sum(v[0] for v in rows) != sum(v["count"] for v in refs)
                or sum(v[2] for v in rows) != sum(v.get("bytes", 0) for v in refs)
                or not math.isclose(sum(v[1] for v in rows) * 1000,
                                    sum(v["duration_us"] for v in refs), rel_tol=1e-8)):
            raise ValueError("Trace totals disagree with Phase 6G summary")


def main():
    """Write compact, reproducible stage and operation inventories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for case in ("control", "grouped"):
        totals = attribute(args.data / "traces" / f"profile-{case}")
        with (args.output / f"{case}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("stage module op size hlo count ms bytes".split())
            for key, row in sorted(totals.items()):
                writer.writerow((*key, *row))
    export(args.data, args.output)


if __name__ == "__main__":
    main()
