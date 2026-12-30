"""Screen action-based grouping using saved continuous-battle traces.

The screen counts padded group slots and action-path exposure. It does not
measure sorting, state movement, compilation, or GPU execution costs.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def action_class(action):
    """Classify an encoded action into the observed execution categories."""
    if action < 5:
        return "move"
    if action == 5:
        return "continue"
    if 8 <= action < 14:
        return "switch"
    if action == 14:
        return "wait"
    return "other"


def screen(trace, chunk_size):
    """Estimate padded slots and category exposure for each trace batch."""
    totals = {"active": 0, "ungrouped_slots": 0, "grouped_slots": 0,
              "ungrouped_path_slots": 0, "grouped_path_slots": 0}
    counts = {}
    for batch in trace:
        actions = batch[batch[:, 0] != 0, 3:5]
        groups = {}
        for pair in actions:
            signature = tuple(action_class(int(value)) for value in pair)
            groups[signature] = groups.get(signature, 0) + 1
        totals["active"] += len(actions)
        if not len(actions):
            continue
        categories = set(category for signature in groups for category in signature)
        baseline_slots = math.ceil(len(actions) / chunk_size) * chunk_size
        totals["ungrouped_slots"] += baseline_slots
        totals["ungrouped_path_slots"] += baseline_slots * len(categories)
        for signature, count in groups.items():
            slots = math.ceil(count / chunk_size) * chunk_size
            totals["grouped_slots"] += slots
            totals["grouped_path_slots"] += slots * len(set(signature))
            key = "/".join(signature)
            counts[key] = counts.get(key, 0) + count
    return {"chunk_size": chunk_size, **totals, "signatures": counts}


def main():
    """Write the screening results for the requested group widths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if any(size <= 0 for size in options.chunk_sizes):
        parser.error("chunk sizes must be positive")
    with np.load(options.trace) as data:
        trace = data["trace"]
    if trace.ndim != 3 or trace.shape[2] < 5:
        parser.error("expected a refill trace with shape (batches, lanes, fields)")
    result = {"source": str(options.trace), "method": "action category screen; path slots are a proxy, not timing", "results": [screen(trace, size) for size in options.chunk_sizes]}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
