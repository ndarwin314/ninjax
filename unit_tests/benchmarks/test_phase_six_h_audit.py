"""Phase 6H launch correlation and HLO disambiguation."""
import csv
import gzip
import io
import json

import pytest

from tools.phase_six_h_audit import attribute, verify
from tools.phase_six_h_hlo import join


def test_delayed_gpu_work_uses_launch_thread(tmp_path):
    """A GPU copy can start long after the matching CPU annotation ends."""
    events = [
        dict(ph="M", pid=1, name="process_name"),
        dict(ph="X", pid=701, tid=5, ts=0, dur=5, name="ninjax.stage.damage"),
        dict(ph="X", pid=701, tid=6, ts=0, dur=5, name="ninjax.stage.finish"),
        dict(ph="X", pid=701, tid=5, ts=2, dur=1, name="launch", args=dict(correlation_id="7")),
        dict(ph="X", pid=1, ts=20, dur=3, name="MemcpyD2D",
             args=dict(correlation_id="7", memcpy_details="size:48")),
        dict(ph="X", pid=1, ts=30, dur=6, name="select_fusion", args={}),
    ]
    with gzip.open(tmp_path / "perfetto_trace.json.gz", "wt") as stream:
        json.dump(dict(displayTimeUnit="ns", traceEvents=events), stream)
    summary = dict(transfers=dict(D2D=dict(count=1, bytes=48, duration_us=3)),
                   kernels_by_name=dict(select_fusion=dict(count=1, duration_us=6)))
    (tmp_path / "trace-summary.json").write_text(json.dumps(summary))
    result = attribute(tmp_path)
    assert result["damage", "", "MemcpyD2D", 48, ""] == [1, .003, 48]
    assert result["unmatched", "", "select_fusion", 0, ""] == [1, .006, 0]
    summary["transfers"]["D2D"]["bytes"] += 1
    with pytest.raises(ValueError):
        verify(result, summary)


def test_join_preserves_program_ambiguity():
    """Use numeric build order and require a complete set of kernel names."""
    rows = [dict(size="0", op=k, stage="damage", module="jit", ms="1") for k in ("a", "b")]
    kernels = dict.fromkeys(("a", "b"), (4, "65536x32x6", "emit"))
    stream = io.StringIO()
    join({"jit(10)": kernels, "jit(2)": kernels, "jit(1)": {"a": ()}}, rows, csv.writer(stream))
    assert stream.getvalue().count("jit(2)|jit(10)") == 2
