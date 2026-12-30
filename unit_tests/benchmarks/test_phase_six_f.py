"""Check the 6F schedule, stage sharing, profiling and control restoration."""
from types import SimpleNamespace

from tools.phase_six_f import group_plan, GAMES, DECISIONS, WIDTH
from tools.phase_six_f_worker import activate, CONTROL, NARROW
from tools.phase_six_e import partitions
from tools.phase_six_e_monitor import analyze_trace
import json


def test_full_plan():
    """Keep one width for all complete runs and isolate the import-time capacity."""
    main, small, restart = group_plan("all")
    assert [group["capacity"] for group in (main, small, restart)] == [32, 24, 32]
    assert main["probes"] == ["damage", "status"]
    assert GAMES == 98304 and DECISIONS == 5742940
    cases = [case["schedule"] for group in (main, small, restart) for case in group["cases"]]
    assert len(set(c["name"] for c in cases)) == len(cases) == 18
    assert sum(c["trace"] for c in cases) == 9
    for case in cases:
        assert WIDTH == case["width"] == 32768
        assert sum(count for _, count in partitions(GAMES, case["workers"])) == GAMES
    assert len(group_plan("6F.2")) == len(group_plan("6F.3")) == 1
    assert group_plan("6F.4")[0]["probes"] == []


def test_reuse_and_restore():
    """A status replacement cannot leak into damage or repeated controls."""
    setup, end, untouched = object(), object(), object()
    original = setup, (("damage", untouched), ("status", object())), end
    tree = SimpleNamespace(children=lambda: [SimpleNamespace(num_leaves=1)])
    executable = SimpleNamespace(flat=lambda *values: values[1:])
    session = SimpleNamespace(layouts={"status": (tree, ())}, prepare=lambda config: None,
                              compile_helper=lambda *args: executable)
    adapter = activate(session, original, "compact_lanes")
    assert adapter(1, 2, 3) == (1, 2, 3)
    assert dict(session.compiled[1])["damage"] is untouched
    assert dict(session.compiled[1])["status"] is adapter
    for name, config in (("narrow_hits", NARROW), ("repeat", CONTROL)):
        activate(session, original, name)
        assert session.case == config and session.compiled is original


def test_graph_coverage(tmp_path):
    """Include graph-linked copies and kernels without counting host time."""
    trace = tmp_path / "trace.json"
    events = [
        dict(ph="M", pid=1, name="process_name", args={"name": "/device:GPU:0"}),
        dict(ph="X", pid=2, name="cuGraphLaunch", dur=100, args=dict(cuda_graph_id=4, correlation_id=9)),
        dict(ph="X", pid=1, name="kernel", ts=0, dur=6, args=dict(correlation_id=9)),
        dict(ph="X", pid=1, name="MemcpyD2D", ts=6, dur=2, args=dict(cuda_graph_id=4)),
        dict(ph="X", pid=1, name="kernel", ts=8, dur=2),
    ]
    trace.write_text(json.dumps(events))
    graphs = analyze_trace(trace)["cuda_graphs"]
    assert graphs["duration_fraction"] == 0.8 and graphs["ids"] == 1


def test_status_confirmation_plans():
    """Keep all pairs in one compatible group and bound profiling to finalists."""
    for phase, width, workers, traces in [
        ("status-check", 65536, 1, 0), ("status-profile", 65536, 1, 2),
        ("status-check-f4", 32768, 3, 0),
    ]:
        group, = group_plan(phase)
        cases = group["cases"]
        assert group["capacity"] == 32 and not group["probes"]
        assert [c["variant"] for c in cases] == [
            "control", "compact_lanes", "compact_lanes", "control", "control", "compact_lanes"]
        assert {c["schedule"]["width"] for c in cases} == {width}
        assert {c["schedule"]["workers"] for c in cases} == {workers}
        assert sum(c["schedule"]["trace"] for c in cases) == traces
