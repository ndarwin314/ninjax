"""Check prepared GPU benchmark defaults without allocating a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_default_gpu_validation(tmp_path):
    """Run the launcher preview against current sources and verify the full suite."""
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "prepared").symlink_to(root, target_is_directory=True)
    preview = subprocess.check_output(
        ["bash", root / "tools/run_phase_six_d.sh", tmp_path, tmp_path / "results"],
        env={**os.environ, "NINJAX_PHASE6D_PYTHON": sys.executable}, text=True)
    manifest = json.loads(preview[preview.index("{"):])
    assert manifest["options"]["width"] == 65_536
    assert manifest["options"]["status_capacity"] == 16_384
    assert manifest["options"]["mode"] == "validate"
    assert manifest["compaction"]["NINJAX_SHARED_MOVE_CATALOGUE"] == "1"
    assert manifest["cases"] == [{"label": "A7-1024", "capacity": 1024}]
    assert manifest["windows"] == [{"steady_batches": None, "games": 98_304}]
