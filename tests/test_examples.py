import shutil
import subprocess
import sys
from pathlib import Path

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_end_to_end_example(tmp_path):
    work = tmp_path / "end_to_end"
    shutil.copytree(EXAMPLES / "end_to_end", work, ignore=shutil.ignore_patterns("data", ".caketool", "out"))
    out = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "promoted to @prod: True" in out.stdout
    assert "reproduced identically: True" in out.stdout
