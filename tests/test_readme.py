from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent.parent
PYTHON = ROOT / ".venv" / "bin" / "python"


def test_readme_cli_block_up_to_date() -> None:
    python = str(PYTHON) if PYTHON.exists() else sys.executable
    result = subprocess.run(
        [python, str(ROOT / "scripts" / "update_readme.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
