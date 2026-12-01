"""Host-side argument validation for the FlashMLA example runners."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("runner", ["run_prefill.py", "run_decode.py"])
@pytest.mark.parametrize("rounds", [0, -3])
def test_bench_rejects_nonpositive_rounds_before_loading_dependencies(runner, rounds, tmp_path):
    script = Path(__file__).with_name(runner)
    output = tmp_path / "results.json"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(script),
            "--reference",
            str(tmp_path),
            "--mode",
            "bench",
            "--rounds",
            str(rounds),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert "error: --rounds must be at least 1 in bench mode" in result.stderr
    assert not output.exists()
