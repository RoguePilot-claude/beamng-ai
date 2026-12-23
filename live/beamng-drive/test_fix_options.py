import subprocess
import sys
from pathlib import Path

import pytest

import drive

HERE = Path(__file__).parent
BASE = ["--dry-run", "--baseline", "--random-track", "1"]


@pytest.mark.parametrize("flag", ["--speed-cap", "--max-time", "--off-margin", "--train-steer-max",
                                  "--lat-g", "--brake-g"])
@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_drive_refuses(flag, bad):
    with pytest.raises(SystemExit):
        drive.parse_args(BASE + [flag, bad])


@pytest.mark.parametrize("args", [["--mass", "nan"], ["--wheelbase", "inf"], ["--window", "nan"],
                                  ["--ref-offset", "nan"]])
def test_calibrate_refuses(args):
    script = HERE.parent / "beamng-calibrate" / "calibrate.py"
    r = subprocess.run([sys.executable, "-B", str(script), "nofile.csv", *args],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "finite" in r.stderr


@pytest.mark.parametrize("flag,bad", [("--watchdog", "nan"), ("--watchdog", "9"),
                                      ("--max-speed", "nan"), ("--max-distance", "inf"),
                                      ("--max-speed", "-1")])
def test_backend_refuses(flag, bad):
    script = HERE.parent / "beamng-fallback" / "mcp_backend.py"
    r = subprocess.run([sys.executable, "-B", str(script), "roads", "--port", "1", flag, bad],
                       capture_output=True, text=True)
    assert r.returncode == 2 and flag in r.stderr
