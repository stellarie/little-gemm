import subprocess
import sys
from pathlib import Path

import pytest

import little_gemm as ig

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"


def write_cpuinfo(path, flags):
    path.write_text(f"processor\t: 0\nmodel name\t: fake\nflags\t\t: {flags}\n")
    return path


def test_real_cpuinfo_passes():
    assert ig.missing_cpu_flags() == []
    ig.check_cpu_flags()


def test_all_flags_present_passes(tmp_path):
    path = write_cpuinfo(tmp_path / "cpuinfo", "sse2 avx avx2 fma f16c")
    ig.check_cpu_flags(path)


def test_missing_flag_raises_import_error_naming_it(tmp_path):
    path = write_cpuinfo(tmp_path / "cpuinfo", "sse2 avx fma")
    assert ig.missing_cpu_flags(path) == ["avx2", "f16c"]
    with pytest.raises(ImportError) as exc:
        ig.check_cpu_flags(path)
    message = str(exc.value)
    assert "avx2" in message and "f16c" in message


def test_flags_match_whole_words_only(tmp_path):
    # Substring matches would accept avx2_foo, xfma and f16c_foo.
    path = write_cpuinfo(tmp_path / "cpuinfo", "avx2_foo xfma f16c_foo")
    assert ig.missing_cpu_flags(path) == ["avx2", "fma", "f16c"]


def test_file_without_flags_line_reports_every_flag(tmp_path):
    path = tmp_path / "cpuinfo"
    path.write_text("processor\t: 0\nFeatures\t: fp asimd\n")
    assert ig.missing_cpu_flags(path) == ["avx2", "fma", "f16c"]


@pytest.mark.skipif(sys.platform == "win32", reason="reads /proc/cpuinfo")
def test_import_runs_the_check_before_loading_the_library(tmp_path):
    fake = write_cpuinfo(tmp_path / "cpuinfo", "sse2 fma f16c")
    child = (
        "import builtins, sys\n"
        "real_open = builtins.open\n"
        f"def fake_open(f, *a, **k):\n"
        f"    return real_open({str(fake)!r} if str(f) == '/proc/cpuinfo' else f, *a, **k)\n"
        "builtins.open = fake_open\n"
        f"sys.path.insert(0, {str(PYTHON_DIR)!r})\n"
        "try:\n"
        "    import little_gemm\n"
        "except ImportError as e:\n"
        "    print('IMPORT_ERROR', e)\n"
        "else:\n"
        "    print('LOADED')\n"
    )
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("IMPORT_ERROR"), r.stdout
    assert "avx2" in r.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="uses kernel32")
def test_import_runs_the_win32_check_before_loading_the_library():
    child = (
        "import sys\n"
        "import ctypes\n"
        "import numpy\n"
        "class Kernel32:\n"
        "    @staticmethod\n"
        "    def IsProcessorFeaturePresent(feature):\n"
        "        return 0\n"
        "ctypes.WinDLL = lambda *a, **k: Kernel32()\n"
        f"sys.path.insert(0, {str(PYTHON_DIR)!r})\n"
        "try:\n"
        "    import little_gemm\n"
        "except ImportError as e:\n"
        "    print('IMPORT_ERROR', e)\n"
        "else:\n"
        "    print('LOADED')\n"
    )
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("IMPORT_ERROR"), r.stdout
    assert "avx2" in r.stdout
