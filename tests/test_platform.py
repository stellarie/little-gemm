import sys

import pytest

import little_gemm as ig

LINUX_NAME = "liblittle_gemm.so"
WIN32_NAME = "little_gemm.dll"


def write_cpuinfo(path, flags):
    path.write_text(f"processor\t: 0\nflags\t\t: {flags}\n")
    return path


def fail_if_called(*args):
    raise AssertionError("the wrong platform source ran")


@pytest.mark.parametrize(
    "platform, name", [("linux", LINUX_NAME), ("win32", WIN32_NAME)]
)
def test_library_name_follows_the_platform(monkeypatch, platform, name):
    monkeypatch.setattr(sys, "platform", platform)
    assert ig._build_target()[0] == name


def test_win32_searches_the_release_directory_too(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    _, build_dirs, command = ig._build_target()
    assert [d.name for d in build_dirs] == ["build", "Release"]
    assert "-G Ninja" in command


def test_linux_searches_only_the_build_directory(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    _, build_dirs, command = ig._build_target()
    assert [d.name for d in build_dirs] == ["build"]
    assert "Ninja" not in command


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_find_lib_reports_the_platform_library_name(monkeypatch, tmp_path, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("LITTLE_GEMM_LIB", raising=False)
    monkeypatch.setattr(ig, "ROOT", tmp_path)
    build = tmp_path / "build"
    build.mkdir()
    (build / (WIN32_NAME if platform == "linux" else LINUX_NAME)).write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        ig._find_lib()
    wanted = build / (LINUX_NAME if platform == "linux" else WIN32_NAME)
    wanted.write_bytes(b"")
    assert ig._find_lib() == wanted


def test_win32_asks_the_os_for_avx2_and_ignores_proc(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ig, "CPUINFO", write_cpuinfo(tmp_path / "cpuinfo", "sse2"))
    asked = []
    monkeypatch.setattr(ig, "_win32_feature_present", lambda f: asked.append(f) or True)
    assert ig.missing_cpu_flags() == []
    assert asked == [40]


def test_win32_names_avx2_when_the_os_reports_none(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        ig, "CPUINFO", write_cpuinfo(tmp_path / "cpuinfo", "avx2 fma f16c")
    )
    monkeypatch.setattr(ig, "_win32_feature_present", lambda f: False)
    assert ig.missing_cpu_flags() == ["avx2"]
    with pytest.raises(ImportError, match="avx2"):
        ig.check_cpu_flags()


def test_linux_reads_cpuinfo_and_never_asks_the_os(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ig, "_win32_feature_present", fail_if_called)
    monkeypatch.setattr(ig, "CPUINFO", write_cpuinfo(tmp_path / "ok", "avx2 fma f16c"))
    assert ig.missing_cpu_flags() == []
    monkeypatch.setattr(ig, "CPUINFO", write_cpuinfo(tmp_path / "bad", "avx2"))
    assert ig.missing_cpu_flags() == ["fma", "f16c"]


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_explicit_cpuinfo_path_is_read_on_every_platform(monkeypatch, tmp_path, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(ig, "_win32_feature_present", fail_if_called)
    path = write_cpuinfo(tmp_path / "cpuinfo", "sse2 avx")
    assert ig.missing_cpu_flags(path) == ["avx2", "fma", "f16c"]
