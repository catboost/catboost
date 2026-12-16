import os
import subprocess

from yatest.common import binary_path


def _rescompressor():
    suffix = ".exe" if os.name == "nt" else ""
    return binary_path("tools/rescompressor/bin/rescompressor" + suffix)


def _compress(directory, input_name, output_name):
    directory.mkdir()
    source = directory / input_name
    source.write_bytes(b"Resource payload")
    output = directory / output_name
    subprocess.run(
        [_rescompressor(), "resource.yasm", source.name, output.name],
        cwd=directory,
        check=True,
    )
    return output.read_bytes()


def test_unicode_paths(tmp_path):
    expected = _compress(tmp_path / "latin", "data.txt", "data.rodata")
    actual = _compress(
        tmp_path / "данные с пробелом",
        "вход.txt",
        "выход.rodata",
    )
    assert expected
    assert actual == expected


def test_missing_input(tmp_path):
    result = subprocess.run(
        [_rescompressor(), "resource.yasm", "missing.txt", "data.rodata"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == 1
    assert b"missing.txt" in result.stderr
    assert not (tmp_path / "data.rodata").exists()
