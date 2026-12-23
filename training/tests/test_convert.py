import subprocess

import pytest
from test_prepare import fingerprint

from vla_fr5_train import convert


def test_a_converter_that_destroys_its_input_cannot_reach_the_recording(
    recording, tmp_path, monkeypatch
):
    """NVIDIA's converter renames its input, and can delete it."""
    before = fingerprint(recording)
    (tmp_path / "convert_v3_to_v2.py").touch()
    monkeypatch.setattr(convert.shutil, "which", lambda name: name)

    def destructive(args, **_):
        root = next(a.split("=", 1)[1] for a in map(str, args) if a.startswith("--root="))
        assert not str(recording).startswith(root)
        for path in list(convert.Path(root).rglob("*")):
            if path.is_file():
                path.unlink()
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(convert.subprocess, "run", destructive)
    with pytest.raises(subprocess.CalledProcessError):
        convert.export_v21(recording, tmp_path / "out", tmp_path)
    assert fingerprint(recording) == before
    assert not (tmp_path / "out").exists()
