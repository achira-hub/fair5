"""Makes a copy in the older v2.1 format, for NVIDIA's and openpi's own training code.

NVIDIA's converter renames the folder it is given, and one of its options deletes it. So it only
ever sees a copy.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import av
import pandas as pd

from .checks import GRIPPER, check_dataset
from .prepare import copy_dataset


def export_v21(source: Path, out: Path, converter: Path) -> None:
    """`converter` is the folder scripts/lerobot_conversion of NVIDIA's Isaac-GR00T."""
    script = converter / "convert_v3_to_v2.py"
    if not script.is_file():
        raise FileNotFoundError(f"{script} not found")
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("the converter needs the program ffmpeg")
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new folder")
    if errors := check_dataset(source).errors:
        raise ValueError("; ".join(errors))

    work = out.with_name(f".{out.name}.unfinished")
    shutil.rmtree(work, ignore_errors=True)
    copy_dataset(source, work / "data")
    subprocess.run(
        ["uv", "run", "--project", converter, "python", script, "--repo-id=data", f"--root={work}"],
        check=True,
    )
    result = work / "data"
    cameras = _check_frames(result)
    _write_modality(result, cameras)
    result.rename(out)
    shutil.rmtree(work)


def _check_frames(root: Path) -> list[str]:
    """Every recorded step must still have its picture. Returns the camera names."""
    cameras = sorted(p.name for p in root.glob("videos/*/*"))
    tables = sorted(root.glob("data/*/episode_*.parquet"))
    if not tables or not cameras:
        raise RuntimeError("the converter made no episodes")
    for table in tables:
        steps = len(pd.read_parquet(table, columns=["frame_index"]))
        for camera in cameras:
            path = root / "videos" / table.parent.name / camera / f"{table.stem}.mp4"
            with av.open(str(path)) as video:
                frames = sum(1 for _ in video.decode(video=0))
            if frames < steps:
                raise RuntimeError(f"{path} has {frames} pictures for {steps} steps")
    return cameras


def _write_modality(root: Path, cameras: list[str]) -> None:
    parts = {
        "single_arm": {"start": 0, "end": GRIPPER},
        "gripper": {"start": GRIPPER, "end": GRIPPER + 1},
    }
    modality = {
        "state": parts,
        "action": parts,
        "video": {c.rsplit(".", 1)[-1]: {"original_key": c} for c in cameras},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    (root / "meta" / "modality.json").write_text(json.dumps(modality, indent=2) + "\n")
