"""What `evaluate` found, kept beside the checkpoints so that `status` can show it."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PICTURE = "new-episode.png"
SCORES = "scores.json"
UNSEEN = "unseen-episodes.json"


def keep_score(run: Path, step: int, score: Any) -> None:
    kept = read_scores(run)
    kept[str(step)] = {
        "joint_deg": round(score.joint_deg, 3),
        "still_deg": round(score.still_deg, 3),
        "gripper": round(score.gripper, 4),
    }
    (run / SCORES).write_text(json.dumps(kept, indent=2) + "\n")


def read_scores(run: Path) -> dict[str, dict[str, float]]:
    return json.loads((run / SCORES).read_text()) if (run / SCORES).is_file() else {}


def keep_unseen(run: Path, held_out: Iterable[int], excluded: Iterable[int], total: int) -> None:
    """The held-out episodes, in the numbers of the recording. A copy without some episodes counts
    differently."""
    left_out = set(excluded)
    original = [n for n in range(total + len(left_out)) if n not in left_out]
    (run / UNSEEN).write_text(json.dumps([original[n] for n in held_out]) + "\n")


def read_unseen(run: Path) -> list[int]:
    return json.loads((run / UNSEEN).read_text()) if (run / UNSEEN).is_file() else []
