"""A trained model: its answers to recorded moments, a dry run, and trials."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import drivers
from ..check_model import run_check_model
from ..config import ConfigError
from ..controller import State
from ..episodes import GRIPPER, Episode
from ..interfaces import Array, Frame
from ..practice import with_screen_pedal
from ..recorder import DISCARD, NO, QUIT, START_STOP, YES
from ..run_model import Guide, run_model
from ..start_pose import StartPose, read_start_poses
from ..trials import Stage, Trials
from .arms import session_live
from .data import PageScreen, folder_named
from .motion import BEFORE
from .setup import Bench
from .talk import Talk, Verdict

MODEL_BEFORE = (
    "The test of the answers and a dry run with this model went well",
    "The cameras stand exactly as in the recordings, and I tested that today",
    "Only things that may be hit or dropped are on the table",
)


def answers(b: Bench, talk: Talk) -> Verdict:
    """Recorded moments are shown to the model. Its answers should be close to what was done."""
    if drivers.is_mock(b.config.model.driver):
        talk.result("Model", "skip", "practice has no trained model to ask")
        return talk.verdict("Only possible with a served model. Start one with ./vla serve NAME.")
    folder = folder_named(b.recordings, str(b.params.get("folder", "")))
    only = [int(x) for x in str(b.params.get("episodes") or "").replace(",", " ").split()]
    talk.now("Wait", f"Recorded moments go to the model at {b.config.model.address}. Nothing moves")
    curves: list[dict[str, Any]] = []

    def seen(episode: Episode, step: int, answer: Array, delay_s: float) -> None:
        n = min(len(answer), len(episode.action) - step)
        curves.append(
            {
                "episode": episode.number, "at_s": step / episode.fps,
                "t": np.arange(n) / episode.fps, "delay_ms": delay_s * 1000,
                "model": np.column_stack(
                    [np.degrees(answer[:n, :GRIPPER]), answer[:n, GRIPPER]]
                ).T,
                "recorded": episode.action[step : step + n].T,
            }
        )  # fmt: skip

    good, lines = False, []

    def show(text: str) -> None:
        lines.append(text)
        talk.say(text.strip("\n"))
        if text.startswith("WARNING"):
            talk.result("Words of the task", "warn", text.removeprefix("WARNING").strip())

    seen_model = [""]

    def known(identity: str) -> None:
        seen_model[0] = identity

    slower = int(b.params.get("slower", 1))
    good = run_check_model(b.config, folder, only, show=show, seen=seen, known=known, slower=slower)
    last = lines[-1].strip().splitlines()
    talk.result("Answers", "ok" if "NOT USABLE" not in lines[-1] else "fail", last[0])
    talk.result("Delay", "ok" if "TOO SLOW" not in lines[-1] else "fail", last[1])
    if slower > 1:
        talk.result("Counts for", "ok", f"trials that are {slower} times slower, or even slower")
    return talk.verdict("" if good else last[-1], curves=curves, model=seen_model[0], slower=slower)


BUTTONS: dict[Stage, dict[str, str]] = {
    Stage.READY: {START_STOP: "Start the model", QUIT: "Finish"},
    Stage.WAITING: {DISCARD: "Not now"},
    Stage.RUNNING: {START_STOP: "End this trial"},
    Stage.REVIEW: {YES: "Yes, it did the task", NO: "No", DISCARD: "Do not count this trial"},
}


def run(b: Bench, talk: Talk) -> Verdict:
    """The model decides, trial by trial. In a dry run the FR5 stands still."""
    dry = bool(b.params.get("dry", True))
    slower = int(b.params.get("slower", 1 if dry else 4))
    config = b.config
    if dry and b.panel is None and drivers.is_mock(config.inputs.hold.driver):
        if screen := b.params.get("screen_pedal"):
            config = with_screen_pedal(config, screen)
    if not dry and not b.motion:
        raise ConfigError("this test moves the FR5, and motion is not enabled")
    results = None if dry else folder_named(b.results, str(b.params.get("results", "")))
    starts: dict[str, StartPose] = {}
    if name := str(b.params.get("folder") or ""):
        starts = read_start_poses(folder_named(b.recordings, name), config.tasks)

    def ask(_: str) -> str:
        note = "This is practice: only the arm on the screen moves. " if b.panel else ""
        talk.choose(
            "The FR5 will move by itself, and nobody knows exactly where",
            f"{note}It moves only while you hold the pedal. Release it to stop.",
            {"go": "I checked all of this. Start"},
            checks=(*BEFORE, *MODEL_BEFORE),
        )
        return "run"

    shown: Any = None
    done: list[dict[str, Any]] = []
    asked = 0
    """How often the model said where to go."""

    def watch(s: np.void, pictures: dict[str, Frame], t: Trials, g: Guide, gripper: float) -> None:
        nonlocal shown, done, asked
        done = t.done
        asked = max(asked, g.answers)
        start = starts.get(t.task)
        waiting = t.stage in (Stage.READY, Stage.WAITING)
        near = start.compare(s["actual_deg"]) if start and waiting else ""
        braking = State(int(s["state"])) in (State.FOLLOWING, State.STOPPING)
        ended = t.stage in (Stage.READY, Stage.REVIEW)
        state = [t.stage, t.number, t.task, near == "start pose OK", bool(t.hindrance),
                 ended and braking]  # fmt: skip
        if state != shown and t.stage is not Stage.FINISHED:
            shown = state
            hand = b.how("with its pendant", "with the orange sliders")
            bring = f"Bring the FR5 to the start pose {hand}, and place the objects."
            if near == "start pose OK":
                bring = "The start pose is right. Place the objects."
            title, text = {
                Stage.READY: (f"Trial {t.number}: {t.task}", bring),
                Stage.WAITING: (
                    "Hold the pedal. The model starts with it",
                    f"Not yet: {t.hindrance} Release the pedal, and try again."
                    if t.hindrance
                    else "Release it to stop. If you hold it already, release it first.",
                ),
                Stage.RUNNING: (
                    "The model runs",
                    "The FR5 stands still. The faint arm shows where the model wants to go."
                    if dry
                    else "Release the pedal at the first surprise.",
                ),
                Stage.REVIEW: ("Did it do the task?", t.task),
            }[t.stage]
            buttons = BUTTONS[t.stage]
            if t.stage is Stage.REVIEW and t.cannot_count:
                title, text = "This trial does not count", t.cannot_count
                buttons = {DISCARD: "Go on"}
            if ended and braking and not dry:
                text = f"THE FR5 IS STILL BRAKING. {text}"
            talk.now(title, text, buttons)
        live = session_live(config, s, gripper, "model")
        if start and waiting:
            live["target"] = start.middle_deg
            live["turn"] = -start.off_deg(s["actual_deg"])
        ahead = s["target_deg"] - s["actual_deg"]
        talk.live(
            **live, stage=t.stage.value, trial=t.number, start=near, waits=g.waits,
            wants=ahead if t.running else None,
        )  # fmt: skip
        talk.pictures(pictures)

    model = ""

    def approve(identity: str) -> None:
        nonlocal model
        model = identity
        talk.result("Model", "ok", f"this one answers: {identity}")
        if not dry and b.panel is None:
            from ..gate import check

            check("trials", b.config, b.history, identity, slower=slower)

    code = run_model(
        config, results, not dry, slower, talk.stopped, talk.pressed, lambda text: None, ask,
        starts, approve, PageScreen(talk), watch,
    )  # fmt: skip
    if code:
        talk.result("Run", "fail", "it stopped by itself. The reason is in the log")
    elif dry and not asked:
        talk.result("Dry run", "skip", "the model never ran")
    elif dry:
        answer = talk.choose(
            "Did the model want to move in the direction in which the task begins?",
            "A good model asks for small steps, a few degrees, and does not jump.",
            {"yes": "Yes, in small steps", "no": "No, or it jumped", "none": "It never ran"},
        )
        if answer != "none":
            text = "small steps in the right direction" if answer == "yes" else "wrong or jumping"
            talk.result("Dry run", "ok" if answer == "yes" else "fail", text)
    if not dry:
        good = sum(t["success"] for t in done)
        text = f"{good} of {len(done)} trials did the task"
        talk.result("Trials", "ok" if done else "skip", text)
    return talk.verdict(results=results.name if results else None, model=model)
