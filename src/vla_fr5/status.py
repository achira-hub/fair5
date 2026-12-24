"""What is set up, what is only a stand-in, and what comes next. It reads files, no device."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import drivers
from .config import Config

Level = Literal["ok", "missing", "stand-in", "locked"]
WORDS: dict[Level, str] = {
    "ok": "set", "missing": "MISSING", "stand-in": "STAND-IN", "locked": "LOCKED"
}  # fmt: skip


@dataclass(frozen=True)
class Part:
    name: str
    level: Level
    text: str
    todo: str = ""
    """What to do about it."""


def parts(config: Config, settings: Path, calibration: Path) -> list[Part]:
    """`settings` and `calibration` are the files of this computer."""
    found = []
    if settings.is_file():
        found.append(Part("Settings", "ok", str(settings)))
    else:
        found.append(
            Part(
                "Settings", "missing", f"there is no {settings.name} yet",
                "Enter the addresses of your robots on the Settings page, or see "
                "docs/FIRST_CONNECTION.md",
            )
        )  # fmt: skip
    for name, arm in (("UR3", config.leader), ("FR5", config.follower)):
        if drivers.is_mock(arm.driver):
            found.append(Part(name, "stand-in", "made up", f"Set the driver of the {name}"))
        elif arm.ip is None:
            found.append(Part(name, "missing", "no address", f"Enter the address of the {name}"))
        else:
            found.append(Part(name, "ok", arm.ip))
    found.append(_libraries(config))
    done = config.mapping.calibrated
    if done:
        found.append(Part("Calibration", "ok", f"done on {done}"))
    else:
        text = f"no {calibration.name} yet"
        todo = "Do the test Calibration on the page"
        found.append(Part("Calibration", "missing", text, todo))
    if not drivers.is_mock(config.follower.driver):
        space = config.workspace
        if not space.tool_known:
            text = "the length of the tool on the FR5 is not entered"
            todo = "Enter the length of the tool and its lowest height on the Settings page"
            found.append(Part("Table", "missing", text, todo))
        elif space.enabled and space.min_tool_height_mm is not None:
            text = f"the tool stays above {space.min_tool_height_mm:g} mm"
            found.append(Part("Table", "ok", text))
        else:
            todo = "Enter the length of the tool and its lowest height on the Settings page"
            text = "nothing keeps the FR5 from driving into the table"
            found.append(Part("Table", "missing", text, todo))
    for name, camera in config.cameras.items():
        device = str(camera.options.get("device", ""))
        if drivers.is_mock(camera.driver):
            todo = "Enter it on the Settings page, or see USB cameras in docs/REFERENCE.md"
            found.append(Part(f"Camera {name}", "stand-in", "made up", todo))
        else:
            found.append(Part(f"Camera {name}", "ok", device or camera.driver))
    own = "It needs a small driver for your model, see docs/REFERENCE.md"
    for name, driver in (
        ("Pedal", config.inputs.hold.driver), ("Gripper", config.gripper.driver),
        ("Gripper input", config.inputs.gripper.driver),
    ):  # fmt: skip
        if drivers.is_mock(driver):
            found.append(Part(name, "stand-in", "made up", own))
        else:
            found.append(Part(name, "ok", driver))
    if not drivers.is_mock(config.follower.driver):
        text = "the program refuses to move the real FR5 until phase 4 is approved"
        found.append(Part("Motion", "locked", text, "Prepare it with docs/FIRST_MOTION.md"))
    return found


def _libraries(config: Config) -> Part:
    if not drivers.is_mock(config.leader.driver) and not importlib.util.find_spec("rtde_receive"):
        todo = "Give `uv sync --extra dataset --extra robots`"
        return Part("Robot software", "missing", "the UR3 library is not installed", todo)
    if drivers.is_real_fr5(config.follower.driver):
        folder = config.follower.options.get("sdk_path")
        if not folder:
            text, todo = "the folder of the FR5 SDK is not set", "Give `sim/fetch.sh VERSION`"
            return Part("Robot software", "missing", text, todo)
        if not Path(folder).is_dir():
            todo = "Give `sim/fetch.sh VERSION`, with the firmware version of your FR5"
            return Part("Robot software", "missing", f"there is no folder {folder}", todo)
    return Part("Robot software", "ok", "installed")


def next_step(found: list[Part]) -> str:
    """The first thing to do. Setting something up comes before testing it."""
    for part in found:
        if part.level == "missing":
            return part.todo
    for part in found:
        if part.level in ("stand-in", "locked"):
            return part.todo
    return "Everything is set. Record: uv run vla-fr5 record datasets/NAME --enable-motion"


def report(config: Config, settings: Path, calibration: Path) -> str:
    found = parts(config, settings, calibration)
    width = max(len(p.name) for p in found)
    lines = [f"  {p.name:<{width}}  {WORDS[p.level]:<8}  {p.text}" for p in found]
    return "\n".join(
        [
            "Robot computer", *lines, "",
            '"set" means that it is in the settings, not that it works. This command touches no '
            "device.", "", f"Next: {next_step(found)}",
            "To set up and test everything step by step, in a browser: uv run vla-fr5 web",
        ]
    )  # fmt: skip
