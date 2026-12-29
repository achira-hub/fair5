"""UR3 to FR5 teleoperation, recording, checks of what was recorded, and trained models."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from . import drivers, gate, process, status
from .bench.history import HISTORY, History
from .calibrate import CalibrationError, run_calibrate
from .check import run_check
from .config import CALIBRATION, LOCAL, Config, ConfigError, load_config
from .controller import Reason, State
from .drivers import with_mocks
from .episodes import load
from .interfaces import DriverError
from .mapping import JointLimits
from .messages import explain
from .motion_log import MotionLog
from .replay import ReplayError, run_replay
from .results import report
from .session import TeleopSession
from .store import StoreError
from .trials import TrialError
from .validate import run_validate


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", metavar="FILE", help="your settings (default: config/local.yaml)"
    )
    common.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="change one setting, for example leader.ip=192.168.1.10 (can be repeated)",
    )
    common.add_argument("--mock", action="store_true", help="replace all hardware with mocks")

    parser = argparse.ArgumentParser(prog="vla-fr5", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("config", parents=[common], help="check and print the settings in use")
    check = commands.add_parser(
        "check", parents=[common], help="test all connections. Nothing moves"
    )
    check.add_argument("--seconds", type=float, default=5.0, help="how long to measure (default 5)")
    calibrate = commands.add_parser(
        "calibrate", parents=[common], help="find sign and offset from two poses. Nothing moves"
    )
    calibrate.add_argument(
        "--exact",
        action="store_true",
        help="the two bases look in different directions: do not round the offset of joint 1",
    )
    teleop = commands.add_parser("teleop", parents=[common], help="follow without recording")
    teleop.add_argument(
        "--enable-motion",
        action="store_true",
        help="let the real FR5 move. Without this it is a dry run",
    )
    teleop.add_argument(
        "--joints",
        type=int,
        nargs="+",
        metavar="N",
        help="only these joints follow, for example --joints 6. The others hold still",
    )
    teleop.add_argument("--duration", type=float, metavar="S", help="stop after S seconds")
    record = commands.add_parser("record", parents=[common], help="follow and record episodes")
    record.add_argument(
        "folder", type=Path, help="the dataset. Created if it is new, continued if it exists"
    )
    record.add_argument("--enable-motion", action="store_true", help="let the real FR5 move")
    record.add_argument(
        "--keep-failures",
        action="store_true",
        help="save failed episodes too, in a separate dataset beside this one",
    )
    validate = commands.add_parser(
        "validate", help="find bad episodes, and plot state against action. Nothing moves"
    )
    validate.add_argument("folder", type=Path, help="the dataset. It is not changed")
    validate.add_argument(
        "--episodes", type=int, nargs="+", default=[], metavar="N", help="only these episodes"
    )
    validate.add_argument("--no-plots", action="store_true", help="only the report, faster")
    replay = commands.add_parser(
        "replay", parents=[common], help="repeat a recorded episode on the FR5, slowly"
    )
    replay.add_argument("folder", type=Path, help="the dataset")
    replay.add_argument("episode", type=int, help="the number of the episode, from 0")
    replay.add_argument(
        "--speed", type=float, default=0.5, help="0.05 to 1, where 1 is as recorded (default 0.5)"
    )
    replay.add_argument(
        "--enable-motion",
        action="store_true",
        help="let the real FR5 move. Without this it is a dry run",
    )
    run = commands.add_parser(
        "run", parents=[common], help="let a trained model move the FR5, trial by trial"
    )
    run.add_argument(
        "folder", type=Path, nargs="?", help="where the results go. Use a new one for each model"
    )
    run.add_argument(
        "--slower",
        type=int,
        default=1,
        metavar="N",
        help="N times slower than in the recordings, 1 to 10 (default 1)",
    )
    run.add_argument(
        "--enable-motion",
        action="store_true",
        help="let the real FR5 move. Without this it is a dry run",
    )
    run.add_argument(
        "--recording",
        type=Path,
        metavar="DATASET",
        help="show the start pose of these episodes, and check the words of your tasks",
    )
    results = commands.add_parser("results", help="compare the trials of models. Nothing moves")
    results.add_argument("folders", type=Path, nargs="+", metavar="FOLDER")
    check_model = commands.add_parser(
        "check-model",
        parents=[common],
        help="show recorded moments to a served model, and measure its delay. Nothing moves",
    )
    check_model.add_argument("folder", type=Path, help="a dataset. It is not changed")
    check_model.add_argument(
        "--episodes", type=int, nargs="+", default=[], metavar="N", help="only these episodes"
    )
    check_model.add_argument(
        "--slower", type=int, default=1, metavar="N", help="as in the trials later (see run)"
    )
    commands.add_parser(
        "status", parents=[common], help="what is set up, and what comes next. Touches no device"
    )
    web = commands.add_parser(
        "web", parents=[common], help="the page for setting up, testing, recording and models"
    )
    web.add_argument(
        "--enable-motion", action="store_true", help="also allow the tests that move the FR5"
    )
    web.add_argument("--port", type=int, default=8010, help="default 8010")
    web.add_argument("--no-browser", action="store_true", help="only show the address")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:] or ["status"])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.command == "validate":
            need_lerobot()
            return 0 if run_validate(args.folder, args.episodes, not args.no_plots) else 1
        if args.command == "results":
            print(report(args.folders))
            return 0
        if args.command == "web":
            return start_web(args)
        if args.command == "teleop" and args.joints:
            args.set.append(f"motion.joints={args.joints}")
        used = None if args.mock or args.command == "calibrate" else CALIBRATION
        if args.config is None and not args.mock and LOCAL.is_file():
            args.config = LOCAL
            print(f"Settings: {LOCAL}", file=sys.stderr)
        config = load_config(args.config, args.set, used)
        if args.mock:
            config = with_mocks(config)
        if args.command == "config":
            print(yaml.safe_dump(config.to_dict(), sort_keys=False), end="")
            return 0
        if args.command == "status":
            print(status.report(config, Path(args.config or LOCAL), CALIBRATION))
            return 0
        if args.command == "check":
            return 0 if run_check(config, args.seconds) else 1
        if args.command == "calibrate":
            return 0 if run_calibrate(config, CALIBRATION, args.exact) else 1
        if args.command == "record":
            return start_record(config, args)
        if args.command == "run":
            return start_run(config, args)
        if args.command == "check-model":
            if not 1 <= args.slower <= 10:
                raise ConfigError("--slower must be from 1 to 10")
            need_lerobot()
            from .check_model import run_check_model

            return (
                0 if run_check_model(config, args.folder, args.episodes, slower=args.slower) else 1
            )
        if args.command == "replay":
            return start_replay(config, args)
        return run_teleop(config, args.enable_motion, args.duration)
    except KeyboardInterrupt:  # `teleop` handles Ctrl+C itself
        print("\nStopped. Nothing was saved.", file=sys.stderr)
        return 1
    except (CalibrationError, DriverError, ReplayError, StoreError, TrialError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    except ConfigError as e:
        print(f"Settings error: {e}", file=sys.stderr)
        return 2


class StopRequest:
    """Becomes true on Ctrl+C, on Ctrl+Z, on `kill`, and when the terminal is closed.

    By default these raise an exception at whatever line is running. If that is the instant between
    the end of start-up and the start of the `with` block, the clean-up is skipped and the UR3 stays
    in freedrive. Setting a flag has no such gap, and a second Ctrl+C cannot cut the clean-up short.

    The FR5 is told at once and directly. This program may be waiting for its terminal, and would
    not get to the line that looks at the flag.
    """

    def __init__(self) -> None:
        self._requested = False
        numbers = (signal.SIGINT, signal.SIGTSTP, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
        for number in numbers:
            signal.signal(number, self._request)

    def _request(self, *_: object) -> None:
        self._requested = True
        process.stop_all()

    def __bool__(self) -> bool:
        return self._requested


def open_gate(
    name: str, config: Config, motion: bool, model: str | None = None, slower: int = 1
) -> None:
    """Everything that must be true before a real FR5 may move, or a real UR3 becomes loose. See
    gate.py."""
    if motion:
        gate.check(name, config, History(HISTORY), model, slower=slower)
    elif name in gate.STEERED and not drivers.is_mock(config.leader.freedrive_driver):
        gate.check_loose(config, History(HISTORY))


def ask_first(word: str, config: Config, motion: bool) -> None:
    """The checklist before real motion, or only the warning about the loose UR3."""
    if motion and not drivers.is_mock(config.follower.driver):
        gate.confirm(word)
        gate.check(word, config, History(HISTORY))  # again: the list may have stayed open for long
    else:
        if (parts := drivers.stand_ins(config)) and not drivers.is_mock(config.leader.driver):
            print(f"ONLY MADE UP in your settings: {', '.join(parts)}. Everything else is real.")
        if motion:
            gate.mind_the_gripper(config)
        gate.hold_the_ur3(config)


def start_record(config: Config, args: argparse.Namespace) -> int:
    real = [
        name
        for name, driver in (("FR5", config.follower.driver), ("gripper", config.gripper.driver))
        if not drivers.is_mock(driver)
    ]
    if real and not args.enable_motion:
        raise ConfigError(
            f"record needs --enable-motion, because it moves the {' and the '.join(real)}. A dry "
            "run has no real motion to save. Practise with `teleop`, or try `record --mock`."
        )
    open_gate("record", config, args.enable_motion)
    need_lerobot()
    from .record import check_setup, run_record

    check_setup(config)
    ask_first("record", config, args.enable_motion)
    return run_record(config, args.folder, args.keep_failures, StopRequest().__bool__)


def start_replay(config: Config, args: argparse.Namespace) -> int:
    open_gate("replay", config, args.enable_motion)
    motion = args.enable_motion or args.mock
    if motion and not sys.stdin.isatty():
        raise ConfigError("replay asks you to confirm. Start it directly in a terminal.")
    need_lerobot()
    return run_replay(
        config, load(args.folder), args.episode, args.speed, motion, StopRequest,
        still_allowed=lambda: open_gate("replay", config, args.enable_motion),
    )  # fmt: skip


def start_run(config: Config, args: argparse.Namespace) -> int:
    if args.enable_motion:  # the model is only known once it answers
        drivers.check_motion_lock(config, True)
    if not 1 <= args.slower <= 10:
        raise ConfigError("--slower must be from 1 to 10")
    motion = args.enable_motion or args.mock
    if not sys.stdin.isatty():
        raise ConfigError("run is controlled with keys. Start it directly in a terminal.")
    if drivers.is_lerobot(config.model.driver) or args.recording:
        need_lerobot()
    from .run_model import run_model

    return run_model(
        config,
        args.folder,
        motion,
        args.slower,
        StopRequest().__bool__,
        recording=args.recording,
        approve=lambda model: open_gate("trials", config, args.enable_motion, model, args.slower),
    )


def start_web(args: argparse.Namespace) -> int:
    need_lerobot()
    from .web.server import Page, run_web

    file = Path(args.config) if args.config else None
    if file and not file.is_file():
        raise ConfigError(f"config file not found: {file}")
    page = Page(
        args.mock, args.enable_motion, file, tuple(args.set), local=LOCAL, calibration=CALIBRATION
    )
    return run_web(page, args.port, StopRequest().__bool__, not args.no_browser)


def need_lerobot() -> None:
    if importlib.util.find_spec("lerobot") is None:
        raise ConfigError("LeRobot is not installed. Run: uv sync --extra dataset --extra robots")


def run_teleop(config: Config, enable_motion: bool, duration_s: float | None) -> int:
    open_gate("follow", config, enable_motion)
    limits = JointLimits.from_config(config.limits)
    print("REAL MOTION ENABLED." if enable_motion else "Dry run: the FR5 will not move.")
    m = config.mapping
    print(f"Mapping: sign {m.sign}, offset {m.offset_deg}, calibrated: {m.calibrated or 'never'}")
    if not config.motion.all_joints:
        names = ", ".join(f"J{j}" for j in config.motion.joints)
        print(f"ONLY {names} CAN FOLLOW. The other FR5 joints hold still.")
    print("Press Ctrl+C to stop.")
    ask_first("follow", config, enable_motion)
    stop = StopRequest()
    code = 0
    with TeleopSession(config, enable_motion) as session:
        log = MotionLog(config, session.control.details.get("generation", ""))
        began = time.monotonic()
        shown = Reason.NONE
        last = None
        while not stop and (duration_s is None or time.monotonic() - began < duration_s):
            if problem := session.problem():
                print(f"\nStopped: {problem}", file=sys.stderr)
                code = 1
                break
            now = session.control.snapshot()
            if now is not None:
                log.add(now)
            if now is not None and (last is None or now["t"] - last["t"] >= 0.1):
                reason = Reason(int(now["reason"]))
                if reason is not shown and reason is not Reason.NONE:
                    text = explain(
                        reason,
                        now["target_deg"],
                        now["follower_deg"],
                        limits,
                        config.safety.align_tolerance_deg,
                    )
                    print(f"\n{text}")
                shown = reason
                print(f"\r{status_line(now, last)}  gripper {session.gripper.state:.2f}", end="")
                sys.stdout.flush()
                last = now
            time.sleep(0.01)
        print()
    if enable_motion:
        print(log.report())
    return code


def status_line(now: np.void, last: np.void | None) -> str:
    error = now["target_deg"] - now["follower_deg"]
    worst = int(np.argmax(np.abs(error)))
    rate = 0.0
    if last is not None and now["t"] > last["t"]:
        rate = (now["cycle"] - last["cycle"]) / (now["t"] - last["t"])
    return (
        f"{State(int(now['state'])).name:<9} hold {'yes' if now['hold'] else 'no ':<3} "
        f"largest gap J{worst + 1} {error[worst]:+6.2f} deg  "
        f"{rate:5.1f} Hz  late cycles {now['missed']}"
    )
