"""Trains pi0.5 and GR00T on your recordings, and serves the result to the robot computer."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="./vla",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Once, at the beginning:\n"
        "  ./vla setup       install everything\n"
        "  ./vla download    download both models\n"
        "  ./vla info        what this computer has: GPU, queues, disk space",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = commands.add_parser("status", help="what is ready, how the training goes, what comes next")
    p.add_argument("run", nargs="?", help="show everything about this run")

    p = commands.add_parser("check", help="check a recorded dataset. Changes nothing")
    p.add_argument("dataset", type=Path)

    p = commands.add_parser("prepare", help="make a training copy for one model")
    p.add_argument("model", help="pi05, groot, or a settings file")
    p.add_argument("dataset", type=Path, help="the recording. It is only read")
    p.add_argument("out", type=Path, help="new folder for the copy")
    p.add_argument("--exclude", type=int, nargs="+", default=[], metavar="EPISODE")

    p = commands.add_parser("probe", help="measure GPU memory and speed. `train` does it by itself")
    p.add_argument("model", help="pi05, groot, or a settings file")
    p.add_argument("dataset", type=Path, help="a copy made by prepare")
    p.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16, 32])

    p = commands.add_parser(
        "train",
        help="train a model on a recording. The same command continues after an interruption",
        epilog="Any LeRobot option can follow, written as --name=value, for example --seed=1.",
    )
    p.add_argument("model", help="pi05, groot, or a settings file")
    p.add_argument("dataset", type=Path, help="the recording. It is only read")
    p.add_argument("output", type=Path, nargs="?", help=argparse.SUPPRESS)  # the older way
    p.add_argument("--name", help="name of this run (default: MODEL-RECORDING)")
    p.add_argument(
        "--exclude", type=int, nargs="+", default=[], metavar="N", help="leave out these episodes"
    )
    p.add_argument("--passes", type=float, default=8, help="passes over the data (default 8)")
    p.add_argument(
        "--checkpoints", type=int, default=10, metavar="N", help="how many to keep (default 10)"
    )

    p = commands.add_parser("evaluate", help="compare predicted with recorded actions. No robot")
    p.add_argument("run", help="pi05-cube: all its checkpoints. pi05-cube/2000: only this one")
    p.add_argument("dataset", type=Path, nargs="?", help="default: the one it was trained on")
    p.add_argument("--training-episodes", action="store_true", help="instead of the held-out ones")
    p.add_argument("--picture", type=Path, help="save a comparison of the first episode")
    p.add_argument("--device", default="cuda")

    p = commands.add_parser("serve", help="let the robot computer use a trained model")
    p.add_argument("run", help="for example pi05-cube, or pi05-cube/2000 for an earlier checkpoint")
    p.add_argument(
        "--listen",
        metavar="ADDRESS",
        help="for example tcp/127.0.0.1:7447, which every user of this computer can reach. "
        "Without it, only you can reach the model",
    )
    p.add_argument("--rtc", action="store_true", help="also offer real-time chunking")
    p.add_argument("--dataset", type=Path, help="only for a checkpoint without a robot description")
    p.add_argument("--device", default="cuda")

    p = commands.add_parser("selftest", help="test everything on a new GPU, with practice data")
    p.add_argument("model", help="pi05 or groot")
    p.add_argument("out", type=Path, nargs="?", help="folder for the report (selftest/MODEL)")

    p = commands.add_parser("export-v21", help="copy in the older format for NVIDIA's own code")
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--converter", type=Path, required=True)

    args, extra = parser.parse_known_args(argv)
    if args.command is None:
        args.command, args.run = "status", None
    if extra and args.command not in ("probe", "train", "selftest"):
        parser.error(f"unknown arguments: {' '.join(extra)}")
    # Before LeRobot is loaded, because the libraries look at this only once. No usage reports, and
    # models are read from disk: many GPU nodes have no internet.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return _run(args, extra)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, extra: list[str]) -> int:
    # Imported here because LeRobot takes seconds to load.
    from .places import RUNS, find_checkpoint, find_config

    # `./vla` uses this before it puts a job in a queue, so that a mistake shows at once.
    only_check = bool(os.environ.get("VLA_ONLY_CHECK"))
    if args.command == "status":
        from .status import status

        print(status(args.run))
        return 0
    import logging

    import av.logging

    av.logging.set_libav_level(av.logging.ERROR)  # or it writes a page about every video
    logging.getLogger("lerobot.utils.import_utils").setLevel(logging.ERROR)  # no FFmpeg: harmless
    if args.command == "check":
        from .checks import check_dataset

        report = check_dataset(args.dataset)
        print(report)
        return 1 if report.errors else 0
    if args.command == "prepare":
        from .prepare import prepare
        from .train import load_settings

        config = find_config(args.model)
        report = prepare(load_settings(config), args.dataset, args.out, args.exclude)
        print(report)
        if report.errors:
            return 1
        print(f"Saved {args.out}. Next: ./vla train {args.model} {args.out} --name NAME")
        return 0
    if args.command == "probe":
        from .probe import probe

        config = find_config(args.model)
        return 0 if only_check or probe(config, args.dataset, args.batches, extra) else 1
    if args.command == "train":
        from .train import start

        config = find_config(args.model)
        name = args.name or f"{config.stem}-{args.dataset.resolve().name}"
        output = args.output or RUNS / name
        return start(
            config, args.dataset, output, args.passes, extra, args.exclude, args.checkpoints,
            only_check,
        )  # fmt: skip
    if args.command == "evaluate":
        return _evaluate(args, only_check)
    if args.command == "serve":
        model = find_checkpoint(args.run)
        if only_check:
            return 0
        from .serve import serve

        return serve(model, args.listen, args.device, args.rtc, args.dataset)
    if args.command == "selftest":
        config = find_config(args.model)
        from .selftest import selftest
        from .train import check_model, load_settings, with_options

        if only_check:
            check_model(with_options(load_settings(config), extra))
            return 0
        return selftest(config, args.out or Path("selftest") / config.stem, extra)
    from .convert import export_v21

    export_v21(args.dataset, args.out, args.converter)
    print(f"Saved {args.out}")
    return 0


def _evaluate(args: argparse.Namespace, only_check: bool) -> int:
    from .places import checkpoints, find_checkpoint, find_run

    whole_run = None
    try:
        whole_run = find_run(args.run)
    except FileNotFoundError:
        pass
    if whole_run and checkpoints(whole_run) and not args.training_episodes and not args.picture:
        if only_check:
            return 0
        from .evaluate import evaluate_run

        evaluate_run(whole_run, args.dataset, args.device)
        return 0
    model = find_checkpoint(args.run)
    if only_check:
        return 0
    from .evaluate import dataset_of, evaluate, save_picture

    dataset = args.dataset or dataset_of(model)
    score = evaluate(model, dataset, args.training_episodes, args.device)
    print(score)
    if args.picture:
        save_picture(score, args.picture)
    return 0


if __name__ == "__main__":
    sys.exit(main())
