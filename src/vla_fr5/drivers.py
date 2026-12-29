"""Turns the driver names in the config into objects."""

from __future__ import annotations

import dataclasses
import importlib
from typing import Any

from .config import Config, ConfigError
from .dry_run import DryRunFollower, DryRunGripper
from .interfaces import Axis, Button, Camera, Device, Follower, Freedrive, Gripper, Leader, Model

_BUILT_IN: dict[type[Device], dict[str, str]] = {
    Leader: {"mock": "vla_fr5.mocks:MockLeader", "ur3_rtde": "vla_fr5.ur3:Ur3Leader"},
    Freedrive: {"mock": "vla_fr5.mocks:MockFreedrive", "ur3_rtde": "vla_fr5.ur3:Ur3Freedrive"},
    Follower: {"mock": "vla_fr5.mocks:MockFollower", "fr5_fairino": "vla_fr5.fr5:Fr5Follower"},
    Gripper: {"mock": "vla_fr5.mocks:MockGripper"},
    Button: {"mock": "vla_fr5.mocks:MockButton"},
    Axis: {"mock": "vla_fr5.mocks:MockAxis"},
    Model: {"mock": "vla_fr5.mocks:MockModel", "lerobot": "vla_fr5.remote_model:LeRobotModel"},
    Camera: {"mock": "vla_fr5.mocks:MockCamera", "usb": "vla_fr5.camera:UsbCamera"},
}
_NEEDS_IP = {"ur3_rtde", "fr5_fairino"}


def _path(kind: type[Device], driver: str) -> str:
    """Every built-in driver has two names: a short one, and this one."""
    return _BUILT_IN[kind].get(driver, driver)


def _make[T: Device](kind: type[T], setting: str, driver: str, **options: Any) -> T:
    needs_ip = _path(kind, driver) in {_BUILT_IN[kind].get(name) for name in _NEEDS_IP}
    if needs_ip and options.get("ip") is None:
        raise ConfigError(f"{setting.split('.')[0]}.ip is not set. Add it, or use --set.")
    cls = _load(kind, setting, driver)
    try:
        return cls(**options)
    except TypeError as e:
        raise ConfigError(f"{setting}: wrong options for '{_path(kind, driver)}': {e}") from e


def _load[T: Device](kind: type[T], setting: str, driver: str) -> type[T]:
    path = _path(kind, driver)
    module, sep, name = path.partition(":")
    if not sep:
        known = ", ".join(sorted(_BUILT_IN[kind]))
        raise ConfigError(
            f"{setting}: unknown driver '{driver}'. Use {known}, or 'package.module:ClassName'."
        )
    try:
        cls = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ConfigError(f"{setting}: cannot load '{path}': {e}") from e
    if not (isinstance(cls, type) and issubclass(cls, kind)):
        raise ConfigError(f"{setting}: '{path}' is not a {kind.__name__}")
    return cls


def make_leader(config: Config) -> Leader:
    c = config.leader
    return _make(Leader, "leader.driver", c.driver, ip=c.ip, **c.options)


def make_freedrive(config: Config) -> Freedrive:
    c = config.leader
    if not is_mock(c.freedrive_driver):
        if c.payload_kg is None:
            raise ConfigError(
                "leader.payload_kg is not set. Enter the weight that is mounted on the UR3 (0 if "
                "there is nothing). With a wrong weight, the loose arm sinks or rises by itself."
            )
        if c.payload_kg > 0 and c.payload_cog_m is None:
            raise ConfigError(
                "leader.payload_cog_m is not set. Enter the centre of gravity of the weight on the "
                "UR3, from its flange, in metres."
            )
    return _make(
        Freedrive,
        "leader.freedrive_driver",
        c.freedrive_driver,
        ip=c.ip,
        payload_kg=c.payload_kg or 0.0,
        payload_cog_m=c.payload_cog_m or (0.0, 0.0, 0.0),
    )


def make_follower(config: Config, enable_motion: bool, lock_checked: bool = False) -> Follower:
    """The real follower only with `enable_motion`. Otherwise one that cannot pass on motion.

    `lock_checked`: only for the control process, whose parent has done it already."""
    if enable_motion and not lock_checked:
        check_motion_lock(config, True)
        check_motion_setup(config)
    c = config.follower
    real = _make(Follower, "follower.driver", c.driver, ip=c.ip, **c.options)
    return real if enable_motion else DryRunFollower(real)


def make_gripper(config: Config, enable_motion: bool) -> Gripper:
    c = config.gripper
    real = _make(Gripper, "gripper.driver", c.driver, **c.options)
    return real if enable_motion else DryRunGripper(real)


def make_hold_button(config: Config) -> Button:
    c = config.inputs.hold
    return _make(Button, "inputs.hold.driver", c.driver, **c.options)


def make_gripper_input(config: Config) -> Button | Axis:
    c = config.inputs.gripper
    kind = Axis if c.behaviour == "proportional" else Button
    return _make(kind, "inputs.gripper.driver", c.driver, **c.options)


def make_model(config: Config, robot: str | None, slower: int = 1) -> Model:
    """`robot` is the kind of robot that the model must be trained for. None accepts any.
    `slower`: only every so many steps, the model is asked for the next target."""
    c = config.model
    return _make(
        Model, "model.driver", c.driver, address=c.address, robot=robot,
        fps=config.dataset.fps, slower=slower,
        cameras={name: (x.height, x.width) for name, x in config.cameras.items()}, **c.options,
    )  # fmt: skip


def make_cameras(config: Config) -> dict[str, Camera]:
    return {
        name: _make(
            Camera, f"cameras.{name}.driver", c.driver,
            width=c.width, height=c.height, fps=c.fps, **c.options,
        )
        for name, c in config.cameras.items()
    }  # fmt: skip


SAME_WEIGHT_KG = 0.1


def weight_problem(own: float | None, ours: float | None) -> str:
    """Why the UR3 must not become loose with these two weights: `own` is what it expects itself,
    and `ours` is in the settings. Nothing if they agree, or if one of them is not known."""
    if own is None or ours is None or abs(own - ours) <= SAME_WEIGHT_KG:
        return ""
    return (  # also if it is no number
        f"the UR3 itself says {own:g} kg, but leader.payload_kg is {ours:g} kg. One of them is "
        "wrong, and the UR3 would sink or rise when it becomes loose. Weigh what is mounted on it, "
        "and enter the same weight in both places"
    )


def is_real_fr5(driver: str) -> bool:
    return _path(Follower, driver) == _path(Follower, "fr5_fairino")


def is_lerobot(driver: str) -> bool:
    return _path(Model, driver) == _path(Model, "lerobot")


def is_mock(driver: str) -> bool:
    return driver == "mock" or driver.startswith(("vla_fr5.mocks:", "vla_fr5.practice:"))


def check_motion_lock(config: Config, enable_motion: bool) -> None:
    """Everything that is not one of this program's own stand-ins counts as a real FR5, also a
    driver of your own."""
    if enable_motion and not is_mock(config.follower.driver):
        raise ConfigError("moving the real FR5 is locked until Phase 4 is approved.")


def check_motion_setup(config: Config) -> None:
    """A real FR5 must never move on the word of a mock leader or pedal, or of a guessed mapping."""
    if is_mock(config.follower.driver):
        return
    for setting, driver in (
        ("leader.driver", config.leader.driver),
        ("inputs.hold.driver", config.inputs.hold.driver),
    ):
        if is_mock(driver):
            raise ConfigError(f"{setting} is a mock. A real FR5 needs a real one to move.")
    if config.mapping.calibrated is None:
        # The start check cannot see a wrong sign on a joint near zero.
        raise ConfigError("the mapping is not calibrated. Do the test Calibration on the page.")
    if not config.workspace.enabled or config.workspace.min_tool_height_mm is None:
        raise ConfigError(
            "workspace: enter the length of the tool and its lowest allowed height first. Without "
            "them, nothing keeps the FR5 from driving into the table."
        )
    if not config.workspace.tool_known:
        raise ConfigError(
            "workspace.tool_offset_mm is still zero, so the program would protect only the flange "
            "and not the tool. Enter how far the tip of the tool is from the flange. Only if "
            "nothing at all is mounted there, confirm that with workspace.no_tool: true."
        )


def check_model_address(config: Config) -> None:
    """LeRobot's connection does not check who answers. At an address that others can use too, each
    of them could move a real FR5. Only the file in your own folder is safe from that."""
    if is_mock(config.model.driver) or config.model.address == "private":
        return
    from .remote_model import LeRobotModel  # it uses the settings, and those are checked here

    # The class counts and not its name in the settings. One of your own may be built on it.
    if issubclass(_load(Model, "model.driver", config.model.driver), LeRobotModel):
        raise ConfigError(
            f"model.address is {config.model.address}. With a real FR5 it must be `private`, "
            "because nobody can check who answers at any other address, and that decides where the "
            "FR5 moves. Use the ssh command that `./vla serve` shows"
        )


def stand_ins(config: Config) -> list[str]:
    """The parts that are only made up in these settings, in words."""
    parts = {
        "UR3": config.leader.driver,
        "FR5": config.follower.driver,
        "gripper": config.gripper.driver,
        "pedal": config.inputs.hold.driver,
        "gripper input": config.inputs.gripper.driver,
        **{f"camera {name}": c.driver for name, c in config.cameras.items()},
    }
    return [name for name, driver in parts.items() if is_mock(driver)]


def with_mocks(config: Config) -> Config:
    """The same settings with every device replaced by its mock, moving gently, pedal held."""
    r = dataclasses.replace
    proportional = config.inputs.gripper.behaviour == "proportional"
    squeeze = {"wave_period_s": 4.0} if proportional else {"held_s": [[1.5, 1.7]]}
    return r(
        config,
        leader=r(config.leader, driver="mock", freedrive_driver="mock", options={"wave_deg": 4.0}),
        follower=r(config.follower, driver="mock", options={}),
        gripper=r(config.gripper, driver="mock", options={}),
        inputs=r(
            config.inputs,
            hold=r(config.inputs.hold, driver="mock", options={"held_s": [[0.5, 1e9]]}),
            gripper=r(config.inputs.gripper, driver="mock", options=squeeze),
        ),
        cameras={k: r(c, driver="mock", options={}) for k, c in config.cameras.items()},
        model=r(config.model, driver="mock", options={}),
    )
