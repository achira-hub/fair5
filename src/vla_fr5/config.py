"""Settings: strict loading, checking, and the hard caps that no config file can exceed."""

from __future__ import annotations

import dataclasses
import grp
import math
import os
import pwd
import shlex
import stat
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
CALIBRATION = PROJECT_ROOT / "config" / "calibration.yaml"
LOCAL = PROJECT_ROOT / "config" / "local.yaml"
"""Your own settings. Used if you name no other file, but never with --mock."""

# Hard caps. Deliberately in code, so that raising one is a reviewed change.
SHORTEST_TOOL_MM = 10.0
"""No tool is shorter. A smaller number was meant in metres."""
LONGEST_TOOL_MM = 500.0
"""More than half of the reach of the FR5. A larger number was meant in another unit, or is a slip
of the finger."""
NO_CAMERA = ("leader", "follower", "command", "gripper")
"""A recording has the fields `debug.leader_age_s` and so on, and one like that for each camera."""
REACH_MM = 1100.0
"""More than any FR5 reaches from its base with its flange."""
SLOWEST_FPS = 15
CAP_SPEED_DEG_S = 60.0
CAP_ACCEL_DEG_S2 = 300.0
CAP_TOOL_SPEED_MM_S = 1000.0
CAP_ALIGN_TOLERANCE_DEG = 5.0
CAP_LEADER_AGE_S = 0.1
CAP_FOLLOWER_AGE_S = 0.2
CAP_HOLD_AGE_S = 0.2
CAP_LEADER_GAP_DEG = 30.0
CAP_TRACKING_ERROR_DEG = 15.0
CAP_DEADLINE_HARD_S = 0.1
CAP_PICTURE_AGE_S = 0.5
CAP_STOP_S = 0.4
"""Longest time from full speed to a standstill. At a tool speed of 250 mm/s, that is 50 mm."""
CAP_SERVO_QUEUE = 10
CAP_DEADLINE_MISSES = 20

Vec3 = tuple[float, float, float]
Vec6 = tuple[float, float, float, float, float, float]


class ConfigError(ValueError):
    """The settings are wrong. The message names the setting."""


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ConfigError(message)


def _in_cap(name: str, value: float, cap: float) -> None:
    _check(0 < value <= cap, f"{name} must be above 0 and at most {cap:g}, got {value:g}")


@dataclass(frozen=True)
class LeaderConfig:
    driver: str
    freedrive_driver: str
    ip: str | None
    payload_kg: float | None
    """None: nobody has entered it yet. Then a real UR3 is never set loose."""
    payload_cog_m: Vec3 | None
    options: dict[str, Any]

    def __post_init__(self) -> None:
        kg, cog = self.payload_kg, self.payload_cog_m
        _check(kg is None or 0 <= kg <= 3, "leader.payload_kg must be 0 to 3 (UR3 maximum)")
        _check(
            cog is None or all(abs(x) <= 0.5 for x in cog),
            "leader.payload_cog_m is in metres, so every value must be -0.5 to 0.5",
        )


@dataclass(frozen=True)
class FollowerConfig:
    driver: str
    ip: str | None
    options: dict[str, Any]


@dataclass(frozen=True)
class GripperConfig:
    driver: str
    type: Literal["open_close", "continuous"]
    options: dict[str, Any]


@dataclass(frozen=True)
class HoldInputConfig:
    driver: str
    options: dict[str, Any]


@dataclass(frozen=True)
class GripperInputConfig:
    driver: str
    behaviour: Literal["toggle", "momentary", "proportional"]
    options: dict[str, Any]


@dataclass(frozen=True)
class InputsConfig:
    hold: HoldInputConfig
    gripper: GripperInputConfig


@dataclass(frozen=True)
class CameraConfig:
    driver: str
    width: int
    height: int
    fps: int
    options: dict[str, Any]

    def __post_init__(self) -> None:
        _check(min(self.width, self.height, self.fps) > 0, "camera width, height, fps must be > 0")


@dataclass(frozen=True)
class MappingConfig:
    sign: tuple[int, int, int, int, int, int]
    offset_deg: Vec6
    calibrated: str | None
    """When `calibrate` measured these values. A real FR5 does not move without it."""

    def __post_init__(self) -> None:
        _check(all(s in (1, -1) for s in self.sign), "mapping.sign values must be 1 or -1")


@dataclass(frozen=True)
class LimitsConfig:
    low_deg: Vec6
    high_deg: Vec6
    margin_deg: float

    def __post_init__(self) -> None:
        _check(self.margin_deg >= 0, "limits.margin_deg must not be negative")
        for i, (low, high) in enumerate(zip(self.low_deg, self.high_deg, strict=True), 1):
            _check(
                low + self.margin_deg < high - self.margin_deg,
                f"limits: J{i} has no usable range left ({low:g} to {high:g})",
            )


@dataclass(frozen=True)
class MotionConfig:
    joints: tuple[int, ...]
    """The joints that follow the UR3. The others hold still."""
    rate_hz: float
    max_speed_deg_s: float
    max_tool_speed_mm_s: float
    """How fast the tool point may move, whatever the joints do together."""
    max_accel_deg_s2: float
    fault_decel_deg_s2: float
    smoothing_cutoff_hz: float
    settle_s: float

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def all_joints(self) -> bool:
        return len(self.joints) == 6

    def __post_init__(self) -> None:
        _check(
            bool(self.joints)
            and all(1 <= j <= 6 for j in self.joints)
            and len(set(self.joints)) == len(self.joints),
            f"motion.joints must list joints from 1 to 6, each once, got {list(self.joints)}",
        )
        # The UR3 (CB3) sends at most 125 Hz. FAIRINO documents a period of at most 0.016 s.
        _check(62.5 <= self.rate_hz <= 125, "motion.rate_hz must be 62.5 to 125")
        _in_cap("motion.max_speed_deg_s", self.max_speed_deg_s, CAP_SPEED_DEG_S)
        _in_cap("motion.max_tool_speed_mm_s", self.max_tool_speed_mm_s, CAP_TOOL_SPEED_MM_S)
        _in_cap("motion.max_accel_deg_s2", self.max_accel_deg_s2, CAP_ACCEL_DEG_S2)
        _in_cap("motion.fault_decel_deg_s2", self.fault_decel_deg_s2, CAP_ACCEL_DEG_S2)
        # The limiter guarantees it can stop inside the joint limits at max_accel. Braking more
        # gently than that would break the guarantee.
        _check(
            self.fault_decel_deg_s2 >= self.max_accel_deg_s2,
            "motion.fault_decel_deg_s2 must be at least motion.max_accel_deg_s2",
        )
        stop_s = self.max_speed_deg_s / self.max_accel_deg_s2
        _check(
            stop_s <= CAP_STOP_S + 1e-9,
            f"motion: with {self.max_speed_deg_s:g} deg/s and an acceleration of "
            f"{self.max_accel_deg_s2:g} deg/s2 the FR5 needs {stop_s:.2g} s to stop. At most "
            f"{CAP_STOP_S:g} s is allowed. Raise motion.max_accel_deg_s2 to at least "
            f"{self.max_speed_deg_s / CAP_STOP_S:g}, or lower motion.max_speed_deg_s",
        )
        _check(self.smoothing_cutoff_hz >= 0, "motion.smoothing_cutoff_hz must not be negative")
        _check(0 <= self.settle_s <= 2, "motion.settle_s must be 0 to 2")


@dataclass(frozen=True)
class SafetyConfig:
    align_tolerance_deg: float
    leader_max_age_s: float
    follower_max_age_s: float
    hold_max_age_s: float
    max_leader_gap_deg: float
    max_tracking_error_deg: float
    max_servo_queue: int
    deadline_miss_s: float
    deadline_max_misses: int
    deadline_hard_s: float

    def __post_init__(self) -> None:
        _in_cap("safety.align_tolerance_deg", self.align_tolerance_deg, CAP_ALIGN_TOLERANCE_DEG)
        _in_cap("safety.leader_max_age_s", self.leader_max_age_s, CAP_LEADER_AGE_S)
        _in_cap("safety.follower_max_age_s", self.follower_max_age_s, CAP_FOLLOWER_AGE_S)
        _in_cap("safety.hold_max_age_s", self.hold_max_age_s, CAP_HOLD_AGE_S)
        _in_cap("safety.max_leader_gap_deg", self.max_leader_gap_deg, CAP_LEADER_GAP_DEG)
        _in_cap(
            "safety.max_tracking_error_deg", self.max_tracking_error_deg, CAP_TRACKING_ERROR_DEG
        )
        _in_cap("safety.deadline_hard_s", self.deadline_hard_s, CAP_DEADLINE_HARD_S)
        _in_cap("safety.deadline_miss_s", self.deadline_miss_s, self.deadline_hard_s)
        _check(
            1 <= self.max_servo_queue <= CAP_SERVO_QUEUE,
            f"safety.max_servo_queue must be 1 to {CAP_SERVO_QUEUE}",
        )
        _check(
            0 <= self.deadline_max_misses <= CAP_DEADLINE_MISSES,
            f"safety.deadline_max_misses must be 0 to {CAP_DEADLINE_MISSES}",
        )
        _check(
            self.max_leader_gap_deg > self.align_tolerance_deg,
            "safety.max_leader_gap_deg must be larger than safety.align_tolerance_deg",
        )


@dataclass(frozen=True)
class WorkspaceConfig:
    enabled: bool
    tool_offset_mm: Vec3
    no_tool: bool
    min_mm: Vec3
    max_mm: Vec3
    min_tool_height_mm: float | None

    def __post_init__(self) -> None:
        _check(
            self.tool_offset_mm[2] >= 0,
            "workspace.tool_offset_mm: the third number is how far the tool reaches out from the "
            "flange. It cannot be negative, because the table would then be protected from the "
            "wrong point",
        )
        length, out = math.hypot(*self.tool_offset_mm), self.tool_offset_mm[2]
        _check(
            all(x == 0 or abs(x) >= 1 for x in self.tool_offset_mm),
            f"workspace.tool_offset_mm is {list(self.tool_offset_mm)}. Each number is in "
            "MILLIMETRES, not in metres: 0, or at least 1",
        )
        _check(
            out == 0 or out >= SHORTEST_TOOL_MM,
            f"workspace.tool_offset_mm gives a tool that reaches out by only {out:g} mm. It is in "
            "MILLIMETRES. Without the real length, the tool itself is not kept from the table",
        )
        _check(
            length <= LONGEST_TOOL_MM,
            f"workspace.tool_offset_mm gives a tool of {length:g} mm. It is in MILLIMETRES, and "
            f"{LONGEST_TOOL_MM:g} is the most that this program accepts. Measure it again",
        )
        _check(
            length == 0 or self.tool_offset_mm[2] > 0,
            "workspace.tool_offset_mm: the third number is missing, which is how far the tool "
            "reaches out from the flange",
        )
        if (low := self.min_tool_height_mm) is not None:
            _check(
                low == 0 or abs(low) >= 1,
                f"workspace.min_tool_height_mm is {low:g}. It is in MILLIMETRES, not in metres",
            )
            _check(
                abs(low) <= REACH_MM + length,
                f"workspace.min_tool_height_mm is {low:g} mm. The FR5 cannot even reach that, so "
                "it would protect nothing. Measure it from the base of the FR5",
            )
        _check(
            all(a < b for a, b in zip(self.min_mm, self.max_mm, strict=True)),
            "workspace.min_mm must be below workspace.max_mm on every axis",
        )
        _check(
            not self.no_tool or not any(self.tool_offset_mm),
            "workspace.no_tool is true, but workspace.tool_offset_mm gives the length of a tool",
        )

    @property
    def tool_known(self) -> bool:
        """A length of zero is what stands in the file before anyone has entered the real one."""
        return self.no_tool or any(self.tool_offset_mm)


@dataclass(frozen=True)
class ModelConfig:
    driver: str
    address: str
    max_gap_deg: float
    options: dict[str, Any]

    def __post_init__(self) -> None:
        _in_cap("model.max_gap_deg", self.max_gap_deg, CAP_LEADER_GAP_DEG)


@dataclass(frozen=True)
class DatasetConfig:
    fps: int
    max_episode_s: float
    max_picture_age_s: float

    def __post_init__(self) -> None:
        _check(
            SLOWEST_FPS <= self.fps <= 60,
            f"dataset.fps must be {SLOWEST_FPS} to 60. With fewer steps, a model could not steer "
            "the FR5 later, because each of its targets counts for only 0.1 s",
        )
        _check(self.max_episode_s > 0, "dataset.max_episode_s must be above 0")
        _in_cap("dataset.max_picture_age_s", self.max_picture_age_s, CAP_PICTURE_AGE_S)


@dataclass(frozen=True)
class Config:
    leader: LeaderConfig
    follower: FollowerConfig
    gripper: GripperConfig
    inputs: InputsConfig
    cameras: dict[str, CameraConfig]
    mapping: MappingConfig
    limits: LimitsConfig
    motion: MotionConfig
    safety: SafetyConfig
    workspace: WorkspaceConfig
    dataset: DatasetConfig
    model: ModelConfig
    tasks: tuple[str, ...]

    def __post_init__(self) -> None:
        _check(
            self.leader.ip is None or self.leader.ip != self.follower.ip,
            "leader.ip and follower.ip are the same",
        )
        for name in self.cameras:
            _check(name.isidentifier(), f"cameras: '{name}' must be a plain name such as 'wrist'")
            _check(
                name not in NO_CAMERA,
                f"cameras: '{name}' cannot be the name of a camera, because the recordings keep "
                f"the age of the {name} under that name. Call it for example '{name}_camera'",
            )
        _check(len(self.tasks) > 0, "tasks: list at least one instruction")
        _check(all(t.strip() for t in self.tasks), "tasks: an instruction is empty")
        _check(len(set(self.tasks)) == len(self.tasks), "tasks: an instruction is listed twice")

    def to_dict(self) -> dict[str, Any]:
        """Plain values only, for saving next to a dataset."""
        return _plain(dataclasses.asdict(self))


def load_config(
    path: Path | str | None = None,
    overrides: typing.Iterable[str] = (),
    calibration: Path | None = None,
) -> Config:
    """Read default.yaml, the calibration, your file, then `name=value` overrides. Later ones win.

    Only the calibration may set the mapping once there is one. Otherwise an old line in your file
    could undo it unnoticed.
    """
    data = read_yaml(DEFAULT_CONFIG)
    calibrated = calibration is not None and calibration.exists()
    clash = f"mapping is also set in {calibration}. Remove one of the two."
    if calibration is not None and calibrated:
        data = _merge(data, read_yaml(calibration), "")
    if path is not None:
        extra = read_yaml(Path(path))
        _check(not (calibrated and "mapping" in extra), clash)
        # Cameras are replaced as a set, so a file can also remove one of the defaults.
        data = _merge(data, extra, "", replace=("cameras",))
    for item in overrides:
        name, sep, value = item.partition("=")
        _check(bool(sep and name), f"--set needs name=value, got '{item}'")
        _check(not (calibrated and name.split(".")[0] == "mapping"), clash)
        nested: Any = yaml.safe_load(value)
        for key in reversed(name.split(".")):
            nested = {key: nested}
        data = _merge(data, nested, "")
    return _build(Config, data, "")


class _NoDoubles(yaml.SafeLoader):
    """Plain YAML keeps only the last of two sections with the same name, without a word."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, typing.Hashable) and key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"'{key}' is written twice. Put both parts together",
                    key_node.start_mark,
                )  # fmt: skip
            seen.add(key)
        return super().construct_mapping(node, deep)


def _only_me(group: int) -> bool:
    """Many Linux systems give every person a group of their own. Its files are writable for it."""
    try:
        me, found = pwd.getpwuid(os.getuid()).pw_name, grp.getgrgid(group)
    except KeyError:
        return False
    return found.gr_name == me and set(found.gr_mem) <= {me}


def _whole_way(path: Path, found: dict[Path, None]) -> dict[Path, None]:
    """This path, all folders above it, and the same for every link among them. Whoever can change
    one of these decides what is read in the end."""
    for part in (path, *path.parents):
        if part not in found:
            found[part] = None
            if part.is_symlink():
                _whole_way(part.parent / part.readlink(), found)
    return found


def check_only_ours(*paths: Path) -> None:
    """Settings name programs that run here, and the list of passed tests lets the real FR5 move. So
    other users of this computer must not be able to change these files. Nor any folder above them,
    where they could put another file or folder in the place of this one."""
    trusted = {0, os.getuid(), PROJECT_ROOT.stat().st_uid}  # who can change this program anyway
    way: dict[Path, None] = {}
    for path in paths:
        if path.exists():
            _whole_way(path.absolute(), way)
    for path in way:
        s = path.lstat()
        # In a folder like /tmp, everybody may add files, but only change their own.
        shared = stat.S_ISDIR(s.st_mode) and s.st_mode & stat.S_ISVTX
        by_group = s.st_mode & stat.S_IWGRP and not _only_me(s.st_gid)
        if s.st_uid not in trusted:
            raise ConfigError(
                f"{path} belongs to another user of this computer, who could change it. Make a "
                "copy of your own and use that"
            )
        # A link has no rights of its own. Its folder and its owner decide.
        if not stat.S_ISLNK(s.st_mode) and not shared and (by_group or s.st_mode & stat.S_IWOTH):
            raise ConfigError(
                f"other users of this computer can change {path}. Give this command: "
                f"chmod go-w {shlex.quote(str(path))}"
            )


def read_yaml(path: Path) -> dict[str, Any]:
    check_only_ours(path)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), _NoDoubles)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if data is None:
        return {}
    _check(isinstance(data, dict), f"{path} must hold named settings")
    return data


def _merge(
    base: dict[str, Any], extra: dict[str, Any], where: str, replace: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Lay `extra` over `base`. Settings named in `replace` are swapped as a whole."""
    out = dict(base)
    for key, value in extra.items():
        name = f"{where}{key}"
        # Only "options" may hold names we do not know: they belong to the driver.
        _check(key in base or ".options." in f".{where}", f"unknown setting '{name}'")
        old = base.get(key)
        if isinstance(value, dict) and isinstance(old, dict) and name not in replace:
            value = _merge(old, value, f"{name}.", replace)
        out[key] = value
    return out


def _build(kind: Any, value: Any, where: str) -> Any:
    """Convert plain YAML values to `kind`, refusing anything that does not fit exactly."""
    label = where or "config"
    if isinstance(kind, type) and dataclasses.is_dataclass(kind):
        _check(isinstance(value, dict), f"{label} must hold named settings")
        hints = typing.get_type_hints(kind)
        prefix = f"{where}." if where else ""
        for key in value:
            _check(key in hints, f"unknown setting '{prefix}{key}'")
        for key in hints:
            _check(key in value, f"missing setting '{prefix}{key}'")
        return kind(**{k: _build(t, value[k], f"{prefix}{k}") for k, t in hints.items()})

    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        return _build(next(a for a in args if a is not type(None)), value, where)
    if origin is Literal:
        _check(value in args, f"{label} must be one of {', '.join(map(str, args))}, got {value!r}")
        return value
    if origin is tuple:
        _check(isinstance(value, list | tuple), f"{label} must be a list")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_build(args[0], v, f"{label}[{i}]") for i, v in enumerate(value))
        _check(len(value) == len(args), f"{label} needs {len(args)} values, got {len(value)}")
        pairs = zip(args, value, strict=True)
        return tuple(_build(a, v, f"{label}[{i}]") for i, (a, v) in enumerate(pairs))
    if origin is dict:
        _check(isinstance(value, dict), f"{label} must hold named settings")
        if args[1] is Any:
            return dict(value)
        return {str(k): _build(args[1], v, f"{label}.{k}") for k, v in value.items()}
    if kind is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        _check(ok and math.isfinite(value), f"{label} must be a number, got {value!r}")
        return float(value)
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
        _check(ok, f"{label} must be a whole number, got {value!r}")
        return value
    _check(isinstance(value, kind), f"{label} must be {kind.__name__}, got {value!r}")
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value
