"""The settings that a new setup needs, as a form. Everything about safety stays in the file."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from ..config import PROJECT_ROOT, Config, ConfigError, load_config, read_yaml
from ..drivers import is_mock

HEADER = "# Your own settings. The page wrote this file. The one before it is {before}.\n"


def read(config: Config, file: Path) -> dict[str, Any]:
    # Two cameras of the same kind can share one name in by-id. In by-path, the name is the plug.
    devices = [
        str(p) for kind in ("by-id", "by-path")
        for p in sorted(Path(f"/dev/v4l/{kind}").glob("*index0"))
    ]  # fmt: skip
    if sys.platform == "darwin":
        devices = ["0", "1", "2"]
    sdks = sorted(
        str(p.relative_to(PROJECT_ROOT)) for p in PROJECT_ROOT.glob("third_party/*sdk*/linux")
    )
    return {
        "file": str(file), "exists": file.is_file(),
        "ur3_ip": config.leader.ip or "", "payload_kg": config.leader.payload_kg,
        "payload_cog_m": list(config.leader.payload_cog_m or (None, None, None)),
        "fr5_ip": config.follower.ip or "",
        "sdk_path": config.follower.options.get("sdk_path", ""), "sdks": sdks,
        "cameras": [
            {
                "name": name, "width": c.width, "height": c.height, "fps": c.fps,
                "device": "" if is_mock(c.driver) else str(c.options.get("device", "")),
                "own": not is_mock(c.driver) and c.driver != "usb",
            }
            for name, c in config.cameras.items()
        ],
        "devices": devices, "tasks": list(config.tasks), "model": config.model.address,
        "speed": config.motion.max_speed_deg_s,
        "workspace": {
            "tool_offset_mm": list(config.workspace.tool_offset_mm)
            if config.workspace.tool_known else [None, None, None],
            "no_tool": config.workspace.no_tool,
            "min_tool_height_mm": config.workspace.min_tool_height_mm,
        },
    }  # fmt: skip


def write(form: dict[str, Any], file: Path, calibration: Path | None) -> None:
    """Check everything first, as the program would read it. Then replace the file."""
    old = file.read_text(encoding="utf-8") if file.is_file() else ""
    data: dict[str, Any] = read_yaml(file) if old else {}
    leader, follower = data.setdefault("leader", {}), data.setdefault("follower", {})
    leader["ip"] = str(form["ur3_ip"]).strip() or None
    # Nobody knows a value that is left empty, and the UR3 then does not become loose.
    leader["payload_kg"] = _or_none(form["payload_kg"], "Weight on the UR3")
    centre = [_or_none(x, "Centre of the weight") for x in form["payload_cog_m"]]
    if None in centre and any(x is not None for x in centre):
        raise ConfigError("Centre of the weight: give all three numbers, or none")
    leader["payload_cog_m"] = None if None in centre else centre
    follower["ip"] = str(form["fr5_ip"]).strip() or None
    options = follower.setdefault("options", {})
    if path := str(form["sdk_path"]).strip():
        if path != options.get("sdk_path") and not (Path(path) / "fairino/Robot.py").is_file():
            raise ConfigError(
                f"there is no FAIRINO SDK in {path}. Give `sim/fetch.sh VERSION` first, with the "
                "firmware version of your FR5"
            )
        options["sdk_path"] = path
    else:
        options.pop("sdk_path", None)
    _table(form["workspace"], data)
    data["cameras"] = _cameras(form["cameras"], data.get("cameras") or {})
    tasks = [str(t).strip() for t in form["tasks"] if str(t).strip()]
    if not tasks:
        raise ConfigError("write at least one task")
    data["tasks"] = tasks
    # An address that nobody has chosen is not written down, because the usual one can change.
    address = str(form["model"]).strip()
    if address and address != load_config().model.address:
        data.setdefault("model", {})["address"] = address
    elif isinstance(data.get("model"), dict):
        data["model"].pop("address", None)

    before = file.with_name(f"{file.stem}.before.yaml")
    text = HEADER.format(before=before.name) + yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True
    )
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=file.parent, suffix=".new", delete=False, encoding="utf-8"
    ) as new:
        new.write(text)
    try:
        load_config(new.name, (), calibration)
    except ConfigError:
        Path(new.name).unlink()
        raise
    if old:
        before.write_text(old, encoding="utf-8")
        before.chmod(0o600)
    Path(new.name).replace(file)


def _table(form: dict[str, Any], data: dict[str, Any]) -> None:
    """The lowest height of the tool. The page can set it, but not switch it off again."""
    space = data.setdefault("workspace", {})
    space["no_tool"] = bool(form.get("no_tool"))
    if space["no_tool"]:
        space["tool_offset_mm"] = [0.0, 0.0, 0.0]
    else:
        tip = [_or_none(x, "Tool tip") for x in form["tool_offset_mm"]]
        if None in tip and any(x is not None for x in tip):
            raise ConfigError(
                "Tool tip: give all three numbers. Write 0 for a side to which it does not reach"
            )
        if any(x is not None for x in tip) and not tip[2]:
            raise ConfigError(
                'Tool tip: the number for "out" is how far the tip is from the flange. It cannot '
                "be 0. If nothing at all is mounted, tick that instead"
            )
        space["tool_offset_mm"] = [x or 0.0 for x in tip]
    if form["min_tool_height_mm"] is None or not str(form["min_tool_height_mm"]).strip():
        if space.get("min_tool_height_mm") is not None:
            raise ConfigError("the lowest height of the tool cannot be removed here")
        return
    height = _number(form["min_tool_height_mm"], "Lowest height of the tool")
    before, low = space.get("min_tool_height_mm"), space.get("min_mm") or [-900.0, -900.0, 0.0]
    space["enabled"], space["min_tool_height_mm"] = True, height
    # What this page wrote itself is 0, or the height if that lies below the base of the FR5.
    from_here = "min_mm" not in space or low[2] == min(0.0, before or 0.0)
    if height == before or (height >= low[2] and not from_here):
        return
    if not from_here:
        # Somebody wrote this into the file by hand, and it protects more than the height did.
        raise ConfigError(
            f"your settings file keeps the tool above {low[2]:g} mm (workspace: min_mm), so "
            f"{height:g} mm would have no effect. If you really want it lower, change min_mm in "
            "the file first"
        )
    if "min_mm" in space or height < low[2]:
        space["min_mm"] = [low[0], low[1], min(0.0, height)]


def _cameras(form: list[dict[str, Any]], old: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    used: dict[str, str] = {}
    for camera in form:
        name, device = str(camera["name"]).strip(), str(camera["device"]).strip()
        if name in out:
            raise ConfigError(f"two cameras have the name {name}")
        if device and device in used:
            raise ConfigError(
                f"{used[device]} and {name} have the same device. Two cameras of the same kind can "
                "share one name in /dev/v4l/by-id. Choose their names in /dev/v4l/by-path instead, "
                "and never swap their plugs"
            )
        used[device] = name
        entry = {k: int(_number(camera[k], f"{name}: {k}")) for k in ("width", "height", "fps")}
        if camera.get("own") and name in old:  # another driver, set up by hand
            out[name] = {**old[name], **entry}
        elif device:
            options = dict(old.get(name, {}).get("options") or {})
            options["device"] = int(device) if device.isdigit() else device
            out[name] = {"driver": "usb", **entry, "options": options}
        else:
            out[name] = {"driver": "mock", **entry, "options": {}}
    if not out:
        raise ConfigError("a model needs at least one camera")
    return out


def _or_none(value: Any, label: str) -> float | None:
    return None if value is None or str(value).strip() == "" else _number(value, label)


def _number(value: Any, label: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{label}: give a number") from None
