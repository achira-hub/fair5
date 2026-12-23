import sys
from dataclasses import replace
from pathlib import Path

import pytest

from vla_fr5.config import Config, load_config

sys.path.insert(0, str(Path(__file__).parent))  # so that "spy:SpyFollower" can be loaded


@pytest.fixture
def config() -> Config:
    return load_config()


@pytest.fixture(autouse=True)
def cache_for_datasets(tmp_path, monkeypatch):
    """The Hugging Face library copies every dataset it opens. Keep that out of the home folder."""
    try:
        import datasets.config
    except ImportError:
        return
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")


@pytest.fixture(autouse=True)
def no_settings_of_this_computer(tmp_path, monkeypatch):
    """The result of a test must not depend on the settings and calibration of your own robots."""
    import vla_fr5.cli

    monkeypatch.setattr(vla_fr5.cli, "LOCAL", tmp_path / "no-local.yaml")
    monkeypatch.setattr(vla_fr5.cli, "CALIBRATION", tmp_path / "no-calibration.yaml")


@pytest.fixture(autouse=True)
def spies_are_no_robots(monkeypatch):
    """Phase 4 locks every follower that is not a stand-in. The spies of these tests are none."""
    from spy import VERSION

    from vla_fr5 import drivers, gate

    # As if the page had tested them.
    monkeypatch.setattr(gate, "tested_robots", lambda: {"UR3": VERSION, "FR5": VERSION})
    lock = drivers.check_motion_lock

    def check(config: Config, enable_motion: bool) -> None:
        if not config.follower.driver.startswith("spy:"):
            lock(config, enable_motion)

    monkeypatch.setattr(drivers, "check_motion_lock", check)


def with_table(config: Config) -> Config:
    """The table that every FR5 needs which counts as real. Far below, so that no pose meets it."""
    far = 1500.0
    space = replace(
        config.workspace, enabled=True, no_tool=True, min_tool_height_mm=-900.0,
        min_mm=(-far, -far, -far), max_mm=(far, far, far),
    )  # fmt: skip
    return replace(config, workspace=space)
