"""What the program says when a robot cannot be reached. Uses addresses reserved for examples."""

import socket
import time

import pytest

from vla_fr5 import cli, network
from vla_fr5.interfaces import DriverError

NOBODY = ["--set", "leader.ip=192.0.2.10", "--set", "follower.ip=192.0.2.11"]
NOBODY += ["--set", "leader.payload_kg=0"]


def test_a_closed_port_is_not_the_same_as_silence():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    with pytest.raises(DriverError, match=r"something answers at 127\.0\.0\.1, but not as the UR3"):
        network.check_reachable("UR3", "127.0.0.1", port)


def test_an_open_port_is_fine_and_gets_no_data():
    with socket.create_server(("127.0.0.1", 0)) as robot:
        network.check_reachable("FR5", "127.0.0.1", robot.getsockname()[1])
        connection, _ = robot.accept()
        assert connection.recv(10) == b""


@pytest.mark.parametrize(
    ("own", "text"),
    [
        ("10.0.0.5", "It has not: it would use 10.0.0.5(?s:.*)such as 192.168.58.100"),
        ("192.168.58.7", "That is right: it uses 192.168.58.7"),
        (None, "no network connection at all"),
    ],
)
def test_silence_is_explained(monkeypatch, own, text):
    def nobody(*_):
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "create_connection", nobody)
    monkeypatch.setattr(network, "own_address", lambda ip: own)
    with pytest.raises(DriverError, match=text):
        network.check_reachable("FR5", "192.168.58.2", 20003)


@pytest.mark.parametrize("command", [["check", "--seconds", "0.2"], ["teleop", "--duration", "1"]])
def test_without_robots_every_command_ends_soon_and_says_why(capfd, monkeypatch, command):
    import signal

    pytest.importorskip("rtde_receive")
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr("vla_fr5.gate.hold_the_ur3", lambda *_: None)
    monkeypatch.setattr("vla_fr5.gate.check_loose", lambda *_: None)  # as if all was tested
    began = time.monotonic()
    assert cli.main([*command, *NOBODY]) == 1
    assert time.monotonic() - began < 12
    said = "".join(capfd.readouterr())
    assert "nothing answers at 192.0.2.10" in said and "Traceback" not in said
