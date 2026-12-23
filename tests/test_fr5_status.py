"""The reader of the FR5's status port, fed by a small local server."""

import ctypes
import socket
import time

import pytest

from vla_fr5.fr5 import _StatusLine, _version
from vla_fr5.interfaces import DriverError


class Layout(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("head", ctypes.c_uint16),
        ("frame_cnt", ctypes.c_uint8),
        ("data_len", ctypes.c_uint16),
        ("value", ctypes.c_uint16),
        ("check_sum", ctypes.c_uint16),
    ]


def packet(value: int, count: int | None = None, *, damaged: bool = False) -> bytes:
    count = value & 0xFF if count is None else count
    body = b"\x5a\x5a" + bytes([count, 2, 0]) + value.to_bytes(2, "little")
    return body + ((sum(body) + damaged) & 0xFFFF).to_bytes(2, "little")


@pytest.fixture
def line(monkeypatch):
    """A reader, and a function that sends it bytes and returns the last value it then reports."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        monkeypatch.setattr("vla_fr5.fr5.STATUS_PORT", server.getsockname()[1])
        reader = _StatusLine("127.0.0.1", Layout)
        robot, _ = server.accept()
        robot.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def send(*pieces: bytes) -> int | None:
            for piece in pieces:
                robot.sendall(piece)
                time.sleep(0.03)
            newest = reader.newest()
            return newest and newest[0].value

        reader.robot = robot
        yield reader, send
        reader.close()
        robot.close()


def test_nothing_is_reported_before_the_first_packet(line):
    _, send = line
    assert send(b"") is None


def test_packets_arriving_joined_give_the_last_one(line):
    _, send = line
    assert send(packet(1) + packet(2) + packet(3)) == 3


@pytest.mark.parametrize("cut", range(1, 9))
def test_a_packet_may_be_split_anywhere(line, cut):
    _, send = line
    assert send(packet(1) + packet(2)[:cut]) == 1
    assert send(packet(2)[cut:]) == 2


def test_a_damaged_packet_is_skipped_and_the_next_one_is_found(line):
    _, send = line
    assert send(packet(1)) == 1
    assert send(packet(9, damaged=True)) == 1
    assert send(packet(9, damaged=True) + packet(2)) == 2


def test_connecting_in_the_middle_of_a_packet(line):
    _, send = line
    assert send(packet(7)[4:] + packet(2)) == 2


def test_values_that_look_like_a_packet_start_do_no_harm(line):
    _, send = line
    assert send(packet(0x5A5A, count=0x5A) + packet(4)[:3], packet(4)[3:]) == 4


def test_each_packet_has_its_arrival_time(line):
    reader, send = line
    send(packet(1))
    time.sleep(0.1)
    assert time.monotonic() - reader.newest()[1] > 0.1


def test_joined_packets_never_share_an_arrival_time(line, monkeypatch):
    """Somebody who looks twice at one time would see two different readings."""
    reader, _ = line
    find = reader._next_packet
    monkeypatch.setattr(reader, "_next_packet", lambda: time.sleep(0.01) or find())
    reader.robot.sendall(packet(1) + packet(2) + packet(3))
    seen = {}
    end = time.monotonic() + 0.2
    while time.monotonic() < end:
        if newest := reader.newest():
            seen.setdefault(newest[1], set()).add(newest[0].value)
    assert list(seen.values()) == [{3}]


def test_a_closed_connection_is_reported(line):
    reader, send = line
    send(packet(1))
    reader.robot.close()
    time.sleep(0.05)
    with pytest.raises(DriverError, match="closed"):
        reader.newest()


def test_packets_too_short_for_the_sdk_are_reported(line):
    _, send = line
    body = b"\x5a\x5a\x00\x01\x00\x07"
    with pytest.raises(DriverError, match="too short"):
        send(body + sum(body).to_bytes(2, "little"))


@pytest.mark.parametrize(
    "text", ["Robot:V3.8.3", "v3.8.3", "V3.8.3", "V3.8.3.1", "V3.8.3-1", "Robot:V3.8.3-rev2"]
)
def test_versions_are_understood(text):
    assert _version(text) == (3, 8, 3)


@pytest.mark.parametrize("text", ["", "V3.8", "unknown", "V3.x.3"])
def test_a_version_that_cannot_be_read_is_refused(text):
    with pytest.raises(DriverError, match="cannot read"):
        _version(text)


@pytest.mark.parametrize("backlog", [1, 9000])
def test_what_waited_while_this_program_hung_is_not_fresh(line, monkeypatch, backlog):
    """The packets came during the pause, and the FR5 has been silent since. 9000 of them do not
    fit into one read."""
    reader, send = line
    send(packet(1), packet(2))
    hung, real = [0.4], time.monotonic
    what_else = reader._what_else_is_there

    def hang_once():
        rest, emptied = what_else()
        if hung:
            time.sleep(hung.pop())
        return rest, emptied

    monkeypatch.setattr(reader, "_what_else_is_there", hang_once)
    send(packet(3))
    reader.robot.sendall(b"".join(packet(4 + i % 200) for i in range(backlog)))
    time.sleep(0.6)
    assert real() - reader.newest()[1] > 0.55
    for count in range(210, 230):  # it sends again, at its usual rate
        reader.robot.sendall(packet(count))
        time.sleep(0.008)
    assert reader.newest()[0].value == 229
    assert real() - reader.newest()[1] < 0.03
