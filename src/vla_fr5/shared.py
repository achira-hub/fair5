"""Passing the latest values between processes without locks.

A lock could make the control loop wait for a slow or crashed process. Here nobody ever waits.
"""

from __future__ import annotations

import zlib
from multiprocessing.context import BaseContext
from typing import Any

import numpy as np


class SharedRecord:
    """The newest record from one writer, for any number of readers.

    There are two slots. The writer fills the one that is not in use, then switches over. So even
    if it is paused or killed halfway through, readers still find the previous record complete.
    """

    # Layout, in 64-bit words: [count, slot 0, slot 1]. A slot is [checksum, record...], and record
    # number n goes to slot n % 2. The checksum catches a reader so slow that its slot was reused,
    # and processors that let other processes see memory writes out of order.

    def __init__(self, ctx: BaseContext, dtype: np.dtype) -> None:
        if dtype.itemsize % 8:
            raise ValueError("record size must be a multiple of 8 bytes")
        self.dtype = dtype
        self._slot_size = 1 + dtype.itemsize // 8
        self._raw = ctx.RawArray("q", 1 + 2 * self._slot_size)

    def write(self, **values: Any) -> None:
        record = np.zeros((), self.dtype)
        for name in self.dtype.names or ():
            record[name] = values[name]
        data = record.tobytes()
        words = np.frombuffer(self._raw, np.int64)
        count = int(words[0]) + 1
        slot = self._slot(words, count)
        slot[1:] = np.frombuffer(data, np.int64)
        slot[0] = zlib.crc32(data, count & 0xFFFFFFFF)
        words[0] = count

    def read(self) -> np.void | None:
        """The newest record, or None if nothing has been written yet."""
        words = np.frombuffer(self._raw, np.int64)
        for _ in range(100):
            count = int(words[0])
            if count == 0:
                return None
            slot = self._slot(words, count).copy()
            data = slot[1:].tobytes()
            if zlib.crc32(data, count & 0xFFFFFFFF) == slot[0]:
                return np.frombuffer(data, self.dtype)[0]
        return None

    def _slot(self, words: np.ndarray, count: int) -> np.ndarray:
        start = 1 + count % 2 * self._slot_size
        return words[start : start + self._slot_size]
