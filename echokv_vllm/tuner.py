"""Find the memory setting from a quality limit: the decision (engine.py feeds it, docs/SELF_TUNING.md has the reasons).

The contract: at most ``share`` of the requests drift more than the limit. Every check (check.py) says of one request whether it
did. A failure raises the average bits by ``step * (1 - share)``, a pass lowers them by ``step * share``, so they come to rest where
``share`` of the checks fail (adaptive conformal inference, evaluation/quality_contract/contract.py).

What a check proves depends on how its request was served, not on today's setting:

* A *failure* says that the setting it was served at, and all below, are too few bits. If that was clearly less than today's, it says
  nothing new: it comes from before the last raise. Counting it would overshoot, as results arrive late.
* A *pass* says that the setting is safe only if memory was short. Otherwise blocks had more bits than the setting promises, as
  nothing had to shrink. Counting those would lower the bits all night and serve the morning's first rush badly. They may only take
  back what failures under such light load have added.

While the bits still move, ``busy`` is True and more requests are checked.
"""

from __future__ import annotations

from collections import deque

WINDOW = 20  # counted checks to look back on
LATE = 3  # steps that failures from before a raise may still add. All of them: up to 8 bits after every hard change. One: a third slower


class Tuner:
    def __init__(self, bits: float, lowest: float, share: float = 0.1, step: float = 0.25, highest: float = 8) -> None:
        self.bits, self.lowest, self.highest, self.share, self.step = float(bits), float(lowest), float(highest), share, step
        self.base = self.bits  # the last setting that a full cache has tested
        self.recent: deque = deque(maxlen=WINDOW)  # the setting before each of the last counted checks
        self.failed: deque = deque(maxlen=5 * WINDOW)  # and whether they failed
        self.counted = self.ignored = 0
        self.quiet = 0  # passes in a row that proved nothing: a server with memory to spare has nothing to search for

    def update(self, failed: bool, setting: float, full: bool) -> bool:
        """One result, from a request served at ``setting``, while the cache was ``full`` or not. False: it proved nothing."""
        x, step = self.bits, self.step
        proof = failed or full and setting <= x + step
        if failed and setting < x - LATE * step or not proof and x <= self.base:
            self.ignored += 1
            self.quiet += not failed
            return False
        self.quiet = 0
        self.recent.append(x)
        self.failed.append(bool(failed))
        self.counted += 1
        x += step * (failed - self.share)
        if not proof:
            x = max(x, self.base)
        self.bits = min(max(x, self.lowest), self.highest)
        if full:
            self.base = self.bits
        return True

    @property
    def busy(self) -> bool:
        """Still searching: too few checks yet, or they have moved the setting by more than one step."""
        return self.quiet < WINDOW and (len(self.recent) < WINDOW or abs(self.bits - self.recent[0]) > self.step + 1e-9)

    def restart(self, bits: float) -> None:
        """Go on from a setting that somebody chose."""
        self.bits = self.base = min(max(float(bits), self.lowest), self.highest)
        self.recent.clear()
        self.quiet = 0

    def state(self) -> dict:
        n = len(self.failed)
        return {
            "bits": self.bits, "lowest": self.lowest, "share": self.share, "counted": self.counted, "ignored": self.ignored,
            "failing": sum(self.failed) / n if n else None, "searching": self.busy,
            "stuck": self.bits >= self.highest and n > 0 and sum(self.failed) / n > 2 * self.share,  # the limit cannot be held
        }
