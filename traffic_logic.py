"""
Traffic signal decision logic based on detected vehicle density.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable


def get_green_duration(vehicle_count: int) -> int:
    """
    Density rule:
    LOW < 5 -> 10 sec
    MEDIUM < 15 -> 20 sec
    HIGH < 30 -> 30 sec
    ELSE -> 45 sec
    """
    if vehicle_count < 5:
        return 10
    if vehicle_count < 15:
        return 20
    if vehicle_count < 30:
        return 30
    return 45


@dataclass
class TrafficLightController:
    """
    Simple finite-state controller:
    GREEN (dynamic) -> YELLOW (fixed) -> RED (fixed) -> GREEN ...

    The green duration is chosen when the green phase starts. While green, it can
    be EXTENDED if traffic builds up, but never shortened, so one frame with a
    missed detection can't cut the green phase short or make the timer jump.
    """

    yellow_duration: int = 3
    red_duration: int = 5
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)

    def __post_init__(self) -> None:
        self.state = "GREEN"
        self.state_start_time = self.clock()
        self.current_state_duration = get_green_duration(0)

    def update(self, vehicle_count: int) -> tuple[str, int]:
        now = self.clock()

        if self.state == "GREEN":
            self.current_state_duration = max(
                self.current_state_duration, get_green_duration(vehicle_count)
            )

        # Catch up through any phases that ended since the last call
        # (e.g. the video stalled for a few seconds).
        while now - self.state_start_time >= self.current_state_duration:
            self._transition_state(vehicle_count, self.state_start_time + self.current_state_duration)

        remaining = self.current_state_duration - (now - self.state_start_time)
        return self.state, max(int(remaining + 0.999), 0)  # round up for display

    def _transition_state(self, vehicle_count: int, start_time: float) -> None:
        if self.state == "GREEN":
            self.state = "YELLOW"
            self.current_state_duration = self.yellow_duration
        elif self.state == "YELLOW":
            self.state = "RED"
            self.current_state_duration = self.red_duration
        else:
            self.state = "GREEN"
            self.current_state_duration = get_green_duration(vehicle_count)
        self.state_start_time = start_time
