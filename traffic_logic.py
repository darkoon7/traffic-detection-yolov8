"""
Traffic signal decision logic based on detected vehicle density.
"""

from __future__ import annotations

import time
from dataclasses import dataclass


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
    """

    yellow_duration: int = 3
    red_duration: int = 5

    def __post_init__(self) -> None:
        self.state = "GREEN"
        self.state_start_time = time.time()
        self.current_state_duration = 10

    def update(self, vehicle_count: int) -> tuple[str, int]:
        now = time.time()

        if self.state == "GREEN":
            self.current_state_duration = get_green_duration(vehicle_count)

        elapsed = int(now - self.state_start_time)
        remaining = max(self.current_state_duration - elapsed, 0)

        if elapsed >= self.current_state_duration:
            self._transition_state()
            remaining = self.current_state_duration

        return self.state, remaining

    def _transition_state(self) -> None:
        if self.state == "GREEN":
            self.state = "YELLOW"
            self.current_state_duration = self.yellow_duration
        elif self.state == "YELLOW":
            self.state = "RED"
            self.current_state_duration = self.red_duration
        else:
            self.state = "GREEN"
            # Will be refreshed in update() based on vehicle count.
            self.current_state_duration = 10
        self.state_start_time = time.time()
