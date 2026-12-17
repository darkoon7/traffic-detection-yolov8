"""
Adaptive traffic light controller for 4-direction intersection simulation.

Each direction has an independent TrafficLightController (from existing traffic_logic.py).
An AI priority algorithm selects which direction gets GREEN based on vehicle density.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

from models.schemas import TrafficControlResponse, TrafficDirection


# ──────────────────────────────────────────────
# Density → green duration mapping
# Mirrors and extends the existing traffic_logic.py
# ──────────────────────────────────────────────

DENSITY_DURATIONS = {
    "LOW": 15,
    "MODERATE": 25,
    "HIGH": 40,
    "CRITICAL": 55,
}

YELLOW_DURATION = 3
RED_HOLD_DURATION = 2

DIRECTIONS = ["NORTH", "SOUTH", "EAST", "WEST"]


@dataclass
class DirectionState:
    direction: str
    vehicle_count: int = 0
    traffic_density: str = "LOW"
    light_state: str = "RED"
    phase_start: float = field(default_factory=time.time)
    phase_duration: int = RED_HOLD_DURATION
    is_active: bool = False  # True when this direction has priority


class IntersectionController:
    """
    Manages a 4-direction intersection.

    Algorithm:
    1. Directions are grouped into two opposing phases:
       Phase A: NORTH + SOUTH (run simultaneously)
       Phase B: EAST + WEST   (run simultaneously)
    2. After each GREEN phase, the algorithm evaluates which phase has
       higher total vehicle count and assigns priority accordingly.
    3. GREEN duration is derived from the density category of the active phase.
    4. Cycle: GREEN → YELLOW → RED (all-red hold) → next phase GREEN
    """

    PHASES = [
        ["NORTH", "SOUTH"],
        ["EAST", "WEST"],
    ]

    def __init__(self) -> None:
        self._states: Dict[str, DirectionState] = {
            d: DirectionState(direction=d) for d in DIRECTIONS
        }
        self._current_phase_idx = 0
        self._phase_state = "GREEN"  # GREEN | YELLOW | ALL_RED
        self._phase_start = time.time()
        self._phase_duration = 20
        self._cycle_count = 0
        self._last_ai_decision = "Initializing traffic control..."
        self._consecutive_greens = 1

        # Activate first phase
        self._activate_phase(0)

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def update_detection(self, vehicle_count: int, density: str) -> None:
        """
        Feed the latest detection data into the controller.
        Distributes vehicle count evenly across all 4 directions as a baseline,
        with slight variation to simulate realistic intersection traffic.
        """
        base = vehicle_count // 4
        remainders = vehicle_count % 4

        for i, direction in enumerate(DIRECTIONS):
            extra = 1 if i < remainders else 0
            self._states[direction].vehicle_count = base + extra
            self._states[direction].traffic_density = density

    def tick(self) -> TrafficControlResponse:
        """Advance the state machine and return current intersection state."""
        self._advance_phase()
        return self._build_response()

    # ──────────────────────────────────────────
    # State machine
    # ──────────────────────────────────────────

    def _advance_phase(self) -> None:
        elapsed = time.time() - self._phase_start
        remaining = self._phase_duration - elapsed

        if remaining > 0:
            return  # Still within current phase

        # Transition
        if self._phase_state == "GREEN":
            self._phase_state = "YELLOW"
            self._phase_duration = YELLOW_DURATION
            self._phase_start = time.time()
            self._set_active_lights("YELLOW")

        elif self._phase_state == "YELLOW":
            self._phase_state = "ALL_RED"
            self._phase_duration = RED_HOLD_DURATION
            self._phase_start = time.time()
            self._set_all_red()

        elif self._phase_state == "ALL_RED":
            self._cycle_count += 1
            # Select next phase based on vehicle count
            next_phase = self._select_priority_phase()
            if next_phase == self._current_phase_idx:
                self._consecutive_greens += 1
            else:
                self._consecutive_greens = 1
            self._current_phase_idx = next_phase
            self._activate_phase(next_phase)

    def _activate_phase(self, phase_idx: int) -> None:
        active_dirs = self.PHASES[phase_idx]
        total_vehicles = sum(
            self._states[d].vehicle_count for d in active_dirs
        )
        max_density = max(
            (self._states[d].traffic_density for d in active_dirs),
            key=lambda x: ["LOW", "MODERATE", "HIGH", "CRITICAL"].index(x),
        )
        green_duration = DENSITY_DURATIONS[max_density]

        self._phase_state = "GREEN"
        self._phase_duration = green_duration
        self._phase_start = time.time()

        for direction in DIRECTIONS:
            state = self._states[direction]
            if direction in active_dirs:
                state.light_state = "GREEN"
                state.is_active = True
            else:
                state.light_state = "RED"
                state.is_active = False

        inactive_dirs = [d for d in DIRECTIONS if d not in active_dirs]
        self._last_ai_decision = (
            f"{'/'.join(active_dirs)} corridor has priority ({total_vehicles} vehicles detected, "
            f"density: {max_density}). "
            f"Green time: {green_duration}s. "
            f"{'/'.join(inactive_dirs)} holding on RED."
        )

    def _set_active_lights(self, state: str) -> None:
        active_dirs = self.PHASES[self._current_phase_idx]
        for direction in active_dirs:
            self._states[direction].light_state = state

    def _set_all_red(self) -> None:
        for state in self._states.values():
            state.light_state = "RED"
            state.is_active = False

    MAX_CONSECUTIVE_GREENS = 2

    def _select_priority_phase(self) -> int:
        """
        Choose which phase to activate next.

        The phase with clearly more vehicles may keep priority, but at most
        MAX_CONSECUTIVE_GREENS times in a row. Otherwise phases alternate.

        The old rule (`counts[0] >= counts[1]` -> phase 0) gave NORTH/SOUTH
        green forever: counts are split evenly, so ties always went to phase 0
        and EAST/WEST never got a green light.
        """
        counts = [
            sum(self._states[d].vehicle_count for d in phase) for phase in self.PHASES
        ]
        current = self._current_phase_idx
        other = 1 - current

        if (
            counts[current] > counts[other]
            and self._consecutive_greens < self.MAX_CONSECUTIVE_GREENS
        ):
            return current
        return other

    # ──────────────────────────────────────────
    # Response builder
    # ──────────────────────────────────────────

    def _build_response(self) -> TrafficControlResponse:
        elapsed = time.time() - self._phase_start
        timer_remaining = max(0, int(self._phase_duration - elapsed))

        directions: List[TrafficDirection] = []
        for direction in DIRECTIONS:
            s = self._states[direction]
            directions.append(
                TrafficDirection(
                    direction=direction,
                    vehicle_count=s.vehicle_count,
                    traffic_density=s.traffic_density,
                    light_state=s.light_state,
                    timer_remaining=timer_remaining if s.is_active else 0,
                    priority=s.is_active,
                )
            )

        active_phase_dirs = self.PHASES[self._current_phase_idx]
        return TrafficControlResponse(
            directions=directions,
            active_phase="/".join(active_phase_dirs),
            ai_decision=self._last_ai_decision,
            cycle_count=self._cycle_count,
        )


# Global singleton
intersection = IntersectionController()
