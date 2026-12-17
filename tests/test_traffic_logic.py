import itertools

from traffic_logic import TrafficLightController, get_green_duration


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run(controller, clock, counts, dt=0.5):
    out = []
    for n in counts:
        out.append(controller.update(n))
        clock.t += dt
    return out


def phases(states, dt=0.5):
    return [(k, len(list(g)) * dt) for k, g in itertools.groupby(s for s, _ in states)]


def test_density_rule():
    assert [get_green_duration(n) for n in (0, 4, 5, 14, 15, 29, 30, 100)] == [10, 10, 20, 20, 30, 30, 45, 45]


def test_full_cycle_durations():
    clock = FakeClock()
    c = TrafficLightController(clock=clock)
    states = run(c, clock, [0] * 60)
    assert phases(states)[:3] == [("GREEN", 10.0), ("YELLOW", 3.0), ("RED", 5.0)]


def test_flickering_detections_do_not_cut_green_short():
    """Regression: one frame with 0 detections used to drop green from 30s to 10s."""
    clock = FakeClock()
    c = TrafficLightController(clock=clock)
    counts = [20] * 10 + [0, 20] * 40
    assert phases(run(c, clock, counts))[0] == ("GREEN", 30.0)


def test_green_extends_when_traffic_builds_up():
    clock = FakeClock()
    c = TrafficLightController(clock=clock)
    run(c, clock, [0] * 10)  # 5 s into a 10 s green
    state, remaining = c.update(40)
    assert state == "GREEN" and remaining == 40  # extended to 45 s total


def test_timer_counts_down_and_never_negative():
    clock = FakeClock()
    c = TrafficLightController(clock=clock)
    timers = [t for _, t in run(c, clock, [0] * 100)]
    assert min(timers) >= 0 and timers[0] == 10


def test_catches_up_after_a_long_stall():
    clock = FakeClock()
    c = TrafficLightController(clock=clock)
    c.update(0)
    clock.t = 11.0  # 10 s green + 1 s into yellow
    assert c.update(0)[0] == "YELLOW"
    clock.t = 100.0
    state, remaining = c.update(0)
    assert state in {"GREEN", "YELLOW", "RED"} and remaining >= 0
