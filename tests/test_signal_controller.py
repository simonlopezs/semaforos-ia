"""Garantías de seguridad del controlador de semáforos."""
import pytest

from src.simulation.enums import TrafficLightState as S
from src.simulation.models.signal_controller import (
    ControlMode,
    Interval,
    SignalController,
    Stage,
)

NS, EW = "ns_street", "ew_street"


def make(mode=ControlMode.FIXED, **kw) -> SignalController:
    return SignalController(
        intersection_id="i",
        stages=[
            Stage("NS", frozenset({NS}), min_green=7, max_green=60),
            Stage("EW", frozenset({EW}), min_green=7, max_green=60),
        ],
        fixed_green=[30, 20],
        yellow=4,
        all_red=2,
        mode=mode,
        **kw,
    )


def trace(ctrl: SignalController, seconds: float, dt: float = 0.1):
    out = []
    for _ in range(round(seconds / dt)):
        ctrl.step(dt)
        out.append((ctrl.state_for_approach(NS), ctrl.state_for_approach(EW)))
    return out


def test_fixed_cycle_timing():
    ctrl = make()
    assert ctrl.cycle_length == 30 + 20 + 2 * (4 + 2)
    states = trace(ctrl, ctrl.cycle_length)
    ns = [a for a, _ in states]
    assert ns.count(S.GREEN) == pytest.approx(300, abs=1)
    assert ns.count(S.YELLOW) == pytest.approx(40, abs=1)


def test_never_two_approaches_open():
    for mode in ControlMode:
        ctrl = make(mode)
        for t, (ns, ew) in enumerate(trace(ctrl, 300)):
            if mode is ControlMode.EXTERNAL and t % 37 == 0:
                ctrl.request_stage(t % 2)
            assert S.RED in (ns, ew)


def test_green_always_followed_by_yellow_then_all_red():
    ctrl = make()
    seq = []
    for ns, ew in trace(ctrl, 200):
        label = (ns.value, ew.value)
        if not seq or seq[-1] != label:
            seq.append(label)
    for prev, nxt in zip(seq, seq[1:]):
        if "green" in prev:
            assert "yellow" in nxt
        if "yellow" in prev:
            assert nxt == ("red", "red")


def test_external_respects_min_green():
    ctrl = make(ControlMode.EXTERNAL)
    ctrl.request_stage(1)  # ask EW immediately
    trace(ctrl, 6.9)
    assert ctrl.interval is Interval.GREEN and ctrl.current_stage == 0
    trace(ctrl, 0.2)
    assert ctrl.interval is Interval.YELLOW
    trace(ctrl, 4 + 2)
    assert ctrl.current_stage == 1 and ctrl.interval is Interval.GREEN


def test_external_forces_change_at_max_green():
    ctrl = make(ControlMode.EXTERNAL)
    trace(ctrl, 59.9)
    assert ctrl.current_stage == 0 and ctrl.interval is Interval.GREEN
    trace(ctrl, 0.2)
    assert ctrl.interval is Interval.YELLOW


def test_request_current_stage_is_noop():
    ctrl = make(ControlMode.EXTERNAL)
    ctrl.request_stage(0)
    trace(ctrl, 30)
    assert ctrl.current_stage == 0 and ctrl.interval is Interval.GREEN


def test_approach_in_two_stages_rejected():
    with pytest.raises(ValueError):
        SignalController("i", [Stage("a", frozenset({NS})), Stage("b", frozenset({NS}))])
