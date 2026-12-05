"""Parallel runs: same numbers as in-process, and the lock-step API works."""
from src.simulation.parallel import EnvSpec, VecSim, build_sim, run_many


def test_parallel_matches_in_process():
    spec = EnvSpec(seed=5, config={"traffic_level": 0.8})
    sim = build_sim(spec)
    sim.step(120)
    local = sim.metrics.window()
    remote = run_many([spec], 120, processes=1)[0]
    for k in ("completed_trips", "total_delay_s", "total_stops", "entry_wait_s"):
        assert remote[k] == local[k]


def test_vecsim_steps_with_actions():
    specs = [EnvSpec(seed=i, external_control=True, config={"traffic_level": 0.8})
             for i in range(3)]
    with VecSim(specs, processes=2) as vec:
        obs = vec.observe()
        assert len(obs) == 3
        n = len(obs[0][0])
        assert n == 9  # interior signals of the 4x4 grid
        out = vec.step(10.0, [[1] * n, None, [0] * n])
        assert len(out) == 3
        for observations, measures in out:
            assert len(observations) == n
            assert measures["time_s"] > 0
        # The requested stage is honoured after the safety intervals
        out = vec.step(20.0, [[1] * n, None, [0] * n])
        assert all(o["stage"] == 1 for o in out[0][0])


def test_pypy_workers_give_identical_numbers():
    import pytest

    from src.simulation.parallel import resolve_python
    try:
        pypy = resolve_python("pypy")
    except FileNotFoundError:
        pytest.skip("PyPy not installed (uv python install pypy@3.11)")
    spec = EnvSpec(seed=5, config={"traffic_level": 0.8})
    a = run_many([spec], 120, processes=1)[0]
    b = run_many([spec], 120, processes=1, python=pypy)[0]
    for k in ("completed_trips", "total_delay_s", "total_stops", "entry_wait_s"):
        assert a[k] == b[k]
