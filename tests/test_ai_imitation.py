"""Teacher action of the imitation warm start (src/ai/imitation.py)."""
import numpy as np

from src.ai.imitation import teacher_options
from src.ai.params import EnvParams


def test_teacher_options_clip_and_round():
    env = EnvParams()                        # A2 = 5 -> options 0..10, centre 5
    cur = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0])
    tgt = np.array([30.0, 33.2, 26.8, 60.0, 5.0, 30.4])
    assert teacher_options(tgt, cur, env).tolist() == [5, 8, 2, 10, 0, 5]


def test_teacher_reaches_target_in_steps():
    env = EnvParams()
    g, tgt = np.array([20.0]), np.array([44.0])
    for _ in range(5):
        g = g + teacher_options(tgt, g, env) - env.max_delta_s
    assert g[0] == 44.0
