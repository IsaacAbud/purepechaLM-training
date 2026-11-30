"""Exercise real time gating independently of GPU and Trainer dependencies."""
from types import SimpleNamespace

import pytest

from progress import PeriodicProgress, trainer_progress_callback


def test_every_stage_is_time_limited_and_finishes_even_before_interval():
    now, lines = [0.0], []
    progress = PeriodicProgress(60, clock=lambda: now[0], emit=lines.append)
    for phase in ("Tokenización train", "Comprobación de contexto test", "Traducción test"):
        progress.update(phase, 0, 3000, force=True)
        for current in range(1, 3001):
            now[0] += 0.05
            progress.update(phase, current, 3000)
        progress.update(phase, 3000, 3000, force=True)
        output = [line for line in lines if line.startswith(phase)]
        assert len(output) == 4
        assert output[0].endswith("0/3000")
        assert output[-1].endswith("3000/3000")


def test_training_logs_do_not_print_per_step_and_nonfinite_metrics_raise():
    now, lines = [0.0], []
    progress = PeriodicProgress(60, clock=lambda: now[0], emit=lines.append)
    callback = trainer_progress_callback(object, progress)
    state = SimpleNamespace(global_step=0, max_steps=2000, epoch=0)
    callback.on_train_begin(None, state, None)
    for step in range(1, 2001):
        state.global_step, state.epoch = step, step / 2000
        now[0] = step * 0.1
        callback.on_log(None, state, None, logs={"loss": 1.0})
        callback.on_step_end(None, state, None)
    callback.on_train_end(None, state, None)
    assert len(lines) == 5
    assert "2000/2000" in lines[-1] and "loss" in lines[-1]
    with pytest.raises(FloatingPointError):
        callback.on_log(None, state, None, logs={"loss": float("nan")})


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_invalid_intervals_fail(interval):
    with pytest.raises(ValueError):
        PeriodicProgress(interval)
