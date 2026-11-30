"""Time-based progress shared by preprocessing, training and test generation."""
import math
import time


class PeriodicProgress:
    def __init__(self, interval=60, clock=time.monotonic, emit=None):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("El intervalo de progreso debe ser positivo y finito.")
        self.interval, self.clock = interval, clock
        self.emit = emit if emit is not None else lambda message: print(message, flush=True)
        self.last = {}

    def update(self, phase, current, total, *, detail="", force=False):
        now = self.clock()
        previous = self.last.get(phase)
        if force or previous is None or now - previous >= self.interval:
            self.emit(f"{phase}: {current}/{total}" + (f" | {detail}" if detail else ""))
            self.last[phase] = now

    def track(self, iterable, phase):
        total = len(iterable)
        self.update(phase, 0, total, force=True)
        for index, item in enumerate(iterable, 1):
            yield item
            self.update(phase, index, total)
        self.update(phase, total, total, force=True)


def trainer_progress_callback(callback_base, progress):
    """Keep full Trainer log history; throttle only screen/process.log output."""
    class TimedProgress(callback_base):
        def on_train_begin(self, args, state, control, **kwargs):
            self.logs = {}
            self.eval_phase, self.eval_seen = None, 0
            progress.update("Entrenamiento", state.global_step, state.max_steps, force=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.logs = logs or {}
            for key, value in self.logs.items():
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise FloatingPointError(f"Métrica no finita: {key}={value}")

        def on_step_end(self, args, state, control, **kwargs):
            progress.update("Entrenamiento", state.global_step, state.max_steps,
                            detail=f"época={state.epoch}; métricas={self.logs}")

        def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
            phase = f"Pérdida evaluación época {state.epoch:g}"
            if phase != self.eval_phase:
                self.eval_phase, self.eval_seen = phase, 0
                progress.update(phase, 0, len(eval_dataloader), force=True)
            self.eval_seen += 1
            progress.update(phase, self.eval_seen, len(eval_dataloader))

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if self.eval_phase:
                progress.update(self.eval_phase, self.eval_seen, self.eval_seen,
                                detail=str(metrics), force=True)

        def on_train_end(self, args, state, control, **kwargs):
            progress.update("Entrenamiento", state.global_step, state.max_steps,
                            detail=str(self.logs), force=True)

    return TimedProgress()
