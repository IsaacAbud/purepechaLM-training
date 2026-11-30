"""Exercise the Colab launcher with real subprocesses, without GPU packages."""
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("fails", [False, True])
def test_launcher_captures_child_output_and_stops_on_failure(tmp_path, capsys, fails):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "nb" / "Gemma3_(4B).ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code"
                  and "selected_folds =" in "".join(cell["source"]))
    worker = tmp_path / "train_fold.py"
    worker.write_text(
        "import sys\n"
        "print('worker started', flush=True)\n"
        "print('diagnostic from stderr', file=sys.stderr, flush=True)\n"
        + ("raise ValueError('synthetic failure')\n" if fails else ""), encoding="utf-8")
    config_path = tmp_path / "experiment" / "config.json"
    log_path = config_path.parent / "fold_0" / "process.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("previous attempt\n", encoding="utf-8")
    namespace = {"WORK": tmp_path, "config_path": config_path,
                 "SMOKE_TEST": False, "RUN_FOLDS": [0, 1]}
    if fails:
        with pytest.raises(RuntimeError) as error:
            exec(compile(source, "colab-launcher", "exec"), namespace)
        assert "ValueError: synthetic failure" in str(error.value)
        assert str(log_path) in str(error.value)
        assert not (config_path.parent / "fold_1").exists()
    else:
        exec(compile(source, "colab-launcher", "exec"), namespace)
        assert (config_path.parent / "fold_1" / "process.log").is_file()
    output = capsys.readouterr().out
    log = log_path.read_text(encoding="utf-8")
    assert log.startswith("previous attempt\n")
    for text in ("worker started", "diagnostic from stderr"):
        assert text in output and text in log


@pytest.mark.parametrize("interval", [0, 3600])
def test_launcher_throttles_carriage_return_progress_but_keeps_metrics_and_errors(
        tmp_path, capsys, interval):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "nb" / "Gemma3_(4B).ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code"
                  and "selected_folds =" in "".join(cell["source"]))
    source = source.replace("PROGRESS_EVERY_SECONDS = 60", f"PROGRESS_EVERY_SECONDS = {interval}")
    (tmp_path / "train_fold.py").write_text(
        "import sys\n"
        "for i in range(3001):\n"
        "    print(f'  {i*100//3000}%|bar| {i}/3000 [00:01<01:00, 5it/s]', end='\\r', flush=True)\n"
        "print()\n"
        "print(\"{'eval_loss': 2.5}\", flush=True)\n"
        "print('  1%|bar| 1/99 [00:01<01:00, 5it/s]WARNING appended', flush=True)\n"
        "raise ValueError('diagnostic after progress')\n", encoding="utf-8")
    config_path = tmp_path / "experiment" / "config.json"
    with pytest.raises(RuntimeError, match="diagnostic after progress"):
        exec(compile(source, "colab-launcher", "exec"), {
            "WORK": tmp_path, "config_path": config_path,
            "SMOKE_TEST": False, "RUN_FOLDS": [0, 1]})
    output = capsys.readouterr().out
    log = (config_path.parent / "fold_0" / "process.log").read_text(encoding="utf-8")
    for content in (output, log):
        assert "0/3000" in content
        assert "3000/3000" in content
        assert ("1501/3000" in content) == (interval == 0)
        assert "{'eval_loss': 2.5}" in content
        assert "WARNING appended" in content
        assert "ValueError: diagnostic after progress" in content
    assert not (config_path.parent / "fold_1").exists()
    if interval:
        assert len(log.splitlines()) < 20
