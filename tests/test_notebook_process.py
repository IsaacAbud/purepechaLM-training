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
