import copy
import json

import pytest

from cv_data import write_json
from train_fold import quantization_metadata


def test_quantization_with_torch_dtypes_can_be_saved_without_mutating_model(tmp_path):
    torch = pytest.importorskip("torch")
    settings = {"load_in_4bit": True, "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.float32,
                "nested": {"dtypes": [torch.float16, torch.bfloat16]},
                "threshold": 6.0, "optional": None}
    original = copy.deepcopy(settings)

    class Config:
        def to_dict(self):
            return settings

    for config in (settings, Config()):
        metadata = quantization_metadata(config)
        path = tmp_path / "environment.json"
        write_json(path, {"quantization": metadata})
        saved = json.loads(path.read_text(encoding="utf-8"))["quantization"]
        assert saved["bnb_4bit_compute_dtype"] == "torch.float32"
        assert saved["nested"]["dtypes"] == ["torch.float16", "torch.bfloat16"]
        assert saved["load_in_4bit"] is True
        assert saved["bnb_4bit_use_double_quant"] is True
        assert saved["threshold"] == 6.0
        assert saved["optional"] is None
    assert settings == original


def test_quantization_does_not_silently_stringify_unexpected_objects():
    pytest.importorskip("torch")
    with pytest.raises(TypeError, match="not JSON serializable"):
        quantization_metadata({"unexpected": object()})
    with pytest.raises(ValueError):
        quantization_metadata({"invalid": float("nan")})
