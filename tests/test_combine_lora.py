"""차례로 합친 결과와 이어 붙인 어댑터 하나의 결과가 같은지 작은 행렬로 확인한다."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from compress.combine_lora import combine  # noqa: E402


def _adapter(path, r, alpha, **extra):
    path.mkdir()
    a, b = torch.randn(r, 6), torch.randn(5, r)
    save_file({"m.lora_A.weight": a, "m.lora_B.weight": b}, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "target_modules": ["m"], "base_model_name_or_path": "x", **extra}))
    return b @ a * (alpha / r)


def test_combined_equals_sum_even_with_different_scales(tmp_path):
    want = _adapter(tmp_path / "a", 2, 8) + _adapter(tmp_path / "b", 3, 6)
    info = combine([tmp_path / "a", tmp_path / "b"], "org/base", tmp_path / "out")
    t = load_file(tmp_path / "out/adapter_model.safetensors"); c = json.loads((tmp_path / "out/adapter_config.json").read_text())
    got = t["m.lora_B.weight"] @ t["m.lora_A.weight"] * (c["lora_alpha"] / c["r"])
    assert info["r"] == c["r"] == 5 and c["base_model_name_or_path"] == "org/base"
    assert torch.allclose(got, want, atol=1e-5)


def test_rejects_rslora(tmp_path):
    _adapter(tmp_path / "a", 2, 4); _adapter(tmp_path / "b", 2, 4, use_rslora=True)
    with pytest.raises(SystemExit):
        combine([tmp_path / "a", tmp_path / "b"], "org/base", tmp_path / "out")
