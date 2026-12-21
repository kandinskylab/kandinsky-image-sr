"""ComfyUI loader regressions without installing ComfyUI or model weights."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kandinsky_image_sr import attention

COMFY = Path(__file__).resolve().parents[1] / "comfyui"


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def lookup(folder, relative):
        assert folder == "diffusion_models"
        file = tmp_path / "extra_models" / relative
        return str(file) if file.is_file() else None

    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lookup))
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_management=Mock(), model_patcher=Mock()))
    io = SimpleNamespace(Custom=Mock(), ComfyNode=object)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", SimpleNamespace(ComfyExtension=object, io=io))
    # A missing dependency should only prevent model loading, not node discovery.
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setitem(sys.modules, "kandinsky_image_sr", None)
    spec = importlib.util.spec_from_file_location("imagesr_node_test", COMFY / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_example_resolves_int8_in_comfy_search_path(node, tmp_path):
    workflow = json.loads(next((COMFY / "example_workflows").glob("*INT8*.json")).read_text(encoding="utf-8"))
    loader = next(n for n in workflow["nodes"] if n["type"] == "LoadKandinskyImageSR")
    filename = loader["widgets_values"][1]
    file = tmp_path / "extra_models" / filename
    file.parent.mkdir()
    file.touch()
    assert node._resolve_weights(filename) == file
    assert node._resolve_weights(f'  "{file}"  ') == file
    local = Path(filename)
    local.touch()
    assert node._resolve_weights(filename).resolve() == local.resolve()


@pytest.mark.parametrize("prefix", ["", "diffusion_models/", "models/diffusion_models/"])
def test_subfolder_and_windows_separators(node, tmp_path, prefix):
    file = tmp_path / "extra_models" / "My SR" / "test.GGUF"
    file.parent.mkdir(parents=True)
    file.touch()
    assert node._resolve_weights(prefix + r"My SR\test.GGUF") == file


def test_invalid_weights_and_local_directory(node, tmp_path):
    assert node._resolve_weights(str(tmp_path)) == tmp_path
    with pytest.raises(FileNotFoundError, match=r"missing\.gguf"):
        node._resolve_weights("missing.gguf")
    with pytest.raises(ValueError, match="Clear transformer_weights"):
        node._resolve_weights('""')
    (tmp_path / "other.pt").touch()
    with pytest.raises(ValueError, match="ConvRot"):
        node._resolve_weights("other.pt")


def test_missing_diffusers_is_reported_at_load_time(node):
    with pytest.raises(RuntimeError, match="Install Diffusers"):
        node.LoadKandinskyImageSR.execute(node.DEFAULT_MODEL, "", False)


@pytest.mark.parametrize("quantized", [False, True])
def test_fp16_loader_uses_execution_device_for_cpu_staging(node, monkeypatch, tmp_path, quantized):
    from contextlib import nullcontext

    import torch

    pipe = SimpleNamespace(transformer=torch.nn.Linear(2, 2), vae=torch.nn.Linear(2, 2))
    pipe.transformer.config = SimpleNamespace(flash_layout=None)
    pipe.transformer.set_attention_backend = Mock()
    load = Mock(return_value=pipe)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(__version__="0.41.0"))
    monkeypatch.setitem(
        sys.modules, "diffusers.models.attention_dispatch", SimpleNamespace(attention_backend=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "kandinsky_image_sr",
        SimpleNamespace(KandinskyImageSRPipeline=SimpleNamespace(from_pretrained=load)),
    )
    monkeypatch.setitem(sys.modules, "kandinsky_image_sr.attention", attention)
    monkeypatch.setitem(sys.modules, "kandinsky_image_sr.quantization", SimpleNamespace(load_quantized_pipeline=load))
    node.io.NodeOutput = lambda value: value
    node.model_management.get_torch_device.return_value = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    weights = tmp_path / "flash.gguf"
    weights.touch()
    node.LoadKandinskyImageSR.execute("bundle", str(weights) if quantized else "", False, attention="auto")
    if quantized:
        load.assert_called_once_with("bundle", weights, "cpu", dtype=torch.float16)
    else:
        load.assert_called_once_with("bundle", dtype=torch.float16)
    pipe.transformer.set_attention_backend.assert_called_once_with("native")
