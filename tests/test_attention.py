from __future__ import annotations

import pytest
import torch

from kandinsky_image_sr.attention import AttentionBackend, configure_attention

CUDA = torch.device("cuda")
CPU = torch.device("cpu")


class RecordingTransformer:
    """Stand-in for a Diffusers model that records `set_attention_backend` calls."""

    def __init__(self, flash_installed: bool) -> None:
        self.flash_installed = flash_installed
        self.calls: list[str] = []

    def set_attention_backend(self, backend: str) -> None:
        self.calls.append(backend)
        if backend == "flash" and not self.flash_installed:
            raise RuntimeError("Flash Attention backend 'flash' is not usable because of missing package")


@pytest.mark.parametrize(
    ("requested", "flash_installed", "device", "expected", "calls"),
    [
        (AttentionBackend.AUTO, True, CUDA, AttentionBackend.FLASH, ["flash"]),
        (AttentionBackend.AUTO, False, CUDA, AttentionBackend.NATIVE, ["flash", "native"]),
        (AttentionBackend.AUTO, True, CPU, AttentionBackend.NATIVE, ["native"]),
        (AttentionBackend.FLASH, True, CUDA, AttentionBackend.FLASH, ["flash"]),
        (AttentionBackend.FLASH3, False, CUDA, AttentionBackend.FLASH3, ["_flash_3_hub"]),
        (AttentionBackend.NATIVE, True, CUDA, AttentionBackend.NATIVE, ["native"]),
    ],
)
def test_configure_attention_selects_backend(
    requested: AttentionBackend,
    flash_installed: bool,
    device: torch.device,
    expected: AttentionBackend,
    calls: list[str],
) -> None:
    transformer = RecordingTransformer(flash_installed)

    assert configure_attention(transformer, requested, device) == expected
    assert transformer.calls == calls


def test_explicit_flash_without_package_raises() -> None:
    transformer = RecordingTransformer(flash_installed=False)

    with pytest.raises(RuntimeError, match="missing package"):
        configure_attention(transformer, AttentionBackend.FLASH, CUDA)


@pytest.mark.parametrize("backend", [AttentionBackend.FLASH, AttentionBackend.FLASH3])
def test_explicit_flash_on_cpu_raises(backend: AttentionBackend) -> None:
    transformer = RecordingTransformer(flash_installed=True)

    with pytest.raises(ValueError, match="requires a CUDA device"):
        configure_attention(transformer, backend, CPU)
    assert transformer.calls == []


@pytest.mark.parametrize("native_bf16", [True, False])
def test_cuda_fallback_targets_selected_gpu(monkeypatch, native_bf16):
    from unittest.mock import MagicMock

    from kandinsky_image_sr.attention import inference_options

    selected = torch.device("cuda:1")
    device = MagicMock()
    query = MagicMock(return_value=native_bf16)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", query)
    dtype, backend = inference_options(selected, AttentionBackend.AUTO)
    device.assert_called_once_with(selected)
    query.assert_called_once_with(including_emulation=False)
    assert dtype == (torch.bfloat16 if native_bf16 else torch.float16)
    assert backend == (AttentionBackend.AUTO if native_bf16 else AttentionBackend.NATIVE)
    if not native_bf16:
        with pytest.raises(ValueError, match="native or auto"):
            inference_options(selected, AttentionBackend.FLASH)
    assert inference_options(CPU, AttentionBackend.AUTO) == (torch.bfloat16, AttentionBackend.AUTO)
