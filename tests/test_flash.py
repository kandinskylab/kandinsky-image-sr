"""Small CPU checks for Flash edge geometry and shared-latent color correction."""

import torch
import torch.nn.functional as F

from kandinsky_image_sr.fast import neighborhood_sdpa, vae_pass, wavelet


def test_shifted_neighborhood():
    q, k, v = torch.randn(3, 1, 18, 19, 2, 8)
    out = neighborhood_sdpa(q, k, v, 5)
    for i, j in [(0, 0), (17, 18), (15, 16), (7, 4), (1, 10)]:
        a, b = max(0, min(i - 2, 13)), max(0, min(j - 2, 14))
        query = q[:, i, j].unsqueeze(2)
        keys, values = [t[:, a : a + 5, b : b + 5].flatten(1, 2).transpose(1, 2) for t in (k, v)]
        expected = F.scaled_dot_product_attention(query, keys, values)
        torch.testing.assert_close(out[:, i, j], expected.squeeze(2))


def test_rectangular_hann_preserves_latents():
    z = torch.rand(1, 16, 24, 38)
    tiles = vae_pass(lambda t: t[:, :3].repeat_interleave(8, 2).repeat_interleave(8, 3), z, 128, 0.25, False)
    torch.testing.assert_close(tiles, F.interpolate(z[:, :3], scale_factor=8))
    encoded = vae_pass(lambda t: t[:, :, ::8, ::8], F.interpolate(z, scale_factor=8), 128, 0.25, True)
    torch.testing.assert_close(encoded, z)


def test_wavelet_restores_dc():
    src = torch.full((1, 3, 35, 46), 0.35)
    torch.testing.assert_close(wavelet(src + 0.16, src), src)


def test_fp16_flash_normalization_and_rotary():
    from kandinsky_image_sr.fast import _norm, _rope, _rotate

    x = torch.randn(1, 4, 2560)
    modulation = torch.zeros(1, 1, 2560, dtype=torch.bfloat16)
    normalized = _norm(x, modulation, modulation, torch.float16)
    assert normalized.dtype == torch.float16
    q = normalized.view(1, 4, 20, 128)
    rotated = _rotate(q, torch.nn.RMSNorm(128, eps=1e-6), _rope(2, 2, x.device))
    assert rotated.dtype == torch.float16
    assert torch.isfinite(rotated).all()
