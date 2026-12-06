"""The chunked scan must match transformers' reference scan exactly (up to float error)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunked_scan import chunked_selective_scan  # noqa: E402
from transformers.models.mamba.modeling_mamba import mamba_selective_scan as reference  # noqa: E402


def _inputs(batch=2, d_inner=8, d_state=4, seq_len=37, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return dict(
        hidden_states=r(batch, d_inner, seq_len),
        dt=r(batch, d_inner, seq_len),
        A=-torch.exp(r(d_inner, d_state)),
        B=r(batch, d_state, seq_len),
        C=r(batch, d_state, seq_len),
        D=r(d_inner),
        z=r(batch, d_inner, seq_len),
        delta_bias=r(d_inner),
        delta_softplus=True,
    )


@pytest.mark.parametrize("chunk", [1, 5, 16, 37, 1024])
def test_matches_reference_output_and_state(chunk):
    kw = _inputs()
    ref_y, ref_h = reference(**kw, return_last_state=True)
    y, h = chunked_selective_scan(**kw, return_last_state=True, chunk=chunk)
    torch.testing.assert_close(y, ref_y, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, ref_h, rtol=1e-4, atol=1e-5)


def test_initial_state_continues_a_split_sequence():
    kw = _inputs(seq_len=40)
    full_y, full_h = chunked_selective_scan(**kw, return_last_state=True)

    def part(sl):
        out = dict(kw)
        for k in ("hidden_states", "dt", "B", "C", "z"):
            out[k] = kw[k][..., sl]
        return out

    y1, h1 = chunked_selective_scan(**part(slice(0, 25)), return_last_state=True)
    y2, h2 = chunked_selective_scan(**part(slice(25, 40)), return_last_state=True, initial_state=h1)
    torch.testing.assert_close(torch.cat([y1, y2], -1), full_y, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h2, full_h, rtol=1e-4, atol=1e-5)
