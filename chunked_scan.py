"""Memory-bounded selective scan for the pure-PyTorch Mamba path.

Why this file exists
--------------------
On Windows the official CUDA kernels (``mamba_ssm``, ``causal_conv1d``) are not
available, so Hugging Face ``transformers`` falls back to a reference scan.
That fallback discretises the whole sequence at once:

    discrete_A = exp(A * dt)      shape (batch, d_inner, L, d_state), float32

For Mamba-1.4B (d_inner = 4096, d_state = 16) this tensor alone is
4096 * 16 * 4 bytes = 256 KiB per token, i.e. 8 GiB at L = 32 768, which no
6 GB laptop GPU can hold, even though Mamba's *inference state* is tiny.

``chunked_selective_scan`` computes exactly the same recurrence

    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
    y_t = C_t . h_t + D * x_t,      y_t <- y_t * silu(z_t)

but discretises ``chunk`` tokens at a time and carries ``h`` from one chunk to
the next. Peak extra memory is O(chunk) instead of O(L). The maths is
unchanged; ``tests/test_chunked_scan.py`` checks it against a naive loop.

This affects only the *prefill* (reading the prompt). Token-by-token
generation uses the one-step update, whose cost does not depend on L.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULT_CHUNK = 1024


def chunked_selective_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
    initial_state: torch.Tensor | None = None,
    chunk: int = DEFAULT_CHUNK,
    **_: object,
):
    """Selective scan with the signature of ``transformers``' ``mamba_selective_scan``.

    Shapes (same convention as transformers):
        hidden_states, dt, z : (batch, d_inner, L)
        A                    : (d_inner, d_state)
        B, C                 : (batch, d_state, L)
        D, delta_bias        : (d_inner,)
    Returns (batch, d_inner, L) and, if requested, the final state
    (batch, d_inner, d_state).
    """
    batch, d_inner, seq_len = hidden_states.shape
    out_dtype = hidden_states.dtype

    if delta_bias is not None:
        dt = dt + delta_bias.to(dt.dtype)[..., None]
    if delta_softplus:
        dt = F.softplus(dt)

    state = (
        initial_state.float().clone()
        if initial_state is not None
        else hidden_states.new_zeros(batch, d_inner, A.shape[-1], dtype=torch.float32)
    )
    A = A.float()
    # Output written chunk by chunk in the input dtype: no full-length float32 copy.
    y = torch.empty(batch, d_inner, seq_len, device=hidden_states.device, dtype=out_dtype)
    for start in range(0, seq_len, chunk):
        stop = min(start + chunk, seq_len)
        dt_c = dt[:, :, start:stop].float()                       # (b, d, c)
        x_c = hidden_states[:, :, start:stop].float()             # (b, d, c)
        B_c = B[:, :, start:stop].float()                         # (b, n, c)
        C_c = C[:, :, start:stop].float()                         # (b, n, c)
        dA = torch.exp(dt_c[..., None] * A[None, :, None, :])     # (b, d, c, n)
        dBx = dt_c[..., None] * B_c.transpose(1, 2)[:, None] * x_c[..., None]
        ys = torch.empty(batch, d_inner, stop - start, device=x_c.device, dtype=torch.float32)
        for i in range(stop - start):
            state = dA[:, :, i] * state + dBx[:, :, i]
            ys[:, :, i] = torch.einsum("bdn,bn->bd", state, C_c[:, :, i])
        del dA, dBx
        if D is not None:
            ys = ys + x_c * D.float()[None, :, None]
        if z is not None:
            ys = ys * F.silu(z[:, :, start:stop].float())
        y[:, :, start:stop] = ys.to(out_dtype)

    if return_last_state:
        return y, state.to(out_dtype)
    return y


def install(chunk: int = DEFAULT_CHUNK) -> bool:
    """Route transformers' pure-PyTorch Mamba scan through the chunked version.

    Returns True if the patch was applied. Does nothing when the official CUDA
    kernels are installed, because they never materialise the full tensor.
    """
    try:
        import mamba_ssm  # noqa: F401  (official kernels present: keep them)

        return False
    except ImportError:
        pass
    from transformers.models.mamba import modeling_mamba

    def _scan(*args, **kwargs):
        kwargs.setdefault("chunk", chunk)
        for unused in ("use_mambapy", "use_associative_scan"):
            kwargs.pop(unused, None)
        return chunked_selective_scan(*args, **kwargs)

    modeling_mamba.mamba_selective_scan = _scan
    return True
