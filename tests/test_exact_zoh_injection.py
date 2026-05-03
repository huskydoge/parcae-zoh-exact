"""Tests for the Exact-ZOH full-matrix Parcae injection patch."""

from types import SimpleNamespace

import torch

from parcae_lm.modules.injection import DiagonalInjection, _exact_zoh_input_gain


class FakeInit:
    """Small initializer shim matching the Parcae config interface used by injection."""

    def fn(self, _name: str, _layer_id: int):
        """Return a deterministic zero initializer for test parameters."""

        def init(tensor: torch.Tensor) -> None:
            """Fill a parameter tensor with zeros."""
            with torch.no_grad():
                tensor.zero_()

        return init


def inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    """Compute the inverse softplus for positive test step sizes."""
    return x + torch.log(-torch.expm1(-x))


def make_config(state_dim: int, input_dim: int) -> SimpleNamespace:
    """Create the minimal config object needed by DiagonalInjection."""
    return SimpleNamespace(
        recurrent_embedding_dimension=state_dim,
        n_embd=input_dim,
        init=FakeInit(),
        injection_type="diagonal",
    )


def test_exact_zoh_full_matrix_formula() -> None:
    """DiagonalInjection should use the held-input ZOH gain, not the Euler gain."""
    torch.manual_seed(0)
    module = DiagonalInjection(make_config(state_dim=3, input_dim=4)).double()
    a = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    dt = torch.tensor([0.2, 0.7, 1.1], dtype=torch.float64)
    b = torch.tensor(
        [[0.4, -0.1, 0.3, 0.2], [0.0, 0.5, -0.2, 0.1], [0.7, -0.3, 0.2, -0.4]],
        dtype=torch.float64,
    )
    x_t = torch.randn(2, 5, 3, dtype=torch.float64)
    e = torch.randn(2, 5, 4, dtype=torch.float64)

    with torch.no_grad():
        module.A_log.copy_(torch.log(a))
        module.dt_bias.copy_(inverse_softplus(dt))
        module.B.copy_(b)

    decay = torch.exp(-dt * a)
    gain = -torch.expm1(-dt * a) / a
    expected = x_t * decay + gain * (e @ b.T)

    torch.testing.assert_close(module(x_t, e), expected)


def test_zoh_gain_is_bounded_by_euler_step() -> None:
    """The held-input gain should be positive and no larger than the Euler step."""
    dt = torch.tensor([0.1, 0.5, 1.2], dtype=torch.float64)
    a = torch.tensor([0.2, 1.0, 4.0], dtype=torch.float64)
    gain = _exact_zoh_input_gain(dt, a)

    assert bool(torch.all(gain > 0))
    assert bool(torch.all(gain <= dt))


def test_full_matrix_zoh_matches_row_rescaled_euler_write() -> None:
    """For fixed rates, full-B ZOH is equivalent to Euler with row-rescaled B."""
    torch.manual_seed(1)
    batch, seq, state_dim, input_dim = 2, 3, 5, 7
    e = torch.randn(batch, seq, input_dim, dtype=torch.float64)
    b = torch.randn(state_dim, input_dim, dtype=torch.float64)
    dt = torch.rand(state_dim, dtype=torch.float64).add(0.05)
    a = torch.rand(state_dim, dtype=torch.float64).add(0.1)
    gain = _exact_zoh_input_gain(dt, a)

    zoh_write = gain * (e @ b.T)
    b_prime = (gain / dt).unsqueeze(1) * b
    euler_equivalent_write = dt * (e @ b_prime.T)

    torch.testing.assert_close(zoh_write, euler_equivalent_write)
