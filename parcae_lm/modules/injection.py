"""Injection modules for Parcae loop-state control paths."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from parcae_lm.models.parcae.config import ParcaeConfig


def _exact_zoh_input_gain(dt: Tensor, A: Tensor) -> Tensor:
    """Return the exact zero-order-hold gain for held inputs and positive diagonal rates."""
    return -torch.expm1(-dt * A) / A


class DiagonalInjection(nn.Module):
    """
    Parcae diagonal injection with exact-ZOH full-matrix input writes.

    The homogeneous state path is the same stable diagonal decay as upstream
    Parcae. The only change is the input-write gain: the upstream Euler gain
    ``dt * (B e)`` is replaced with the held-input integral
    ``((1 - exp(-dt * A)) / A) * (B e)``.
    """

    def __init__(
        self,
        config: "ParcaeConfig",
        layer_id: int = 0,
    ):
        """Initialize the stable diagonal rates, step sizes, and full write matrix."""
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        assert hasattr(config, "recurrent_embedding_dimension"), "Config missing 'recurrent_embedding_dimension'"
        assert getattr(config, "recurrent_embedding_dimension") is not None, "'recurrent_embedding_dimension' must not be None"
        state_dim = config.recurrent_embedding_dimension
        input_dim = config.n_embd

        self.A_log = nn.Parameter(torch.empty(state_dim))
        config.init.fn("ssm_A_log", layer_id)(self.A_log)
        self.A_log._no_weight_decay = True

        self.dt_bias = nn.Parameter(torch.empty(state_dim))
        config.init.fn("ssm_dt_bias", layer_id)(self.dt_bias)
        self.dt_bias._no_weight_decay = True

        # Always use identity initialization for B.
        self.B = nn.Parameter(torch.empty(state_dim, input_dim))
        config.init.fn("ssm_B_identity", layer_id)(self.B)
        self.B._no_weight_decay = True

    def _decay_and_input_gain(self) -> tuple[Tensor, Tensor]:
        """Compute exact state decay and exact-ZOH input gain for one recurrent step."""
        dt = F.softplus(self.dt_bias)
        A = torch.exp(self.A_log)
        decay = torch.exp(-dt * A)
        input_gain = _exact_zoh_input_gain(dt, A)
        return decay, input_gain

    def forward(self, x_t: Tensor, e: Tensor) -> Tensor:
        """Apply one diagonal control update using the exact-ZOH full-matrix write."""
        decay, input_gain = self._decay_and_input_gain()
        input_write = e @ self.B.T
        return x_t * decay + input_gain * input_write

    @torch.no_grad()
    def get_spectral_norm(self) -> float:
        """Return the largest diagonal state-decay factor."""
        decay, _ = self._decay_and_input_gain()
        return decay.max().item()

    @torch.no_grad()
    def get_contraction_factor(self) -> float:
        """Return the mean diagonal state-decay factor."""
        decay, _ = self._decay_and_input_gain()
        return decay.mean().item()


class LinearInjection(nn.Module):
    """Concatenate state and input embeddings before a learned linear adapter."""

    def __init__(self, config: "ParcaeConfig"):
        """Initialize the linear injection adapter."""
        super().__init__()
        self.config = config
        self.adapter = config.Linear(
            config.recurrent_embedding_dimension + config.n_embd,
            config.recurrent_embedding_dimension,
            bias=config.bias,
            init_method=config.init.fn("adapter", config.n_layers_in_prelude),
        )

    def forward(self, x: Tensor, input_embeds: Tensor) -> Tensor:
        """Project the concatenated recurrent state and input embeddings."""
        return self.adapter(torch.cat([x, input_embeds], dim=-1))


class AdditiveInjection(nn.Module):
    """Inject the input embedding by direct addition."""

    def __init__(self, config: "ParcaeConfig"):
        """Validate dimensions for additive injection."""
        super().__init__()
        assert config.recurrent_embedding_dimension == config.n_embd, (
            "Recurrent embedding dimension and input dimension must be the same"
        )
        self.config = config

    def forward(self, x: Tensor, input_embeds: Tensor) -> Tensor:
        """Add input embeddings to the recurrent state."""
        return x + input_embeds


def _get_injection_method(config: "ParcaeConfig") -> nn.Module:
    """Construct the configured injection module."""
    assert hasattr(config, "injection_type"), "Config missing 'injection_type'"

    if config.injection_type == "diagonal":
        return DiagonalInjection(config)
    elif config.injection_type == "linear":
        return LinearInjection(config)
    elif config.injection_type == "add":
        return AdditiveInjection(config)
    else:
        raise ValueError(f"Invalid injection type: {config.injection_type}")
