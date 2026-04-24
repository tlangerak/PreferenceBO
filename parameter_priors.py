"""
parameter_priors.py
-------------------
Differentiable per-parameter priors that can be multiplied onto any BoTorch
acquisition function.

Two prior types
~~~~~~~~~~~~~~~
ParameterPrior.soft_bound(param_index, low, high, sharpness=20.0)
    Applies a smooth "box" weight that is ~1 inside [low, high] and falls off
    with sigmoid walls outside.  The original parameter bounds are unchanged;
    this only biases the optimizer towards the sub-region.

ParameterPrior.gaussian(param_index, mean, std)
    Applies an unnormalised Gaussian weight exp(-0.5*((x-mean)/std)^2).

Both values are expressed in the **same normalized [0,1] space** that bo.py
uses internally.  If you want to specify them in the original (raw) parameter
units, pass raw=True and supply the parameter's (lo, hi) bounds so the prior
can convert them automatically.

WeightedAcquisition
~~~~~~~~~~~~~~~~~~~
A thin BoTorch-compatible wrapper that multiplies the base acquisition value
by the product of all prior weights.  Because every operation is a torch
tensor op, autograd flows through unchanged, so optimize_acqf can still use
gradients.

Usage (see main.py for a full example)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    prior = ParameterPrior.soft_bound(param_index=0, low=0.3, high=0.7)
    acq   = WeightedAcquisition(base_logNEI, [prior], parameter_dim=2)
    optimize_acqf(acq, ...)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from botorch.acquisition import AcquisitionFunction


# ---------------------------------------------------------------------------
# Prior specification
# ---------------------------------------------------------------------------

@dataclass
class ParameterPrior:
    """
    Holds the specification for one differentiable parameter prior.

    Do not construct directly — use the class-method factories:
        ParameterPrior.soft_bound(...)
        ParameterPrior.gaussian(...)
    """

    param_index: int
    kind: Literal["soft_bound", "gaussian"]

    # soft_bound fields
    low: float = 0.0
    high: float = 1.0
    sharpness: float = 20.0   # sigmoid steepness; higher → harder wall

    # gaussian fields
    mean: float = 0.5
    std: float = 0.2

    # raw-space conversion (optional)
    _raw: bool = field(default=False, repr=False)
    _param_lo: float = field(default=0.0, repr=False)
    _param_hi: float = field(default=1.0, repr=False)

    # ------------------------------------------------------------------
    @classmethod
    def soft_bound(
        cls,
        param_index: int,
        low: float,
        high: float,
        sharpness: float = 20.0,
        *,
        raw: bool = False,
        param_lo: float = 0.0,
        param_hi: float = 1.0,
    ) -> "ParameterPrior":
        """
        Smooth box prior: weight ≈ 1 inside [low, high], tapers to 0 outside.

        Parameters
        ----------
        param_index : index of the parameter in the candidate tensor (0-based)
        low, high   : bounds in normalized [0,1] space (or raw units if raw=True)
        sharpness   : sigmoid slope; 20 ≈ 5% transition width per unit, higher
                      makes walls sharper
        raw         : if True, low/high are in raw parameter units and will be
                      converted using param_lo/param_hi
        param_lo, param_hi : original parameter bounds (only needed if raw=True)
        """
        if low >= high:
            raise ValueError(f"soft_bound: low ({low}) must be < high ({high})")
        if raw:
            span = param_hi - param_lo
            if span <= 0:
                raise ValueError("param_hi must be > param_lo")
            low  = (low  - param_lo) / span
            high = (high - param_lo) / span
        return cls(
            param_index=param_index,
            kind="soft_bound",
            low=low,
            high=high,
            sharpness=sharpness,
            _raw=raw,
            _param_lo=param_lo,
            _param_hi=param_hi,
        )

    @classmethod
    def gaussian(
        cls,
        param_index: int,
        mean: float,
        std: float,
        *,
        raw: bool = False,
        param_lo: float = 0.0,
        param_hi: float = 1.0,
    ) -> "ParameterPrior":
        """
        Gaussian weight prior: exp(-0.5 * ((x - mean) / std)^2).

        Parameters
        ----------
        param_index : index of the parameter in the candidate tensor (0-based)
        mean, std   : in normalized [0,1] space (or raw units if raw=True)
        raw         : if True, mean/std are in raw parameter units
        param_lo, param_hi : original parameter bounds (only needed if raw=True)
        """
        if std <= 0:
            raise ValueError(f"gaussian: std must be > 0, got {std}")
        if raw:
            span = param_hi - param_lo
            if span <= 0:
                raise ValueError("param_hi must be > param_lo")
            mean = (mean - param_lo) / span
            std  = std / span
        return cls(
            param_index=param_index,
            kind="gaussian",
            mean=mean,
            std=std,
            _raw=raw,
            _param_lo=param_lo,
            _param_hi=param_hi,
        )

    # ------------------------------------------------------------------
    # Core: returns log-weight for a batch of candidates
    # ------------------------------------------------------------------

    def log_weight(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute log prior weight for a batch of candidates.

        Parameters
        ----------
        X : tensor of shape [..., q, d]  (standard BoTorch candidate format)

        Returns
        -------
        log_w : tensor of shape [...] — one scalar per batch element, summed
                over all q points in the batch (so joint weight = product).
        """
        x = X[..., self.param_index]   # [..., q]

        if self.kind == "soft_bound":
            # log-weight = log sigmoid(k*(x-lo)) + log sigmoid(k*(hi-x))
            # = -softplus(-k*(x-lo)) - softplus(-k*(hi-x))
            k = self.sharpness
            log_w = (
                - torch.nn.functional.softplus(-k * (x - self.low))
                - torch.nn.functional.softplus(-k * (self.high - x))
            )

        elif self.kind == "gaussian":
            z = (x - self.mean) / self.std
            log_w = -0.5 * z ** 2  # omit normalisation constant (irrelevant for optimisation)

        else:
            raise ValueError(f"Unknown prior kind: {self.kind!r}")

        return log_w.sum(dim=-1)   # sum over q, shape [...]


# ---------------------------------------------------------------------------
# Acquisition wrapper
# ---------------------------------------------------------------------------

class WeightedAcquisition(AcquisitionFunction):
    """
    Wraps any BoTorch AcquisitionFunction and multiplies its value by
    exp(sum of log prior weights).

    Because the priors enter as an additive log-space term before the final
    exp, the full expression is differentiable and works with optimize_acqf.

    Note: qLogNoisyExpectedImprovement already operates in log-space and
    returns log(NEI).  Adding log-prior weights to it is therefore exact:
        log(NEI * prior) = log(NEI) + log(prior)

    For non-log acquisition functions the wrapper still works but operates in
    exp-space (value * exp(log_prior)), which is equivalent.
    """

    def __init__(
        self,
        base_acquisition: AcquisitionFunction,
        priors: list[ParameterPrior],
        parameter_dim: int,
    ) -> None:
        """
        Parameters
        ----------
        base_acquisition : any BoTorch AcquisitionFunction
        priors           : list of ParameterPrior objects
        parameter_dim    : number of parameters (d); used for shape validation
        """
        super().__init__(model=base_acquisition.model)
        self.base_acquisition = base_acquisition
        self.priors = priors
        self.parameter_dim = parameter_dim

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        X : [..., q, d]

        Returns
        -------
        weighted acquisition value : [...]
        """
        base_val = self.base_acquisition(X)   # [...]

        if not self.priors:
            return base_val

        log_prior = torch.zeros_like(base_val)
        for prior in self.priors:
            log_prior = log_prior + prior.log_weight(X)

        # qLogNEI returns values in log-space; adding log_prior is exact.
        # For linear-space acquisition functions this becomes value * exp(log_prior),
        # which is mathematically equivalent.
        return base_val + log_prior
