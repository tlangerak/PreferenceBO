import torch
import numpy as np
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.optim.optimize import optimize_acqf
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from parameter_priors import ParameterPrior, WeightedAcquisition

# some a
def branin_normalized(x: torch.Tensor) -> torch.Tensor:
    """x: [..., 2] in [0,1]^2 → scalar [...] (negated Branin, maximise)."""
    x1 = x[..., 0] * 15.0 - 5.0   # [-5, 10]
    x2 = x[..., 1] * 15.0          # [0, 15]
    a, b, c = 1.0, 5.1 / (4 * np.pi**2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)
    val = a * (x2 - b * x1**2 + c * x1 - r)**2 + s * (1 - t) * torch.cos(x1) + s
    return -val  # negate: higher is better


# ── simple BO loop ────────────────────────────────────────────────────────────

def run_bo(
    n_initial: int = 6,
    n_iter: int = 10,
    priors: list[ParameterPrior] | None = None,
    seed: int = 0,
    label: str = "run",
) -> float:
    """Return best objective found."""
    torch.manual_seed(seed)
    bounds = torch.stack([torch.zeros(2, dtype=torch.double), torch.ones(2, dtype=torch.double)])

    # initial Sobol samples
    train_x = draw_sobol_samples(bounds=bounds, n=1, q=n_initial, seed=seed).squeeze(0).double()
    train_y = branin_normalized(train_x).unsqueeze(-1)  # [n, 1]

    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]), seed=seed)

    for it in range(n_iter):
        model = SingleTaskGP(train_x, train_y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        base_acq = qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=train_x,
            sampler=sampler,
        )
        acq = WeightedAcquisition(base_acq, priors or [], parameter_dim=2) if priors else base_acq

        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=1,
            num_restarts=8,
            raw_samples=256,
            options={"batch_limit": 5, "maxiter": 100},
            sequential=True,
        )
        new_y = branin_normalized(candidate).unsqueeze(-1)
        train_x = torch.cat([train_x, candidate])
        train_y = torch.cat([train_y, new_y])

    best = train_y.max().item()
    print(f"[{label}] best = {best:.4f}  (last candidate: {candidate.squeeze().tolist()})")
    return best


# ── test scenarios ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # vanilla
    run_bo(label="vanilla")

    # soft-bound prior: restrict parameter 0 to [0.3, 0.7] (normalized)
    prior_bound = ParameterPrior.soft_bound(
        param_index=0,
        low=0.3,
        high=0.7,
        sharpness=20.0,   # steepness of the sigmoid walls
    )
    run_bo(priors=[prior_bound], label="soft_bound p0=[0.3,0.7]")

    # Gaussian prior: centre parameter 1 around 0.5
    prior_gauss = ParameterPrior.gaussian(
        param_index=1,
        mean=0.5,
        std=0.15,
    )
    run_bo(priors=[prior_gauss], label="gaussian p1 mean=0.5 std=0.15")

    # combined
    run_bo(priors=[prior_bound, prior_gauss], label="combined")
