import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.optim.optimize import optimize_acqf
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from parameter_priors import ParameterPrior, ParameterSpace


class PriorWeightedAcquisition(AcquisitionFunction):
    """Adds log-prior weights to a log-space acquisition (e.g. qLogNEI).
    THE ACQUISITION FUNCTION BEING IN LOG-SPACE IS VITAL. OTHERWISE THE SUMMATION IN FORWARD SHOULD BE A MULTIPLICATION
    """

    def __init__(self, base_acq: AcquisitionFunction, priors: list[ParameterPrior]) -> None:
        super().__init__(model=base_acq.model)
        self.base_acq = base_acq
        self.priors = priors

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        val = self.base_acq(X)
        for p in self.priors:
            val = val + p.log_weight(X)
        return val


# some abritrary ground truth function, because I dont have unity installed. Rosenbrock is pretty standard. 
# Rosenbrock in normalized [0,1]^2, mapped to [-2,2]^2
def rosenbrock_normalized(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0] * 4.0 - 2.0   # [-2, 2]
    x2 = x[..., 1] * 4.0 - 2.0
    val = (1 - x1) ** 2 + 100 * (x2 - x1 ** 2) ** 2
    return -val  # negate: higher is better


# ── BO loop ───────────────────────────────────────────────────────────────────

def run_bo(
    n_initial: int = 6,
    n_iter: int = 15,
    priors: list[ParameterPrior] | None = None,
    prior_update_fn=None,   # callable(iteration, train_x, train_y) -> list[ParameterPrior] | None
    seed: int = 0,
    label: str = "run",
) -> dict:
    """
    Run BO and return a results dict with per-iteration history.

    prior_update_fn: optional callback called each iteration to update priors
        on the fly. Receives (iteration, train_x, train_y), returns a new
        list of ParameterPrior (or None to keep current priors).
    """
    torch.manual_seed(seed)
    bounds = torch.stack([torch.zeros(2, dtype=torch.double), torch.ones(2, dtype=torch.double)])

    train_x = draw_sobol_samples(bounds=bounds, n=1, q=n_initial, seed=seed).squeeze(0).double()
    train_y = rosenbrock_normalized(train_x).unsqueeze(-1)

    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]), seed=seed)

    active_priors = list(priors) if priors else []
    history = []  # list of {x, y, best_so_far}

    for it in range(n_iter):
        # online prior update 
        # THIS IS JUST FOR TESTING. IN ONE SETTING WE UPDATE THE PRIOR AFTER N STEPS. 
        if prior_update_fn is not None:
            updated = prior_update_fn(it, train_x, train_y)
            if updated is not None:
                active_priors = updated

        model = SingleTaskGP(train_x, train_y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        # STANARD ACQUISITION FUNCTION, THAT PASCAL AND MARK ALSO USE. 
        base_acq = qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=train_x,
            sampler=sampler,
        )
        
        # UPDATE THE ACQUISITION FUNCTION WITH A PRIOR. THIS IS THE CORE PART AND THE MAIN CHANGE THE ORIGINAL LIBRARY SHOULD NEED. 
        acq_fn = PriorWeightedAcquisition(base_acq, active_priors) if active_priors else base_acq

        # STANDARD OPTIMIZATING THE ACQUISITION FUNCTION. 
        candidate, _ = optimize_acqf(
            acq_function=acq_fn,
            bounds=bounds,
            q=1,
            num_restarts=8,
            raw_samples=256,
            options={"batch_limit": 5, "maxiter": 100},
            sequential=True,
        )
        
        # JUST SYNTHIC UPDATING SO I DONT HAVE TO CLICK PREFERENCES. 
        new_y = rosenbrock_normalized(candidate).unsqueeze(-1)
        train_x = torch.cat([train_x, candidate])
        train_y = torch.cat([train_y, new_y])

        history.append({
            "x": candidate.squeeze().tolist(),
            "y": new_y.item(),
            "best": train_y.max().item(),
        })

    best = train_y.max().item()
    print(f"[{label}] best = {best:.4f}  (last candidate: {candidate.squeeze().tolist()})")
    return {
        "label": label,
        "history": history,
        "train_x": train_x,
        "train_y": train_y,
        "n_initial": n_initial,
        "priors": list(priors) if priors else [],
    }


# ── plotting ──────────────────────────────────────────────────────────────────

def _draw_priors(ax, priors: list):
    """Overlay prior regions on a 2-D scatter axes (x0=col0, x1=col1)."""
    for prior in priors:
        idx = prior.param_index
        if prior.kind == "soft_bound":
            lo, hi = prior.low, prior.high
            if idx == 0:   # vertical band
                ax.axvspan(lo, hi, alpha=0.15, color="cyan", zorder=2)
                ax.axvline(lo, color="cyan", linewidth=1.2, linestyle="--", zorder=2)
                ax.axvline(hi, color="cyan", linewidth=1.2, linestyle="--", zorder=2)
            else:          # horizontal band
                ax.axhspan(lo, hi, alpha=0.15, color="cyan", zorder=2)
                ax.axhline(lo, color="cyan", linewidth=1.2, linestyle="--", zorder=2)
                ax.axhline(hi, color="cyan", linewidth=1.2, linestyle="--", zorder=2)

        elif prior.kind == "gaussian":
            mu, sigma = prior.mean, prior.std
            for k, alpha in [(1, 0.18), (2, 0.09)]:
                lo, hi = mu - k * sigma, mu + k * sigma
                if idx == 0:
                    ax.axvspan(lo, hi, alpha=alpha, color="orange", zorder=2)
                else:
                    ax.axhspan(lo, hi, alpha=alpha, color="orange", zorder=2)
            ax.axvline(mu, color="orange", linewidth=1.2, linestyle="--", zorder=2) if idx == 0 \
                else ax.axhline(mu, color="orange", linewidth=1.2, linestyle="--", zorder=2)


def plot_results(results: list[dict], save_path: str = "bo_results.png"):
    """Plot convergence curves and final sample distributions side by side."""
    import numpy as np

    n = len(results)
    fig = plt.figure(figsize=(6 * n, 10))
    gs = gridspec.GridSpec(2, n, hspace=0.4, wspace=0.3)

    # contour of the objective — clip to top 10% of range so detail is visible
    res = 200
    grid = torch.linspace(0, 1, res, dtype=torch.double)
    xx, yy = torch.meshgrid(grid, grid, indexing="ij")
    xy = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
    zz = rosenbrock_normalized(xy).reshape(res, res).numpy()
    vmin = np.percentile(zz, 60)   # clip the deep-bad region
    vmax = zz.max()

    for col, r in enumerate(results):
        label = r["label"]
        history = r["history"]
        train_x = r["train_x"].numpy()
        n_initial = r.get("n_initial", 0)
        priors = r.get("priors", [])

        # convergence curve
        ax_conv = fig.add_subplot(gs[0, col])
        bests = [h["best"] for h in history]
        ax_conv.plot(range(1, len(bests) + 1), bests, marker="o", linewidth=2)
        ax_conv.set_title(f"{label}\nConvergence", fontsize=9)
        ax_conv.set_xlabel("BO iteration")
        ax_conv.set_ylabel("Best value so far")
        ax_conv.grid(True, alpha=0.3)

        # scatter: objective contour + prior overlays + separated init/BO points
        ax_scat = fig.add_subplot(gs[1, col])
        ax_scat.contourf(
            xx.numpy(), yy.numpy(), zz,
            levels=40, cmap="Greys_r", alpha=0.85,
            vmin=vmin, vmax=vmax,
        )

        _draw_priors(ax_scat, priors)

        init_x = train_x[:n_initial]
        bo_x   = train_x[n_initial:]
        n_bo   = len(bo_x)

        # initial samples: grey crosses
        ax_scat.scatter(
            init_x[:, 0], init_x[:, 1],
            marker="x", s=60, color="white", linewidths=1.2,
            zorder=4, label="initial",
        )

        # BO samples: colored by iteration order (early=blue, late=red)
        if n_bo > 0:
            order = np.arange(n_bo)
            sc = ax_scat.scatter(
                bo_x[:, 0], bo_x[:, 1],
                c=order, cmap="cool", s=55,
                edgecolors="white", linewidths=0.5,
                zorder=5, label="BO samples",
            )
            cbar = plt.colorbar(sc, ax=ax_scat)
            cbar.set_label("BO iteration", fontsize=7)
            cbar.set_ticks([0, n_bo - 1])
            cbar.set_ticklabels(["early", "late"], fontsize=7)

        ax_scat.legend(fontsize=7, loc="upper right")
        ax_scat.set_title(f"{label}\nSamples", fontsize=9)
        ax_scat.set_xlabel("x0 (normalized)")
        ax_scat.set_ylabel("x1 (normalized)")
        ax_scat.set_xlim(0, 1)
        ax_scat.set_ylim(0, 1)

    plt.suptitle("Bayesian Optimization — Rosenbrock (negated)", fontsize=12, y=1.01)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    print(f"Plot saved to {save_path}")
    plt.show()


# ── test scenarios ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # The Rosenbrock test function lives in [-2, 2]^2 (mapped internally to [0,1]^2).
    # We define the space in raw units so priors can be expressed naturally.
    # A colleague using a real simulator would do exactly this with their own ranges.
    space = ParameterSpace([
        ("x0", -2.0, 2.0),   # raw range for parameter 0
        ("x1", -2.0, 2.0),   # raw range for parameter 1
    ])

    all_results = []

    # SETTING 1: vanilla — no priors
    all_results.append(run_bo(label="vanilla"))

    # SETTING 2: soft-bound prior in raw units: prefer x0 in [-0.8, 0.8]
    all_results.append(run_bo(
        priors=[space.soft_bound("x0", low=-0.8, high=0.8, sharpness=200.0)],
        label="soft_bound x0=[-0.8, 0.8]",
    ))

    # SETTING 3: Gaussian prior in raw units: prefer x1 near 0.0 (centre of [-2, 2])
    all_results.append(run_bo(
        priors=[space.gaussian("x1", mean=0.0, std=0.6)],
        label="gaussian x1 mu=0.0",
    ))

    # SETTING 4: online update in raw units — start broad, tighten after iteration 5
    def tighten_after_5(it, train_x, train_y):
        if it == 5:
            print("  [online] tightening x0 prior to [-0.4, 0.4]")
            return [space.soft_bound("x0", low=-0.4, high=0.4, sharpness=200.0)]
        return None  # keep current priors

    all_results.append(run_bo(
        priors=[space.soft_bound("x0", low=-1.6, high=1.6)],
        prior_update_fn=tighten_after_5,
        label="online update x0",
    ))

    plot_results(all_results)
