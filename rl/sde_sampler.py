"""Flow-GRPO SDE in decreasing flow time, without a diffusers dependency.

Mathematical reference: yifan123/flow_grpo@879042cf5707f8b90daa98d147d7deac2317c5da
sd3_sde_with_logprob.py (MIT). Unlike upstream we SUM coordinate log densities.
"""
from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class SDEConfig:
    steps: int = 2
    eta: float = 0.05
    kernel: str = "flow_grpo"

    def __post_init__(self):
        if self.steps < 1 or not math.isfinite(self.eta) or self.eta < 0:
            raise ValueError("SDE requires steps >= 1 and finite eta >= 0")
        if self.kernel not in ("flow_grpo", "euler"):
            raise ValueError("Unknown SDE transition kernel")

    @property
    def grid(self):
        return tuple(1 - k / self.steps for k in range(self.steps + 1))


@dataclass
class FlowTrace:
    latents: Tensor                 # K+1, B, H, D; original, unclipped samples
    old_log_probs: Tensor           # K, B
    old_means: Tensor               # K, B, H, D
    variances: Tensor               # K; actual transition variance, including -dt
    config: SDEConfig

    def cpu(self):
        return FlowTrace(*(t.detach().cpu() for t in (
            self.latents, self.old_log_probs, self.old_means, self.variances)), self.config)


def require_finite(tensor: Tensor, name: str):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite {name}")


def transition(z: Tensor, velocity: Tensor, config: SDEConfig, k: int):
    if not 0 <= k < config.steps:
        raise ValueError("Invalid denoising index")
    z, velocity = z.float(), velocity.float()
    if z.shape != velocity.shape:
        raise ValueError("Velocity and latent shapes differ")
    require_finite(z, "latent")
    require_finite(velocity, "velocity")
    tau, next_tau = config.grid[k:k + 2]
    dt = next_tau - tau
    if config.kernel == "euler":
        # Valid conditional Markov exploration without assuming a standard-normal source.
        mean = z + dt * velocity
        variance = z.new_tensor(config.eta ** 2 * -dt)
        require_finite(mean, "transition mean")
        return mean, variance
    # At tau=1, upstream uses the next grid point in the denominator only.
    denominator = 1 - (config.grid[1] if k == 0 else tau)
    g2 = config.eta ** 2 * tau / denominator
    mean = z + dt * (velocity + g2 / (2 * tau) * (z + (1 - tau) * velocity))
    variance = z.new_tensor(g2 * -dt)
    require_finite(mean, "transition mean")
    return mean, variance


def gaussian_log_prob(sample: Tensor, mean: Tensor, variance: Tensor, mask: Tensor | None = None):
    """Summed coordinate log-density; `mask` (broadcast to one sample) restricts the sum."""
    if sample.shape != mean.shape or sample.ndim < 2:
        raise ValueError("Expected matching batched samples and means")
    if not torch.isfinite(variance).all() or not (variance > 0).all():
        raise ValueError("Gaussian likelihood requires positive variance; ODE has no density")
    elementwise = -0.5 * ((sample.detach().float() - mean.float()).square() / variance
                          + torch.log(variance) + math.log(2 * math.pi))
    if mask is not None:
        elementwise = elementwise * mask.to(elementwise).expand_as(elementwise)
    result = elementwise.flatten(1).sum(1)
    require_finite(result, "log probability")
    return result


def gaussian_kl(mean: Tensor, reference_mean: Tensor, variance: Tensor, mask: Tensor | None = None):
    if not (variance > 0).all():
        raise ValueError("KL requires positive transition variance")
    elementwise = (mean.float() - reference_mean.detach().float()).square() / (2 * variance)
    if mask is not None:
        elementwise = elementwise * mask.to(elementwise).expand_as(elementwise)
    return elementwise.flatten(1).sum(1)


def independent_noise(shape, *, device, generator):
    """One RNG stream per trajectory, invariant to batch order and compaction."""
    if isinstance(generator, (list, tuple)):
        if len(generator) != shape[0]:
            raise ValueError("One generator is required per batch row")
        return torch.cat([torch.randn((1, *shape[1:]), device=device, dtype=torch.float32,
                                     generator=g) for g in generator], dim=0)
    return torch.randn(shape, device=device, dtype=torch.float32, generator=generator)


@torch.no_grad()
def sample_with_trace(velocity: Callable, initial: Tensor, config: SDEConfig,
                      generator: torch.Generator):
    if config.eta == 0:
        raise ValueError("Use sample_ode for eta=0, never create a zero-variance trace")
    z = initial.detach().float()
    latents, means, variances, logps = [z.clone()], [], [], []
    for k, tau in enumerate(config.grid[:-1]):
        mean, variance = transition(z, velocity(z, tau), config, k)
        z = mean + variance.sqrt() * independent_noise(z.shape, device=z.device, generator=generator)
        logps.append(gaussian_log_prob(z, mean, variance))
        latents.append(z.clone())
        means.append(mean)
        variances.append(variance)
    trace = FlowTrace(torch.stack(latents), torch.stack(logps), torch.stack(means),
                      torch.stack(variances), config)
    return z, trace


def evaluate_trace(velocity: Callable, trace: FlowTrace, *, device=None):
    config = trace.config
    if config.eta <= 0 or trace.latents.shape[0] != config.steps + 1:
        raise ValueError("Invalid training trace")
    latents = trace.latents.detach().to(device=device, dtype=torch.float32)
    means, logps = [], []
    for k, tau in enumerate(config.grid[:-1]):
        mean, variance = transition(latents[k], velocity(latents[k], tau), config, k)
        if not torch.allclose(variance, trace.variances[k].to(variance), atol=1e-8, rtol=1e-6):
            raise ValueError("Stored trace variance differs from sampler configuration")
        logps.append(gaussian_log_prob(latents[k + 1], mean, variance))
        means.append(mean)
    return torch.stack(logps), torch.stack(means)


@torch.no_grad()
def sample_ode(velocity: Callable, initial: Tensor, steps: int = 2):
    if steps < 1:
        raise ValueError("steps must be positive")
    # Preserve the original sampler's latent dtype and Euler arithmetic.
    z = initial.clone()
    dt = -1.0 / steps
    for k in range(steps):
        v = velocity(z, 1.0 + k * dt).to(z.dtype)
        z = z + dt * v
        require_finite(z, "ODE sample")
    return z
