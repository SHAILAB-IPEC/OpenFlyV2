"""CosFly-VLA EG-FPO primitives (arXiv:2607.15004, equations 10--12).

The action Gaussian is distinct from a flow SDE transition density. Its mean
is obtained by differentiable deterministic integration. Configuration values
not specified by the paper must be recorded by the run, not inferred as facts.
"""
from dataclasses import dataclass
import math

import torch

from .sde_sampler import require_finite


@dataclass(frozen=True)
class EGFPOConfig:
    online_trajectories: int = 4
    flow_steps: int = 8
    action_std: tuple = (.1, .1, .1, .1)
    clip: float = .2
    dual_clip: float = 3.
    advantage_epsilon: float = 1e-8
    target_kl: float = .02
    expert_lr: float = 4e-8
    epochs: int = 2
    grad_norm: float = 1.
    context_cache_gb: float = 1.
    old_logprob_tolerance: float = .01
    # Fixed base noise makes the flow mean a function of state and parameters.
    # This is an explicit implementation choice; the paper does not specify it.
    flow_noise_seed: int = 42

    def __post_init__(self):
        if (type(self.online_trajectories) is not int or self.online_trajectories < 2
                or type(self.flow_steps) is not int or self.flow_steps < 1
                or type(self.epochs) is not int or self.epochs < 1):
            raise ValueError('Invalid EG-FPO trajectory/integration/update counts')
        values = (*self.action_std, self.clip, self.dual_clip, self.advantage_epsilon,
                  self.target_kl, self.expert_lr, self.grad_norm,
                  self.context_cache_gb, self.old_logprob_tolerance)
        if (len(self.action_std) != 4 or not all(math.isfinite(v) for v in values)
                or min(self.action_std) <= 0 or not 0 < self.clip < 1
                or self.dual_clip <= 1 or min(self.advantage_epsilon, self.target_kl,
                    self.expert_lr, self.grad_norm, self.old_logprob_tolerance) <= 0
                or self.context_cache_gb < 0):
            raise ValueError('Invalid EG-FPO numerical configuration')


@dataclass
class GaussianActionTrace:
    sample: torch.Tensor
    old_mean: torch.Tensor
    std: torch.Tensor
    old_log_prob: torch.Tensor
    initial: torch.Tensor
    is_expert: bool = False

    def cpu(self):
        return GaussianActionTrace(*(x.detach().cpu() for x in (
            self.sample, self.old_mean, self.std, self.old_log_prob, self.initial)),
            is_expert=self.is_expert)


def integrate_mean(velocity, initial, steps):
    """Euler flow integration with gradients through every integration step."""
    if type(steps) is not int or steps < 1:
        raise ValueError('Positive flow step count required')
    value = initial.detach().float().clone()
    for k in range(steps):
        value = value - velocity(value, 1. - k / steps).float() / steps
    require_finite(value, 'EG-FPO action mean')
    return value


def action_log_prob(sample, mean, std):
    """Joint diagonal Gaussian density over the entire sampled action chunk."""
    if sample.shape != mean.shape or sample.ndim != 3:
        raise ValueError('Matching BxHxD action tensors required')
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('Action standard deviation must be finite and positive')
    elements = -.5 * ((sample.detach().float() - mean.float()) / std).square()
    elements = elements - std.log() - .5 * math.log(2 * math.pi)
    result = elements.flatten(1).sum(1)
    require_finite(result, 'EG-FPO action log probability')
    return result


def relative_advantages(returns, epsilon=1e-8):
    """Population std plus epsilon, including the expert anchor; no floor/clip."""
    values = torch.as_tensor(returns, dtype=torch.float32)
    if values.ndim != 1 or values.numel() < 3 or epsilon <= 0:
        raise ValueError('Online trajectories plus expert anchor required')
    require_finite(values, 'EG-FPO returns')
    return (values - values.mean()) / (values.std(unbiased=False) + epsilon)


def dual_clipped_objective(new_logp, old_logp, advantage, clip=.2, dual_clip=3.):
    """PPO clipped objective, with a lower bound for negative advantages."""
    log_ratio = new_logp.float() - old_logp.detach().float()
    require_finite(log_ratio, 'EG-FPO log likelihood ratio')
    advantage = torch.as_tensor(advantage, device=log_ratio.device, dtype=log_ratio.dtype)
    # Apply the exact PPO/dual-clip bounds before exponentiation. Large ratios
    # are already constant branches of the objective; exp() must not overflow
    # before those branches are selected.
    positive = log_ratio.clamp(max=math.log1p(clip)).exp() * advantage
    negative = log_ratio.clamp(min=math.log(1 - clip), max=math.log(dual_clip)).exp() * advantage
    objective = torch.where(advantage < 0, negative, positive)
    # Diagnostics only: saturate ratios outside the float32 representable range.
    ratio = log_ratio.detach().clamp(max=math.log(torch.finfo(torch.float32).max) - 1.).exp()
    return objective, ratio


def online_gaussian_kl(mean, old_mean, std, *, is_expert=False):
    """Exact equal-variance KL; expert steps do not enter the KL monitor."""
    if is_expert:
        return None
    result = (.5 * ((mean.float() - old_mean.detach().float()) / std).square()).flatten(1).sum(1)
    require_finite(result, 'EG-FPO online KL')
    return result
