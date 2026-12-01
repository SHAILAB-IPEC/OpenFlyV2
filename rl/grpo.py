"""Per-factor clipping and exact equal-variance KL with fixed group weights."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
import time

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from . import distributed as coordination
from .contracts import ContractError, digest
from .sde_sampler import evaluate_trace, gaussian_kl, gaussian_log_prob, require_finite

LAST_TRANSITION_MASKS = ("none", "executed_rows", "executed")


@dataclass(frozen=True)
class GRPOConfig:
    expert_lr: float = 1e-5
    clip: float = .1
    epochs: int = 2
    beta_flow: float = .01
    grad_norm: float = 1.0
    old_logprob_tolerance: float = .01
    # Restrict the LAST denoising transition's ratio to coordinates that can
    # affect reward. 'executed_rows': rows up to the terminal row, stop row only
    # its stop coordinate. 'executed': additionally drop constant coordinates
    # (decode bounds lo==hi, or simulator z disabled). Earlier transitions stay
    # whole: rows are coupled through the expert. Unbiased; removes zero-mean noise.
    last_transition_mask: str = "none"
    mask_kl: bool = False
    # Keep each decision's frozen VLM/MAM prefix context on the device across epochs,
    # up to this many GB per rank (0: recompute every epoch, as before). The context
    # does not depend on trainable weights, so reuse is exact; the reference means are
    # always reused (tiny). Decisions beyond the budget are recomputed.
    context_cache_gb: float = 0.0

    def __post_init__(self):
        if self.last_transition_mask not in LAST_TRANSITION_MASKS or type(self.mask_kl) is not bool:
            raise ValueError("Invalid last-transition mask configuration")
        if not math.isfinite(self.context_cache_gb) or self.context_cache_gb < 0:
            raise ValueError("context_cache_gb must be a nonnegative number")
        if (not all(math.isfinite(v) for v in (self.expert_lr, self.clip, self.beta_flow, self.grad_norm, self.old_logprob_tolerance))
                or min(self.expert_lr, self.grad_norm) <= 0
                or not 0 < self.clip < 1 or self.epochs < 1 or self.beta_flow < 0):
            raise ValueError("Invalid GRPO configuration")
        if not 0 < self.old_logprob_tolerance < math.log1p(self.clip):
            raise ValueError('Old-policy replay tolerance must be positive and tighter than PPO clipping')


def last_transition_mask(decision, member, constant=None):
    """(H, D) coordinates of the final sampled chunk that can influence the outcome.

    Rows after the last executed row never ran; a stop row's motion is zeroed, so
    only its stop coordinate matters; `constant` marks dims whose executed value
    cannot vary. The stopping row depends only on earlier rows, so dropping the
    rest leaves the policy gradient unbiased.
    """
    horizon, dims = decision.flow.latents.shape[-2:]
    executed = len(decision.primitive_indices)
    if not 1 <= executed <= horizon:
        raise ContractError("Decision must execute between one and H native actions")
    stopped = member.primitives[decision.primitive_indices[-1]].receipt["execution"]["executed_action"][-1] == 1
    mask = torch.zeros(horizon, dims)
    mask[:executed] = 1
    if constant is not None:
        mask[:executed] *= 1 - constant.float()
    if stopped:
        mask[executed - 1] = 0
        mask[executed - 1, dims - 1] = 1
    return mask


@dataclass(frozen=True)
class AdaptiveLRConfig:
    """Keep the LAST epoch's clip fraction (the first epoch is on-policy, ratio 1) in a band."""
    enabled: bool = False
    clip_fraction_band: tuple = (.03, .15)
    factor: float = 1.25   # multiply / divide the lr when the (smoothed) clip fraction leaves the band
    min_lr: float = 1e-8
    max_lr: float = 1e-6
    ema: float = .5        # smoothing of the per-batch clip fraction (0: none)

    def __post_init__(self):
        if len(self.clip_fraction_band) != 2:
            raise ValueError('clip_fraction_band is [low, high]')
        low, high = self.clip_fraction_band
        if (type(self.enabled) is not bool or not 0 <= low < high <= 1 or not self.factor > 1
                or not 0 < self.min_lr <= self.max_lr or not 0 <= self.ema < 1):
            raise ValueError('Invalid adaptive_lr configuration')


class AdaptiveLR:
    def __init__(self, config=AdaptiveLRConfig()):
        self.config, self.smoothed = config, None

    def step(self, learner, update):
        """Return (new lr, info) from one update's metrics and apply it to the optimizer."""
        lr = learner.optimizer.param_groups[0]['lr']
        epochs = update.get('epoch_clip_fraction') or []
        if not self.config.enabled or len(epochs) < 2:
            return lr, None
        value = epochs[-1]
        self.smoothed = value if self.smoothed is None else self.config.ema * self.smoothed + (1 - self.config.ema) * value
        low, high = self.config.clip_fraction_band
        new = lr
        if self.smoothed < low:
            new = min(self.config.max_lr, lr * self.config.factor)
        elif self.smoothed > high:
            new = max(self.config.min_lr, lr / self.config.factor)
        for group in learner.optimizer.param_groups:
            group['lr'] = new
        return new, {'clip_fraction': value, 'smoothed': self.smoothed, 'old_lr': lr, 'new_lr': new}

    def state_dict(self):
        return {'smoothed': self.smoothed}

    def load_state_dict(self, state):
        self.smoothed = state['smoothed']


class ContextCache:
    """Per-update store of frozen prefix contexts and reference means, keyed by decision.

    A plain object (not a dict) so DDP passes it through to forward() unchanged."""
    def __init__(self, budget_bytes=0):
        self.budget, self.bytes = int(budget_bytes), 0
        self.contexts, self.references = {}, {}
        self.hits = self.misses = 0
        self.seconds = {'prepare': 0., 'reference': 0., 'decision_total': 0.}

    def context(self, decision, compute):
        key = id(decision)
        if key in self.contexts:
            self.hits += 1
            return self.contexts[key]
        self.misses += 1
        cuda = self.budget > 0 and torch.cuda.is_available() and torch.cuda.is_initialized()
        before = torch.cuda.memory_allocated() if cuda else 0
        value = compute()
        # Never keep anything that carries an autograd graph (it must be frozen).
        if self.budget > 0 and not any(t.requires_grad for t in context_tensors(value)):
            # Retained device memory also counts tensors the attribute walk cannot see.
            size = max(tensor_bytes(value), torch.cuda.memory_allocated() - before if cuda else 0)
            if self.bytes + size <= self.budget:
                self.contexts[key], self.bytes = value, self.bytes + size
        return value

    def reference(self, decision, compute):
        key = id(decision)
        if key not in self.references:
            self.references[key] = compute()
        return self.references[key]


def context_tensors(value, depth=0, seen=None):
    """Distinct tensors reachable from a context (dicts, lists, cache objects' attributes)."""
    seen = set() if seen is None else seen
    if id(value) in seen or depth > 6:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
        return
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, (list, tuple)):
        items = value
    elif hasattr(value, '__dict__') and not isinstance(value, (nn.Module, type)):
        items = vars(value).values()
    else:
        return
    for item in items:
        yield from context_tensors(item, depth + 1, seen)


def tensor_bytes(value):
    storages = {(t.untyped_storage().data_ptr(), t.device): t.untyped_storage().nbytes() for t in context_tensors(value)}
    return sum(storages.values())


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def clipped_objective(new_logp, old_logp, advantage, epsilon):
    log_ratio = new_logp.float() - old_logp.detach().to(new_logp).float()
    ratio = log_ratio.exp()
    require_finite(ratio, "probability ratio")
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    return objective, ratio


class DecisionObjective(nn.Module):
    def __init__(self, policy, config):
        super().__init__()
        self.policy, self.config = policy, config

    def forward(self, decision=None, advantage=0.0, weight=1.0, validate_old=False, mask=None, cache=None):
        # Every trainable parameter participates, including immediate-stop and padding
        # ranks. This makes the final DDP zero-forward a safe reduction barrier.
        zero = sum(p.reshape(-1)[0] * 0 for _, p in self.policy.trainable_named_parameters())
        if decision is None:
            return zero, {}
        policy, config = self.policy, self.config
        cache = ContextCache() if cache is None else cache
        device = policy.backend.device
        tick = time.perf_counter()
        context = cache.context(decision, lambda: policy.backend.prepare(
            decision.context, decision.history_seed, prefix_width=getattr(decision, 'prefix_width', None)))
        _synchronize(device)
        cache.seconds['prepare'] += time.perf_counter() - tick
        # The stop coordinate is part of the same Hx4 stochastic flow path.
        # Never discard a trace because its decoded action stops the episode.
        if decision.flow is None or decision.flow.config != policy.sde:
            raise ContractError("Missing action trace or sampler version mismatch")
        trace = decision.flow
        logps, means = evaluate_trace(lambda z, tau: policy.backend.velocity(context, z, tau),
                                      trace, device=policy.backend.device)
        replay_error = float((logps.detach()-trace.old_log_probs.to(logps)).abs().max()) if validate_old else 0.
        if replay_error > config.old_logprob_tolerance:
            raise ContractError(f'Old-policy action likelihood changed on replay: {replay_error:.6g}; check precision/batching/context')
        tick = time.perf_counter()

        def reference():
            with torch.no_grad():
                return evaluate_trace(lambda z, tau: policy.reference_backend.velocity(context, z, tau),
                                      trace, device=policy.backend.device)[1]
        ref_means = cache.reference(decision, reference)
        _synchronize(device)
        cache.seconds['reference'] += time.perf_counter() - tick
        old_logps = trace.old_log_probs.to(logps)
        last = policy.sde.steps - 1
        if mask is not None:
            # Exact old density under the same mask, from the stored old means.
            latents = trace.latents.to(device=means.device, dtype=torch.float32)
            variance = trace.variances[last].to(means)
            logps = torch.cat([logps[:last], gaussian_log_prob(latents[last + 1], means[last], variance, mask)[None]])
            old_logps = torch.cat([old_logps[:last], gaussian_log_prob(
                latents[last + 1], trace.old_means[last].to(means), variance, mask)[None]])
        flow_objective, flow_ratios = clipped_objective(logps, old_logps, advantage, config.clip)
        per_step_kl = torch.stack([gaussian_kl(means[k], ref_means[k], trace.variances[k].to(means),
                                               mask if mask is not None and config.mask_kl and k == last else None)
                                  for k in range(policy.sde.steps)])
        kl_flow = per_step_kl.sum()
        objective = flow_objective.sum() - config.beta_flow * kl_flow
        ratios = [flow_ratios.detach().flatten()]
        loss = zero - objective * weight
        require_finite(loss, "GRPO loss")
        ratios = torch.cat(ratios)
        with torch.no_grad():
            # Trust-region monitors vs the sampling policy: exact Gaussian KL of the full
            # transitions (from the stored old means) and the k3 estimate from the ratios.
            kl_old = sum(float(gaussian_kl(means[k], trace.old_means[k].to(means), trace.variances[k].to(means)).sum())
                         for k in range(policy.sde.steps))
            log_ratio = ratios.log()
            approx_kl_old = float((ratios - 1 - log_ratio).mean())
        metrics = {"loss": float(loss.detach()),
                   "old_logprob_error": replay_error,
                   "flow_kl": float(kl_flow.detach()), "ratio_mean": float(ratios.mean()),
                   "clip_fraction": float(((ratios - 1).abs() > config.clip).float().mean()),
                   "kl_old": kl_old, "approx_kl_old": approx_kl_old,
                   "masked_fraction": 0. if mask is None else float(1 - mask.float().mean())}
        return loss, metrics


class GRPOLearner:
    def __init__(self, policy, config=GRPOConfig()):
        self.policy, self.config = policy, config
        self.optimizer = torch.optim.AdamW(
            [p for _, p in policy.trainable_named_parameters()], lr=config.expert_lr, weight_decay=0.0)
        self.objective = DecisionObjective(policy, config)
        if coordination.active():
            device = policy.backend.device
            self.objective = DistributedDataParallel(self.objective,
                device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False,
                find_unused_parameters=False)
        self.update_step = 0
        self._constant_dims = {}

    def constant_dims(self, env_id, z_enabled):
        """Decoded coordinates that are fixed in this scene (bounds lo==hi or z disabled)."""
        key = (env_id, bool(z_enabled))
        if key not in self._constant_dims:
            backend = self.policy.backend
            ones = torch.ones(1, 1, backend.action_dim, device=backend.device)
            with torch.no_grad():
                lo, hi = backend.decode(-ones, env_id)[0, 0].cpu(), backend.decode(ones, env_id)[0, 0].cpu()
            constant = (lo == hi).float()
            constant[-1] = 0  # the stop coordinate is never constant
            if not z_enabled:
                constant[2] = 1
            self._constant_dims[key] = constant
        return self._constant_dims[key]

    def masks_for(self, group, member):
        mode = self.config.last_transition_mask
        if mode == "none":
            return [None] * len(member.decisions)
        constant = (self.constant_dims(group.env_id, group.metadata.get("rollout_z_enabled", True))
                    if mode == "executed" else None)
        return [last_transition_mask(d, member, constant) for d in member.decisions]

    def update(self, groups, *, policy_version, expected_envs=None, expected_groups=None):
        error = None
        try:
            for group in groups:
                if (group.policy_version != policy_version or len(group.members) != 4
                        or sorted(m.member_id for m in group.members) != list(range(4))):
                    raise ContractError("Incomplete or stale group")
                if group.sampler_version != digest(asdict(self.policy.sde)):
                    raise ContractError("Sampler version changed since collection")
                if group.advantages is None or len(group.advantages) != len(group.members):
                    raise ContractError("Missing group advantages")
                if not all(math.isfinite(float(a)) for a in group.advantages):
                    raise ContractError("Nonfinite group advantages")
                if (group.metadata.get("execute_horizon") not in (1, 3, 12)
                        or group.metadata["execute_horizon"] > self.policy.backend.horizon):
                    raise ContractError("Invalid group execution horizon")
                for member in group.members:
                    if (not member.decisions or not member.primitives or not 1 <= member.effective_budget <= 200
                            or len(member.primitives) > member.effective_budget
                            or not member.primitives[-1].receipt["lifecycle"]["rollout_complete"]):
                        raise ContractError("Incomplete member trajectory")
                    if any(d.policy_version != policy_version for d in member.decisions):
                        raise ContractError("Mixed decision versions")
        except Exception as exc:
            error = exc
        coordination.check_errors(error, "group validation")
        summaries = coordination.gather([(g.group_id, g.env_id, len(g.members)) for g in groups])
        flat = [entry for entries in summaries for entry in entries]
        if not flat or len({row[0] for row in flat}) != len(flat):
            raise ContractError("Empty or duplicated global group batch")
        if expected_groups is not None and len(flat) != expected_groups:
            raise ContractError("Global group quota incomplete")
        if expected_envs is not None and sorted(row[1] for row in flat) != sorted(expected_envs):
            raise ContractError("Environment quotas differ from the predeclared batch")
        global_groups = len(flat)
        metrics = []
        cache = ContextCache(self.config.context_cache_gb * 2**30)
        device = self.policy.backend.device
        step_seconds = 0.
        for epoch in range(self.config.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            error = None
            # Different ranks may process different numbers of decisions. No
            # gradient collectives until all local backwards have completed.
            sync_context = self.objective.no_sync() if coordination.active() else nullcontext()
            try:
                with sync_context:
                    for group in groups:
                        budget = group.members[0].effective_budget
                        c_max = self.policy.sde.steps * math.ceil(budget / group.metadata["execute_horizon"])
                        weight = coordination.world_size() / (global_groups * len(group.members) * c_max)
                        for member, advantage in zip(group.members, group.advantages):
                            if member.effective_budget != budget:
                                raise ContractError("Group budgets differ")
                            for decision, mask in zip(member.decisions, self.masks_for(group, member)):
                                tick = time.perf_counter()
                                loss, stats = self.objective(decision, float(advantage), weight,
                                                             validate_old=epoch == 0, mask=mask, cache=cache)
                                loss.backward()
                                _synchronize(device)
                                cache.seconds['decision_total'] += time.perf_counter() - tick
                                metrics.append({**stats, "epoch": epoch})
                for _, parameter in self.policy.trainable_named_parameters():
                    if parameter.grad is not None:
                        require_finite(parameter.grad, "local gradient")
            except Exception as exc:
                error = exc
            coordination.check_errors(error, "local learner backward")
            # DDP synchronizes the accumulated gradients in this common pass.
            # CUDA DDP's input mover rejects an entirely empty args/kwargs
            # tuple (CPU/Gloo bypasses it). Pass the explicit padding decision.
            tick = time.perf_counter()
            zero, _ = self.objective(None)
            zero.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for _, p in self.policy.trainable_named_parameters()],
                                                  self.config.grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            _synchronize(device)
            step_seconds += time.perf_counter() - tick
            self.update_step += 1
            self.policy.backend.clear_cache()
        coordination.assert_equal_weights(self.policy)
        keys = ("loss", "clip_fraction", "flow_kl")
        epoch_keys = ("clip_fraction", "flow_kl", "kl_old", "approx_kl_old")
        totals = coordination.gather({"count": len(metrics),
            "old_logprob_error": max((m['old_logprob_error'] for m in metrics), default=0.), **{
            key: sum(m[key] for m in metrics) for key in keys},
            "epochs": [{"count": sum(m["epoch"] == e for m in metrics),
                        **{key: sum(m[key] for m in metrics if m["epoch"] == e) for key in epoch_keys}}
                       for e in range(self.config.epochs)],
            "seconds": {**cache.seconds, "optimizer": step_seconds},
            "cache": {"hits": cache.hits, "misses": cache.misses, "gb": cache.bytes / 2**30}})
        count = sum(t["count"] for t in totals)
        per_epoch = {key: [sum(t["epochs"][e][key] for t in totals) / max(1, sum(t["epochs"][e]["count"] for t in totals))
                           for e in range(self.config.epochs)] for key in epoch_keys}
        return {"optimizer_steps": self.update_step, "decisions_evaluated": count,
                "max_old_logprob_error": max(t['old_logprob_error'] for t in totals),
                "grad_norm": float(norm), "lr": self.optimizer.param_groups[0]["lr"],
                **{"epoch_" + key: value for key, value in per_epoch.items()},
                # Slowest rank per phase: the update waits for it.
                "seconds_max_rank": {key: max(t["seconds"][key] for t in totals) for key in totals[0]["seconds"]},
                "context_cache": {"hits": sum(t["cache"]["hits"] for t in totals),
                                  "misses": sum(t["cache"]["misses"] for t in totals),
                                  "max_rank_gb": max(t["cache"]["gb"] for t in totals)},
                **{
                    "mean_" + key: sum(t[key] for t in totals) / max(1, count)
                    / (coordination.world_size() if key == "loss" else 1) for key in keys}}
