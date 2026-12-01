"""Expert-guided Gaussian action PPO with group-relative advantages."""
from contextlib import nullcontext
from dataclasses import asdict
import math
import time

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from . import distributed as coordination
from .contracts import ContractError, digest
from .eg_fpo import action_log_prob, dual_clipped_objective, online_gaussian_kl
from .grpo import ContextCache, _synchronize
from .sde_sampler import require_finite


class EGFPOObjective(nn.Module):
    def __init__(self, policy, config):
        super().__init__()
        self.policy, self.config = policy, config

    def forward(self, decision=None, advantage=0., weight=1., validate_old=False, cache=None):
        zero = sum(p.reshape(-1)[0] * 0 for _, p in self.policy.trainable_named_parameters())
        if decision is None:
            return zero, {}
        trace = decision.gaussian
        if trace is None or decision.flow is not None:
            raise ContractError('EG-FPO requires an action Gaussian, not an SDE density')
        config, policy = self.config, self.policy
        cache = ContextCache() if cache is None else cache
        tick = time.perf_counter()
        prepared = cache.context(decision, lambda: policy.backend.prepare(decision.context,
                                      decision.history_seed, prefix_width=decision.prefix_width))
        _synchronize(policy.backend.device)
        cache.seconds['prepare'] += time.perf_counter() - tick
        mean = policy.mean(prepared, trace.initial.to(policy.backend.device))
        std = trace.std.to(mean)
        configured = torch.tensor(config.action_std, device=mean.device, dtype=torch.float32)
        if not torch.equal(std, configured):
            raise ContractError('Sampled action variance differs from pinned configuration')
        old_logp = trace.old_log_prob.to(mean)
        logp = action_log_prob(trace.sample.to(mean), mean, std)
        replay_error = float((logp.detach() - old_logp).abs().max()) if validate_old else 0.
        if replay_error > config.old_logprob_tolerance:
            raise ContractError(f'EG-FPO old action log-prob changed on replay: {replay_error}')
        objective, ratio = dual_clipped_objective(logp, old_logp, advantage, config.clip, config.dual_clip)
        loss = zero - objective.sum() * weight
        require_finite(loss, 'EG-FPO loss')
        with torch.no_grad():
            online_kl = online_gaussian_kl(mean, trace.old_mean.to(mean), std, is_expert=trace.is_expert)
        return loss, {'loss': float(loss.detach()), 'clip_fraction': float(((ratio - 1).abs() > config.clip).float().mean()),
                      'online_kl': None if online_kl is None else float(online_kl.mean()),
                      'old_logprob_error': replay_error, 'is_expert': trace.is_expert,
                      'ratio_min': float(ratio.min().detach()), 'ratio_max': float(ratio.max().detach())}


class EGFPOLearner:
    def __init__(self, policy, config):
        self.policy, self.config = policy, config
        self.optimizer = torch.optim.AdamW([p for _, p in policy.trainable_named_parameters()],
                                           lr=config.expert_lr, weight_decay=0.)
        self.objective = EGFPOObjective(policy, config)
        if coordination.active():
            device = policy.backend.device
            self.objective = DistributedDataParallel(self.objective,
                device_ids=[device.index] if device.type == 'cuda' else None,
                broadcast_buffers=False, find_unused_parameters=False)
        self.update_step = 0

    def update(self, groups, *, policy_version, expected_envs=None, expected_groups=None):
        error = None
        try:
            for group in groups:
                if group.sampler_version != digest({'algorithm': 'eg_fpo', **asdict(self.config)}):
                    raise ContractError('EG-FPO sampler configuration changed')
                if group.policy_version != policy_version or len(group.members) != self.config.online_trajectories + 1:
                    raise ContractError('Incomplete or stale EG-FPO group')
                if group.advantages is None or len(group.advantages) != len(group.members):
                    raise ContractError('Missing EG-FPO group advantages')
                if not torch.isfinite(group.advantages).all():
                    raise ContractError('Nonfinite EG-FPO advantages')
                for index, member in enumerate(group.members):
                    if member.member_id != index or not member.decisions or not member.primitives:
                        raise ContractError('Incomplete EG-FPO trajectory')
                    if not member.primitives[-1].receipt['lifecycle']['rollout_complete']:
                        raise ContractError('Nonterminal EG-FPO trajectory')
                    for decision in member.decisions:
                        if (decision.policy_version != policy_version or decision.gaussian is None
                                or decision.gaussian.is_expert != (index == self.config.online_trajectories)):
                            raise ContractError('Missing or misplaced expert anchor')
        except Exception as exc:
            error = exc
        coordination.check_errors(error, 'EG-FPO group validation')
        records = coordination.gather([(g.group_id, g.env_id, sum(len(m.decisions) for m in g.members)) for g in groups])
        flat = [r for batch in records for r in batch]
        if not flat or len({r[0] for r in flat}) != len(flat):
            raise ContractError('Empty or duplicated EG-FPO groups')
        if expected_groups is not None and len(flat) != expected_groups:
            raise ContractError('EG-FPO global group quota incomplete')
        if expected_envs is not None and sorted(r[1] for r in flat) != sorted(expected_envs):
            raise ContractError('EG-FPO environment quotas changed')
        # Equation 12 is an expectation over trajectory decision steps. Do not
        # import the old SDE factor/budget weighting or its reference-KL penalty.
        weight = coordination.world_size() / sum(r[2] for r in flat)
        cache = ContextCache(self.config.context_cache_gb * 2**30)
        all_metrics, epoch_metrics = [], []
        norm, stopped, steps = 0., False, 0
        for epoch in range(self.config.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            metrics, error = [], None
            sync = self.objective.no_sync() if coordination.active() else nullcontext()
            try:
                with sync:
                    for group in groups:
                        for member, advantage in zip(group.members, group.advantages):
                            for decision in member.decisions:
                                tick = time.perf_counter()
                                loss, stats = self.objective(decision, float(advantage), weight,
                                                validate_old=epoch == 0, cache=cache)
                                loss.backward()
                                _synchronize(self.policy.backend.device)
                                cache.seconds['decision_total'] += time.perf_counter() - tick
                                metrics.append(stats)
                for _, parameter in self.policy.trainable_named_parameters():
                    if parameter.grad is not None:
                        require_finite(parameter.grad, 'EG-FPO local gradient')
            except Exception as exc:
                error = exc
            coordination.check_errors(error, 'EG-FPO local backward')
            totals = coordination.gather({'count': len(metrics),
                'online_count': sum(m['online_kl'] is not None for m in metrics),
                'online_kl': sum(m['online_kl'] or 0. for m in metrics),
                'clip': sum(m['clip_fraction'] for m in metrics),
                'error': max((m['old_logprob_error'] for m in metrics), default=0.)})
            kl = sum(t['online_kl'] for t in totals) / max(1, sum(t['online_count'] for t in totals))
            clip_fraction = sum(t['clip'] for t in totals) / max(1, sum(t['count'] for t in totals))
            epoch_metrics.append({'online_kl': kl, 'clip_fraction': clip_fraction})
            all_metrics.extend(metrics)
            # All ranks use the globally reduced ONLINE-only KL decision.
            if epoch > 0 and kl > self.config.target_kl:
                self.optimizer.zero_grad(set_to_none=True)
                stopped = True
                break
            zero, _ = self.objective(None)
            zero.backward()
            norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in self.policy.trainable_named_parameters()],
                                                        self.config.grad_norm, error_if_nonfinite=True))
            self.optimizer.step()
            self.update_step += 1
            steps += 1
            self.policy.backend.clear_cache()
        coordination.assert_equal_weights(self.policy)
        totals = coordination.gather({'count': len(all_metrics),
            'error': max((m['old_logprob_error'] for m in all_metrics), default=0.),
            'loss': sum(m['loss'] for m in all_metrics),
            'expert_decisions': sum(m['is_expert'] for m in all_metrics),
            'ratio_max': max((m['ratio_max'] for m in all_metrics), default=1.)})
        count = sum(t['count'] for t in totals)
        return {'algorithm': 'eg_fpo', 'optimizer_steps': self.update_step, 'update_optimizer_steps': steps,
                'decisions_evaluated': count, 'expert_decisions_evaluated': sum(t['expert_decisions'] for t in totals),
                'max_old_logprob_error': max(t['error'] for t in totals), 'grad_norm': norm,
                'lr': self.optimizer.param_groups[0]['lr'], 'kl_early_stopped': stopped,
                'epoch_online_kl': [m['online_kl'] for m in epoch_metrics],
                'epoch_clip_fraction': [m['clip_fraction'] for m in epoch_metrics],
                'mean_loss': sum(t['loss'] for t in totals) / max(1, count) / coordination.world_size(),
                'max_ratio': max(t['ratio_max'] for t in totals),
                'configuration': asdict(self.config)}
