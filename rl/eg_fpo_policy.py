"""A deterministic flow mean with output-space Gaussian exploration."""
import torch

from .buffer import PolicyDecision
from .contracts import ContractError, NATIVE_STOP_THRESHOLD
from .eg_fpo import GaussianActionTrace, action_log_prob, integrate_mean
from .flow_policy import FlowPolicy
from .sde_sampler import SDEConfig, independent_noise, require_finite


class EGFPOPolicy(FlowPolicy):
    def __init__(self, backend, config):
        super().__init__(backend, SDEConfig(steps=config.flow_steps, eta=0.))
        self.eg_config = config

    def fixed_initial(self, batch):
        generator = torch.Generator(device=self.backend.device).manual_seed(self.eg_config.flow_noise_seed)
        noise = torch.randn(1, self.backend.horizon, self.backend.action_dim,
                            generator=generator, device=self.backend.device, dtype=torch.float32)
        return noise.expand(batch, -1, -1).clone()

    def mean(self, prepared, initial):
        return integrate_mean(lambda value, tau: self.backend.velocity(prepared, value, tau),
                              initial, self.eg_config.flow_steps)

    @torch.no_grad()
    def decide_batch(self, contexts, generators, policy_version, *, history_seeds,
                     deterministic=False, stop_threshold=NATIVE_STOP_THRESHOLD, expert_chunks=None):
        if stop_threshold != NATIVE_STOP_THRESHOLD:
            raise ContractError('Native stop semantics must remain fixed')
        size = len(contexts)
        if not size or len(generators) != size or len(history_seeds) != size:
            raise ValueError('Contexts, generators and history seeds must align')
        prepared = self.backend.prepare_batch(contexts, history_seeds)
        initial = self.fixed_initial(size)
        mean = self.mean(prepared, initial)
        std = torch.tensor(self.eg_config.action_std, device=mean.device, dtype=torch.float32)
        sample = mean if deterministic else mean + std * independent_noise(mean.shape,
                                                  device=mean.device, generator=generators)
        if expert_chunks is not None:
            if len(expert_chunks) != size:
                raise ValueError('Expert chunks must align with contexts')
            for row, raw in enumerate(expert_chunks):
                if raw is not None:
                    sample[row:row+1] = self.encode(raw.to(mean), contexts[row].observation.env_id)
        logp = action_log_prob(sample, mean, std)
        decisions = []
        for row, context in enumerate(contexts):
            expert = expert_chunks is not None and expert_chunks[row] is not None
            raw = (expert_chunks[row].detach().cpu() if expert else
                   self.backend.decode(sample[row:row+1], context.observation.env_id).detach().cpu())
            require_finite(raw, 'EG-FPO decoded action')
            trace = GaussianActionTrace(sample[row:row+1], mean[row:row+1], std,
                        logp[row:row+1], initial[row:row+1], is_expert=expert).cpu()
            decisions.append(PolicyDecision(context, None, raw, policy_version, history_seeds[row],
                                             prefix_width=prepared.get('prefix_len'), gaussian=trace))
        return decisions

    def encode(self, raw, env):
        from inference.action_coordinates import encode_action_target
        from inference.preprocessing import normalize_action
        if hasattr(self.backend, 'model'):
            return encode_action_target(raw, self.backend.model.config,
                                        lambda value: normalize_action(value, env))
        # Inverse ToyBackend.decode for CPU infrastructure validation.
        value = raw.clone()
        value[..., 0] = raw[..., 0] / 1.5 - 1
        value[..., 1:3] = raw[..., 1:3] / .3
        return value
