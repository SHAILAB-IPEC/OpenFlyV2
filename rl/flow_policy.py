"""Original Hx4 action policy, including its continuous stop coordinate."""
import copy
from contextlib import contextmanager
import random

import numpy as np
import torch
from torch import nn
from PIL import Image

from .buffer import PolicyDecision
from .contracts import NATIVE_STOP_THRESHOLD, ContractError
from .images import load_policy_image
from .sde_sampler import FlowTrace, SDEConfig, independent_noise, sample_with_trace, sample_ode, require_finite


@contextmanager
def history_rng(seed):
    """Make random prompt-history selection reproducible when re-evaluating a trace."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    np.random.seed(seed % (2**32))
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class ToyBackend(nn.Module):
    """Small differentiable policy for infrastructure tests, not a VLM surrogate."""
    hidden_size = 8
    horizon = 12
    action_dim = 4
    model_identity = "toy-policy-v1"

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 8)
        self.encoder.requires_grad_(False)
        self.expert = nn.Sequential(nn.Linear(13, 32), nn.Tanh(), nn.Linear(32, 4))

    @property
    def device(self):
        return next(self.parameters()).device

    def prepare(self, context, history_seed, *, prefix_width=None):
        return self.prepare_batch([context], [history_seed])

    def prepare_batch(self, contexts, history_seeds):
        state = torch.tensor([c.observation.relative_state for c in contexts],
                             dtype=torch.float32, device=self.device) / 50
        with torch.no_grad():
            features = self.encoder(state)
        return {"states": state, "stop_features": features}

    def select_context(self, context, indices):
        return {key: value[indices] for key, value in context.items()}

    def velocity(self, context, z, tau):
        features = context["stop_features"][:, None, :].expand(-1, z.shape[1], -1)
        time = z.new_full((*z.shape[:2], 1), tau)
        return self.expert(torch.cat([z, features, time], -1))

    def decode(self, chunk, env_id):
        raw = chunk.float().clamp(-1, 1).clone()
        raw[..., 0] = (raw[..., 0] + 1) * 1.5
        raw[..., 1:3] *= .3
        return raw

    def make_reference(self):
        return copy.deepcopy(self).requires_grad_(False)

    def clear_cache(self):
        pass


class OpenFLYBackend(nn.Module):
    """Real Gaussian/noAPC OpenFLY model with frozen VLM/vision/MAM."""
    def __init__(self, model, processor, *, model_identity):
        super().__init__()
        self.model, self.processor, self.model_identity = model, processor, model_identity
        config = model.config
        template = getattr(model.motion_prior, 'template_conditioned', False)
        if ((model.motion_prior is not None and not template)
                or model._action_prefix_enabled() or getattr(model, "_eval_prev_action_prior", None) is not None):
            raise ValueError("RL v1 requires Gaussian/noAPC/noRTC base checkpoint")
        if config.action_dim != 4:
            raise ValueError("RL v1 requires four native action coordinates")
        self.horizon, self.action_dim, self.hidden_size = config.chunk_size, config.action_dim, model.hidden_size
        model.requires_grad_(False)
        # Small SDE variance amplifies BF16 batch-vs-scalar rounding into large
        # likelihood-ratio errors. Keep both frozen context and expert in FP32.
        # Sampling and replay must use the same numerical policy.
        model.float()
        # cuDNN otherwise permits TF32 for MAM's Conv1d even with FP32
        # tensors. Its batch-dependent rounding changes sampled densities.
        # Pin the numerical policy for inference, replay and backward alike.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.qwen3_5_with_expert.expert.float().requires_grad_(True)
        model.qwen3_5_with_expert.expert.gradient_checkpointing = False
        model.eval()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def compute_context(self):
        return torch.autocast(self.device.type, enabled=False)

    def _prepare_inputs(self, context, history_seed):
        from inference.policy import build_runtime_mam_kwargs
        from inference.preprocessing import normalize_state, sample_history
        from model.constants import SYSTEM_MESSAGE
        config, observation = self.model.config, context.observation
        self.clear_cache()
        # Resize at the policy boundary; native camera geometry and producer
        # evidence keep their original dimensions. PIL preserves wire RGB.
        read = load_policy_image
        images = [read(entry.before.frame_path) for entry in context.history]
        actions = [np.asarray(entry.executed_action, dtype=np.float32) for entry in context.history]
        with history_rng(history_seed):
            selected = sample_history(images, int(getattr(config, "history_size", 0) or 0),
                                      str(getattr(config, "history_sampling", "memory_curve"))) \
                if getattr(config, "use_history", False) else []
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
                    {"role": "user", "content": [
                        *[{"type": "image", "image": image} for image in selected + [read(observation.frame_path)]],
                        {"type": "text", "text": f"Instruction:{observation.instruction}; <|history_token|>"}]}]
        self.processor.image_processor.size = {"longest_edge": 64 * 32 * 32, "shortest_edge": 32 * 32 * 32}
        inputs = self.processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                  return_tensors="pt", add_generation_prompt=False, enable_thinking=False).to(self.device)
        states = normalize_state(torch.tensor(observation.relative_state).reshape(1, 1, 4),
                                 observation.env_id, None, None).to(self.device, dtype=torch.float32)
        mam = build_runtime_mam_kwargs(self.model, self.processor, observation.env_id, images, actions)
        return dict(inputs), states, mam

    def prepare(self, context, history_seed, *, prefix_width=None):
        return self.prepare_batch([context], [history_seed], prefix_width=prefix_width)

    def prepare_batch(self, contexts, history_seeds, *, prefix_width=None):
        from .batching import collate_policy_inputs
        if not contexts or len(contexts) != len(history_seeds):
            raise ValueError("Expected nonempty aligned contexts/history seeds")
        # Preprocessing may be per-row; VLM/vision/MAM execute on the collated batch.
        rows = [self._prepare_inputs(c, seed) for c, seed in zip(contexts, history_seeds)]
        inputs = collate_policy_inputs(rows, pad_token_id=self.processor.tokenizer.pad_token_id)
        with self.compute_context():
            return self.model.prepare_rl_context(**inputs, rl_prefix_width=prefix_width)

    def sample_initial(self, prepared, contexts, generators):
        prior = self.model.motion_prior
        if prior is None:
            return independent_noise((len(contexts), self.horizon, self.action_dim),
                                     device=self.device, generator=generators)
        # The frozen template/head define the source; each trajectory owns its RNG.
        ids = prior.environment_ids([c.observation.env_id for c in contexts], device=self.device)
        return torch.cat([prior.sample(prepared['source_features'][i:i+1],
            prepared['states'][i:i+1], environment=ids[i:i+1], generator=g)
            for i, g in enumerate(generators)], dim=0)

    def select_context(self, context, indices):
        indices = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        selected = {key: value for key, value in context.items()}
        for key in ("states", "stop_features", "mask", "rope", "source_features"):
            if key not in context:
                continue
            if context[key] is not None:
                selected[key] = context[key].index_select(0, indices)
        positions = context["position_ids"]
        if positions is not None:
            selected["position_ids"] = positions.index_select(1 if positions.ndim == 3 else 0, indices)
        selected["cache"] = self.model._clone_cache_for_reuse(context["cache"])
        # Hybrid Qwen caches implement reorder_cache for both KV and recurrent
        # layers; batch_select_indices is absent on LinearAttentionLayer.
        selected["cache"].reorder_cache(indices)
        return selected

    def velocity(self, context, z, tau):
        with self.compute_context():
            return self.model.rl_velocity(context, z, tau)

    def decode(self, chunk, env_id):
        from inference.preprocessing import unnormalize_action
        from inference.action_coordinates import decode_action_prediction
        return decode_action_prediction(chunk, self.model.config, lambda value: unnormalize_action(value, env_id))

    def make_reference(self):
        # Clone only trainable expert. Frozen VLM/vision/MAM are identical and shared.
        ref = copy.copy(self)
        ref._modules = self._modules.copy()
        model = copy.copy(self.model)
        model._modules = self.model._modules.copy()
        wrapper = copy.copy(self.model.qwen3_5_with_expert)
        wrapper._modules = self.model.qwen3_5_with_expert._modules.copy()
        wrapper.expert = copy.deepcopy(wrapper.expert).requires_grad_(False)
        model.qwen3_5_with_expert = wrapper
        ref.model = model
        return ref

    def clear_cache(self):
        self.model.clear_mam_event_cache()


class FlowPolicy(nn.Module):
    def __init__(self, backend, sde=SDEConfig()):
        super().__init__()
        if (getattr(getattr(getattr(backend, 'model', None), 'motion_prior', None), 'template_conditioned', False)
                and sde.eta > 0 and sde.kernel != 'euler'):
            raise ValueError('Frozen Template source requires the Euler exploration kernel')
        self.backend, self.sde = backend, sde
        self.reference_backend = backend.make_reference()
        self.eval()

    def train(self, mode=True):
        # Gradients remain enabled by callers; dropout must match sampling/ref.
        return super().train(False)

    def trainable_named_parameters(self):
        return [(name, p) for name, p in self.named_parameters() if p.requires_grad]

    def reference_state(self):
        trainable = {name for name, p in self.backend.named_parameters() if p.requires_grad}
        return {"backend": {name: value.detach().cpu().clone()
                            for name, value in self.reference_backend.state_dict().items()
                            if name in trainable}}

    @torch.no_grad()
    def decide(self, context, generator, policy_version, *, history_seed, deterministic=False, stop_threshold=NATIVE_STOP_THRESHOLD):
        return self.decide_batch([context], [generator], policy_version, history_seeds=[history_seed],
                                 deterministic=deterministic, stop_threshold=stop_threshold)[0]

    @torch.no_grad()
    def decide_batch(self, contexts, generators, policy_version, *, history_seeds,
                     deterministic=False, stop_threshold=NATIVE_STOP_THRESHOLD):
        size = len(contexts)
        if size == 0 or len(generators) != size or len(history_seeds) != size:
            raise ValueError("Batch contexts, generators and history seeds must align")
        if len({id(g) for g in generators}) != size:
            raise ValueError("Each trajectory needs an independent generator")
        if stop_threshold != NATIVE_STOP_THRESHOLD:
            raise ContractError("Original OpenFLY stop threshold is fixed at 0.7")
        prepared = self.backend.prepare_batch(contexts, history_seeds)
        initial = (self.backend.sample_initial(prepared, contexts, generators)
                   if hasattr(self.backend, 'sample_initial') else
                   independent_noise((size, self.backend.horizon, self.backend.action_dim),
                                     device=self.backend.device, generator=generators))
        velocity = lambda z, tau: self.backend.velocity(prepared, z, tau)
        if deterministic:
            latent = sample_ode(velocity, initial, self.sde.steps)
            flow = None
        else:
            latent, flow = sample_with_trace(velocity, initial, self.sde, generators)
            flow = flow.cpu()
        decisions = []
        for row, context in enumerate(contexts):
            raw = self.backend.decode(latent[row:row+1], context.observation.env_id).detach().cpu()
            require_finite(raw, "decoded actions")
            trace = None if flow is None else FlowTrace(
                flow.latents[:, row:row+1], flow.old_log_probs[:, row:row+1],
                flow.old_means[:, row:row+1], flow.variances.clone(), flow.config)
            decisions.append(PolicyDecision(context, trace, raw, policy_version, history_seeds[row],
                                            prefix_width=prepared.get('prefix_len')))
        return decisions
