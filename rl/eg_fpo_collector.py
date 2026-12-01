"""K online trajectories and one real expert replay from the same anchor."""
from dataclasses import asdict, replace
import math
from time import perf_counter

import torch

from .contracts import ContractError, digest, validate_action
from .eg_fpo import relative_advantages
from .group_collector import GroupCollector


class EGFPOCollector(GroupCollector):
    def __init__(self, *args, eg_reward=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.group_size != self.policy.eg_config.online_trajectories + 1:
            raise ValueError('EG-FPO requires K online members and one expert')
        self.eg_reward = dict(eg_reward or {})
        self.target_distance = float(self.eg_reward.get('target_distance', 20.))
        self.collision_penalty = float(self.eg_reward.get('collision_penalty', -5.))
        self.success_bonus = float(self.eg_reward.get('success_bonus', 10.))
        if (not all(math.isfinite(v) for v in (self.target_distance, self.collision_penalty, self.success_bonus))
                or self.target_distance <= 0 or self.collision_penalty >= 0 or self.success_bonus <= 0):
            raise ValueError('Invalid EG-FPO reward configuration')

    def _advantages(self, returns):
        return relative_advantages(returns, self.policy.eg_config.advantage_epsilon)

    def _reward_version(self):
        return 'eg_fpo_standoff20_no_iou_v1'

    def _sampler_version(self):
        return digest({'algorithm': 'eg_fpo', **asdict(self.policy.eg_config)})

    def _decide(self, contexts, generators, policy_version, history_seeds, states, task):
        chunks = []
        for state in states:
            if state['payload']['member_id'] != self.group_size - 1:
                chunks.append(None)
                continue
            actions = task.get('expert_actions')
            if not actions:
                raise ContractError('EG-FPO expert anchor requires audited full expert actions')
            # episode_step includes the expert prefix and confirmed replay actions.
            step = state['reply']['episode_step'] + len(state['primitives'])
            rows = [a[:3] + [a[4]] for a in actions[step:step + self.policy.backend.horizon]]
            rows = rows + [[0., 0., 0., 1.]] * (self.policy.backend.horizon - len(rows))
            chunks.append(torch.tensor([rows], dtype=torch.float32))
        return self.policy.decide_batch(contexts, generators, policy_version,
                                       history_seeds=history_seeds, expert_chunks=chunks)

    def _action_queue(self, decision, state, task, scale, caps):
        if not decision.gaussian.is_expert:
            return super()._action_queue(decision, state, task, scale, caps)
        step = state['reply']['episode_step'] + len(state['primitives'])
        actions = task['expert_actions']
        row = actions[step] if step < len(actions) else [0., 0., 0., 0., 1.]
        row = [float(x) * scale for x in row[:3]] + [float(row[3]), float(row[4])]
        return [validate_action(row)]

    def _evidence(self, reply, scale, task, *, pose=None, perturbation_id=None):
        observed = super()._evidence(reply, scale, task, pose=pose, perturbation_id=perturbation_id)
        if observed is None:
            raise ContractError('EG-FPO requires verified target and collision evidence')
        target = reply['privileged'].get('target_geometry', {}).get('position')
        if pose is None or target is None:
            raise ContractError('EG-FPO target stand-off reward requires measured pose and target')
        conversion = task.get('distance_to_meters')
        if conversion is None or not math.isfinite(conversion) or conversion <= 0:
            raise ContractError('EG-FPO requires an audited conversion to physical meters')
        distance = math.dist(pose[:3], target[:3]) / scale * conversion
        return replace(observed, distance=distance)

    def _score(self, initial, steps, terminal_reason, *, config, **kwargs):
        if not steps:
            raise ContractError('Cannot score an empty expert/online rollout')
        collided = initial.collision or any(s.collision for s in steps)
        if (terminal_reason == 'collision') != collided:
            raise ContractError('Collision reward disagrees with terminal evidence')
        # Success retains the audited navigation completion condition; the
        # paper's visibility-based tracking condition has no navigation analog.
        success = (terminal_reason == 'stop' and not collided and steps[-1].required_complete
                   and steps[-1].goal_distance <= config.goal_radius)
        parts = {'distance': sum(-abs(s.distance - self.target_distance) / self.target_distance for s in steps),
                 'collision': self.collision_penalty if collided else 0.,
                 'success': self.success_bonus if success else 0.}
        return {'total': sum(parts.values()), 'parts': parts, 'valid_stop': success,
                'collision': collided, 'steps': len(steps), 'reward_version': 'eg_fpo_standoff20_no_iou_v1',
                'target_distance': self.target_distance}
