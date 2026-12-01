"""Explicit sixteen-to-thirty-two-rank EG-FPO continuation validation."""
from collections import Counter
from .contracts import ContractError, digest


def validate_expansion(payload, metadata, migration):
    old = payload['metadata']
    if (payload['world_size'] != 16 or len(payload['rank_states']) != 16
            or old.get('algorithm') != 'eg_fpo' or metadata.get('algorithm') != 'eg_fpo'
            or old['rl_source_sha256'] not in migration['from_source_sha256']
            or metadata['rl_source_sha256'] != migration['to_source_sha256']):
        raise ContractError('Unauthorized EG-FPO topology/source migration')
    fields = {'rl_source_sha256', 'groups_per_iteration', 'rollout_actor_ranks',
              'rollout_actor_rank_ids', 'rollout_worker_owners', 'environments'}
    if {k:v for k,v in old.items() if k not in fields} != {k:v for k,v in metadata.items() if k not in fields}:
        raise ContractError('Expansion changed data, reward, model, or optimizer configuration')
    for value, world in [(old, 16), (metadata, 32)]:
        owners = {f'eg-fpo-node{node}-{env}': node * 8 + index
                  for node in range(world // 8) for index, env in enumerate(value['env_ids'])}
        if (len(value['env_ids']) != 8 or value['groups_per_iteration'] != world
                or value['rollout_actor_ranks'] != world
                or value['rollout_actor_rank_ids'] != list(range(world))
                or value['rollout_assignment'] != 'replicated_scenes'
                or value['rollout_worker_owners'] != owners):
            raise ContractError('Unexpected expanded sampling ownership')
    def signatures(value):
        return Counter(digest({k:v for k,v in env.items() if k != 'config_sha256'})
                       for env in value['environments'])
    before, after = signatures(old), signatures(metadata)
    if len(before) != 8 or set(before.values()) != {2} or after != Counter({k:v*2 for k,v in before.items()}):
        raise ContractError('Expansion changed scene assets or coordinate contracts')
    sampler = payload['rank_states'][0]['sampler']
    if any(state['sampler'] != sampler for state in payload['rank_states']):
        raise ContractError('Source ranks disagree on task sampler state')
