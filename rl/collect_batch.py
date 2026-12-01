"""Join independent groups into one actor batch while keeping group statistics separate."""
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace


class BatchBroker:
    """Batch actor requests from concurrent groups without lockstep.

    A batch runs as soon as every unfinished group is waiting, or the oldest
    request has waited `max_wait` seconds, or `max_batch` contexts are queued.
    Groups doing environment I/O (prefix replay, stepping) never hold back the
    others for longer than `max_wait`. Composition does not change results:
    each trajectory has its own RNG stream, and the sampled prefix layout is
    stored with the decision for exact replay.
    """

    def __init__(self, policy, *, max_wait=0.25, max_batch=None):
        if max_wait < 0 or (max_batch is not None and max_batch < 1):
            raise ValueError('Invalid broker wait/batch bounds')
        self.policy = policy
        self.max_wait, self.max_batch = max_wait, max_batch
        self.condition = threading.Condition()
        self.pending = []
        self.error = None
        self.batch_sizes = []
        self.wait_seconds = []

    def decide_batch(self, contexts, generators, version, *, history_seeds):
        future = Future()
        with self.condition:
            if self.error is not None:
                raise self.error
            self.pending.append((contexts, generators, version, history_seeds, future, time.monotonic()))
            self.condition.notify_all()
        return future.result()

    def abort(self, error):
        with self.condition:
            self.error = error
            for request in self.pending:
                request[4].set_exception(error)
            self.pending.clear()
            self.condition.notify_all()

    def _queued(self):
        return sum(len(r[0]) for r in self.pending)

    def run_ready(self, active):
        """Run at most one batch; return early when a group finishes so it can be harvested."""
        with self.condition:
            while True:
                if any(f.done() for f in active):
                    if not self.pending or any(f.exception() is not None for f in active if f.done()):
                        return
                running = sum(not f.done() for f in active)
                if self.pending and (len(self.pending) >= running
                                     or time.monotonic() - self.pending[0][5] >= self.max_wait
                                     or (self.max_batch is not None and self._queued() >= self.max_batch)):
                    break
                if not running:
                    return
                self.condition.wait(timeout=.02)
            # Oldest first; a group's members stay in one request, so never split a request.
            requests, size = [], 0
            while self.pending and (not requests or self.max_batch is None
                                    or size + len(self.pending[0][0]) <= self.max_batch):
                requests.append(self.pending.pop(0))
                size += len(requests[-1][0])
        now = time.monotonic()
        try:
            if len({r[2] for r in requests}) != 1:
                raise ValueError('Cannot batch different policy versions')
            contexts = [c for r in requests for c in r[0]]
            generators = [g for r in requests for g in r[1]]
            seeds = [s for r in requests for s in r[3]]
            self.batch_sizes.append(len(contexts))
            self.wait_seconds.append(max(now - r[5] for r in requests))
            decisions = self.policy.decide_batch(contexts, generators, requests[0][2], history_seeds=seeds)
            offset = 0
            for c, _, _, _, future, _ in requests:
                future.set_result(decisions[offset:offset+len(c)])
                offset += len(c)
        except BaseException as error:
            for request in requests:
                if not request[4].done():
                    request[4].set_exception(error)
            self.abort(error)
            raise


def scene_capacity(collector, probe=True):
    """Groups each scene can run at once: one per `parallel_members` sessions of ONE world.

    A shared AeroLoop world has one session per vehicle; a legacy worker is a
    one-session world. Legacy scenes pool their independent workers as before.
    probe=False uses the last known up/down state without re-probing down workers
    (heartbeat thread: a probe can block for the RPC timeout and stall liveness).
    """
    from .env_pool import world_of, worlds_for
    pool = collector.pool
    clients = pool.clients if probe or not hasattr(pool, 'down') else [
        c for c in pool.all_clients if c.caps['worker_id'] not in pool.down]
    capacity = {}
    for env in {client.env_id for client in clients}:
        if any(world_of(c) for c in clients if c.env_id == env):
            capacity[env] = sum(max(1, len(w) // collector.parallel_members) for w in worlds_for(clients, env))
        else:
            capacity[env] = max(1, sum(c.env_id == env for c in clients) // collector.parallel_members)
    return capacity


def collect_stream(collector, take, *, finished, on_group, on_drop=None, cancel=None,
                   max_wait=0.25, max_batch=None, idle_sleep=0.2, **kwargs):
    """Pull tasks while worlds are free and report each group as soon as it completes.

    `take(free_envs)` returns the next `(index, task)` for one of the scenes with a
    free world, or None. The stream ends when nothing is active and `finished()`
    (or `cancel()`) is true. With `cancel`, running groups stop at their next step
    and are reported to `on_drop(index, reason)` together with incomplete groups;
    without `on_drop` an incomplete group aborts the stream (all-or-nothing).
    """
    from .group_collector import GroupCancelled, GroupCollector, IncompleteGroup
    capacity = scene_capacity(collector)
    broker = BatchBroker(collector.policy, max_wait=max_wait, max_batch=max_batch)
    proxy = SimpleNamespace(backend=collector.policy.backend, sde=collector.policy.sde, decide_batch=broker.decide_batch)
    active = {}
    with ThreadPoolExecutor(max_workers=max(1, sum(capacity.values())), thread_name_prefix='rl-group') as pool:
        try:
            while True:
                stopping = cancel is not None and cancel()
                if not stopping:
                    occupied = Counter(task['env_id'] for _, task in active.values())
                    while True:
                        free = {env for env, n in capacity.items() if occupied[env] < n}
                        item = take(free) if free else None
                        if item is None:
                            break
                        index, task = item
                        if task['env_id'] not in free:
                            raise ValueError(f'take() returned a task for a busy scene: {task["env_id"]}')
                        local = GroupCollector(proxy, collector.pool, collector.store, group_size=collector.group_size,
                            execute_horizon=collector.m, reward_config=collector.reward_config,
                            member_retries=collector.member_retries, parallel_members=collector.parallel_members,
                            require_reward=collector.require_reward, check_reset_images=collector.check_reset_images)
                        active[pool.submit(local.collect, task, group_index=index, cancel=cancel, **kwargs)] = item
                        occupied[task['env_id']] += 1
                if not active:
                    if stopping or finished():
                        break
                    time.sleep(idle_sleep)
                    continue
                broker.run_ready(list(active))
                for future, (index, _) in list(active.items()):
                    if not future.done():
                        continue
                    del active[future]
                    error = future.exception()
                    if isinstance(error, GroupCancelled) or (on_drop is not None and isinstance(error, IncompleteGroup)):
                        on_drop(index, str(error))
                        continue
                    group = future.result()
                    group.metadata['actor_batch_sizes'] = list(broker.batch_sizes)
                    group.metadata['actor_batch_wait_seconds'] = list(broker.wait_seconds)
                    on_group(index, group)
        except BaseException as error:
            broker.abort(error)
            raise


def collect_groups(collector, indexed_tasks, *, max_wait=0.25, max_batch=None, dropped=None, **kwargs):
    """A fixed list of groups, run concurrently with shared batched inference.

    Groups beyond a scene's capacity queue instead of racing for leases. With a
    `dropped` dict, a group that stays incomplete after its member retries is
    recorded there (index -> reason) and the rest continue; any other failure
    still aborts the whole batch.
    """
    pending = list(indexed_tasks)
    results = {}

    def take(free):
        for item in pending:
            if item[1]['env_id'] in free:
                pending.remove(item)
                return item
        return None
    collect_stream(collector, take, finished=lambda: not pending, on_group=results.__setitem__,
                   on_drop=None if dropped is None else dropped.__setitem__,
                   max_wait=max_wait, max_batch=max_batch, **kwargs)
    return results
