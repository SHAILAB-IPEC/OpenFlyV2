"""Static worker registry; scene routing is independent of learner rank count.

Workers may be restarted behind the same endpoint by their node (rl_worlds.py).
A worker that cannot create a session is refreshed once (EnvClient.refresh): a
restarted instance with the same identity is adopted, a dead one is marked down,
hidden from `clients` (so per-batch scene capacity skips it) and re-probed every
`retry_down_seconds`. A group whose scene has only down workers is dropped
(WorldsUnavailable is an IncompleteGroup) instead of failing the actor.
"""
from contextlib import contextmanager, ExitStack
import threading
import time

from .contracts import BusyError, ContractError, InfrastructureError
from .group_collector import IncompleteGroup


class WorldsUnavailable(IncompleteGroup):
    """Every worker of the scene is down (e.g. its world is being restarted)."""


def world_of(client):
    """Simulator world a worker drives (AeroLoop shared multi-vehicle worlds), else None."""
    world = ((client.caps.get("determinism") or {}).get("world") or {})
    if world.get("vehicles", 1) > 1:
        return world.get("id")
    return getattr(client, "rollout_world_id", None)


def worlds_for(clients, env_id):
    """Workers of a scene grouped by simulator world; legacy workers are their own world."""
    worlds = {}
    for client in clients:
        if client.env_id == env_id:
            worlds.setdefault(world_of(client) or client.caps["worker_id"], []).append(client)
    return list(worlds.values())


def limit_rollout_worlds(clients, gpu_by_worker, worlds_per_gpu, rollouts_per_world):
    """Use registry order to select worlds and independent vehicle endpoints."""
    by_gpu = {}
    selected = []
    for client in clients:
        worker = client.caps["worker_id"]
        gpu = gpu_by_worker[worker]
        world = world_of(client) or worker
        worlds = by_gpu.setdefault(gpu, {})
        if world not in worlds and len(worlds) >= worlds_per_gpu:
            continue
        count = worlds.get(world, 0)
        if count < rollouts_per_world:
            client.rollout_world_id = world
            selected.append(client)
            worlds[world] = count + 1
    return selected


class EnvPool:
    def __init__(self, clients, *, retry_down_seconds=30.0):
        self.all_clients = list(clients)
        ids = [c.caps["worker_id"] for c in self.all_clients]
        if len(ids) != len(set(ids)):
            raise ContractError("Duplicated worker identity")
        self.locks = {key: threading.Lock() for key in ids}
        self.retry_down_seconds = retry_down_seconds
        self.down = {}  # worker_id -> monotonic time of the last failed probe
        self.events = []  # (time, worker_id, 'down' | 'restarted' | 'up')
        self._health = threading.Lock()

    @property
    def clients(self):
        """Workers believed up; down workers due for a retry are probed first."""
        self.revive()
        return [c for c in self.all_clients if c.caps["worker_id"] not in self.down]

    def _mark(self, client, event):
        with self._health:
            key = client.caps["worker_id"]
            if event == "down":
                self.down[key] = time.monotonic()
            else:
                self.down.pop(key, None)
            self.events.append((time.time(), key, event))

    def _probe(self, client):
        """Refresh a worker; returns True when it answers with the same identity."""
        try:
            changed = client.refresh()
        except (InfrastructureError, ContractError):
            self._mark(client, "down")
            return False
        self._mark(client, "restarted" if changed else "up")
        return True

    def revive(self):
        now = time.monotonic()
        with self._health:
            due = [c for c in self.all_clients if now - self.down.get(c.caps["worker_id"], now) >= self.retry_down_seconds]
        for client in due:
            lock = self.locks[client.caps["worker_id"]]
            if lock.acquire(blocking=False):
                try:
                    self._probe(client)
                finally:
                    lock.release()

    def _create(self, client):
        """New session, or None when the worker is busy or down (after one refresh)."""
        try:
            return client.create()
        except BusyError:
            return None
        except (InfrastructureError, ContractError) as error:
            # A restarted worker answers VERSION_CONFLICT for the old configuration
            # hash; a dead one fails the transport. Anything else is a real error.
            if not self._probe(client):
                return None
            try:
                return client.create()
            except BusyError:
                return None
            except InfrastructureError:
                self._mark(client, "down")
                return None
            except ContractError:
                raise error from None

    @contextmanager
    def _lease(self, client):
        """Lease one idle world session; yields None when the worker is busy or down."""
        lock = self.locks[client.caps["worker_id"]]
        if client.caps["worker_id"] in self.down or not lock.acquire(blocking=False):
            yield None
            return
        try:
            session = self._create(client)
            if session is None:
                yield None
                return
            try:
                yield session
            except BaseException as original:
                try:
                    session.close()
                except Exception as cleanup:
                    if hasattr(original, "add_note"):
                        original.add_note(f"Session close also failed: {cleanup}")
                raise
            else:
                session.close()
        finally:
            lock.release()

    def _candidates(self, env_id):
        candidates = [c for c in self.all_clients if c.env_id == env_id]
        if not candidates:
            raise ContractError(f"No worker for {env_id}")
        return candidates

    def _unavailable(self, env_id, candidates):
        if all(c.caps["worker_id"] in self.down for c in candidates):
            return WorldsUnavailable(f"Every worker for {env_id} is down")
        return BusyError(f"No idle compatible worker for {env_id}", code="SIM_BUSY", action_applied=False)

    @contextmanager
    def acquire(self, env_id):
        candidates = self._candidates(env_id)
        for client in candidates:
            with self._lease(client) as session:
                if session is None:
                    continue
                yield session
                return
        raise self._unavailable(env_id, candidates)

    @contextmanager
    def acquire_many(self, env_id, count):
        """Lease up to count independent sessions; never reset an occupied world.

        Vehicles of one shared simulator world render identically, so a group's
        members are leased from a single world (the one with most idle vehicles)
        and never span worlds. Legacy independent workers keep the old behaviour.
        """
        if count < 1:
            raise ValueError("Session count must be positive")
        candidates = self._candidates(env_id)
        if not any(world_of(c) for c in candidates):
            with ExitStack() as stack:
                sessions = []
                for _ in range(count):
                    try:
                        sessions.append(stack.enter_context(self.acquire(env_id)))
                    except (BusyError, WorldsUnavailable):
                        break
                if not sessions:
                    raise self._unavailable(env_id, candidates)
                yield sessions
                return
        idle = lambda world: sum(not self.locks[c.caps["worker_id"]].locked() and c.caps["worker_id"] not in self.down
                                 for c in world)
        for world in sorted(worlds_for(candidates, env_id), key=lambda w: -idle(w)):
            with ExitStack() as stack:
                sessions = []
                for client in world:
                    if len(sessions) == count:
                        break
                    session = stack.enter_context(self._lease(client))
                    if session is not None:
                        sessions.append(session)
                if sessions:
                    yield sessions
                    return
        raise self._unavailable(env_id, candidates)
