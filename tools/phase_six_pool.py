"""Bounded, ordered producer of initialized replacement battles."""
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter

import jax
import numpy as np

from tools.event_rollout_common import initialize
from tools.event_team_bank import gather_teams


class RollingPool:
    """Prepare fixed chunks on a worker and retain at most a bounded number."""

    def __init__(self, bank, start, end, chunk, seed, depth):
        """Set up a lazy producer over a contiguous range of global game IDs."""
        if depth < 1:
            raise ValueError('async_pool_chunks must be positive')
        self.bank, self.start, self.end, self.chunk, self.seed = bank, start, end, chunk, seed
        self.queue = Queue(maxsize=depth)
        self.stop = Event()
        self.thread = Thread(target=self._produce, daemon=True)
        self.current = None
        self.cursor = 0
        self.produced = self.consumed = self.wait_seconds = self.production_seconds = 0
        self.high_water = 0

    def start_worker(self):
        """Begin initialization after the benchmark's compilation warmup."""
        self.thread.start()

    def _put(self, item):
        """Make bounded queue insertion interruptible during cleanup."""
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                self.high_water = max(self.high_water, self.queue.qsize())
                return
            except Full:
                continue

    def _produce(self):
        """Initialize in game order and copy states to host-owned arrays."""
        try:
            for start in range(self.start, self.end, self.chunk):
                if self.stop.is_set():
                    break
                before = perf_counter()
                n = min(self.chunk, self.end - start)
                ids = np.pad(np.arange(start, start + n, dtype=np.int32), (0, self.chunk - n))
                state = initialize(gather_teams(self.bank, ids), ids, self.seed)
                leaves, tree = jax.tree.flatten(state)
                key_impls = [jax.random.key_impl(x) if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
                             else None for x in leaves]
                host = jax.device_get([jax.random.key_data(x) if impl is not None else x
                                       for x, impl in zip(leaves, key_impls, strict=True)])
                self.production_seconds += perf_counter() - before
                self.produced += n
                self._put((start, n, tree, key_impls, host))
            self._put(None)
        except BaseException as error:
            self._put(error)

    def get(self, start, count):
        """Retrieve a padded chunk, preserving the exact requested global IDs."""
        if count < 1 or count > self.chunk:
            raise ValueError('invalid rolling pool request')
        parts = []
        remaining = count
        while remaining:
            if self.current is None:
                before = perf_counter()
                item = self.queue.get()
                self.wait_seconds += perf_counter() - before
                if isinstance(item, BaseException):
                    raise RuntimeError('replacement producer failed') from item
                if item is None:
                    raise RuntimeError('replacement producer exhausted early')
                self.current, self.cursor = item, 0
            offset, n, tree, impls, leaves = self.current
            if offset + self.cursor != start + count - remaining:
                raise RuntimeError('replacement producer delivered games out of order')
            take = min(remaining, n - self.cursor)
            parts.append([x[self.cursor:self.cursor + take] for x in leaves])
            self.cursor += take
            remaining -= take
            if self.cursor == n:
                self.current = None
        combined = [np.concatenate(values, axis=0) for values in zip(*parts, strict=True)]
        combined = [np.pad(x, ((0, self.chunk - count), *((0, 0),) * (x.ndim - 1))) for x in combined]
        selected = jax.device_put(combined)
        self.consumed += count
        return tree.unflatten([jax.random.wrap_key_data(x, impl=impl) if impl is not None else x
                               for x, impl in zip(selected, impls, strict=True)])

    def close(self):
        """Stop and join the producer before the session returns."""
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()

    def statistics(self):
        """Report queue work and consumer stalls in seconds and game counts."""
        return dict(produced_games=self.produced, consumed_games=self.consumed,
                    wait_seconds=self.wait_seconds, production_seconds=self.production_seconds,
                    high_water_chunks=self.high_water, capacity_chunks=self.queue.maxsize)
