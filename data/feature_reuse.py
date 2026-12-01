"""Bounded tensor caches for opt-in, frozen offline feature extraction."""
from collections import OrderedDict


class TensorLRU(OrderedDict):
    def __init__(self, budget_bytes):
        super().__init__()
        self.budget_bytes = budget_bytes
        self.bytes = self.hits = self.misses = 0

    @staticmethod
    def size(value):
        if isinstance(value, (tuple, list)):
            return sum(TensorLRU.size(v) for v in value)
        return value.numel() * value.element_size()

    def get(self, key, default=None):
        if key not in self:
            self.misses += 1
            return default
        self.hits += 1
        self.move_to_end(key)
        return self[key]

    def __setitem__(self, key, value):
        if key in self:
            self.bytes -= self.size(super().pop(key))
        size = self.size(value)
        if size > self.budget_bytes:
            return
        while self and self.bytes + size > self.budget_bytes:
            _, old = self.popitem(last=False)
            self.bytes -= self.size(old)
        super().__setitem__(key, value)
        self.bytes += size

    def clear(self):
        super().clear()
        self.bytes = 0

    def __reduce__(self):
        return (type(self), (self.budget_bytes,), self.__dict__, None, iter(self.items()))
