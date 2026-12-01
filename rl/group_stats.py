"""Statistics belong to a complete same-condition group, never to a GPU batch."""
import torch


def group_advantages(rewards, *, expected_size=4, std_floor=0.1, tie_epsilon=1e-5, clip=5.0):
    values = torch.as_tensor(rewards, dtype=torch.float32)
    if values.ndim != 1 or len(values) != expected_size or expected_size < 2:
        raise ValueError("Advantages require one complete group")
    if not torch.isfinite(values).all():
        raise ValueError("Invalid reward in group")
    if std_floor <= 0 or tie_epsilon < 0 or clip <= 0:
        raise ValueError("Invalid advantage configuration")
    std = values.std(unbiased=False)
    if std < tie_epsilon:
        return torch.zeros_like(values)
    return ((values - values.mean()) / std.clamp_min(std_floor)).clamp(-clip, clip)

