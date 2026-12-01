"""Distributed head training; all ranks use identical global sample selection."""
import os

import torch
import torch.distributed as dist


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def initialize(device):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        if device.startswith("cuda"):
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        dist.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    expected = int(os.environ.get("EXPECTED_WORLD_SIZE", str(world)))
    if rank_world()[1] != expected:
        raise ValueError("Distributed world size differs from requested allocation")
    return device


@torch.no_grad()
def synchronize_parameters(model):
    if dist.is_initialized():
        for tensor in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(tensor, src=0)


def average_gradients(model):
    """Static arm/stage selects the same unused parameters on every rank.

    Equal local batches make the average equal to the global mean loss. Skip
    the unused regression/disabled branches instead of fabricating gradients.
    """
    if dist.is_initialized():
        for parameter in model.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(dist.get_world_size())


def average_values(values):
    values = torch.stack([value.detach() for value in values])
    if dist.is_initialized():
        dist.all_reduce(values)
        values.div_(dist.get_world_size())
    return values
