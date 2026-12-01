"""Episode-affine, deterministic batching for offline extraction only."""
import random
import numpy as np
import torch


def episode_groups(bounds, batch_size, schedule):
    ordered = sorted(bounds, key=lambda p: (p[1]-p[0], p[0]))
    width = batch_size if schedule == 'lanes' else 1
    return [ordered[i:i+width] for i in range(0, len(ordered), width)]


def group_batches(group, batch_size, schedule):
    if schedule == 'lanes':
        for t in range(max(end-start for start,end in group)):
            yield [start+t for start,end in group if start+t < end]
    else:
        start,end = group[0]
        for i in range(start,end,batch_size):
            yield list(range(i,min(i+batch_size,end)))


class EpisodeBatches(torch.utils.data.IterableDataset):
    """A whole episode/group stays on one worker, including all video caches."""
    def __init__(self, dataset, bounds, batch_size, schedule, seed, collator):
        self.dataset, self.batch_size, self.schedule = dataset,batch_size,schedule
        self.seed,self.collator = seed,collator
        self.groups = episode_groups(bounds,batch_size,schedule)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        offset,stride = (worker.id,worker.num_workers) if worker else (0,1)
        for group in self.groups[offset::stride]:
            # Keep memory bounded by the active group, never by dataset size.
            from data import video_decode
            video_decode._video_cache.clear()
            video_decode._video_cache_bytes = 0
            for ids in group_batches(group,self.batch_size,self.schedule):
                samples=[]
                for index in ids:
                    random.seed(self.seed+index)
                    np.random.seed((self.seed+index) % 2**32)
                    torch.manual_seed(self.seed+index)
                    samples.append(self.dataset.__getitem__(index,_allow_fallback=False))
                batch=self.collator(samples)
                batch['_sample_index']=torch.tensor(ids,dtype=torch.int64)
                yield batch
