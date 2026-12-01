"""PyAV decoding that converts only requested frames to RGB.

Inter-frame codec dependencies still need decoding. Avoid allocating RGB tensors
for the entire history span; keep only each query's nearest decoded frame.
"""
import math
import os
from collections import OrderedDict

import numpy as np
import torch


_video_cache = OrderedDict()
_video_cache_bytes = 0


def decode_video_frames_cached(video_path, timestamps, tolerance_s):
    """Bounded, process-local uint8 episode cache for sequential extraction.

    Only exact float32 timestamp matches use the cache. Off-grid requests retain
    selective decoding's seek/tolerance semantics. Oversized videos fall back;
    no persistent decoded copies are written to disk.
    """
    import av

    global _video_cache_bytes
    if not timestamps or not all(math.isfinite(t) and t >= 0 for t in timestamps):
        raise ValueError('Expected nonempty finite nonnegative timestamps')
    if not math.isfinite(tolerance_s) or tolerance_s <= 0:
        raise ValueError('Expected positive finite timestamp tolerance')
    budget = int(os.environ.get('OPENFLY_VIDEO_CACHE_MB', '512')) * 2**20
    if budget <= 0:
        return decode_video_frames_selective(video_path, timestamps, tolerance_s)
    stat = os.stat(video_path)
    key = (os.path.realpath(video_path), stat.st_size, stat.st_mtime_ns)
    while _video_cache and _video_cache_bytes > budget:
        _, old = _video_cache.popitem(last=False)
        _video_cache_bytes -= old[1]
    entry = _video_cache.get(key)
    if entry is None:
        frames, size = {}, 0
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            threads = int(os.environ.get('OPENFLY_VIDEO_THREADS', '0'))
            if threads < 0:
                raise ValueError('OPENFLY_VIDEO_THREADS must be nonnegative')
            stream.codec_context.thread_count = threads
            oversized = stream.frames * stream.width * stream.height * 3 > budget
            if not oversized:
                for frame in container.decode(video=0):
                    stamp = float(np.float32(float(frame.pts * frame.time_base)))
                    if stamp in frames:
                        continue
                    nbytes = frame.width * frame.height * 3
                    if size + nbytes > budget:
                        oversized = True
                        break
                    while _video_cache and _video_cache_bytes + size + nbytes > budget:
                        _, old = _video_cache.popitem(last=False)
                        _video_cache_bytes -= old[1]
                    frames[stamp] = torch.from_numpy(frame.to_rgb().to_ndarray()).permute(2, 0, 1)
                    size += nbytes
        entry = ({}, 0) if oversized else (frames, size)
        # Negative entries prevent repeated full decode of oversized episodes.
        _video_cache[key] = entry
        _video_cache_bytes += entry[1]
        while len(_video_cache) > 32:
            _, old = _video_cache.popitem(last=False)
            _video_cache_bytes -= old[1]
    _video_cache.move_to_end(key)
    query = [float(np.float32(t)) for t in timestamps]
    if all(t in entry[0] for t in query):
        return torch.stack([entry[0][t] for t in query]).float().div_(255)
    return decode_video_frames_selective(video_path, timestamps, tolerance_s)


def decode_video_frames_selective(video_path, timestamps, tolerance_s):
    import av

    if not timestamps or not all(math.isfinite(t) and t >= 0 for t in timestamps):
        raise ValueError('Expected nonempty finite nonnegative timestamps')
    if not math.isfinite(tolerance_s) or tolerance_s <= 0:
        raise ValueError('Expected positive finite timestamp tolerance')
    query = np.asarray(timestamps, dtype=np.float32)
    distances = np.full(len(query), np.inf, dtype=np.float32)
    nearest = [None] * len(query)
    # Match torchvision's backward keyframe seek, float32 timestamp matching,
    # first-match tie handling, and stopping at the first frame >= last query.
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        # Auto-threading sees host CPUs, not the container's CPU quota. With
        # multiple DataLoader workers this can create hundreds of AV1 threads
        # per batch and rebuild those pools for every video open.
        # Keep codec auto-threading by default; fewer threads can also hurt
        # AV1 throughput. Tune this per worker count with the stage-1 probe.
        threads = int(os.environ.get('OPENFLY_VIDEO_THREADS', '0'))
        if threads < 0:
            raise ValueError('OPENFLY_VIDEO_THREADS must be nonnegative (0 = auto)')
        stream.codec_context.thread_count = threads
        container.seek(int(round(min(timestamps) / stream.time_base)),
                       backward=True, any_frame=False, stream=stream)
        for frame in container.decode(video=0):
            pts = float(frame.pts * frame.time_base)
            delta = np.abs(query - np.float32(pts))
            for index in np.flatnonzero(delta < distances):
                distances[index] = delta[index]
                nearest[index] = frame
            if pts >= max(timestamps):
                break
        if not np.all(distances < tolerance_s):
            raise AssertionError(f'Video timestamp mismatch: {distances}, tolerance={tolerance_s}, video={video_path}')
        converted = {}
        frames = []
        for frame in nearest:
            key = id(frame)
            if key not in converted:
                converted[key] = torch.from_numpy(frame.to_rgb().to_ndarray()).permute(2, 0, 1)
            frames.append(converted[key])
        return torch.stack(frames).float().div_(255)
