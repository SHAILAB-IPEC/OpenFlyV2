"""Stream all complete training chunks into four shape-conditioned Gaussians."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import time
import numpy as np
import pyarrow.parquet as pq
import yaml
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from analyze_motion_shapes import geometry


def moments(path, lo, hi, centers):
    a = np.asarray(pq.read_table(path, columns=['actions'], use_threads=False)['actions'].to_pylist(), dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
        raise ValueError(f'Invalid actions in {path}')
    n = np.zeros(4, dtype=np.int64)
    sums = np.zeros((4, 36), dtype=np.float64)
    outer = np.zeros((4, 36, 36), dtype=np.float64)
    windows = max(0, len(a)-11)
    stationary = 0
    if windows:
        raw = np.lib.stride_tricks.sliding_window_view(a, 12, axis=0).transpose(0,2,1)
        normalized = ((a-lo)/(hi-lo+np.float32(1e-8))*2-1).astype(np.float32)
        values = np.lib.stride_tricks.sliding_window_view(normalized[:,:3],12,axis=0).transpose(0,2,1).reshape(-1,36)
        for start in range(0,windows,4096):
            shapes,length,_,_ = geometry(raw[start:start+4096])
            stationary += int((length <= 1e-3).sum())
            features = shapes.reshape(-1,36)
            labels = ((features[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
            for k in range(4):
                x = values[start:start+4096][labels==k].astype(np.float64)
                n[k] += len(x)
                sums[k] += x.sum(0)
                outer[k] += x.T @ x
    return n,sums,outer,len(a),windows,min(11,len(a)),stationary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('preview',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    preview=np.load(args.preview/'samples.npz')
    features=preview['shapes'].reshape(-1,36)
    labels=np.load(args.preview/'labels_k4.npy')
    training=preview['train'] & (preview['length']>1e-3)
    centers=np.stack([features[training & (labels==k)].mean(0) for k in range(4)])
    reassigned=((features[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
    assert np.array_equal(reassigned,labels), 'Reconstructed centers changed preview labels'
    np.save(args.output/'shape_centers.npy',centers)
    rows=yaml.safe_load(args.data.read_text())['lerobot_datasets']
    totals=np.zeros(4,dtype=np.int64); sums=np.zeros((4,36)); outer=np.zeros((4,36,36))
    scenes=[]; start=time.monotonic()
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in rows:
            if row.get('episodes') is not None or row.get('episodes_path') or row.get('delta_action'):
                raise ValueError('Subset/delta-action recipes need explicit handling')
            assert row['state_mode']=='MIN_MAX' and row['select_action_keys']==['actions']
            root=Path(row['root'])/row['repo_id']
            info=json.loads((root/'meta/info.json').read_text())
            metadata=[json.loads(line) for line in (root/'meta/episodes.jsonl').open()]
            metadata_stats=[json.loads(line)['stats']['actions'] for line in (root/'meta/episodes_stats.jsonl').open()]
            lo=np.min([s['min'] for s in metadata_stats],axis=0).astype(np.float32)
            hi=np.max([s['max'] for s in metadata_stats],axis=0).astype(np.float32)
            files=[root/info['data_path'].format(episode_chunk=e['episode_index']//info['chunks_size'],episode_index=e['episode_index']) for e in metadata]
            assert len(files)==info['total_episodes'] and sum(e['length'] for e in metadata)==info['total_frames']
            scene_n=np.zeros(4,dtype=np.int64); scene_s=np.zeros((4,36)); scene_q=np.zeros((4,36,36))
            frames=windows=padding=stationary=0
            for offset in range(0,len(files),256):
                for n,s,q,f,w,pad,static in pool.map(lambda file: moments(file,lo,hi,centers),files[offset:offset+256]):
                    scene_n+=n; scene_s+=s; scene_q+=q
                    frames+=f; windows+=w; padding+=pad; stationary+=static
                print(json.dumps(dict(scene=row['repo_id'],episodes_done=min(offset+256,len(files)),episodes_total=len(files),chunks=windows,elapsed_s=round(time.monotonic()-start))),flush=True)
            assert frames==info['total_frames'] and windows+padding==frames and scene_n.sum()==windows
            totals+=scene_n; sums+=scene_s; outer+=scene_q
            np.savez(args.output/(row['repo_id']+'_moments.npz'),count=scene_n,sum=scene_s,outer=scene_q)
            scenes.append(dict(scene=row['repo_id'],episodes=len(files),frames=frames,complete_chunks=windows,
                               padded_starts_excluded=padding,near_static_chunks=stationary,class_counts=scene_n.tolist(),
                               action_min=lo.tolist(),action_max=hi.tolist()))
    means=sums/totals[:,None]
    covariance=(outer-totals[:,None,None]*means[:,:,None]*means[:,None,:])/(totals[:,None,None]-1)
    covariance=(covariance+covariance.transpose(0,2,1))/2
    # Preserve empirical estimates; separately supply a positive-definite sampling version.
    regularized=np.empty_like(covariance)
    for k in range(4):
        regularized[k]=.99*covariance[k]+.01*np.diag(np.diag(covariance[k]))+1e-6*np.eye(36)
    cholesky=np.linalg.cholesky(regularized)
    np.savez(args.output/'components.npz',means=means,covariance=covariance,
             variance=np.diagonal(covariance,axis1=-2,axis2=-1),sampling_covariance=regularized,
             cholesky=cholesky,counts=totals,weights=totals/totals.sum(),shape_centers=centers)
    result=dict(status='complete',horizon=12,dimensions=36,components=4,
                coordinate_space='legacy_env MIN_MAX per scene, identical to training; xyz only, time-major',
                assignment='Nearest of frozen preview K=4 shape centers; IDs preserved',
                class_names=['straight','negative_turn','negative_z_forward','positive_turn'],
                counts=totals.tolist(),weights=(totals/totals.sum()).tolist(),
                means=means.tolist(),variances=np.diagonal(covariance,axis1=-2,axis2=-1).tolist(),
                empirical_covariance=covariance.tolist(),sampling_covariance=regularized.tolist(),
                sampling_regularization='0.99*cov + 0.01*diag(cov) + 1e-6*I',scenes=scenes,
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                elapsed_seconds=time.monotonic()-start,
                note='All complete stride-1 train chunks; padded episode tails excluded, no cross-episode windows. Full covariance artifact; not directly a v3 diagonal/DCT config.')
    (args.output/'components.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['means','variances','empirical_covariance','sampling_covariance']}),flush=True)


if __name__=='__main__': main()
