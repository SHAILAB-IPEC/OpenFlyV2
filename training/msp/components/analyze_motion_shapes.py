"""Cluster body-frame training action geometry; never modifies training data."""
import argparse
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_mutual_info_score, adjusted_rand_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def geometry(actions):
    # Each delta is in its own step's body frame, not the chunk-start frame.
    xy = actions[..., :2]
    speed = np.linalg.norm(xy, axis=-1)
    dyaw = np.where((speed > 1e-6) & (xy[..., 0] != 0),
                    np.arctan2(xy[..., 1], xy[..., 0]), 0.)
    yaw_before = np.cumsum(dyaw, axis=1)-dyaw
    dx = xy[..., 0]*np.cos(yaw_before)-xy[..., 1]*np.sin(yaw_before)
    dy = xy[..., 0]*np.sin(yaw_before)+xy[..., 1]*np.cos(yaw_before)
    delta = np.stack([dx, dy, actions[..., 2]], axis=-1)
    paths = np.cumsum(delta, axis=1)
    length = np.linalg.norm(delta, axis=-1).sum(1)
    shapes = paths / np.maximum(length[:,None,None], 1e-6)
    return shapes, length, np.rad2deg(dyaw.sum(1)), np.rad2deg(np.abs(dyaw).sum(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    chunks=[]; scenes=[]; refs=[]; split=[]; counts={}
    rows=yaml.safe_load(args.data.read_text())['lerobot_datasets']
    for env_id,row in enumerate(rows):
        root=Path(row['root'])/row['repo_id']
        files=sorted((root/'data').rglob('*.parquet'))
        chosen=rng.choice(len(files),min(250,len(files)),replace=False)
        count=0
        for n,i in enumerate(chosen):
            a=np.asarray(pq.read_table(files[i],columns=['actions'])['actions'].to_pylist(),dtype=np.float32)
            if len(a)<12 or not np.isfinite(a).all(): continue
            for start in rng.choice(len(a)-11,min(8,len(a)-11),replace=False):
                chunks.append(a[start:start+12]); scenes.append(env_id); split.append(n%5!=0)
                refs.append(dict(file=str(files[i]),start=int(start))); count+=1
        counts[row['repo_id']]=count
        print(row['repo_id'],count,flush=True)
    actions=np.asarray(chunks); scene=np.asarray(scenes); train=np.asarray(split)
    shapes,length,turn,total_turn=geometry(actions)
    keep=length>1e-3
    # Features share a global metric; no per-scene MIN_MAX in geometry space.
    # A path length scale removes magnitude but preserves forward orientation.
    features=shapes.reshape(len(shapes),-1)
    summary=dict(samples=len(actions),scene_counts=counts,excluded_near_static=int((~keep).sum()),
                 method='KMeans on 12-step 3D path / total path length; body yaw integrated per step',
                 sampling='250 random episodes per scene, up to 8 full chunks per episode; 20% episode holdout',
                 turn_abs_percentiles=np.percentile(np.abs(turn),[25,50,75,90,95,99]).tolist(),
                 turn_threshold_fractions={str(t):float((np.abs(turn)>t).mean()) for t in (5,10,20,30,60)},
                 comparisons=[])
    np.savez_compressed(args.output/'samples.npz',actions=actions,shapes=shapes,scene=scene,
                        train=train,length=length,turn=turn,total_turn=total_turn)
    (args.output/'sample_refs.json').write_text(json.dumps(refs))
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    ax[0].hist(np.clip(turn,-180,180),bins=90,color='#4477aa',log=True)
    ax[0].set(xlabel='Net yaw change per 12-step chunk (degrees; clipped to +/-180)',ylabel='Chunks (log scale)')
    for t in (-10,10): ax[0].axvline(t,color='orange',ls='--')
    ax[1].hist(shapes[:, -1,2],bins=70,color='#228833')
    ax[1].set(xlabel='Vertical displacement / 3D path length',ylabel='Chunks')
    fig.savefig(args.output/'geometry_histogram.png',dpi=150); plt.close(fig)
    for k in (4,6,8):
        with threadpool_limits(limits=2):
            model=KMeans(k,n_init=10,random_state=42).fit(features[train&keep])
            alternate=KMeans(k,n_init=10,random_state=73).fit(features[train&keep])
            labels=model.predict(features)
            test=~train&keep
            silhouette=float(silhouette_score(features[test],labels[test],sample_size=min(2000,int(test.sum())),random_state=42))
            stability=float(adjusted_rand_score(labels[test],alternate.predict(features[test])))
        result=dict(k=k,holdout_silhouette=silhouette,seed_stability_ari=stability,
                    scene_ami=float(adjusted_mutual_info_score(scene[keep],labels[keep])),clusters=[])
        fig,axes=plt.subplots(3,k,figsize=(3.1*k,9),layout='constrained')
        for c in range(k):
            ix=np.flatnonzero((labels==c)&keep)
            center=model.cluster_centers_[c].reshape(12,3)
            hist=np.bincount(scene[ix],minlength=len(rows))
            nearest=ix[np.argsort(((features[ix]-model.cluster_centers_[c])**2).sum(1))[:3]]
            result['clusters'].append(dict(id=c+1,count=len(ix),fraction=len(ix)/int(keep.sum()),
                median_turn=float(np.median(turn[ix])),turn_p10_p90=np.percentile(turn[ix],[10,90]).tolist(),
                median_total_turn=float(np.median(total_turn[ix])),
                median_vertical_fraction=float(np.median(shapes[ix,-1,2])),
                median_length=float(np.median(length[ix])),stop_fraction=float((actions[ix,:,3]>.5).any(1).mean()),
                scene_counts=hist.tolist(),examples=[refs[j] for j in nearest]))
            for j in rng.choice(ix,min(50,len(ix)),replace=False):
                path=np.vstack([np.zeros(3),shapes[j]])
                axes[0,c].plot(path[:,0],path[:,1],alpha=.13,color='#4477aa',lw=.8)
                axes[1,c].plot(np.arange(13)/12,path[:,2],alpha=.13,color='#228833',lw=.8)
            for j in nearest[:1]:
                path=np.vstack([np.zeros(3),shapes[j]])
                axes[0,c].plot(path[:,0],path[:,1],color='#ee6677',lw=2)
                axes[1,c].plot(np.arange(13)/12,path[:,2],color='#ee6677',lw=2)
            axes[0,c].set(title=f'C{c+1} | {len(ix)/keep.sum():.1%} | yaw {np.median(turn[ix]):.1f} deg',
                           xlabel='Forward / path length',ylabel='Lateral / path length',xlim=(-1,1),ylim=(-1,1))
            axes[0,c].set_aspect('equal'); axes[0,c].grid(alpha=.2)
            axes[1,c].set(xlabel='Chunk progress',ylabel='Vertical / path length',ylim=(-1,1))
            axes[1,c].grid(alpha=.2)
            axes[2,c].bar(np.arange(len(rows)),hist/len(ix),color='#aa3377')
            axes[2,c].set(xticks=np.arange(len(rows)),xticklabels=[r['repo_id'].replace('env_','') for r in rows],ylim=(0,1),ylabel='Scene fraction')
            axes[2,c].tick_params(axis='x',rotation=90)
        fig.suptitle(f'K={k} | actual normalized-length paths, red=representative | holdout silhouette={silhouette:.3f}',fontsize=15)
        fig.savefig(args.output/f'clusters_k{k}.png',dpi=130); plt.close(fig)
        np.save(args.output/f'labels_k{k}.npy',labels)
        summary['comparisons'].append(result)
        print(json.dumps(result),flush=True)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__': main()
