"""Replay checkpoints independently on CPU under clean, evaluation and training noise."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from math import sqrt
torch.set_num_threads(1)
P=np.r_[[.500,.333,.250,.200,.166,.143,.125],1/np.arange(2.5,8,1.)]
@torch.no_grad()
def replay(path,seed,reps,condition):
    d=torch.load(path,map_location="cpu",weights_only=True)
    w=d["model"]
    W=w["w_hh"].abs()
    W[:,400:]*=-1
    W.fill_diagonal_(0)
    torch.manual_seed(seed)
    p=np.tile(P,reps)
    onsets=np.random.default_rng(seed).uniform(0,.1,len(p))
    time=np.arange(2000)[:,None]/1000.
    active=time>=onsets
    pulses=np.zeros_like(active)
    for i,q in enumerate(p):
        for start in np.arange(0,1,q)+onsets[i]:
            pulses[:,i] |= (time[:,0]>=start)&(time[:,0]<start+.01)
    x=torch.tensor(np.stack([pulses,active*.1/p],-1),dtype=torch.float32)
    y=torch.tensor(active*(.5+.5*np.cos(2*np.pi*(time-onsets)/p)),dtype=torch.float32)
    h=torch.zeros(len(p),500)
    preds=[]
    for xi in x:
        if condition != "clean":
            # The repository draws this sample in eval mode but ignores it.
            eps=.01*sqrt(.2)*torch.randn_like(xi)
            if condition == "training": xi=(xi+eps).relu()
        rec=h.relu()@W.T+w["b_hh"]
        if condition != "clean":rec+=.01*sqrt(20)*torch.randn_like(h)
        h=h+.1*(-h+xi@w["w_ih"].T+rec)
        preds.append(h.relu()@w["w_ho"].T+w["b_ho"])
    out=torch.stack(preds).view(2000,reps,13)
    target=y.view_as(out)
    err=out-target
    def rmse(x): return float(x.square().mean().sqrt())
    stats=dict(step=d["step"],seed=seed,repeats=reps,condition=condition,
               full=rmse(err[:,:,:7]),continuation=rmse(err[1100:,:,:7]),
               heldout=rmse(err[1100:,:,7:]),late_std=float(out[1500:].std(0,correction=0).mean()),
               late_std_trained=float(out[1500:,:,:7].std(0,correction=0).mean()),
               constant=rmse(.5-target[1100:,:,:7]),
               constant_heldout=rmse(.5-target[1100:,:,7:]),
               per_hz=[rmse(err[1100:,:,j]) for j in range(13)])
    return stats,target[:,0].numpy(),out[:,0].numpy(),onsets[:13]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument("path",type=Path)
    ap.add_argument("--seed",type=int,default=97123)
    ap.add_argument("--reps",type=int,default=20)
    ap.add_argument("--checkpoint",choices=["best","latest"],default="best")
    args=ap.parse_args()
    records=[]; traces={}
    for f in sorted(args.path.glob('*/*/'+args.checkpoint+'.pt')):
        # Keep only completed runs, skipping both partial runs in the initial log.
        if not (f.parent/'test.json').is_file(): continue
        for condition in ('clean','evaluation','training'):
            stats,target,prediction,onsets=replay(f,args.seed,args.reps,condition)
            stats['method']=f.parent.name
            stats['checkpoint']=args.checkpoint
            records.append(stats)
            key='' if condition=='clean' else condition+'_'
            traces[key+f.parent.name]=prediction
            traces['target']=target
            traces['onsets']=onsets
            print(stats['method'],stats['step'],condition,*[round(stats[k],6) for k in ['full','continuation','heldout','late_std','constant']])
    if not records: ap.error('No matching checkpoints were found')
    prefix='' if args.checkpoint=='best' else 'final_'
    (args.path/(prefix+'cpu_check.json')).write_text(json.dumps(records,indent=2,allow_nan=False))
    np.savez_compressed(args.path/(prefix+'traces.npz'),**traces)
