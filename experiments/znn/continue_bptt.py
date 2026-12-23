"""Train the three matched methods. Checkpoints use one model and optimizer state per arm."""
import argparse, datetime, time, json, os, sys, copy, traceback
from pathlib import Path
import numpy as np
import torch
from engine import B, T, N, Engine, create, generate_stimuli, PERIODS

RULES={'bptt':0,'hebb':1,'anti':-1}
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def report(event,**kwargs):
    print(json.dumps(dict(utc=now(), event=event, **kwargs),allow_nan=False),flush=True)
def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    os.replace(tmp,path)
def capture(m):
    return {k:v.detach().clone() for k,v in m.state_dict().items()}

# Fixed validation onsets are separate from the training stream. 
def validation_data(seed):
    f=np.r_[PERIODS,1./np.arange(2.5,8.,1.)]
    n=B//len(f)
    tt=np.random.default_rng(seed).uniform(0,.1,B)
    arr=[generate_stimuli(f[i%len(f)],tt[i]) for i in range(B)]
    x=torch.as_tensor(np.stack([np.stack([a[1],a[2]],-1) for a in arr],1),device='cuda',dtype=torch.float32)
    y=torch.as_tensor(np.stack([a[3] for a in arr],1),device='cuda',dtype=torch.float32)
    return x,y,n
def evaluate(net,data):
    x,y,n=data
    net.x.copy_(x)
    pred=net.simulate(False)
    def expand(z): return z[:,:13*n].reshape(T,n,13)
    e=expand(pred-y)
    out=expand(pred)
    def rmse(z): return z.square().mean().sqrt()
    scores=torch.stack([rmse(e[:,:,:7]),rmse(e[1100:,:,:7]),rmse(e[1100:,:,7:]),
                        out[1500:].std(0,correction=0).mean(),pred.abs().max()])
    if not scores.isfinite().all() or scores[-1]>100: raise ArithmeticError('nonfinite or runaway validation')
    return dict(zip(('rmse','continuation','heldout','late_std','peak'),scores.tolist()))

@torch.no_grad()
def train(args):
    root=Path(args.output)
    root.mkdir(exist_ok=True)
    steps=args.steps
    model=create()
    initial=capture(model)
    engine=Engine(model)
    val=validation_data(122)
    test=validation_data(7389)
    report('start',pid=os.getpid(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
           steps=steps,batch=B,initial=evaluate(engine,val))
    states={}
    for name in args.methods:
        folder=root/name
        folder.mkdir(exist_ok=True)
        resume=folder/'latest.pt'
        if resume.exists():
            state=torch.load(resume,map_location='cuda',weights_only=True)
            if state['opt'] is not None:
                for v in state['opt']['state'].values(): v['step']=v['step'].cpu()
        else:
            state=dict(step=0,model=initial,opt=None,best=1e6,seed=41,scale=args.scale,method=name)
        states[name]=state
    failed=set()
    while True:
        active=False
        for name,state in states.items():
            if name in failed or state['step']>=steps: continue
            active=True
            model.load_state_dict(state['model'])
            model.zero_grad(set_to_none=True)
            p=RULES[name]
            opt=None
            if not p:
                opt=torch.optim.Adam(model.parameters(),lr=.001)
                if state['opt'] is not None: opt.load_state_dict(copy.deepcopy(state['opt']))
            folder=root/name
            first=state['step']
            end=min(steps,first+(10 if first==0 else (40 if first==10 else (50 if first==50 else args.block))))
            start=time.perf_counter()
            try:
                losses=[]
                for k in range(first+1,end+1):
                    loss=float(engine.update(k,p,opt,state['scale']))
                    if not np.isfinite(loss): raise ArithmeticError('unstable training MSE '+str(loss))
                    if loss>10: report("spike",step=k,mse=loss)
                    losses.append(loss)
                secs=time.perf_counter()-start
                metrics=evaluate(engine,val)
                if not all(torch.isfinite(v).all() for v in model.parameters()): raise ArithmeticError('invalid parameters')
            except ArithmeticError as error:
                report('unstable',method=name,attempted=k,last_saved=first,reason=str(error))
                failed.add(name)
                continue
            improved=metrics['rmse']<state['best']
            state.update(step=end,model=capture(model),opt=opt.state_dict() if opt else None,
                         best=min(state['best'],metrics['rmse']))
            if improved:
                save(folder/'best.pt',dict(step=end,model=state['model'],validation=metrics))
            save(folder/'latest.pt',state)
            row=dict(method=name,step=end,examples=end*B,s_per_step=secs/(end-first),
                     mse=np.mean(losses).item(),scale=state['scale'],**metrics)
            with open(folder/'metrics.jsonl','a') as out: print(json.dumps(dict(utc=now(),**row)),file=out)
            report('progress',**row)
            if end==steps:
                best=torch.load(folder/'best.pt',map_location='cuda',weights_only=True)
                model.load_state_dict(best['model'])
                scores=evaluate(engine,test)
                summary=dict(method=name,steps=end,examples=end*B,selected=best['step'],test=scores)
                (folder/'test.json').write_text(json.dumps(summary,indent=2))
                report('completed',**summary)
        if not active: break
    report('finished',failed=sorted(failed),steps={k:v['step'] for k,v in states.items()})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='run')
    ap.add_argument('--steps',type=int,default=10000)
    ap.add_argument('--block',type=int,default=100)
    ap.add_argument('--scale',type=float,default=1.)
    ap.add_argument('--methods',nargs='+',choices=list(RULES),default=list(RULES))
    train(ap.parse_args())
