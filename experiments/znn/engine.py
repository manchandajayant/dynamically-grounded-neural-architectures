"""512 x 2000 full-sequence training using the ZemlianovaRNN parameters and CUDA graphs."""
import torch, math, time, numpy as np
from zrnn.models import ZemlianovaRNN
from zrnn.datasets import generate_stimuli
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
PERIODS=[.500,.333,.250,.200,.166,.143,.125]
B,T,N=512,2000,500
def create(seed=41):
    torch.manual_seed(seed)
    return ZemlianovaRNN(2,N,1,.001,.01,.8).cuda()

def samples(step,seed=41):
    # Vectorized version of generate_stimuli. All configured periods are whole ms.
    rng=np.random.default_rng([seed, step, 239])
    ix=rng.integers(0,7,B)
    periods=np.asarray(PERIODS)[ix]
    onset=rng.uniform(0,.1,B)
    ms=(periods*1000).round().astype(int)
    first=np.ceil(onset*1000).astype(int)
    ticks=np.arange(T)[:,None]-first
    on=ticks>=0
    phase=ticks%ms
    stim=on & (ticks-phase<1000) & (phase<10)
    cue=on*(.1/periods)
    # Decompose cos(a-b) using a table to avoid 1M transcendental calls per update.
    angle=(np.arange(T)[:,None]*.001-onset)*(2*np.pi/periods)
    y=np.where(on,.5+.5*np.cos(angle),0)
    return np.stack((stim,cue),-1).astype('f'),y.astype('f'),periods,onset

class Engine:
    def __init__(self,model):
        self.m=model
        self.a=model.dt/model.tau
        self.W=torch.empty_like(model.w_hh)
        self.sign=model.EI_mask[None,:]*model.zero_diag_mask.cuda()
        self.drive=torch.empty(T,B,N,device='cuda')
        self.r=torch.empty(T+1,B,N,device='cuda')
        self.r[0].zero_()
        self.direct=torch.empty_like(self.drive)
        self.ds=torch.empty_like(self.drive)
        self.x=torch.empty(T,B,2,device='cuda')
        self.y=torch.empty(T,B,device='cuda')
        self.v=model.w_ho
        self.drive.zero_(); self.direct.zero_(); self.W.zero_()
        self.g=torch.Generator('cuda')
        self.gates=torch.Generator('cuda')
        self.forward_graph=self.capture(self.forward)
        self.backward_graph=self.capture(self.reverse)
    def capture(self,fn):
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): fn()
        torch.cuda.current_stream().wait_stream(s)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): fn()
        return graph
    def forward(self):
        # The raw masked matrix is constant across all 2000 steps of this batch.
        h=self.r[0]
        a=self.a
        wt=self.W.T
        for j in range(T):
            h=torch.addmm(h,self.r[j],wt,alpha=a,beta=1-a)
            h.add_(self.drive[j],alpha=a)
            torch.clamp_min(h,0,out=self.r[j+1])
    def reverse(self):
        # Full BPTT adjoint through the unrectified Euler state, with r = ReLU(h).
        dh=self.r[0]
        for j in reversed(range(T)):
            q=torch.addmm(self.direct[j],dh,self.W,alpha=self.a)
            dh=q.mul_(self.r[j+1]>0).add_(dh,alpha=1-self.a)
            self.ds[j].copy_(dh)
    def load(self,k,seed=41):
        x,y,_,_=samples(k,seed)
        self.x.copy_(torch.from_numpy(x))
        self.y.copy_(torch.from_numpy(y))
        self.g.manual_seed(21000000+seed*100000+k)
        self.gates.manual_seed(41000000+seed*100000+k)
    def simulate(self,noisy):
        m=self.m
        self.W.copy_(m.w_hh.abs()*self.sign)
        if noisy:
            self.x.add_(torch.randn(self.x.shape,device='cuda',generator=self.g),alpha=.01*math.sqrt(2*self.a)).relu_()
            self.drive.normal_(generator=self.g)
            self.drive.mul_(.01*math.sqrt(2/self.a))
        else: self.drive.zero_()
        self.drive.add_(m.b_hh)
        self.drive.view(-1,N).addmm_(self.x.view(-1,2),m.w_ih.T)
        self.forward_graph.replay()
        rates=self.r[1:].view(-1,N)
        return (rates@self.v.T).view(T,B)+m.b_ho
    def backprop(self,err):
        m=self.m
        dy=(2/err.numel())*err.reshape(-1,1)
        m.w_ho.grad=dy.T@self.r[1:].view(-1,N)
        m.b_ho.grad=dy.sum(0)
        torch.mm(dy,m.w_ho,out=self.direct.view(-1,N))
        self.backward_graph.replay()
        ds=self.ds.view(-1,N).mul_(self.a)
        m.w_hh.grad=(ds.T@self.r[:-1].view(-1,N))*self.sign*m.w_hh.sign()
        m.b_hh.grad=ds.sum(0)
        m.w_ih.grad=ds.T@self.x.view(-1,2)
    def local(self,err,polarity,scale):
        # Rate Pearson r per sample, then independent selection from each 5% tail.
        m=self.m
        rates=self.r[1:].view(-1,N)
        dv=err.reshape(1,-1)@rates
        db=err.mean()
        du=rates.T@self.x.view(-1,2)
        dh=.1-rates.mean(0)
        delta=torch.zeros_like(self.W)
        for g in self.r[301:].split(64,dim=1):
            a=g.transpose(0,1).contiguous()
            a.sub_(a.mean(1,keepdim=True))
            a.div_(torch.linalg.vector_norm(a,dim=1,keepdim=True).clamp_min_(1e-12))
            c=torch.bmm(a.transpose(1,2),a).clamp_(-1,1)
            off=c.flatten(1)[:,1:].reshape(len(c),N-1,N+1)[:,:,:N].reshape(len(c),-1)
            k=round(.05*off.shape[1])
            vals=off.sort(dim=1,stable=True).values
            active=(c<=vals[:,k-1,None,None])|(c>=vals[:,-k,None,None])
            active.diagonal(dim1=1,dim2=2).zero_()
            if polarity>0:
                active.logical_and_(torch.rand(c.shape,device='cuda',generator=self.gates)<.5)
            delta.add_(c.mul_(active).sum(0))
        m.w_ho.add_(dv,alpha=-.002/err.numel())
        m.b_ho.add_(db,alpha=-.002)
        m.w_ih.add_(du,alpha=.0001/err.numel())
        m.b_hh.add_(dh,alpha=.0001)
        m.w_hh.add_(delta*m.EI_mask,alpha=scale*(.0001 if polarity>0 else -.0005)/B).clamp_min_(0)
        m.w_hh.fill_diagonal_(0)
    def update(self,k,p,opt,scale=1.):
        self.load(k)
        pred=self.simulate(True)
        err=pred-self.y
        loss=err.square().mean()
        if not p:
            self.backprop(err)
            opt.step()
        else: self.local(err,p,scale)
        return loss

@torch.no_grad()
def bench():
    m=create()
    start={k:v.clone() for k,v in m.state_dict().items()}
    net=Engine(m)
    for p in (0,1,-1):
        m.load_state_dict(start)
        opt=torch.optim.Adam(m.parameters(),lr=.001)
        torch.cuda.reset_peak_memory_stats()
        ts=[]
        for k in range(1,8):
            torch.cuda.synchronize()
            t=time.perf_counter()
            loss=net.update(k,p,opt).item()
            dt=time.perf_counter()-t
            print('step',p,k,loss,round(dt,4),flush=True)
            if k>=3: ts.append(dt)
        print('median s',p,np.median(ts),'GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
if __name__=='__main__': bench()
