from engine import *
import torch.nn.functional as F
import copy, itertools
from unittest.mock import patch
from pathlib import Path

@torch.no_grad()
def check():
    m=create()
    ref=copy.deepcopy(m)
    # Avoid repeating unchanged CPU->GPU copies in the unmodified forward.
    ref.zero_diag_mask=ref.zero_diag_mask.cuda()
    net=Engine(m)
    for k in (1,2):
        x,y,f,a=samples(k)
        for j in range(B):
            _,s,c,z=generate_stimuli(f[j],a[j])
            np.testing.assert_allclose(x[:,j,0],s)
            np.testing.assert_allclose(x[:,j,1],c)
            np.testing.assert_allclose(y[:,j],z,atol=1e-7)
        print('dataset checked',k)
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    refopt=torch.optim.Adam(ref.parameters(),lr=.001)
    for k in (1,2):
        net.load(k)
        inputs=net.x.clone()
        state=net.g.get_state()
        noises=torch.Generator('cuda')
        noises.set_state(state)
        xn=torch.randn(net.x.shape,device='cuda',generator=noises)
        rn=torch.empty_like(net.drive).normal_(generator=noises)
        if k==1: first=xn[0].clone()
        else: assert not torch.equal(first,xn[0])
        it=iter(itertools.chain.from_iterable(zip(xn,rn)))
        pred=net.simulate(True)
        net.backprop(pred-net.y)
        with torch.enable_grad(),patch('torch.randn_like',side_effect=lambda arg:next(it)):
            h=ref.initHidden(B)
            oo=[]
            for t in range(T):
                out,h=ref(inputs[t],h)
                oo.append(out)
            o=torch.stack(oo)[:,:,0]
            refopt.zero_grad()
            F.mse_loss(o,net.y).backward()
        print('step',k,'max forward error',float((o-pred).abs().max()))
        torch.testing.assert_close(o,pred,atol=1e-5,rtol=1e-5)
        for (name,p),q in zip(m.named_parameters(),ref.parameters()):
            if p.grad is None:
                assert name=='b_ih' and q.grad is None
                continue
            e=float((p.grad-q.grad).norm()/q.grad.norm())
            print(name,'relative gradient discrepancy',e)
            assert e<5.e-4
        opt.step();refopt.step()
        print('max absolute Adam parameter discrepancy',max(float((v-w).abs().max()) for v,w in zip(m.parameters(),ref.parameters())))
        del oo,o,h,rn,xn,pred,it
    print('PASS: full 512 x 2000 forward, fresh noise and BPTT vs PyTorch autograd')
if __name__=='__main__': check()
