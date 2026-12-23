"""Small, independent check of both correlation updates against NumPy."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import engine

# Keep 300 initial samples so an incorrect cutoff affects correlations.
T,B,N=347,5,20

def check(polarity,scale):
    rng=np.random.default_rng(318)
    rates=rng.random((T,B,N))
    inputs=rng.random((T,B,2))
    errors=rng.normal(size=(T,B))
    weights=rng.uniform(0,1e-4,(N,N))
    sign=np.where(np.arange(N)<.8*N,1.,-1.)
    draws=rng.uniform(size=(B,N,N))
    ref=[]
    for trial in range(B):
        c=np.corrcoef(rates[300:,trial,:],rowvar=False)
        # Pearson correlations are symmetric. NumPy can differ by one rounding
        # unit between directions, which splits an otherwise tied cutoff pair.
        c=(c+c.T)/2
        values=np.sort(c[~np.eye(N,dtype=bool)])
        k=round(.05*len(values))
        gate=(c<=values[k-1])|(c>=values[-k])
        np.fill_diagonal(gate,False)
        if polarity>0:
            gate&=draws[trial]<.5
        ref.append(np.where(gate,c,0.))
    change=np.mean(ref,axis=0)*scale*(.0001 if polarity>0 else -.0005)
    expected=np.maximum(weights+change*sign,0.)
    np.fill_diagonal(expected,0.)
    model=SimpleNamespace(w_ih=torch.zeros(N,2,dtype=torch.float64),
            w_ho=torch.zeros(1,N,dtype=torch.float64),b_ho=torch.zeros(1,dtype=torch.float64),
            b_hh=torch.zeros(N,dtype=torch.float64),EI_mask=torch.tensor(sign),w_hh=torch.tensor(weights))
    batch=SimpleNamespace(m=model,r=torch.tensor(np.concatenate((np.zeros((1,B,N)),rates))),
            x=torch.tensor(inputs),W=model.w_hh,gates=None)
    # Substitute fixed random draws so the CUDA-only gate can be checked on CPU.
    with patch.multiple(engine,N=N,B=B),patch('torch.rand',return_value=torch.tensor(draws)) as rand:
        engine.Engine.local(batch,torch.tensor(errors),polarity,scale)
        assert rand.call_count==int(polarity>0)
    def close(a,b):
        np.testing.assert_allclose(a.numpy(),b,rtol=1e-9,atol=1e-13)
    close(model.w_hh,expected)
    close(model.w_ih,.0001*np.einsum('tbi,tbj->ij',rates,inputs)/(B*T))
    close(model.b_hh,.0001*(.1-rates.mean(axis=(0,1))))
    close(model.w_ho,-.002*(errors[:,:,None]*rates).mean(axis=(0,1))[None,:])
    close(model.b_ho,np.array([-.002*errors.mean()]))
    print('Passed', 'Hebbian' if polarity>0 else 'anti-Hebbian','scale',scale)

if __name__=='__main__':
    check(1,1.)
    check(1,.01)
    check(-1,1.)
