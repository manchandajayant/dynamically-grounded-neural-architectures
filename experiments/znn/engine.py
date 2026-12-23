"""Vectorised training trials for the Zemlianova RNN."""
import numpy as np

PERIODS=[.500,.333,.250,.200,.166,.143,.125]
B,T,N=512,2000,500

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
