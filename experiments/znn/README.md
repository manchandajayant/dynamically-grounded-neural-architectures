# Zemlianova RNN · Beat keeping

The network receives clicks for one second and a continuous tempo cue. Its target is a cosine waveform aligned with the clicks. We measure how accurately it continues that waveform after the clicks stop. This task tests cue-assisted continuation.

## Reference

[Zemlianova, Bose and Rinzel (2024)](https://doi.org/10.1038/s41598-024-77849-x) describe the task. The following files are unmodified snapshots from [Iran Roman’s ZemlianovaRNN](https://github.com/iranroman/ZemlianovaRNN). The identifiers are Git blob IDs.

| File | Upstream blob |
|---|---|
| [Model](zrnn/models.py) | `5b835c0f987b9066dae26126573c114a83bb5758` |
| [Stimuli](zrnn/datasets.py) | `e2b26feff0c7ad3c16fc807a3584af1bc528ca68` |

## Setup and checks

Run these commands from `experiments/znn` with Python 3.13. The CPU tests cover all 512 stimuli in a generated batch, the forward recurrence, the backward recurrence against autograd and both local learning rules against NumPy.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 verify_local.py
```

## CUDA training

[engine.py](engine.py) vectorises trial generation, computes the signed recurrent matrix once per batch and replays the 2,000 steps using a CUDA Graph. A separate graph computes the reverse recurrence for backpropagation through time (BPTT). Matrix products accumulate the parameter gradients. Data and noise change between replays.

The original run used CUDA-enabled PyTorch 2.8.0+cu129 on an NVIDIA A40 with TF32 disabled. [verify.py](verify.py) checks two full batches against the reference model with identical noise. See the [recorded GPU check](reference/verification.txt).

To train the BPTT baseline from scratch, use an empty output directory. Both training scripts automatically resume from an existing latest.pt. The continuation runner also supports a fresh start.

```sh
python3 verify.py
python3 -u continue_bptt.py --methods bptt --steps 10000 --output results/continuation
```

To run the forward-only controls, use the following commands. All three runs use 500 units, seed 41, 512 trials per step and 5,120,000 examples. The positive Hebbian control uses a reduced recurrent learning rate of 0.000001 after the initial pilot became unstable. The anti-Hebbian rate is −0.0005. Both controls change the input, bias and readout learning rules as well as the recurrent update.

```sh
python3 -u train_graphs.py --methods hebb --scale 0.01 --steps 10000 --output results/positive_retry
python3 -u continue_bptt.py --methods anti --steps 10000 --output results/run
```

## Replay and results

The repository includes [summary metrics](reference/scores.csv). Checkpoints, raw outputs and generated reports stay local. On the original machine the completed weights are available under `results/`. In a fresh clone, run the training commands above or copy the existing results directory into this folder.

```sh
python3 check_saved.py results --checkpoint latest
python3 check_saved.py results --checkpoint best
python3 results.py
```

Replay works with individual completed methods. The report script requires all three full runs in the layout shown above and generates Comparison.png and Explore.html. The table below uses **final** checkpoints and independent CPU evaluation with recurrent noise across 20 fresh onsets per tempo. Lower RMSE means more accurate waveform continuation from 1.1 to 2.0 seconds.

| Method | Seven trained tempos | Six unseen tempos |
|---|---:|---:|
| BPTT | 0.0700 | 0.0664 |
| Hebbian | 0.3500 | 0.3533 |
| Anti-Hebbian | 0.3505 | 0.3528 |

BPTT continued the rhythm on both groups of tempos. Both local variants produced nearly flat outputs after the clicks ended. This was one training seed with a sustained tempo cue. The experiment cannot establish that the network could infer tempo from clicks alone.

The A40 BPTT run resumed from step 9,400 after a finite loss spike, retaining Adam state. Its best clean validation checkpoint came at step 8,500 and scored 0.2654 on unseen continuation under evaluation noise. The final checkpoint at `results/continuation/bptt/latest.pt` produced the 0.0664 score shown above. The fixed training budget, optimiser and evaluation differ from the paper.
