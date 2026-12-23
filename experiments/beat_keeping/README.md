# Beat keeping from clicks alone

Can a network infer tempo from clicks and keep time once the input stops?
I connected 64 oscillators, each with excitation, fast inhibition, slow inhibition and a slowly changing drive. The model receives a single binary click channel.

![The 64 oscillators combine clicks and recurrent signals to predict a waveform. Only the training objective reads the auxiliary tempo estimate.](reference/network.png)

## Replay the pilot on CPU

Run these commands from the repository root with Python 3.13. The experiment includes three small inference checkpoints. No dataset download or training is required.

```sh
python3 -m pip install -r experiments/beat_keeping/requirements.txt
python3 -m unittest -v experiments.beat_keeping.test_beat
python3 -m experiments.beat_keeping.evaluate experiments/beat_keeping/reference/seed*.pt --output runs/replay.csv
python3 -m experiments.beat_keeping.plot
```

Evaluation requires a new CSV path. Omit `--output` for console output only. The plot command writes `runs/beat-report.png` using the archived GPU metrics and a CPU replay of seed 41. To plot newly computed pass rates, add `--trials runs/replay.csv`.

## Results on unseen tempos

| Seed | Four beats | Ten seconds |
|---|---:|---:|
| 41 | 28/204 | 0/204 |
| 42 | 44/204 | 0/204 |
| 43 | 39/204 | 0/204 |
| **Total** | **111/612 (18.1%)** | **0/612** |

The six faster tempos account for 110 of 111 passes. The three runs repeat the same 204 test conditions. These are exploratory results on a benchmark used during development.

![Training and validation error, four-beat pass rates by tempo, and two model predictions against their targets](reference/results.png)

The archived [trial scores](reference/trials.csv) and [training curves](reference/history.csv) come from the original continuous-tempo GPU runs at 10,000 updates. The three checkpoints contain only model tensors, seed and step. CPU replay matched all 612 four-beat and ten-second decisions on the development machine. Floating-point differences can grow over long simulations, so individual waveforms and late errors can differ between devices.

## Model and task

- [Dynamics](model.py) follow the three-variable model in [Zemlianova, Bose and Rinzel (2024)](https://doi.org/10.1038/s41598-024-77849-x), with parameters from [Iran Roman’s implementation](https://github.com/iranroman/ZemlianovaRNN/blob/main/zrnn/analysis.py). Each 1 ms step uses RK4. Changes in excitation feed other units through learned velocity connections inspired by [HORN](https://doi.org/10.1073/pnas.2412830122).
- **Adaptive drive.** Each unit’s fourth state relaxes over 500 ms towards a sigmoid of the click, weighted excitation from other units and a bias. BPTT trains these weights. The design draws on [Bose et al.](https://doi.org/10.1371/journal.pcbi.1006450) and [ASHLE](https://doi.org/10.1371/journal.pcbi.1011154). A linear readout combines the 192 excitation and inhibition values into one waveform.
- [Data](data.py) consist of two-second trials. The first click starts between 0 and 99 ms. Each click lasts 10 ms and starts within one second of the first click. The target is a raised cosine peaking on each expected beat. Continuous training samples uniformly from 2–8 Hz outside a ±0.05 Hz margin around the six validation and twelve test tempos.
- [Loss](loss.py) combines waveform MSE, peak placement (0.35), period consistency (0.05) and optional normalised tempo prediction error (0.25). The auxiliary head reads the drives during training only. Its prediction never feeds the oscillators.
- [Scoring](metrics.py) starts at 1.1 s. The dominant peak in every beat window must be within 10% of a period of the target, the peak-to-trough swing at least 0.25 and mean tempo within 5%. The tests cover the first four beats and the full ten seconds separately. Smaller extra peaks can go unpenalised.

## Train from scratch

The fast path uses Linux, an NVIDIA GPU, CUDA-enabled PyTorch 2.8 and CUDA 12 NVRTC. The [CUDA wrapper](cuda.py) loads `libcuda.so.1` and `libnvrtc.so.12` and compiles [the fused forward and backward kernels](oscillators.cu) for the active GPU. Run the tests on the target GPU first. The CUDA test compares outputs and gradients with double-precision PyTorch autograd.

For a one-update CPU check, use a new output directory.

```sh
python3 -m experiments.beat_keeping.train --device cpu --condition continuous --steps 1 --batch-size 2 --seeds 41 --output runs/smoke
```

For the main experiment, [train](train.py) with Adam at 0.001, gradient clipping at 1, batches of 128 and seeds 41, 42 and 43. Each seed gets 10,000 updates. The trainer writes configuration, history, validation-selected weights and milestone weights in separate seed directories. Existing seed directories are protected against overwrites.

```sh
python3 -m experiments.beat_keeping.train --condition continuous --output runs/continuous
python3 -m experiments.beat_keeping.evaluate runs/continuous/seed*/step10000.pt --device cuda --output runs/continuous/test.csv
python3 -m experiments.beat_keeping.plot --history runs/continuous/seed*/history.csv --trials runs/continuous/test.csv --model runs/continuous/seed41/step10000.pt --output runs/continuous/results.png
```

For the two controls, use the seven fixed intervals of 500, 333, 250, 200, 166, 143 and 125 ms. Each command defaults to 2,000 updates per seed. The first omits the auxiliary head. The second keeps it.

```sh
python3 -m experiments.beat_keeping.train --condition fixed --output runs/fixed
python3 -m experiments.beat_keeping.train --condition fixed-aux --output runs/fixed-aux
```

[Evaluation](evaluate.py) accepts any saved milestone and uses only the model weights. For the controls, pass `runs/fixed/seed*/step2000.pt` or `runs/fixed-aux/seed*/step2000.pt`. Keep the two conditions separate when pooling seeds. The cued [Zemlianova RNN](../znn/) uses a different task and evaluation protocol.
