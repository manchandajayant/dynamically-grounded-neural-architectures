# Zemlianova RNN · Beat keeping

The network receives clicks for one second and a continuous tempo cue. Its target is a cosine waveform aligned with the clicks. We measure how accurately it continues that waveform after the clicks stop. This task tests cue-assisted continuation.

## Reference

[Zemlianova, Bose and Rinzel (2024)](https://doi.org/10.1038/s41598-024-77849-x) describe the task. The following files are unmodified snapshots from [Iran Roman’s ZemlianovaRNN](https://github.com/iranroman/ZemlianovaRNN). The identifiers are Git blob IDs.

| File | Upstream blob |
|---|---|
| [Model](zrnn/models.py) | `5b835c0f987b9066dae26126573c114a83bb5758` |
| [Stimuli](zrnn/datasets.py) | `e2b26feff0c7ad3c16fc807a3584af1bc528ca68` |
