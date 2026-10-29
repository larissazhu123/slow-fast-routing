# Transformer run

The matched-lottery test repeated with the authors' released backbone: PRL from
[the DS-Frame repository](https://github.com/ZichenYuan233/Recommender-System-as-Slow-and-Fast-Thinkers)
(commit c216ec4), a SASRec Transformer with two latent reasoning steps. Fast is its first
pass and Slow its output after both steps. The release has no selector, so the selector is
the gate from `study.py`, fed only the first-pass hidden state.

## Run it

Copy `run_real.py` into the repository root next to `study.py` and `plot.py`, then:

```bash
python run_real.py --quick   # two-minute smoke test
python run_real.py           # full run on a GPU
```

`run_wsl.sh` and `RUN_WSL.bat` are the launchers used on a Windows laptop with an
RTX 5070 Ti under WSL. The script downloads the data and the authors' code, makes two
changes to that code (it initializes a contrastive loss term that otherwise crashes the
first epochs, and ranks evaluation users in batches instead of storing every score), trains
the backbone, scores both paths for every user and runs `study.analyze`.

## Results (`results/`)

| NDCG@10 at 40% | Mean |
| --- | ---: |
| Fast only | 0.019581 |
| Slow only | 0.019219 |
| Global lottery | 0.019436 |
| Matched lottery | 0.019700 |
| Learned | 0.020828 |

Learned minus matched: 0.001128 (seed SD 0.000147), paired bootstrap interval
[0.000876, 0.001381]. `paths.json` gives both paths over all 50,498 test users.
