# Who benefits from a second look?

A reduced-scale study of the routing claim in [Yuan et al. (CIKM 2026)](https://arxiv.org/abs/2609.02671). We ask whether a neural selector can predict the value of extra work among users with the same history length and similar historical item popularity.

The fitted models use an earlier Beauty release and two item-based rankers. At a 40% budget the selector used 16,090 Slow calls for 40,226 users. This is a reduced-scale test, not an exact DS-Frame replication.

| Policy | Mean NDCG@10 | Mean HR@10 |
| --- | ---: | ---: |
| Fast only | 0.014266 | 0.022746 |
| Slow only | 0.013032 | 0.023293 |
| Uniform, 40% | 0.013773 | 0.022965 |
| Matched, 40% | 0.013876 | 0.023036 |
| Learned, 40% | 0.015036 | 0.024581 |

The learned minus matched difference is 0.001160, with a seed SD of 0.000122 and a conditional paired user bootstrap interval of [0.000862, 0.001434]. The pilot exposed a feature construction problem. See PLAN.md for the correction. The archived pilot is separate from the corrected runs.

## Run the notebook

Open RoutingStudy.ipynb in Jupyter or upload it to Colab. Run all cells on CPU in a fresh workspace. The code cells include the full implementation. You need network access only for the initial public dataset download. To supply the file manually, put it in data/Beauty.txt.

## Run the scripts

Use Python 3.11 or newer in the project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 prepare.py
python3 study.py
python3 followup.py
python3 plot.py
```

To reproduce the reported numbers exactly, skip `python3 prepare.py` and run the other commands on the included cache/branches.npz. Running prepare.py rebuilds and overwrites that file.

The original run used Python 3.14, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2 on a Mac CPU. Ties are resolved by descending item frequency and ascending ID. Numerical differences in similarity scores can affect ties on other platforms.

Running study.py on the included cache/branches.npz reproduces every reported number exactly. Rebuilding the cache with prepare.py on Linux (Python 3.13, NumPy 2.5.3, SciPy 1.18.1) changed tied ranks for about 1,850 of 40,226 test users. At 40%, learned minus matched became 0.001173 with interval [0.000874, 0.001443], and Fast became 0.014248. The policy ordering did not change. The notebook always rebuilds the cache, so on other platforms its numbers can differ by the same small amount.

- prepare.py verifies the input checksum, creates two reference folds and saves the frozen ranks and gate features in cache/branches.npz. To specify the input location, use the --data option with the path to Beauty.txt.
- study.py fits five gates, computes both random-routing expectations, and writes results/runs.csv, summary.csv, intervals.csv, groups.csv, diagnostics.csv and sensitivity.csv. The last five columns of each cached matrix hold history length, mean popularity, Fast rank, Slow rank and target training count. They are excluded from the model inputs.
- followup.py writes extra_matching.csv and extra_groups.csv. These checks were added after reviewing the primary results.
- plot.py regenerates report/budgets.pdf, the figure in the report.
- Evidence.zip contains the original results/ and pilot/ CSVs for comparison. The notebook and scripts independently generated identical corrected CSVs in the tested environment.

## Interpretation

For user i let d be Slow minus Fast ranking credit, z the learned binary assignment and p the assigned fraction in the same group. The mean of (z - p) times d gives the exact gap against a uniform within-group shuffle. A group-only policy has expected gap zero. Replacing p with the overall Slow fraction gives the gap against uniform routing.

We use the [SASRec Beauty data from Kang and McAuley (2018)](https://github.com/kang205/SASRec/blob/master/data/Beauty.txt). The input file is external. The [original DS-Frame repository](https://github.com/ZichenYuan233/Recommender-System-as-Slow-and-Fast-Thinkers) is a separate implementation. The frequency control in Nilawar, Kim, Zeng and Ly (2026), Think, Probe, or Retrieve?, motivated the comparison. No model weights, code or results from that project enter our measurements.
