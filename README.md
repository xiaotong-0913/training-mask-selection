# Selected code for reviewer inspection

**Manuscript:** Aligning Training Mask Distributions and Model Selection for Robust Tabular Classification  


## Included code

| File | Purpose |
|---|---|
| `preprocessing.py` | Fit-only numeric standardization, categorical missing/unseen channels, original-field masking and indicators. |
| `training.py` | The original full-budget MLP training function and its required helper functions, assembled into one module. |
| `selection.py` | The original validation-only checkpoint selection function, including earliest ties and patience replay. |
| `reproduce.py` | Replay all 720 primary selections and recompute Table 4's paired effects and 95% t intervals. |

The first three modules contain unchanged function/class bodies extracted from the research implementation. Only their module imports and packaging have been rearranged. `source_provenance.json` records the original source file and symbol for every excerpt. `reproduce.py` is a new, self-contained reviewer entry point.


Use Python 3.10 or later. From this folder:

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script first selects checkpoints from validation curves alone and saves those choices. It then opens the recorded test scores to verify the choices and calculate the paired contrasts. It writes:

- `reproduced/checkpoint_choices.csv`: all 720 primary choices;
- `reproduced/paired_effects.csv`: 120 seed-level effects under full-budget/patience-10 selection;
- `reproduced/table4.csv`: fixed-budget means, sample SDs and pointwise 95% t intervals;
- `reproduced/verification.json`: the checks performed and their scope.

The included `reproduced/` files are the output of the verified run. Running the command again regenerates them. Use `--output another_folder` to preserve that copy.

Expected full-budget interaction means (percentage points):

| Task | q=0.2 versus q=1 | q=0.8 versus q=1 |
|---|---:|---:|
| Bank | -0.712 | -0.449 |
| Wine Red | +0.019 | +0.681 |
| Covertype-20k | -10.758 | -10.879 |

The interaction is calculated within each seed:

`I_q = [S(q, Joint-F1) - S(1, Joint-F1)] - [S(q, Joint-NLL) - S(1, Joint-NLL)]`, where `S = (Clean F1 + Missing F1)/2`.

The uncertainty unit is the ten paired split/training seeds. Intervals use `mean ± t(0.975, 9) × sample_SD / sqrt(10)`. The q conditions, masks and selection rules are not additional independent seeds.

## Included data records

`data/primary_results.csv.gz` contains selected columns from all 720 primary selections: 3 tasks × 3 q values × 10 seeds × 4 rules × 2 regimes. Values retain their original 0–1 metric scale. The analysis converts F1 differences to percentage points.

`data/validation_curves.csv.gz` contains the 100 validation epochs of all 90 primary training trajectories (9000 rows), using the original validation-mask draw. These are actual recorded validation scores, not synthetic examples. They allow the choice of epoch and stopping trigger to be checked without access to trained weights.

This package covers the original-mask primary analysis. The larger 720-interaction-record count in the manuscript additionally includes five individual validation-mask draws and their metric average: 3 tasks × 10 seeds × 6 validation settings × 2 regimes × 2 augmentation contrasts. The two counts of 720 refer to different objects. Only the primary 120 interaction records are regenerated here.

## Training API — optional, requires caller-supplied data

Install the additional dependencies only to inspect/import or run the training implementation:

```bash
python -m pip install -r requirements-training.txt
```

`training.py` is a library module, not a complete dataset-to-paper command. Its original API can be called as follows:

```python
import json
from pathlib import Path
import torch
from preprocessing import Preprocessor
from training import run_trajectory

cfg = json.loads(Path('training_config.json').read_text())
torch.set_num_threads(cfg['threads'])
# x: a pandas DataFrame of original fields.
# y: a NumPy integer label array, with classes encoded as 0,...,K-1.
# splits: a dictionary with positional integer arrays for 'fit' and 'stop'.
pre = Preprocessor().fit(x.iloc[splits['fit']])
target = Path('training_output')
target.mkdir(exist_ok=True)
run_trajectory('q0.8', 11, x, y, pre, splits, None, target, cfg)
```

The unused `parent` argument is retained to preserve the original function signature. The function creates a new q-specific subfolder, saves all epoch weights and validation curves, and refuses to overwrite an existing q folder. The primary distributions are `q0.2`, `q0.8` and `q1`; all retain the same 100-epoch budget and MLP architecture. The additional historical `mean_matched` helper branch is preserved as original source but is not part of the primary reproduction command. `selection.py` retains the historical mode name `online10`; its explicit `patience` argument controls the actual patience value.

## Scope of this compact release

The package reproduces choices from stored validation curves and statistical aggregation from stored evaluation scores. It does **not** independently reconstruct those scores from raw data and trained model probabilities. Raw datasets, all split indices, fitted preprocessors, model weights, prediction arrays, the full sensitivity/audit analyses, plotting scripts and development experiments are omitted to keep this release compact. The training function is supplied for implementation inspection and use with caller-provided inputs; it does not substitute for these omitted artifacts.

Consequently, this package should be described as **selected core code and primary-analysis reproduction**, not as a complete end-to-end reproduction archive or a release of every supplementary experiment. The public repository provides access to this compact release; the scope above specifies which analyses and artifacts it contains.

`tested_environment.json` records the locally checked dependency versions. Dependency ranges in the requirement files are installation bounds, not a guarantee of bitwise identical training across software/hardware versions.
