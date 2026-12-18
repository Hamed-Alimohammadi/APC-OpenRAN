# Arithmetic Policy Composition (APC)

APC selects a functional split for each of 100 radio units in each of five
time slots. It uses the operator's preferences to weight the action
probabilities of three frozen specialists, then applies a physical
feasibility filter. Operators can change preferences without retraining.

## Related paper and citation

This repository accompanies our paper on Arithmetic Policy Composition
for intent-based functional split selection in Open RAN. The paper studies
how operator preferences and KPI bounds affect the trade-offs among
O-DU utilisation, controllable energy consumption and DU–CU load balancing.

**If you use the code, trained models or experimental results in your
research, please cite the accompanying APC paper.** To help others
reproduce your work, please also link to this repository and identify
the commit you used.

The paper details will be available here once it is published online.

## Quick start

The project runs on CPU and includes 27 specialist checkpoints, 54 learned
baseline checkpoints and [paper results](paper/). You can evaluate the
models without training or downloading additional data. Keep the
`paper/` folder in place because the launcher reads its checkpoint registry.

**Platform compatibility:** We tested this project on Windows with Python
3.11 and CPU-only PyTorch. Linux and macOS are untested and may require
minor adjustments, such as replacing Windows backslashes (`\`) with
forward slashes (`/`) in `paper/checkpoint_registry.csv`.

Run from this directory. Use Python 3.11 (tested on Windows, CPU).
On Windows choose a short checkout path such as C:\src\APC.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on Linux/macOS. Then:

```sh
python -m pip install -r requirements.txt
python apc.py verify
python apc.py evaluate APC --intent 0.50 0.35 0.15
```

Verification uses only the standard library and checks the 81 selected files
against SHA-256 hashes in [the registry](paper/checkpoint_registry.csv).
Only load trusted files: the PyTorch snapshots include Python objects.
A matching hash checks file integrity, not the trustworthiness of a download.

The evaluation prints JSON for **one macro** (500 decisions). For the example
above, expect roughly 0.8385 DU utilisation, 269.08 MJ controllable energy
and 0.3692 DU–CU imbalance on the default validation case. Higher utilisation
and utility, lower energy and imbalance are preferred. Physical feasibility
and fallback rate are separate from KPI-bound satisfaction.

## Choose a method

One launcher, `apc.py`, dispatches to the relevant trainer or evaluator.
Names are case-sensitive. See `python apc.py evaluate --help` and
`python apc.py train --help`.

| Method | What runs | Training |
|---|---|---|
| APC / APC-2 | Arithmetic mixture of three / two specialists | No composer training |
| SP-U, SP-E, SP-L | Utilisation, energy, load-balancing specialists | Separate single-objective policies |
| PC-MORL / PC-MORL-2 | Preference-conditioned policy | Policy and value network |
| LG-PMoE / LG-PMoE-2 | Learned gate over frozen specialists | Gate and value network |
| FIXED-KB, REACTIVE-KB, GUARDED-KB | Fixed, pressure-based or guarded mixture | No controller training |
| BC-PC-MORL | Bound-conditioned policy (internal BC-PPO) | Policy and reward/cost critics |
| BC-LG-PMoE | Bound-conditioned gate over frozen specialists | Gate and reward/cost critics |

Without a suffix, the intent methods use three objectives (internal suffix
`-3`). The two-objective versions use U and E only. Evaluate a retained
specialist through its APC corner, e.g. `python apc.py evaluate APC --intent 0 0 1`
for load balancing. There is no separate trainable APC policy.

## Change a request

Weights are in **U, E, L** order (U, E for `-2`). Use nonnegative numbers
summing to one; omit the argument for equal weights. L favours **lower**
DU–CU imbalance. Keep the same seeds and repetition when comparing methods.

```sh
python apc.py evaluate PC-MORL --intent 0.15 0.50 0.35
python apc.py evaluate LG-PMoE --intent 0.15 0.50 0.35
python apc.py evaluate APC-2 --intent 0.65 0.35 --ppo 1235 --order 1236 --repetition 2
python apc.py evaluate GUARDED-KB --intent 0.50 0.35 0.15 --mask U+E --level relaxed
python apc.py evaluate BC-PC-MORL --intent 0.15 0.50 0.35 --mask E --level moderate
python apc.py evaluate BC-LG-PMoE --intent 0.15 0.50 0.35 --mask E+L --level moderate
```

- `--ppo` and `--order` select a training cell: policy seed and training
  RU-order seed, each 1234, 1235 or 1236 (default 1234). The nine cells
  share seed factors. They are not nine different operator preferences.
- `--repetition` selects one of 20 validation order realisations, 0–19
  (default 0, validation seed 12026). The canonical demands and topology
  are built into the simulator. The order within a slot varies; slot order
  stays TS0 through TS4. This command does **not** run the held-out study.
- All five bound methods require both `--level` (relaxed or moderate)
  and `--mask` (U, E, L, U+E, E+L, U+L or U+E+L). L is called LB internally.
  U+L and U+E+L are infeasible stress cases. Both participate in training.
  `joint_sat_0pct` is 1 only when every active bound passes in every slot
  with no percentage relaxation.
- [Intent bank](paper/final_intent_request_bank.csv) · [Bound bank](paper/final_kpi_bound_request_bank.csv) · [Expansion requests](paper/final_two_to_three_request_bank.csv) · [Per-slot targets](results/kpi_bounds/per_ts_kpi_bounds.csv)

## KPI-bound methods

All five methods use the same **collective KPI calibration**. Use the
bundled checkpoints, target values and guard parameters together.

For each slot and objective, the [calibration inputs](paper/kpi_bound/APC_bound_calibration.csv)
give equal weight to APC, PC-MORL and LG-PMoE. B is the mean under
equal preferences and S the mean under the corresponding one-hot request.
The target is `B + eta * (S - B)` with eta 0.1 for relaxed and 0.5 for moderate.
The code reads the full-precision endpoints and encodes active targets as
float32. Inactive inputs are zero with a separate active indicator.
U is a lower bound on utilisation, E an upper bound in MJ per slot and
L an upper bound on DU–CU load imbalance.

GUARDED-KB uses beta 0.2 and epsilon 0.005, selected on
[validation cases](paper/kpi_bound/guard_summary.csv). REACTIVE-KB uses
zero for both. FIXED-KB always uses the requested weights.
The CLI reports `worst_violation_pct` for one macro. This is the largest
positive relative miss over active targets and all five slots, multiplied
by 100. Successful macros contribute zero. Exact satisfaction allows only
1e-12 in the native units. Relative violations can exceed 100%.

Example for the stress case with all targets active:

```sh
python apc.py evaluate BC-LG-PMoE --mask U+E+L --level moderate --intent 0.35 0.15 0.50
```

## Train one cell

Specify the number of **macros**, not individual decisions. A macro consists
of five 100-step recurrent episodes. The examples are short functionality
checks, not selected paper models.

```sh
python apc.py train SP-U --macros 1
python apc.py train PC-MORL --macros 1 --ppo 1234 --order 1234
python apc.py evaluate PC-MORL --checkpoint runs/PC-MORL-3/p1234_o1234/macros_1/checkpoints/checkpoint_macro_1.pt --intent 0.50 0.35 0.15
```

| Family | Full macros per cell | Slot episodes | RU decisions |
|---|---:|---:|---:|
| Each specialist | 2,000 | 10,000 | 1,000,000 |
| Each learned baseline | 6,000 | 30,000 | 3,000,000 |

For a full single cell, for example, run
`python apc.py train LG-PMoE --macros 6000 --ppo 1234 --order 1235`.
The maximum is the corresponding paper budget. Shorter runs keep the
original learning-rate horizon. PPO uses a 64-unit feature layer, a
32-unit LSTM, gamma 0.95 and GAE lambda 0.95. Resources and recurrent
state reset each slot; previous splits carry by RU identity.

Training samples one Dirichlet(1,…,1) preference per macro for conditioned
methods. Bound-conditioned training also samples a uniform mask including
the no-bound case and a continuous severity between the two levels.
`--intent`, `--mask` and `--level` are inference controls, not training
overrides. Learned gates use the bundled specialists for their seed cell.

Both BC trainers sample each of the eight masks with probability 1/8.
They hold the request fixed for 500 decisions. A uniform severity zeta
maps to eta = 0.1 + 0.4 zeta. All seven nonempty masks receive constraint
updates, including both infeasible masks. Each of the 12 active mask/objective
pairs has a multiplier in each of three severity thirds, giving 36 entries.
The no-bound case has zero KPI costs. A BC checkpoint from a different
calibration cannot be used with the current CLI.

New runs go to `runs/<family>/p<ppo>_o<order>/macros_<N>/`. Specialist
folders are `utilisation`, `energy` and `load_balancing`. Look for
`training_history.csv` and `checkpoints/checkpoint_macro_<number>.pt`.
Checkpoints are written every 100 macros and at the requested endpoint.
The last checkpoint is **not** necessarily the best validation checkpoint.

Repeat an interrupted learned baseline command with identical arguments
to use its latest resume snapshot (every ten macros and at the endpoint).
Completed baseline runs are skipped. Specialist training requires a fresh
output directory and does not resume. Move an existing run aside before a
fresh repeat. New checkpoints never automatically replace the registry.
Use `--checkpoint` for a trusted baseline snapshot with matching method and
seeds. To try three locally trained specialists, pass their paths in order:

```sh
python apc.py evaluate APC --intent 0.5 0.35 0.15 --specialists U.pt E.pt L.pt
```

Replace the example filenames with real checkpoint paths. APC-2 takes two.

## Paper results and limits

[Paper data](paper/) contains retained summaries, banks and the selected
registry. [Study data](paper/study_data/) includes the geometric comparator,
guard sensitivity, warm starts, latency and other figure inputs. For total
incremental training cost, use [expansion_cost.csv](paper/study_data/expansion_cost.csv).
Full LG-PMoE training requires 27M gate interactions and 9M new-specialist
interactions. The X1 series lists only the 27M gate component. These CSVs
contain the study results. The CLI supports single-cell training and
single-case evaluation. Full training sweeps, checkpoint selection,
held-out evaluation, warm-start experiments and manuscript rendering
are outside its scope.

Paper comparisons average 20 paired macros per cell, then give nine
cells equal weight. Cell SD is the sample SD of those nine means.
Three- and two-objective intent baselines used 20 preferences crossed
with 20 validation macros per candidate. Bound-conditioned selection used
24 contexts crossed with 20 macros, with physical eligibility first and
compatible-context satisfaction before utility. The paper's final test
seed was 2026, separate from the examples.

### Reading the retained results

- [KPI aggregate](paper/kpi_bound/aggregate.csv) uses the five feasible
  masks and three preferences per level. [Stress results](paper/kpi_bound/stress.csv)
  cover U+L and U+E+L separately. The [endpoint bank](paper/final_kpi_bound_request_bank.csv)
  has five slot rows for each of 42 requests. The study covered 37,800
  macros. [Cell results](paper/kpi_bound/request_cells.csv) average 20
  repetitions per row. The columns sat and viol are percentages.
- [BC selection](paper/kpi_bound/selected.csv) covers 18 cells. Each
  candidate had to pass physical and numerical checks across 480 cases.
  The first three ranking criteria used 300 feasible-mask cases, in order
  of exact satisfaction, satisfaction with 1% tolerance and mean utility
  on exact successes. Lower unsafe mass and intervention across all 480
  cases and then earlier checkpoints broke remaining ties. The reported
  endpoints use exact satisfaction.
- [Additional preferences](paper/study_data/additional_preferences_comparison.csv)
  and [one-hot probes](paper/study_data/one_hot_figure_source.csv) complement
  the seven primary requests. The matched latency files cover intent
  methods only. No latency estimates are supplied for the collective
  bound campaign.
- [Training fallback](paper/training_fallback/summary.csv) counts decisions
  with no admissible action across full training budgets. The
  [checkpoint prefixes](paper/training_fallback/summary_through_selection.csv)
  end at the selected macro. NA means unavailable. Fallback counts do
  not measure how often the incremental physical penalty was nonzero.

Conditioned training uses a fixed 139.0674245 MJ slot scale for energy
increments, whereas requested utility uses macro energy E in MJ:
`qU * mean(U) + qE * (516.7210105 - E) / 513.9061705 + qL * (1 - mean(D))`.
D is DU–CU imbalance. The training reward is a surrogate, not the exact
macro utility. Bound-conditioned training also uses constraint costs.

## Implementation and checks

- [Simulator](common/env.py), [topology](common/topology.py), [physical filter](baselines/common/masking.py), [accounting](baselines/common/accounting.py).
- [Shared learned trainer](results/learned_baselines/source/train_cell.py) and [sequential PPO](results/learned_baselines/source/probability_contract.py).
- [Specialist trainer](results/learned_baselines/source/specialists/train.py) includes additional diagnostics and explicit fallback handling. The bundled specialist weights come from the original training runs used in the paper.
- [Intent evaluator](methods/conditioned_baselines_unified/core.py), [two-objective evaluator](results/objective_expansion/stage6_core.py), [bound controllers](methods/kpi_bound/paired.py). Run these through `apc.py`. Some checkpoint metadata refers to files in the training environment. The launcher uses the local registry to find the models.

```sh
python smoke_test.py
python regression_test.py
python check_release.py
```

The first two checks exercise six learned families and synthetic PPO
fallback branches. The third check loads the trusted weights, verifies
both bound request banks and the guard setting, and reconstructs the
two aggregate tables from the included cell data. Keep the directory structure intact. The
`runs/` directory is ignored by Git; the selected .pt files are part of
the distribution.
