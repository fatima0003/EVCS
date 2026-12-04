# CHANGELOG: `eFLBoost with NSGAII & RS.ipynb`

The notebook is edited in place: same file, still one self-contained Colab notebook with no external modules.
Saved outputs from the old version were cleared because they came from the old pipeline.
**No experiments were run on the real datasets, and no results in this file are new.**
The only checks were static ones plus an end-to-end dry run on a small synthetic dataset
(`CONFIG["smoke_test"] = True`). That dry run covered the default mode and also `score_prefixes=True`,
`final_train_set="fit_val"`, `latency_objective="wallclock"` and `selection_rule="fastest_within_f1"`.

## Unchanged

- The eFL-Boost algorithm cells are copied verbatim: Cut Points, Histogram Helpers, Split Gain and Leaf Value,
  Tree Node and Prediction, Tree Building, Data Partitioning, eFL-Boost Helpers, eFL-Boost Model.
  This covers tree building, histogram aggregation, leaf values and communication accounting.
  I checked mechanically that these cells match the original byte for byte.
- `sizeof_mb` and `softmax` are unchanged.
- Datasets, label columns, LabelEncoder on IoTID2020 only, 10 clients, IID and Dirichlet(alpha=0.5) are unchanged.

## Changes, by request item

### 1. Colab and resuming after a disconnect
- **Setup** cell: `%pip install optuna lightgbm` and `drive.mount`. This only runs on Colab. Elsewhere, paths fall back to `./`.
- **Configuration** cell: a single `CONFIG` dict holds paths, datasets, seeds, split, budget, population size,
  delta, utility weights, selection rule, latency settings, search space, HV and bootstrap settings, and flags.
- Each job writes `results/runs/{dataset}__{mode}__{algo}__seed{seed}.json`. Search jobs also write
  `..._trials.csv`. Files are written to a temp file and then renamed, so a disconnect cannot leave a half-written file.
  `run_job` skips a job whose JSON already exists. Use `force=True` to recompute.
- **Run Experiments** driver cell: four lists (`RUN_DATASETS`, `RUN_MODES`, `RUN_SEEDS`, `RUN_ALGOS`) choose the
  subset for the session. Loop order is dataset → mode → seed → algorithm, with the baseline first.
- Resuming works per job. A job interrupted in the middle of its search restarts from trial 0. I chose not to
  resume half-finished Optuna studies, because a reloaded NSGA sampler would not reproduce an uninterrupted run
  with the same seed.

### 2. Shared data setup
- `get_data_setup(dataset, mode, seed)` returns one `DataSetup` with:
  - the stratified 64/16/20 fit/val/test split (test is 20 % of all rows, val is 20 % of the rest);
  - the client partition of the fit portion;
  - `clients_final`, which is the same object unless `final_train_set="fit_val"`.
- The baseline, LightGBM, the search and the final test all use this object. `split_hash` (md5 of the index
  arrays) is saved in every file. Search jobs refuse a baseline file whose hash does not match.
- The seed controls the split, the partition, the Optuna sampler seed, `EFLBoostConfig.random_state` and the LightGBM `random_state`.
- Default seeds are `[42, 43, 44, 45, 46]`. With seed 42 and no rare classes, the split is identical to the old
  `moo_tune` fit/val split. I checked this on synthetic labels.
- `CONFIG["final_train_set"]`:
  - `"fit"` (default): the selected config is retrained on the same fit partition used in the search, then
    tested once. Training is deterministic, so the retrain is checked against the trial's validation F1.
    The result is saved as `selection.retrain_reproduces_trial`.
  - `"fit_val"`: fit+val are re-partitioned with the same seed. A second baseline is trained on that data, so
    test comparisons stay like-for-like.
- Classes with fewer than `split.min_count_stratify` (5) rows are not stratified. Their rows are assigned at
  random with the same 64/16/20 proportions. This is printed and saved in `data.rare_classes`.
- Classes missing from a split and clients with no rows are also logged and saved.

### 3. Algorithms
- Random Search (`RandomSampler`), NSGA-II and NSGA-III all run with 30 trials, population 10 and the same seed.
  NSGA-II and NSGA-III get `constraints_func`.
- The first `population_size` candidates are saved per run. They are compared against the other methods already
  saved at run time, and again in the aggregation cell. In the dry run they were identical across all three methods.
- Only the full model is scored per trial. The old every-10-tree prefix scoring is behind
  `CONFIG["score_prefixes"]` (off by default, step `prefix_step`).
  - For prefixes, communication is computed exactly by re-applying the class's own message accounting round by
    round (`per_round_comm_mb`). In the dry run its total matched `EFLBoost.comm_mb` exactly.

### 4. Paired timer and deterministic latency proxy
- `measure_latency_group(models, X, batch=1024, runs=5)`:
  - one warm-up pass per model;
  - then `runs` timed passes, interleaved across models, with the order rotated each run;
  - returns the median per model, the per-sample ms and the ratio to the baseline.
- `latency_proxy(model, X)`: the mean number of nodes a sample visits (root-to-leaf, leaf included), summed over
  all trees (rounds × classes). Total node count comes from `cost_summary`.
  - LightGBM gets the same proxy through `pred_leaf` and `node_depth`. I checked that LightGBM's root has depth 1.
- The search objective is the proxy ratio (candidate / baseline) on the validation set.
  - `CONFIG["latency_objective"]="wallclock"` switches the objective to a paired baseline-vs-candidate timing on
    the validation set.
- Final models (baseline, LightGBM, selected) get:
  - paired wall-clock on the test set (batch 1024), with the ratio to the baseline;
  - single-sample latency (batch = 1) on the first `single_sample_n` = 500 test rows, so it fits in a Colab
    session. Raise this number to time the full test set.

### 5. Objectives, feasibility and selection
- The default baseline (50 trees, depth 6, lr 0.1, 64 bins, lam 0.1, plus the class defaults gamma 0.001,
  min_child_weight 0, round_robin) is trained first on the fit set. Its validation values are the denominators of every ratio.
- The three objectives are:
  - maximize validation macro-F1;
  - minimize the latency-proxy ratio;
  - minimize the total communication ratio.
- Communication rounds, message count, model size and size ratio are logged as secondary values.
- **Feasible** means `val_F1 >= base_val_F1 - delta`, with delta = 0.008 and F1 on a 0–1 scale.
  - NSGA methods receive the constraint value through `trial.user_attrs`.
  - The same filter is applied after the fact to all methods, including Random Search.
- **Selection**, identical for all methods:
  1. Take the feasible trials.
  2. Keep their Pareto front.
  3. Choose the highest utility: 0.5·F1 + 0.25·latency + 0.25·comm, each objective min-max normalized over that
     front, so higher is better. Ties go to the earlier trial.
  4. If no trial is feasible, fall back to the baseline. This is saved as `selection.fallback_to_baseline`.
- The old rule is still available as `selection_rule="fastest_within_f1"` with `f1_tolerance=0.01`
  (1.0 F1 point), now applied to the feasible front.

### 6. Search space
- The space lives in `CONFIG["search_space"]`:
  - n_trees 10–150, step 10;
  - depth 2–10;
  - learning rate 0.02–0.5, log scale;
  - bins {16, 32, 64, 128};
  - lam 1e-3–30, log scale;
  - gamma 1e-4–1, log scale;
  - min_child_weight 0–5;
  - builder_rule {round_robin, random}.
- `check_param_passthrough()` runs in the notebook in a few seconds. It asserts that:
  - every parameter is an `EFLBoostConfig` field and reaches `model.cfg`;
  - gamma = 1 and min_child_weight = 5 each shrink the trees;
  - `random` changes the builder sequence.

  On synthetic data the node counts were 221 (default), 143 (gamma = 1) and 89 (min_child_weight = 5).
- Per-trial wall time (`trial_wall_s`), training time and total search time (`search_time_s`) are saved.

### 7. Baselines
- Centralized LightGBM with default parameters (only `random_state` and `verbose` set), trained on the pooled fit data.
  - It uses the same test set, the same metrics and the same paired timer as eFL-Boost.
  - Communication is recorded as n/a.
- To add another baseline (for example a federated GBDT): write `fn(setup, seed) -> dict` with the same keys as
  `lightgbm_centralized`, then add it to `BASELINE_REGISTRY` and `CONFIG["extra_baselines"]`.

### 8. What each run file contains
- Per-trial records:
  - parameters;
  - validation accuracy, macro-F1 and weighted F1;
  - proxy, proxy ratio, communication MB, ratio and rounds, size and size ratio, nodes;
  - objectives, constraint value, feasibility;
  - training and wall time.
- The feasible Pareto front with utilities.
- The first candidates.
- The selection record.
- Test results: accuracy, macro-F1, weighted F1, per-class report, size, nodes, communication MB and breakdown,
  rounds, messages, proxy and proxy ratio, paired wall-clock per-sample ms and ratio, and single-sample ms and ratio.
- `y_test` and `y_pred`, used for the bootstrap.

### 9. Aggregation cells (they only read saved files)
- **Hypervolume**: exact 3-D HV by slicing, in the space [1 − F1, latency ratio, comm ratio].
  - The self-test covers known cases (0.125, 0.375, a dominated point, a point outside the reference, an empty
    set) plus a cross-check against pymoo, or a Monte-Carlo estimate if pymoo is missing.
  - There is one reference point per (dataset, mode, seed): the worst value over all trials of all methods
    plus 5 % of the range. The points are saved to `tables/hv_reference_points.csv`.
  - HV uses feasible trials only (`hv_feasible_only`).
- **HV curves and trials to 99 %**: HV after k trials for k = 1..30, and the first k that reaches 99 % of the final value.
- **Summary per setting**: mean ± std over seeds for test macro-F1, wall-clock and proxy latency ratios,
  single-sample ms, size, communication MB, rounds, HV, trials to 99 %, search time and common-scale utility.
  Exported as `tables/summary_mean_std.csv` and `.tex`, plus `tables/per_run.csv`.
- **Wilcoxon signed-rank tests**: NSGA-III vs RS and NSGA-II vs RS, on HV and on selected-model utility.
  - Run per setting and pooled over settings, saved to `tables/wilcoxon.csv`.
  - Each row also reports wins, losses and the median difference.
  - A note on low power is printed in the notebook (see "Points to be aware of").
- **Bootstrap 95 % confidence intervals** for test macro-F1, for every saved model, in `tables/bootstrap_f1_ci.csv`.
  - 1000 resamples, stratified by true class. A plain bootstrap let a class with one test row drop out of a
    resample, which inflated macro-F1. The fast macro-F1 matches sklearn exactly.
- **Plots** (PNG + PDF in `figures/`):
  - Pareto fronts in three 2-D projections, seeds overlaid;
  - HV vs trials as mean ± std;
  - selected models (test F1 vs wall-clock ratio and vs comm ratio) against the baseline and LightGBM.

### Other
- Removed: `measure_inference_time`, `run_eflboost`, `ALL_RESULTS`, `moo_tune`, `knee_point`, the 2-D
  `pareto_front`/`hypervolume`, `convergence_table`, `compare_searches`, `search_summary`, and the 18 per-dataset
  experiment cells. The driver and the aggregation cells replace them.
- Removed the duplicate `LabelEncoder` import and the unused `confusion_matrix` import.
- The per-10-round progress `print` in `EFLBoost.fit` is silenced with `redirect_stdout` instead of being edited.

## Points to be aware of (behaviour flagged, not silently changed)
1. **Old final runs used different data from the search.** `moo_tune` searched on a 64 % fit partition, but
   `run_eflboost` retrained the chosen config on the 80 % train split with a different client partition.
   Fixed as you asked.
2. **gamma, min_child_weight and builder_rule were never tuned or passed before.** The model always used
   gamma 0.001, min_child_weight 0 and round_robin.
   - `find_best_split` has `min_child_weight=1.0` as its default argument, but the model always passes the config
     value (0). The baseline keeps 0, as in the original.
3. **The old wall-clock objective was noisy.** The same configuration got different "objective" values from
   NSGA-II and RS. For example, CICIDS2017 IID trial 1 scored 0.0553 vs 0.0344 ms/sample. This motivates the proxy.
4. **The old hypervolume used inconsistent reference points.** `convergence_table` used each run's own reference,
   while `compare_searches` used the union of runs. Now there is one shared reference point per (dataset, mode, seed).
5. **An IoTID2020 Dirichlet comparison is missing in the old outputs.** The comparison table for that setting
   lists only random search: the NSGA-II entry was missing from the in-memory `MOO_FRONTS`, probably after a
   runtime restart. Saving to Drive prevents this.
6. **Units changed.** F1 is now on a 0–1 scale everywhere (the old notebook used %). delta = 0.008 means 0.8 F1 points.
7. **Prefix points were inconsistent in the old notebook.** NSGA optimized full-model values, but selection could
   pick a prefix point (for example `n_trees=10` cut from a 90-tree trial). This is now off by default.
8. **How communication is measured.** It is the size of `pickle` + `sys.getsizeof`, so it includes Python and
   pickle overhead, not raw payload bytes.
   - Structures are counted ×(M−1), leaf statistics once per client (the builder included), and leaf values ×M.
   - Left unchanged as requested. The fixed per-message overhead slightly biases ratios towards 1.
9. **Two different utility normalizations.** Selection normalizes over each run's own feasible front, because a
   run cannot see the other methods. For the Wilcoxon test on utility, selected models are re-scored with bounds
   shared by all methods (`utility_common`). The two can rank models differently.
10. **HV caveats.** Absolute HV depends on the objective scales and the reference point. Within one setting the
    method comparison is fair. The pooled Wilcoxon on raw HV mixes settings with different scales: it is a rank
    test on the paired differences, so read it alongside the per-setting rows.
11. **Low statistical power.** With 5 seeds the smallest exact two-sided Wilcoxon p-value is 0.0625, so a
    per-setting test can never reach 0.05.
12. **LightGBM wall-clock compares implementations.** LightGBM prediction is C++ while eFL-Boost is Python
    recursion, so the wall-clock ratio compares implementations, not algorithms. The proxy ratio is comparable.
    LightGBM's default 100 rounds give a large proxy.
13. **NSGA can propose duplicate configurations.** This happened in the dry run. Duplicates count against the
    same 30-trial budget for all methods.
14. **CICEVSE2024 could not be checked.** The CSV is not in the repository. If it has non-numeric feature columns,
    `astype(float64)` will fail, exactly as in the original. String labels are fine.
15. **Trials to 99 % HV counts all trials,** including infeasible ones. HV stays at 0 until the first feasible
    trial; if a run never gets a feasible trial, the value is NaN.

## Estimated Colab runtime per (dataset, mode, algorithm, seed)

**These are estimates, not measurements.** They are based on the saved outputs of the old notebook, run on
whatever machine produced them, with the old space and prefix scoring. Your Colab CPU may be faster or slower.

Old mean time per trial (total search time / 30) was 52 s for CICIDS2017 IID, 36 s for CICIDS2017 Dirichlet,
68 s for IoTID2020 IID and 54 s for IoTID2020 Dirichlet (NSGA-II and RS averaged).

Training cost grows roughly with n_trees × depth:
- old space average: 55 × 5;
- new space average: 80 × 6;
- so about **1.75×** more per trial (plausible range 1.3–2.5×, since depth 10 adds per-node overhead while gamma
  and min_child_weight prune).

Removing the prefix timing saves a few seconds per trial. The proxy adds one prediction pass.

| Dataset / mode | Search job (`random`, `nsga2`, `nsga3`), each: 30 trials + retrain + test timing | `baseline` job | `lightgbm` job |
|---|---|---|---|
| CICIDS2017 IID | ~45 min (range 35–65) | ~2–3 min | < 1 min |
| CICIDS2017 Dirichlet | ~32 min (range 25–45) | ~2 min | < 1 min |
| IoTID2020 IID | ~60 min (range 45–85) | ~2–3 min | < 1 min |
| IoTID2020 Dirichlet | ~48 min (range 35–70) | ~2–3 min | < 1 min |
| CICEVSE2024 (both modes) | no saved timings; scale CICIDS2017 by rows × classes of your file | – | – |

- The baseline estimate is the old 50-tree training time (55–90 s on 80 % of the data) scaled to the 64 % fit
  set, plus about 1 min of timing.
- One (dataset, mode, seed) with all 5 jobs takes about 1.7–3.1 h. Five seeds of one setting take about 8–15 h,
  so plan roughly one or two seeds per Colab session. The skip logic picks up where the last session stopped.
- The search printout shows each trial's wall time, and every file stores `trial_wall_s`. After the first run,
  use those numbers to replace this estimate.
