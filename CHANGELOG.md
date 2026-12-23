# CHANGELOG: `eFLBoost with NSGAII & RS.ipynb`

## Version 3: all results saved directly in one Google Drive folder
- Cell 4 (settings): removed `PROJECT_DIR` and `os.chdir`. `CONFIG["results_dir"]` is now the Drive folder
  `/content/drive/MyDrive/eflboost_results` (local `eflboost_results` outside Colab).
- Cell 6 (load data): `DATA_FILE = "/content/CICEVSE2024_12classes_sample.csv"` (CSV uploaded to the Colab runtime).
- Cell 10 (results folder): no CSV-named folder and no `baselines/ efl/ ablation/ search/ models/ tables/ figures/`
  subfolders any more; every file is written directly in `results_dir` (`TABLE_DIR = FIG_DIR = RESULTS_DIR`).
  A sampled trial run (`sample_frac < 1`) writes to the sibling folder `eflboost_results_frac<f>`.
- Cells 17, 48, 53, 58: file names now carry a prefix so they stay unique in one folder:
  `baseline__`, `final__`, `model__`, `ablation__`, `search__`.
- Cells 0 and 3: markdown updated to match. Static checks pass again; algorithm cells untouched.

## Version 2: top-down layout in the style of the MOO-AutoML reference notebook
The notebook was rearranged so it reads like a script from top to bottom, following the layout of the
MOO-AutoML CICEVSE2024 notebook (format only; no code, models or hyperparameters were taken from it).
**Nothing was run**; the same static checks pass (all 48 code cells compile, no cell uses a name defined in a
later cell, pyflakes clean apart from the `%pip` magic, no NSGA-II / smoke mentions), and the protected algorithm
cells are still byte-identical to version 1 (the diff in the appendix still applies).

- **No more "all helpers at the start".** The old section 3 (all metric, latency, storage, table and plot
  helpers in one place) is gone: every helper is now defined in the cell right before its first use
  (e.g. `fmt_values`/`format_table`/`save_table` in the baseline summary cell, `save_fig`/`style` in the
  ablation chart cell, `pareto_mask` in the Pareto report, `utility_scores`/`select_candidate` in the selection step).
- **Headings as in the reference:** "Import libraries", "Read the CICEVSE2024 dataset", "Train / validation /
  test split", "# Baseline Machine Learning Models", "# MOO IDS" with numbered steps 1-14
  (algorithm, partitioning, default, local-only, ablation, search settings, run search, Pareto front report,
  hypervolume, selection, final test evaluation, final reports, analyses, Pareto visualization).
- **Data step split into small cells:** load, preview `data`, `value_counts()`, optional sampling + label
  encoding + X/y, results folder.
- **One cell per baseline** (Random Forest, Decision Tree, XGBoost, LightGBM), each printing a result block in
  the reference's format: training time, testing time ms/sample, P99, model size, Accuracy %, Precision %,
  Recall %, Weighted F1 %, Macro F1 %, Macro recall %, worst-class recall %, confusion matrix and
  classification report. New `print_report` (same block for eFL-Boost models) and `baseline(name, factory)`;
  `BASELINE_MODELS` removed (each model is constructed in its own cell). Baseline result files now also store
  `y_pred` for the confusion matrix.
- **Visible outputs per step:** full report for the default eFL-Boost (step 3) and for the F1-only and both
  MOO-selected models (step 11, with their hyperparameters); a new Pareto front report (step 8) prints the
  feasible Pareto-optimal trials of every search.
- Algorithm cells now each have a short markdown title (softmax, cut points, histograms, split gain, tree node,
  tree building, builder choice, model, training wrapper).
- Settings stay in `CONFIG`, each group added in the step that first uses it (hypervolume settings in step 9,
  bootstrap in step 12).
- If you ran version 1 already, delete its `results/<csv>` folder first: version-1 baseline files have no `y_pred`.

## Version 1

The notebook was edited in place and reorganised to read top to bottom in the sections 1 to 5.7 listed below.
**Nothing was run.** The only checks were static ones: the notebook JSON parses; every code cell compiles (IPython
magics converted first); no cell uses a name defined in a later cell; pyflakes finds no unused imports or
undefined names; every top-level name is used; and grep finds no `nsga2`, `NSGAII`, `NSGA-II` or `smoke`.
Saved outputs: none (the old notebook had none either).

Cell numbers below are positions in the new notebook (0-based). "Original cell N" means the old notebook.

## Removed completely
- **NSGA-II**: the `"nsga2"` entry in `CONFIG["algorithms"]`, the `NSGAIISampler` branch of `make_sampler`, the
  `SAMPLER_NAMES`, `ALGO_ORDER`, `ALGO_COLOR` and `ALGO_MARKER` entries, the Wilcoxon pair "NSGA-II vs Random
  Search", and every mention in markdown and comments.
- **Smoke test / synthetic data**: `CONFIG["smoke_test"]` and its override block, `make_synthetic_frame`,
  `check_param_passthrough` (trained on random synthetic data) and its markdown cell, and the random-point
  pymoo / Monte-Carlo cross-check inside `hypervolume_self_test` (the deterministic hypervolume asserts remain).
- **Dataset-selection machinery**: `CONFIG["datasets"]`, `CONFIG["data_dir"]`, `load_dataset`, `_DATA_CACHE`,
  the per-dataset `_SETUP_CACHE` eviction, and the `dataset` dimension of file names, tables and plots.
- **Job dispatcher** `run_job(dataset, mode, algo, seed)` / `run_all` and the "Run Experiments" cell (original
  cells 41 and 42). Every section now runs its own jobs; a generic `run_job(path, job, *args)` skips a job whose
  result file exists.
- **LightGBM-vs-eFL-Boost comparison**: `lightgbm_centralized`, `lightgbm_latency_proxy`, `BASELINE_REGISTRY`,
  `CONFIG["extra_baselines"]`, `run_extra_baseline_job`, and LightGBM in every eFL-Boost table and plot
  (baselines now live only in section 4).
- The `proxy_fn` parameter of `final_section` (only LightGBM used it).
- The old per-algorithm summary table (`summary_mean_std.csv/.tex`); replaced by the main summary table (G).

## Cell by cell

**0 (markdown) Title.** Rewritten: purpose, how to run on Colab, `sample_frac`. No NSGA-II or smoke test.

### 1. Imports and shared settings
**1 (markdown)** Section heading.
**2 (code)** Merges original cells 2 (install + Drive mount) and 4 (imports), plus the shared part of original
cell 6. Installs `optuna lightgbm xgboost`. Imports sorted; unused ones removed; added `precision_score`,
`recall_score`, `RandomForestClassifier`, `DecisionTreeClassifier`, `xgboost`, `lightgbm` (moved up from inside a
function). `PROJECT_DIR` is the single data/project path (the only absolute path, plus the Colab mount point
`/content/drive` needed by `drive.mount`); the cell `chdir`s there so `Data/...` resolves. `CONFIG` now starts with
only `seeds` (default **`[42]`**, was `[42..46]`), `sample_frac` (new, default 1.0) and `results_dir`.

### 2. Load dataset and train/validation/test split
**3 (markdown)** Section heading.
**4 (code)** New. `CONFIG.update` with `split` (unchanged values) and `final_train_set` (unchanged option). Plain
`DATA_FILE`, `LABEL_COL`, `ENCODE_LABELS` variables and `data = pd.read_csv(DATA_FILE)`. If `sample_frac < 1`,
a stratified sample (same fraction of every class, at least one row per class, rng seeded with the first seed).
`LabelEncoder` (mapping printed) when `ENCODE_LABELS`. `X` = all non-label columns as float64, `y` = label.
Results folder `results/<csv stem>` (or `results/<csv stem>_frac<f>` for a sampled run, so trial runs never mix
with full runs), subfolders `baselines/ efl/ ablation/ search/ models/ tables/ figures/`.
**5 (code)** `split_indices` moved here **unchanged**. New `split_hash` (the exact md5 expression that
`get_data_setup` used, factored out so baselines can store it) and `train_indices` (rows the final models train
on). `SPLITS` / `SPLIT_HASH` per seed; prints split sizes and class counts per split for every seed.

### 3. Shared evaluation helpers
**6 (markdown)** Section heading.
**7 (code)** `sizeof_mb` moved from original cell 8 (text unchanged; comment states it is the pickled-object size,
used for every model). `classification_metrics` moved from original cell 28 and extended: accuracy, weighted
precision, weighted recall, macro-F1, weighted F1, macro recall, worst-class recall (keys used before are
unchanged). New `test_metrics` (all metrics with `test_` prefix + per-class report).
**8 (code)** Latency settings (`CONFIG["latency"]`, unchanged values) and the one timer for all models (from
original cell 30): `_timed_pass` now returns per-call times; `measure_latency_group` additionally reports
`p99_ms_per_sample`; `paired_latency` renamed `measure_latency`, whose reference model is the first one passed.
**9 (markdown)** Storage and table conventions.
**10 (code)** From original cell 38: `_to_json`, `save_json`, `save_pickle` (atomic, unchanged); new `load_json`,
`load_pickle`, `check_split`, `run_job`; `run_meta` without the dataset loop. New table helpers `fmt_values`
(one value: plain; several: mean ± std), `format_table`, `save_table` (CSV + LaTeX); `save_fig` and `style` moved
here from the old plots cell.

### 4. Baselines
**11 (markdown)** Untuned, centralized, privacy-violating references.
**12 (code)** New. Random Forest, Decision Tree, XGBoost (wrapped in `EncodedLabels` because it needs labels
0..K-1), LightGBM, library defaults with only `random_state` set. Trained once per seed on the training split,
evaluated once on the shared test set; training time, ms/sample, P99, pickled size and all metrics saved to
`baselines/<name>__seed<s>.json`.
**13 (code)** New. One result block per baseline and one table of the four baselines
(`baselines_untuned_centralized.csv/.tex`). No eFL-Boost values.

### 5. eFL-Boost pipeline
**14 (markdown)** Section heading.

#### 5.1 Algorithm cells
**15 (markdown)** Heading and short description.
**16 (code)** `softmax`, moved from original cell 8, unchanged.
**17-21 (code)** Original cells 10, 12, 14, 16, 18 (CutPoints, histograms, split finding, TreeNode/predict_tree,
build_one_federated_tree), moved, **byte-identical**.
**22 (markdown)** Builder rules and the privacy note for `"diverse"` (one scalar, the label entropy, is shared
with the aggregator: an extra disclosure compared with the original eFL-Boost).
**23 (code)** Original cell 22 (collect_leaves, count_nodes, structure_only, route_to_leaves unchanged). Section-A
edit: `BUILDER_RULES`, `label_entropy`, and a `"diverse"` branch in `choose_builder` (new optional `entropies`
argument; draw with the model's rng with probability proportional to entropy; uniform if all are 0).
**24 (code)** Original cell 24. Section-A edits: `EFLBoostConfig.__post_init__` validates `builder_rule`;
`EFLBoost.fit` computes each client's training-label entropy once and passes it to `choose_builder`
(see "Notes" for why `fit` had to change). Everything else byte-identical.
**25 (markdown)** Latency-proxy description (from original cell 27).
**26 (code)** From original cell 28: `train_eflboost`, `path_lengths`, `latency_proxy` unchanged;
`cost_summary["model_size_mb"]` is now `sizeof_mb(model)` (whole pickled model, the same definition as the
baselines) instead of `sizeof_mb(model.trees)`. `classification_metrics` moved to section 3, `per_round_comm_mb` to 5.5.

#### 5.2 Client partitioning
**27 (markdown)** Heading.
**28 (code)** `CONFIG.update` with `modes`, `n_clients`, `dirichlet_alpha` (unchanged values).
**29 (code)** Original cell 20 (partition_iid / partition_dirichlet), moved, **byte-identical**.
**30 (code)** From original cell 26: `partition`, `client_summary` unchanged. `DataSetup` without the `dataset`
field. `get_data_setup(X, y, split, mode, seed)` takes the loaded data and the section-2 split; partitioning and
`info` (including `split_hash`, same value) unchanged. `data_setup(mode, seed)` shortcut. Prints rows, classes and
label entropy per client for every mode and seed.

#### 5.3 Default eFL-Boost and local-only reference
**31 (markdown)** Heading.
**32 (code)** `CONFIG.update` with `baseline_params` (unchanged values, `builder_rule: "round_robin"` now explicit).
`final_section` (from original cell 36): uses `test_metrics`, stores all new metrics and `p99_ms`, reference key
renamed `"default"`. `run_baseline_job`/`load_baseline` renamed `run_default_job`/`load_default`, saved as
`efl/<mode>__efl_default__seed<s>.json` (logic unchanged). New `run_local_only_job`: each client trains the
default configuration on its own rows only (clients with fewer than `min_builder_samples` rows skipped), tested
on the shared test set.
**33 (code)** New. Default vs local-only table (`default_vs_local_only.csv/.tex`).

#### 5.4 Builder-rule ablation (new)
**34 (markdown)** Heading, design, and the "differences smaller than the std" warning.
**35 (code)** `CONFIG.update` with `ablation_rules` (round_robin, random, diverse) and `ablation_repeats` (5).
`baseline_params` with only `builder_rule` changed, same split and partition; `round_robin` once, the others with
model-rng seeds `seed + repeat`. Records test macro-F1, worst-class recall, comm ratio (vs default) and node count.
**36 (code)** Table per mode and rule (`ablation_builder_rule.csv/.tex`), grouped bar chart
(`figures/ablation_builder_rule`).

#### 5.5 Multi-objective search
**37 (markdown)** Objectives and feasibility (from original cell 33), NSGA-II removed.
**38 (code)** From original cell 34. `CONFIG.update` with all search and utility settings (values unchanged
except `algorithms` = `["random", "nsga3"]` and `builder_rule` choices + `"diverse"`). Objectives, feasibility
constraint, `pareto_mask`, `utility_scores`, `select_candidate`, `params_from_row`: **unchanged**. `make_sampler`
without NSGA-II; wall-clock reference key renamed `"default"`; `per_round_comm_mb` moved here; prefix size uses
`sizeof_mb(sub)`; the per-trial print no longer lists the parameter dict.
**39 (code)** `run_search_job` now only searches and saves `search/<mode>__<algo>__seed<s>.json` (+ `_trials.csv`):
trials, first candidates, search time, default validation values. Selection moved to 5.6.

#### 5.6 Selection, F1-only control, final evaluation
**40 (markdown)** Heading, selection rule, F1-only definition.
**41 (code)** `run_selection_job`: the original selection / retrain / reproduction check / test evaluation, now
reading the saved search file; adds `trials_to_selected`. New `run_f1_only_job` (`efl_tuned_f1_only`): highest
validation macro-F1 among the saved Random Search trials of the same (mode, seed), no feasibility filter,
retrained and evaluated like the MOO models. Shared helpers `load_search`, `chosen_summary`, `retrain_selected`,
`report_final`. Key `fallback_to_baseline` renamed `fallback_to_default`.

#### 5.7 Results (eFL-Boost only)
**42 (markdown)** Heading and the seed note.
**43 (code)** `CONFIG.update` with hypervolume and bootstrap settings (unchanged values). Loads the final models
and searches for the configured modes and seeds, checks their split hash, prints
"Results come from N seed(s); with one seed, differences between methods cannot be tested for significance."
and the first-candidate check.
**44-45** Hypervolume and convergence (from original cells 44-45, 48-49), grouped by (mode, seed).
**46-47** Common-scale utility (from original cells 50-51).
**48-49** New main summary table (`main_summary.csv/.tex`): per mode, test F1 / latency (ms/sample) / comm
ratio / nodes for default, F1-only, RS, NSGA-III, plus RS and NSGA-III utility, trials to the selected model and
active search time. Plain values for one seed, mean ± std otherwise. `per_run.csv` kept.
**50-51** Wilcoxon (from original cells 54-55): NSGA-III vs Random Search only; skipped with fewer than 5 seeds.
**52-53** Stratified bootstrap CI for test macro-F1 (from original cells 56-57), eFL-Boost models only.
**54-55** New objective-correlation analysis: Spearman among `obj_f1_err`, `obj_latency`, `obj_comm`,
`size_ratio`, `n_nodes` per mode over feasible trials and over the Pareto fronts (CSV + heatmap).
**56-57** New proxy-vs-wall-clock analysis over the selected models (F1-only, RS, NSGA-III): table, Spearman and
Pearson (only with at least 5 models), scatter plot.
**58-59** New builder-rule breakdown of the search trials, with the confounding note.
**60-61** Plots (from original cells 58-59): Pareto fronts and HV curves for RS and NSGA-III, final-model scatter
for the four eFL-Boost models; no NSGA-II, no LightGBM.

## Notes and open points
- **`EFLBoost.fit` edit.** The brief limits algorithm edits to `choose_builder` and the rule validation, but also
  requires the entropy to be computed once at fit time from the training labels. `choose_builder` receives no
  labels, so `fit` got one added line (compute `entropies`) and one extra argument in the `choose_builder` call.
  This doesn't affect `round_robin` or `random`: no extra rng draws.
- `partition_iid`, `partition_dirichlet` and `EFLBoostConfig` keep their `= 42` default arguments (protected
  cells). Every call passes the seed explicitly.
- Baselines' "precision" and "recall" are support-weighted (weighted recall equals accuracy by definition);
  macro recall and worst-class recall are reported separately.
- With `final_train_set = "fit_val"`, the baselines also train on fit + validation, so they match the eFL-Boost
  final models.
- The notebook file name still contains "NSGAII"; renaming the file was outside "edit the notebook file only".
  The old `CHANGELOG_eFLBoost_NSGAII_RS.md` describes the previous version and was left untouched.

## Appendix: diff of the protected algorithm cells (original vs new)
`IDENTICAL` means the text is byte-identical (cells were only moved). The `sizeof_mb` entry is listed as changed
only because the function now shares a cell with the new metric helpers; its own two lines are unchanged.

```diff
### cell 8 (sizeof_mb part): CHANGED
--- original cell 8 (sizeof_mb part)
+++ new cell 8 (sizeof_mb part)
@@ -2 +2,21 @@
     return sys.getsizeof(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)) / (1024 * 1024)
+
+
+def classification_metrics(y_true, y_pred) -> Dict[str, float]:
+    # scores in [0, 1]; precision and recall are support-weighted; worst-class recall is over the true classes
+    per_class_recall = recall_score(y_true, y_pred, labels=np.unique(y_true), average=None, zero_division=0)
+    return {"accuracy": float(accuracy_score(y_true, y_pred)),
+            "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
+            "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
+            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
+            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
+            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
+            "recall_worst_class": float(per_class_recall.min())}
+
+
+def test_metrics(model, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
+    # one test-set evaluation: every metric with a "test_" prefix plus the per-class report
+    y_pred = model.predict(X_test)
+    out = {f"test_{k}": v for k, v in classification_metrics(y_test, y_pred).items()}
+    out["per_class"] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
+    return out, y_pred
### cell 8 (softmax part): IDENTICAL
### cell 10 CutPoints: IDENTICAL
### cell 12 histograms: IDENTICAL
### cell 14 split finding: IDENTICAL
### cell 16 TreeNode/predict_tree: IDENTICAL
### cell 18 build_one_federated_tree: IDENTICAL
### cell 20 partition_iid/partition_dirichlet: IDENTICAL
### cell 22 helpers + choose_builder: CHANGED
--- original cell 22 helpers + choose_builder
+++ new cell 22 helpers + choose_builder
@@ -32,4 +32,16 @@
 
+BUILDER_RULES = ("round_robin", "random", "diverse")
+
+
+def label_entropy(y: np.ndarray) -> float:
+    # Shannon entropy (natural log) of a client's label distribution
+    if len(y) == 0:
+        return 0.0
+    p = np.unique(y, return_counts=True)[1] / len(y)
+    return float(-(p * np.log(p)).sum())
+
+
 def choose_builder(t: int, client_ids: List[int], sizes: Dict[int, int], rule: str,
-                   rng: np.random.Generator, min_samples: int) -> int:
+                   rng: np.random.Generator, min_samples: int,
+                   entropies: Optional[Dict[int, float]] = None) -> int:
     eligible = [c for c in client_ids if sizes[c] >= min_samples]
@@ -39,2 +51,8 @@
         return int(rng.choice(eligible))
+    if rule == "diverse":
+        # draw proportional to label entropy; uniform if every eligible client holds a single class
+        w = np.array([entropies[c] for c in eligible], dtype=np.float64)
+        if w.sum() <= 0:
+            return int(rng.choice(eligible))
+        return int(rng.choice(eligible, p=w / w.sum()))
     raise ValueError(rule)
### cell 24 EFLBoostConfig + EFLBoost: CHANGED
--- original cell 24 EFLBoostConfig + EFLBoost
+++ new cell 24 EFLBoostConfig + EFLBoost
@@ -12,2 +12,6 @@
     min_builder_samples: int = 2
+
+    def __post_init__(self):
+        if self.builder_rule not in BUILDER_RULES:
+            raise ValueError(f"builder_rule must be one of {BUILDER_RULES}, got {self.builder_rule!r}")
 
@@ -36,2 +40,3 @@
         sizes = {cid: len(client_y[cid]) for cid in client_ids}
+        entropies = {cid: label_entropy(client_y[cid]) for cid in client_ids}  # training labels, once per fit
         M = len(client_ids)
@@ -53,3 +58,3 @@
 
-            b = choose_builder(t, client_ids, sizes, cfg.builder_rule, rng, cfg.min_builder_samples)
+            b = choose_builder(t, client_ids, sizes, cfg.builder_rule, rng, cfg.min_builder_samples, entropies)
             self.builders.append(b)
### split_indices (from cell 26): IDENTICAL
```
