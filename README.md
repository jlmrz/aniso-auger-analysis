# Pierre Auger

**Evaluate** pretrained source classifiers with `src/point_flux_constraints.py`.

**Settings** live in
`config/point_flux_constraints.yaml`.

For an interactive walkthrough of observed scores, isotropy tests, and constraint
plots, open [jupyter/multiple_sources.ipynb](jupyter/multiple_sources.ipynb).

The selected `results/<model_run>/` directory must contain exactly one full `.h5`
model and its adjacent `.h5.yaml` training configuration.

Project requires Python 3.13, matching ml-cr-aniso. Create an isolated
environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

First check the catalog, configuration, spectra, and requested source-bank paths:

```bash
python src/point_flux_constraints.py check_only=true
```

Run testing on one source, one turbulence seed, 128 isotropic maps,
 and 16 source maps per fraction. Check `results/debug/<model_run>/<timestamp>/run.log` 
 to see if the run completed successfully. 

```bash
python src/point_flux_constraints.py --config-name point_flux_constraints_debug
```

A passing input check does not verify model loading or inference compatibility.
To run evaluation after checking the inputs:

```bash
python src/point_flux_constraints.py
```

Each invocation creates a new output directory and redirects Python and native
output to `run.log` inside it. Existing run directories are never overwritten.

### The main run and input parameters 

| Parameter | Default | Meaning |
| --- | --- | --- |
| `model_run` | `kstt-jf-auger-sc1-emin32` | Model directory inside `results/`. |
| `observed_path` | `data/AugerApJS2022_Yr_JD_UTC_Th_Ph_RA_Dec_E_Expo.dat` | Tab-separated catalog containing `RA`, `Dec` in degrees and `E` in EeV. The number of events passing the model's energy cut must equal `Neecr`. |
| `data_dir` | `data` | Root containing isotropic spectra and turbulent source-event banks. |
| `source_sample_suffix` | `''` | Optional suffix before `.txt.xz` in source-bank filenames. |
| `result_dir` | `results/${model_run}` | Parent directory for analysis runs. |
| `run_stamp` | `null` | Run-directory name. `null` generates a UTC timestamp; a custom value must be a simple, unused directory name. |
| `check_only` | `false` | Validate inputs and write inventories without running inference. |
| `retry_failed_bounds_from` | `null` | Previous analysis run to retry after expanding a failed search bound; see the retry example below. |


### Procedure parameters

`procedures.<name>.enabled` selects which procedures run, and `kind` selects the
calculation:

| Kind | Calculation |
| --- | --- |
| `holm` | Test the complete model source family against isotropy using right-tail Monte Carlo p-values and Holm correction. No source-fraction search. |
| `minimum` | Perform the Holm tests, then search for a lower source-fraction estimate for rejected sources. Non-rejected sources receive `not_significant` and fraction zero. |
| `maximum` | Search for an individual upper source-fraction estimate for each selected source, without a Holm detection filter or adjustment. |

The supplied configuration enables all five named procedures: `holm`,
`baseline_minimum` (`kstt`), `jf_minimum` (`jf`), `scenario2_minimum` (`kstt` with
`auger_scenario2`), and `baseline_maximum`. The maximum procedure inherits the
model's training magnetic fields, so its name does not restrict it to `kstt`.

### The simulation and numerical parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n_isotropic` | `5000` | Number of isotropic maps used for detection p-values and zero-fraction scores. Null predictions are shared between procedures using the same spectrum scenario. |
| `isotropic_seed` | `67108864` | Random seed for isotropic-map sampling. |
| `plus_one_pvalues` | `true` | Use `(k+1)/(N+1)`, where `N` is the isotropic-map count and `k` counts null scores at least as large as the observed score. With zero exceedances and `N=5000`, the p-value is `1/5001`, rather than zero. `false` uses `k/N`. This setting affects detection p-values, not flux-bound quantiles. |
| `simulation_batch_size` | `250` | Number of maps generated together. Controls generation memory use; the generator may adjust the actual batch size. |
| `prediction_batch_size` | `32` | Number of maps passed through the network per inference batch. |
| `min_tail_count` | `10` | Warning threshold for the expected number of simulated scores in the relevant tail. It does not increase simulation counts or stop an under-resolved calculation. |
| `interval_coverages` | `[0.68, 0.95]` | Central empirical ranges in `seed_summary.csv` across turbulence seeds, calculated separately for each magnetic field, source, confidence, and Monte Carlo seed. These ranges describe seed variation, not validated confidence intervals. |

Keep `plus_one_pvalues` enabled for the finite Monte Carlo correction.

The default 5,000 isotropic maps provide
about 1.125 expected tail scores, and 4,000 source maps provide about 0.9. 

`procedure_defaults`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `magnetic_fields` | `null` | Use the model's training fields, or select a list such as `[kstt]` or `[jf]`. |
| `spectrum_scenario` | `null` | Use the training spectrum, or select an available scenario such as `auger_scenario2`. This changes simulation inputs, not the trained network. |
| `turbulence_seeds` | `null` | Discover all available seed directories, or select a list such as `[97842539]`. Discovery includes training and validation seeds; use explicit held-out seeds when that is the intended evaluation. `seed_role` records known roles. |
| `sources` | `null` | Evaluate fractions for all model sources, or select a list such as `[CenA]`. Holm always tests the full model source family. |
| `mc_seeds` | `[67108864]` | Random seeds for source-map sampling. |
| `confidences` | `[0.97725, 0.99865]` | Requested one-sided 2-sigma and 3-sigma conventions. For detection, total significance level is `1-confidence`, followed by Holm correction. |
| `n_source` | `4000` | Number of simulated maps at each tested positive source fraction, for each bank and Monte Carlo seed. At fraction zero, cached isotropic maps are used. |
| `fraction_min`, `fraction_max` | `0.0`, `0.10` | Allowed source-event fraction interval. Bounds must satisfy `0 <= min < max <= 1`. |
| `adaptive` | `true` | Use the previous successful turbulence-seed result as a starting hint for the same field, source, Monte Carlo seed, and confidence. |
| `warm_factor`, `warm_margin` | `5.0`, `0.005` | With hint `h`, propose an initial upper fraction `max(warm_factor*h, h+warm_margin)`, limited by `fraction_max`. The margin is an absolute fraction. |
| `initial_upper` | unset | Initial upper fraction when no hint exists. If unset, start at `fraction_max`. |
| `expansion_factor` | `2.0` | Grow an initial upper bracket until a crossing is found or `fraction_max` is reached. Must be greater than one. |

Searches operate on integer source-event counts from `ceil(Neecr*fraction_min)`
to `floor(Neecr*fraction_max)`; the interval must contain at least two counts.
An upper bracket can expand within this interval, but never beyond
`fraction_max`. Bisection stops at adjacent counts, giving a fraction spacing of
`1/Neecr`.

Configuration `n_source` counts **simulated maps**, while `limits.csv:n_source`
counts **source events in one map**. The output fraction is
`f_source = n_source/Neecr`.

Procedure-specific overrides take precedence. In particular,
`baseline_maximum` uses 20,000 source maps, confidence `[0.99865]`, turbulence seed
`[87654321]`, and a maximum fraction of `1.0`. Changing the corresponding
`procedure_defaults` does not replace those explicit values.


For example, command-line override of parameters that checks only the baseline
minimum procedure for CenA and one turbulence bank:

```bash
python src/point_flux_constraints.py check_only=true \
  procedures.holm.enabled=false \
  procedures.jf_minimum.enabled=false \
  procedures.scenario2_minimum.enabled=false \
  procedures.baseline_maximum.enabled=false \
  'procedure_defaults.sources=[CenA]' \
  'procedure_defaults.confidences=[0.97725]' \
  'procedures.baseline_minimum.turbulence_seeds=[97842539]'
```
Remove `check_only=true` to evaluate that selection.

To retry a baseline-minimum search that reached its upper bound, replace
`PREVIOUS_RUN` below with the original run-directory name and expand the cap:

```bash
python src/point_flux_constraints.py \
  retry_failed_bounds_from=results/kstt-jf-auger-sc1-emin32/PREVIOUS_RUN \
  procedures.holm.enabled=false \
  procedures.jf_minimum.enabled=false \
  procedures.scenario2_minimum.enabled=false \
  procedures.baseline_maximum.enabled=false \
  ++procedures.baseline_minimum.fraction_max=0.25
```

Retries select only `above_upper_bound`, `below_lower_bound`, and
`no_crossing_up_to_cap` rows matching the enabled procedures and selectors.
For an upper-bound failure, increase `fraction_max`; for `below_lower_bound`,
decrease `fraction_min`. 
Successful and non-significant rows are preserved in a new run directory, and
the original run is unchanged. This is a bound retry, not a general resume of an
interrupted run.

### Outputs 

| File | Contents |
| --- | --- |
| `settings.yaml`, `run.log`, `status.json` | Resolved run settings, captured output, and process status. Check `exit_code` and `check_only` together. |
| `observed_events.csv`, `observed_features.npy`, `observed_scores.*` | Selected observations, model inputs, and scores from an inference run. |
| `<procedure>/seed_inventory.csv`, `<procedure>/generator_config.yaml` | Requested source-bank paths and simulation configuration; inventories apply to fraction procedures. |
| `<procedure>/holm_diagnostics.csv`, `<procedure>/resolution.csv` | Detection p-values, Holm decisions, and isotropic-tail diagnostics for Holm/minimum procedures. |
| `<procedure>/limits.csv` | One estimate per field, turbulence seed, source, Monte Carlo seed, and confidence, with status and search diagnostics. |
| `<procedure>/seed_summary.csv` | Median and empirical ranges across usable turbulence seeds. Incomplete groups have no median or interval; intervals need at least two seeds. |
| `<procedure>/search_traces.jsonl`, `<procedure>/scores/` | Evaluated source counts and saved prediction arrays. An unfinished prediction stays in a `.partial.npy` file. |
| `<procedure>/retry_plan.csv`, `<procedure>/retried_limits.csv` | Selected retry rows and their replacement results. |
| `<procedure>/COMPLETE` | Procedure computation or input check completed. The file text distinguishes the two. |

An `ok` limit means the search found a crossing. 

`not_significant` means the
minimum procedure did not reject isotropy for that source.

Bound-failure statuses
indicate the search interval did not bracket the crossing. `trace_nonmonotone`
flags increases among evaluated objective values; a false flag does not prove
monotonicity between those points.

For a small real-data smoke run, use the debug configuration:

```bash
python src/point_flux_constraints.py --config-name point_flux_constraints_debug check_only=true
python src/point_flux_constraints.py --config-name point_flux_constraints_debug
```

It selects CenA, `kstt`, one turbulence seed, one Monte Carlo seed, and confidence
`0.8`, using 128 isotropic maps and 16 source maps per evaluated fraction. Outputs
go under `results/debug/`. A positive `fraction_min` ensures the maximum search
evaluates source-containing maps. The minimum can still be skipped by Holm, and
either search can stop at a bound. These settings test execution, not scientific
precision or successful convergence.

To guarantee exactly one bisection step for each kind of constraint, run the
deterministic workflow smoke tests:

```bash
python -m pytest -q tests/test_point_flux_workflow.py -k one_bisection_step
```

These tests use fake predictions with a known crossing and check that both
searches evaluate the lower endpoint, upper endpoint, and one midpoint. They do
not require TensorFlow; the real-data smoke run checks model and generator
compatibility separately.
 
