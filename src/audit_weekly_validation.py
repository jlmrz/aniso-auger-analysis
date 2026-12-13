"""Verify completed validation artifacts against their saved prediction arrays."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from point_flux_constraints import holm
from validate_flux_crossings import completed_settings, grid

run = Path("results/weekly-validation/full.Q7UYzM").resolve()
seed_dirs = []
observed_scores = []
observed_names = []
physical_gpus = {}
for seed in (67108864, 67108865):
    path = run / "holm" / f"seed-{seed}"
    seed_dirs.append(path)
    settings = completed_settings(path)
    assert settings["n_isotropic"] == 50000
    assert settings["isotropic_seed"] == seed
    assert settings["jit_compile"] is False and settings["plus_one_pvalues"] is True
    log = (path / "run.log").read_text()
    devices = [line for line in log.splitlines() if "Created device" in line and "RTX 3090" in line]
    assert len(devices) == 1
    physical_gpus[seed] = devices[0].split("pci bus id: ")[1].split(",")[0]
    assert "GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]" in log
    observed = np.load(path / "observed_scores.npy")
    names = pd.read_csv(path / "observed_scores.csv").sort_values("source_id").source.tolist()
    assert len(names) == 6 and observed.shape == (7,)
    assert np.load(path / "observed_features.npy").shape[:2] == (1, 2635)
    observed_scores.append(observed)
    observed_names.append(names)
    for index, (label, scenario) in enumerate((("holm", 1), ("holm_scenario2", 2))):
        assert settings["procedures"][label]["spectrum_scenario"] == f"auger_scenario{scenario}"
        assert (path / label / "COMPLETE").read_text().strip() == "completed"
        null = np.load(path / f"isotropic_{index}.npy")
        assert null.shape == (50000, 7) and np.isfinite(null).all()
        saved = pd.read_csv(path / label / "holm_diagnostics.csv")
        assert len(saved) == 12 and set(saved.confidence) == {0.97725, 0.99865}
        for confidence, rows in saved.groupby("confidence"):
            actual = holm(observed, null, names, confidence).reset_index(drop=True)
            pd.testing.assert_frame_equal(rows.drop(columns="confidence").reset_index(drop=True), actual)
        print(f"Holm verified: {seed} / S{scenario} / 50,000 maps / six sources / two levels")
assert observed_names[0] == observed_names[1]
np.testing.assert_allclose(observed_scores[0], observed_scores[1], atol=1e-6, rtol=1e-5)
assert len(set(physical_gpus.values())) == 2

for mode, targets in (("minimum", {("jf", "NGC4941"), ("jf", "NGC5643"), ("jf", "CenA")}),
                      ("maximum", {("kstt", "CenA"), ("jf", "CenA")})):
    path = run / f"grid-{mode}"
    assert (path / "COMPLETE").read_text().strip() == "completed"
    log = (path / "run.log").read_text()
    gpu = physical_gpus[67108864 if mode == "minimum" else 67108865]
    devices = [line for line in log.splitlines() if "Created device" in line and "RTX 3090" in line]
    assert len(devices) == 1 and f"pci bus id: {gpu}," in devices[0]
    settings = OmegaConf.load(path / "settings.yaml")
    assert settings.n_source == 10000 and list(settings.mc_seeds) == [67108864, 67108866]
    assert settings.jit_compile is False and settings.isotropic_seed == 67108864
    relative_holm_run = seed_dirs[0].resolve().relative_to(run.parent.parent)
    assert Path(settings.holm_run).parts[-len(relative_holm_run.parts):] == relative_holm_run.parts
    summary = pd.read_csv(path / "grid_summary.csv", dtype={"turbulence_seed": str})
    points_path = path / "grid_points.csv"
    points = pd.read_csv(points_path, dtype={"turbulence_seed": str}) if points_path.exists() else pd.DataFrame()
    assert set(zip(summary.gmf, summary.source)) == targets
    assert set(summary.mc_seed) == {67108864, 67108866}
    assert set(summary.turbulence_seed) == {"87654321"}
    assert len(summary) == 2 * len(targets)
    assert not summary.duplicated(["gmf", "source", "mc_seed"]).any()
    for row in summary.itertuples():
        panel = (points.loc[(points.gmf == row.gmf) & (points.source == row.source)
                            & (points.mc_seed == row.mc_seed)].sort_values("n_source")
                 if not points.empty else points)
        assert row.n_grid_points == len(panel)
        if row.status == "not_significant":
            assert mode == "minimum" and len(panel) == 0
            continue
        assert panel.n_source.tolist() == grid(row.center, settings.offsets, 2635)
        for point in panel.itertuples():
            score_file = path / f"{row.procedure}_{row.gmf}_{row.source}_{row.turbulence_seed}" / f"mc{row.mc_seed}" / f"n{point.n_source}.npy"
            values = np.load(score_file)
            assert values.shape == (10000,) and np.isfinite(values).all()
            quantile = float(np.quantile(values, row.quantile))
            np.testing.assert_allclose([point.simulated_quantile, point.distance],
                                       [quantile, row.observed_score - quantile], atol=1e-10)
        changes = np.diff((panel.distance > 0).astype(int).to_numpy())
        down = np.flatnonzero(changes == -1)
        correct_status = ("nonmonotone_crossing" if (changes == 1).any() or len(down) > 1
                          else "bracketed" if len(down) else "no_crossing_in_grid")
        assert row.status == correct_status
        assert row.nonmonotone_score == (np.diff(panel.distance) > 1e-7).any()
        if correct_status == "bracketed":
            n = int(down[0])
            np.testing.assert_allclose([row.bracket_low, row.bracket_high],
                                       panel.n_source.iloc[n:n+2].to_numpy() / 2635)
        print(f"Grid verified: {mode} / {row.gmf} / {row.source} / {row.mc_seed} / {row.status}")

assert (run / "pipeline.exit").read_text().strip() == "0"
assert (run / "parallel.exit").read_text().strip() == "0"
report = run / "report"
for artifact in ("holm_by_run.csv", "holm_seed_comparison.csv", "observed_scores_by_run.csv",
                 "grid_by_run.csv", "grid_points.csv", "model_metadata.json", "archived_crossing_examples.pdf"):
    assert (report / artifact).stat().st_size > 0
plots = list(report.glob("grid_*.pdf"))
assert len(plots) == 5
for path in [report / "archived_crossing_examples.pdf", *plots]:
    assert path.read_bytes().startswith(b"%PDF-")
print("Verified report tables and PDF files.")
