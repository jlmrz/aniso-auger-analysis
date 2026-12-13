"""Render the audit report tables from saved CSV output."""
from pathlib import Path
import pandas as pd

run = Path("results/weekly-validation/full.Q7UYzM").resolve()
report = run / "report"
holm = pd.read_csv(report / "holm_by_run.csv")
holm = holm.loc[holm.n_isotropic == 50000]
names = {"NGC4941": "NGC 4941", "NGC5643": "NGC 5643", "CenA": "Centaurus A",
         "CircinusGalaxy": "Circinus Galaxy", "FornaxA": "Fornax A", "M87": "M87"}

def fmt(x):
    return f"{x:.6g}"

print("| Scenario | Source | Exceedances, seed 67108864 / 67108865 | Holm p, seed 67108864 / 67108865 | 97.725% | 99.865% |")
print("| --- | --- | ---: | ---: | --- | --- |")
for scenario, tests in holm.groupby("spectrum", sort=True):
    for source, label in names.items():
        rows = tests.loc[tests.source == source]
        strict = rows.loc[rows.confidence == 0.99865].sort_values("isotropic_seed")
        assert len(strict) == 2
        raw = " / ".join(str(k) for k in strict.null_exceedances)
        pvals = " / ".join(fmt(p) for p in strict.adjusted_pvalue)
        decision = []
        for confidence in (0.97725, 0.99865):
            subset = rows.loc[rows.confidence == confidence].sort_values("isotropic_seed")
            assert len(subset) == 2
            flags = subset.reject.tolist()
            decision.append(("Yes" if flags[0] else "No") if flags[0] == flags[1]
                            else " / ".join("Yes" if flag else "No" for flag in flags))
        cells = ["S1" if scenario.endswith("1") else "S2", label, raw, pvals, *decision]
        print("| " + " | ".join(cells) + " |")

print()
grids = pd.read_csv(report / "grid_by_run.csv")
print("| Bound | Source and field | Archived center, events | MC 67108864 | MC 67108866 | Interpretation |")
print("| --- | --- | ---: | --- | --- | --- |")

def bracket(row):
    if row.status != "bracketed":
        return {
            "nonmonotone_crossing": "Multiple or reverse crossings",
            "no_crossing_in_grid": "No crossing on the grid",
            "not_significant": "Holm test did not reject isotropy",
        }[row.status]
    n1, n2 = round(row.bracket_low * 2635), round(row.bracket_high * 2635)
    return f"{n1}–{n2} events ({fmt(row.bracket_low*100)}–{fmt(row.bracket_high*100)}%)"

for (kind, field, source), subset in grids.groupby(["kind", "gmf", "source"], sort=False):
    rows = list(subset.sort_values("mc_seed").itertuples())
    assert [row.mc_seed for row in rows] == [67108864, 67108866]
    joint = (all(row.status == "bracketed" for row in rows)
             and max(row.bracket_low for row in rows) < min(row.bracket_high for row in rows))
    state = "Reproduced on the local grid" if joint else "Preliminary"
    field_name = {"kstt": "KST24", "jf": "JF12"}[field]
    cells = ["Lower 97.725%" if kind == "minimum" else "Upper 99.865%",
             f"{names[source]}, {field_name}", str(rows[0].center), *map(bracket, rows), state]
    print("| " + " | ".join(cells) + " |")
