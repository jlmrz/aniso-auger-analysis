"""Collect weekly validation CSVs and export diagnostic figures for the manuscript."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from point_flux_constraints import discover_model, load_model_config, save_table
from validate_flux_crossings import REFERENCE, completed_settings


def holm_tables(directory):
    settings = completed_settings(directory)
    seen = set()
    for label in settings['procedures']:
        procedure = directory / label
        diagnostics = procedure / 'holm_diagnostics.csv'
        if not diagnostics.is_file() or not (procedure / 'COMPLETE').is_file():
            continue
        reference = json.loads((procedure / 'isotropic_scores.json').read_text())
        spectrum = reference['spectrum']
        if spectrum in seen:
            continue
        seen.add(spectrum)
        yield pd.read_csv(diagnostics).assign(
            run=str(directory), spectrum=spectrum, n_isotropic=settings['n_isotropic'],
            isotropic_seed=settings['isotropic_seed'],
        )
    if not seen:
        raise ValueError(f'{directory}: no completed Holm diagnostics')


def summarize_holm(reference, runs, out):
    rows = pd.concat([table for directory in [reference, *runs] for table in holm_tables(directory)],
                     ignore_index=True)
    save_table(rows, out / 'holm_by_run.csv')
    observed = [pd.read_csv(directory / 'observed_scores.csv').assign(run=str(directory))
                for directory in [reference, *runs]]
    keys = ['source_id', 'source']
    scores = pd.concat(observed, ignore_index=True).merge(
        observed[0][keys + ['score']].rename(columns={'score': 'archived_score'}),
        on=keys, how='left', validate='many_to_one',
    )
    scores['difference_from_archive'] = scores.score - scores.archived_score
    save_table(scores, out / 'observed_scores_by_run.csv')
    if not runs:
        return
    baseline = observed[1].sort_values('source_id').set_index(keys).score
    for table in observed[2:]:
        current = table.sort_values('source_id').set_index(keys).score
        if not current.index.equals(baseline.index) or not np.allclose(
                current, baseline, atol=1e-6, rtol=1e-5):
            raise ValueError('Fresh Holm runs have different observed scores; '
                             'compare the individual runs in holm_by_run.csv')
    fresh = rows.loc[rows.run != str(reference)]
    comparison = fresh.groupby(['spectrum', 'source', 'confidence'], as_index=False).agg(
        n_runs=('run', 'nunique'), n_seeds=('isotropic_seed', 'nunique'),
        min_maps=('n_isotropic', 'min'), max_maps=('n_isotropic', 'max'),
        min_adjusted_p=('adjusted_pvalue', 'min'), max_adjusted_p=('adjusted_pvalue', 'max'),
        rejected_runs=('reject', 'sum'),
    )
    comparison['decision_stable'] = (
        (comparison.n_seeds >= 2)
        & ((comparison.rejected_runs == 0) | (comparison.rejected_runs == comparison.n_runs))
    )
    save_table(comparison, out / 'holm_seed_comparison.csv')


def export_model_metadata(reference, out):
    settings = completed_settings(reference)
    model = discover_model(settings['model_run'])
    with h5py.File(model) as weights:
        training = json.loads(weights.attrs.get('training_config', '{}'))
        architecture = json.loads(weights.attrs.get('model_config', '{}'))
    config = load_model_config(dict(settings, model_path=model))
    data = config.data
    metadata = dict(
        model_file=Path(model).name, n_events=data.Neecr,
        energy_threshold_eev=data.Emin if data.EminData is None else data.EminData,
        healpix_nside=data.Nside, exposure=data.exposure, include_energy=not data.exclude_energy,
        training_spectrum=data.spectrum_scenario, training_loss_yaml=config.train.loss,
        training_loss_h5=training.get('loss'), optimizer_h5=training.get('optimizer_config'),
        layers_h5=[layer['class_name'] for layer in architecture.get('config', {}).get('layers', [])],
        field_and_seed_roles={key: list(values) for key, values in config.mf.items()
                              if key.endswith(('_mf', '_turbulence_seeds'))},
    )
    (out / 'model_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def plot_trace(axis, table, label):
    table = table.sort_values('f_source')
    axis.plot(100*table.f_source, table.distance, marker='o', markersize=3, label=label)


def style_axis(axis, title):
    axis.axhline(0, color='0.5', linewidth=0.8, linestyle='--')
    axis.set(title=title, xlabel='Source fraction (%)', ylabel='Observed score − simulated quantile')
    axis.legend(frameon=False)


def archived_examples(reference, out):
    trace = pd.read_json(reference / 'baseline_maximum/search_traces.jsonl', lines=True)
    picks = [(4, 'Centaurus A · crossing'), (1, 'NGC 4941 · search cap')]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
    for axis, (source, title) in zip(axes, picks):
        points = trace.loc[(trace.gmf == 'kstt') & (trace.source_id == source)]
        if points.empty:
            raise ValueError(f'{reference}: missing archived KST24 example for {title}')
        plot_trace(axis, points, 'KST24/S1')
        style_axis(axis, title)
    figure.savefig(out / 'archived_crossing_examples.pdf')
    plt.close(figure)


def summarize_grid(runs, out):
    tables, point_tables = [], []
    for directory in runs:
        marker = directory / 'COMPLETE'
        if not marker.is_file() or marker.read_text().strip() != 'completed':
            raise ValueError(f'{directory}: expected a completed grid inference run')
        tables.append(pd.read_csv(directory / 'grid_summary.csv').assign(run=str(directory)))
        points = directory / 'grid_points.csv'
        if points.is_file():
            point_tables.append(pd.read_csv(points, dtype={'turbulence_seed': str}).assign(run=str(directory)))
    save_table(pd.concat(tables, ignore_index=True), out / 'grid_by_run.csv')
    if not point_tables:
        return
    points = pd.concat(point_tables, ignore_index=True)
    save_table(points, out / 'grid_points.csv')
    panels = ['kind', 'gmf', 'source', 'confidence']
    for (kind, field, source, confidence), table in points.groupby(panels):
        figure, axis = plt.subplots(figsize=(7, 4))
        figure.subplots_adjust(left=0.16, right=0.98, bottom=0.31, top=0.91)
        multiple_calibrations = table.isotropic_seed.nunique() > 1
        for (run, iso, turbulence, mc), group in table.groupby(
                ['run', 'isotropic_seed', 'turbulence_seed', 'mc_seed']):
            phase = Path(run).name
            label = f'{phase} · turb {turbulence} · MC {mc}'
            if multiple_calibrations:
                label += f' · iso {iso}'
            plot_trace(axis, group, label)
        style_axis(axis, f'{source} / {field} / {kind} / {100*confidence:g}%')
        axis.set_ylabel('Observed score −\nsimulated quantile')
        axis.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncols=2,
                    frameon=False, fontsize=8)
        figure.savefig(out / f'grid_{kind}_{field}_{source}_{confidence:g}.pdf')
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--holm-run', type=Path, action='append', default=[])
    parser.add_argument('--grid-run', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    reference = args.reference.resolve()
    holm_runs = list(dict.fromkeys(p.resolve() for p in args.holm_run if p.resolve() != reference))
    grid_runs = list(dict.fromkeys(p.resolve() for p in args.grid_run))
    args.out.mkdir(parents=True)
    summarize_holm(reference, holm_runs, args.out)
    export_model_metadata(reference, args.out)
    archived_examples(reference, args.out)
    if grid_runs:
        summarize_grid(grid_runs, args.out)


if __name__ == '__main__':
    main()
