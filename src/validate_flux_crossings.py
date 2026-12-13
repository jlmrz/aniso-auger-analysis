"""Evaluate a fixed count grid around selected archived crossings."""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from itertools import repeat
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from point_flux_constraints import (
    ROOT, OBSERVED_PREPROCESSING, Analysis, discover_model, holm, redirect_output,
    read_limits, save_table,
)

REFERENCE = ROOT / 'results/kstt-jf-auger-sc1-emin32/20261123T075012.377619Z'
WEEKLY = ROOT / 'results/weekly-validation'
SPECTRUM = 'auger_scenario1'
TARGETS = (
    ('jf_minimum', 'jf', 'NGC4941', 0.97725),
    ('jf_minimum', 'jf', 'NGC5643', 0.97725),
    ('jf_minimum', 'jf', 'CenA', 0.97725),
    ('baseline_maximum', 'kstt', 'CenA', 0.99865),
    ('baseline_maximum', 'jf', 'CenA', 0.99865),
)
EXTRA_TARGETS = (
    ('baseline_minimum', 'kstt', 'NGC5643', 0.97725),
)


def completed_settings(directory):
    status_path = directory / 'status.json'
    if not status_path.is_file():
        raise ValueError(f'{directory}: missing status.json')
    status = json.loads(status_path.read_text())
    if status.get('exit_code') != 0 or status.get('check_only') is not False:
        raise ValueError(f'{directory}: expected a completed inference run')
    return OmegaConf.to_container(OmegaConf.load(directory / 'settings.yaml'), resolve=True)


def grid(center, offsets, n_events):
    return sorted({min(n_events, max(0, center + offset)) for offset in offsets})


def selected_targets(reference, args):
    candidates = TARGETS + EXTRA_TARGETS if args.target else TARGETS
    for procedure, field, source, confidence in candidates:
        mode = 'minimum' if procedure.endswith('minimum') else 'maximum'
        if (args.mode != 'all' and mode != args.mode
                or args.target and f'{field}:{source}' not in args.target):
            continue
        if args.counts:
            for seed in args.turbulence_seed:
                yield dict(procedure=procedure, kind=mode, gmf=field, source=source,
                           confidence=confidence, turbulence_seed=seed, center_seed=None, center=None)
            continue
        rows = read_limits(reference / procedure / 'limits.csv')
        rows = rows.loc[
            (rows.gmf == field) & (rows.source == source)
            & np.isclose(rows.confidence, confidence, rtol=0, atol=1e-10)
            & (rows.spectrum_scenario == SPECTRUM) & (rows.status == 'ok')
        ]
        # This seed gives matching archive centers for lower and upper checks.
        centers = rows.loc[rows.turbulence_seed == '87654321']
        if len(centers) != 1:
            raise ValueError(f'{procedure}/{field}/{source}: expected one archived crossing on seed 87654321')
        center = int(centers.iloc[0].n_source)
        seeds = args.turbulence_seed or ['87654321']
        for seed in seeds:
            matching = rows.loc[rows.turbulence_seed == seed]
            if len(matching) > 1:
                raise ValueError(f'{procedure}/{field}/{source}/{seed}: ambiguous archived crossing')
            yield dict(procedure=procedure, kind=mode, gmf=field, source=source,
                       confidence=confidence, turbulence_seed=seed,
                       center_seed=seed if len(matching) else '87654321',
                       center=int(matching.iloc[0].n_source) if len(matching) else center)


def target_counts(target, args, n_events):
    return args.counts or grid(target['center'], args.offsets, n_events)


def load_null(directory, analysis):
    settings = completed_settings(directory)
    for key in ('model_run', 'observed_preprocessing'):
        if settings.get(key) != analysis.s[key]:
            raise ValueError(f'{directory}: incompatible {key}')
    if Path(settings['model_path']).name != Path(analysis.s['model_path']).name:
        raise ValueError(f'{directory}: incompatible model weights filename')
    if settings.get('plus_one_pvalues') is not True:
        raise ValueError(f'{directory}: expected plus-one Monte Carlo p-values')
    features = np.load(directory / 'observed_features.npy')
    if not np.array_equal(features, analysis.features):
        raise ValueError(f'{directory}: observed features differ')
    source_names = read_limits(directory / 'observed_scores.csv').sort_values('source_id').source.tolist()
    if source_names != analysis.names:
        raise ValueError(f'{directory}: model source order differs')

    for label, job in settings['procedures'].items():
        if job['kind'] != 'holm' or not (directory / label / 'COMPLETE').is_file():
            continue
        info = json.loads((directory / label / 'isotropic_scores.json').read_text())
        if info['spectrum'] != SPECTRUM:
            continue
        null = np.load(directory / Path(info['path']).name, mmap_mode='r')
        if (null.shape != (settings['n_isotropic'], len(analysis.names) + 1)
                or not np.isfinite(null).all()):
            raise ValueError(f'{directory}: invalid isotropic scores')
        return null, settings['isotropic_seed'], settings.get('jit_compile')
    raise ValueError(f'{directory}: no completed Holm test for {SPECTRUM}')


def evaluate(analysis, plans, null, null_seed, args):
    summary, points = [], []
    for target, plan in plans:
        bank, = plan['banks'].to_dict('records')
        confidence = target['confidence']
        context = dict(target, spectrum_scenario=SPECTRUM, seed_role=bank['seed_role'],
                       isotropic_seed=null_seed, observed_score=float(analysis.observed[bank['source_id']]))
        if target['kind'] == 'minimum':
            test = holm(analysis.observed, null, analysis.names, confidence).set_index('source').loc[bank['source']]
            context.update(reject=bool(test.reject), pvalue=float(test.pvalue),
                           holm_divisor=int(test.holm_divisor))
            quantile = 1 - float(test.critical_alpha)
        else:
            quantile = 1 - confidence

        for seed in args.mc_seed:
            entry = dict(context, mc_seed=seed, quantile=quantile)
            if entry.get('reject') is False:
                summary.append(dict(entry, status='not_significant', n_grid_points=0))
            else:
                directory = plan['out'] / f'mc{seed}'
                directory.mkdir()
                counts = target_counts(target, args, analysis.n)
                distances = []
                generator = analysis.generator(plan['data'], args.n_source, seed, bank['source'],
                                               bank['gmf'], bank['turbulence_seed'])
                for count in counts:
                    if count == 0:
                        scores = null[:, bank['source_id']]
                    else:
                        generator.sampler = repeat((count, analysis.n - count))
                        scores = analysis.predict(generator, args.n_source, directory / f'n{count}.npy',
                                                  bank['source_id'])
                    q_score = float(np.quantile(scores, quantile))
                    distance = entry['observed_score'] - q_score
                    distances.append(distance)
                    points.append(dict(entry, n_source=count, f_source=count / analysis.n,
                                       n_scores=len(scores), simulated_quantile=q_score, distance=distance,
                                       expected_tail_count=len(scores)*min(quantile, 1 - quantile)))
                    save_table(points, analysis.out / 'grid_points.csv')
                down = [(a, b) for a, b, x, y in zip(counts, counts[1:], distances, distances[1:])
                        if x > 0 >= y]
                up = sum(x <= 0 < y for x, y in zip(distances, distances[1:]))
                if up or len(down) > 1:
                    status = 'nonmonotone_crossing'
                else:
                    status = 'bracketed' if down else 'no_crossing_in_grid'
                summary.append(dict(entry, status=status, n_grid_points=len(counts),
                                    nonmonotone_score=bool(np.any(np.diff(distances) > 1e-7)),
                                    bracket_low=down[0][0]/analysis.n if status == 'bracketed' else None,
                                    bracket_high=down[0][1]/analysis.n if status == 'bracketed' else None))
            save_table(summary, analysis.out / 'grid_summary.csv')
    (analysis.out / 'COMPLETE').write_text('completed\n')


def main():
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--holm-run', type=Path, help='Completed S1 Holm run to calibrate the grid')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--mode', choices=('all', 'minimum', 'maximum'), default='all')
    parser.add_argument('--target', action='append', help='Select a field and source as FIELD:SOURCE')
    parser.add_argument('--turbulence-seed', action='append')
    parser.add_argument('--mc-seed', type=int, action='append')
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument('--offsets', nargs='+', type=int, default=[-10, -3, 0, 3, 10])
    counts.add_argument('--counts', nargs='+', type=int, help='Absolute integer source counts for a fixed grid')
    parser.add_argument('--n-source', type=int, default=10000)
    parser.add_argument('--simulation-batch-size', type=int, default=250)
    parser.add_argument('--prediction-batch-size', type=int, default=32)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    args.mc_seed = list(dict.fromkeys(args.mc_seed or [67108864, 67108866]))
    args.turbulence_seed = list(dict.fromkeys(args.turbulence_seed or ['87654321']))
    if args.target:
        known = {f'{field}:{source}' for _, field, source, _ in TARGETS + EXTRA_TARGETS}
        if set(args.target) - known:
            parser.error('Unknown field/source selection')
    if args.counts is not None:
        args.counts = sorted(set(args.counts))
        if len(args.counts) < 2 or args.counts[0] < 0:
            parser.error('Supply at least two distinct nonnegative source counts')
    if args.target and 'kstt:NGC5643' in args.target and args.counts is None:
        parser.error('The archived KST24 NGC5643 run reached its cap. Supply explicit --counts.')
    if any(not seed.isdecimal() for seed in args.turbulence_seed):
        parser.error('turbulence seeds must contain digits only')
    if any(not 0 <= seed < 2**32 for seed in args.mc_seed):
        parser.error('Monte Carlo seeds must be in [0, 2**32)')
    if not min(args.offsets) < 0 < max(args.offsets):
        parser.error('offsets must include a negative and a positive value')
    if min(args.n_source, args.simulation_batch_size, args.prediction_batch_size) <= 0:
        parser.error('all simulation and batch sizes must be positive')
    if not args.check_only and args.holm_run is None:
        parser.error('--holm-run is required for inference')

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    reference = args.reference.resolve()
    settings = completed_settings(reference)
    if settings.get('observed_preprocessing') != OBSERVED_PREPROCESSING:
        raise ValueError(f'{reference}: incompatible observed preprocessing')
    for key in ('observed_path', 'data_dir'):
        location = Path(settings[key])
        if not location.exists():
            settings[key] = str(ROOT / 'data' / location.name) if key == 'observed_path' else str(ROOT / 'data')
    model_path = discover_model(settings['model_run'])
    if Path(model_path).name != Path(settings['model_path']).name:
        raise ValueError(f'{reference}: incompatible model weights filename')
    settings.update(model_path=model_path, retry_failed_bounds_from=None,
                    simulation_batch_size=args.simulation_batch_size,
                    prediction_batch_size=args.prediction_batch_size)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = (args.out or WEEKLY / 'grid' / stamp).resolve()
    out.mkdir(parents=True)
    print(f'Grid output: {out}', flush=True)
    redirect_output(out / 'run.log')
    analysis = Analysis(settings, out)
    if analysis.n != 2635 or float(analysis.config.data.Emin) != 32:
        raise ValueError('Expected the 2635-event, 32 EeV model')
    if not np.array_equal(np.load(reference / 'observed_features.npy'), analysis.features):
        raise ValueError(f'{reference}: archived observed features differ')
    targets = list(selected_targets(reference, args))
    if not targets:
        parser.error('No targets match the requested mode and source selection')
    if args.counts and max(args.counts) > analysis.n:
        parser.error(f'Source counts cannot exceed {analysis.n}')
    plans = []
    for target in targets:
        job = dict(target, magnetic_fields=[target['gmf']], sources=[target['source']],
                   turbulence_seeds=[target['turbulence_seed']], fraction_min=0.0, fraction_max=1.0)
        label = f"{target['procedure']}_{target['gmf']}_{target['source']}_{target['turbulence_seed']}"
        plans.append((target, analysis.prepare_procedure(label, job)))
    save_table([dict(t, counts=','.join(map(str, target_counts(t, args, analysis.n))))
                for t in targets], out / 'grid_plan.csv')
    config = dict(settings, reference=str(reference), holm_run=str(args.holm_run.resolve()) if args.holm_run else None,
                  n_source=args.n_source, mc_seeds=args.mc_seed, offsets=args.offsets,
                  counts=args.counts, check_only=args.check_only)
    if args.check_only:
        OmegaConf.save(OmegaConf.create(config), out / 'settings.yaml')
        (out / 'COMPLETE').write_text('input paths checked\n')
        return
    null, seed, jit_compile = load_null(args.holm_run.resolve(), analysis)
    analysis.s.update(isotropic_seed=seed, jit_compile=jit_compile)
    config.update(isotropic_seed=seed, jit_compile=jit_compile)
    OmegaConf.save(OmegaConf.create(config), out / 'settings.yaml')
    analysis.load_model()
    saved_scores = np.load(args.holm_run / 'observed_scores.npy')
    if saved_scores.shape != analysis.observed.shape or not np.allclose(
            saved_scores, analysis.observed, atol=1e-6, rtol=1e-5):
        raise ValueError('Current and Holm-run observed scores differ')
    evaluate(analysis, plans, null, seed, args)


if __name__ == '__main__':
    main()
