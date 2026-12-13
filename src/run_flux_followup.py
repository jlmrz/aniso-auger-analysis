"""Run and report the focused Auger follow-up on two GPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from point_flux_constraints import ROOT
from validate_flux_crossings import WEEKLY, completed_settings

BASELINE = WEEKLY / 'full.Q7UYzM'
DEFAULT_OUT = WEEKLY / 'followup'
OBSERVED_EVENTS = 2635
COMMON_SEEDS = (67108864, 67108866)
PRECISION_SEEDS = (67108867, 67108868)


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    target: str
    turbulence: int
    counts: tuple[int, ...]
    maps: int = 12000
    seeds: tuple[int, ...] = COMMON_SEEDS
    refine: bool = False


WORKERS = (
    (
        Case('turb-jf-ngc4941-lower', 'minimum', 'jf:NGC4941', 97842539,
             (60, 80, 95, 105, 120, 145, 180), refine=True),
        Case('turb-jf-ngc5643-lower', 'minimum', 'jf:NGC5643', 97842539,
             (160, 185, 200, 210, 225, 250, 290), refine=True),
        Case('turb-jf-cena-upper', 'maximum', 'jf:CenA', 97842539,
             (65, 90, 105, 120, 140, 165, 210), refine=True),
        Case('cap-kstt-ngc5643-reference', 'minimum', 'kstt:NGC5643', 87654321,
             (185, 225, 263, 315, 395, 525, 659), maps=15000, refine=True),
    ),
    (
        Case('precision-kstt-cena-upper', 'maximum', 'kstt:CenA', 87654321,
             (170, 174, 177, 181, 185), maps=50000, seeds=PRECISION_SEEDS),
        Case('turb-jf-cena-lower', 'minimum', 'jf:CenA', 97842539,
             (5, 12, 17, 22, 28, 38, 55), refine=True),
        Case('turb-kstt-cena-upper', 'maximum', 'kstt:CenA', 97842539,
             (100, 135, 155, 180, 205, 240, 300), refine=True),
        Case('cap-kstt-ngc5643-test', 'minimum', 'kstt:NGC5643', 97842539,
             (185, 225, 263, 315, 395, 525, 659), maps=15000, refine=True),
    ),
)

JF12_PRECISION_SEEDS = (67108869, 67108870)
JF12_PRECISION_WORKERS = (
    (
        Case('precision-jf-ngc4941-lower', 'minimum', 'jf:NGC4941', 97842539,
             (95, 98, 100, 102, 105), maps=50000, seeds=JF12_PRECISION_SEEDS),
        Case('precision-jf-ngc5643-lower', 'minimum', 'jf:NGC5643', 97842539,
             (200, 202, 205, 208, 210), maps=50000, seeds=JF12_PRECISION_SEEDS),
    ),
    (
        Case('precision-jf-cena-lower', 'minimum', 'jf:CenA', 97842539,
             (17, 18, 20, 21, 22), maps=50000, seeds=JF12_PRECISION_SEEDS),
        Case('precision-jf-cena-upper', 'maximum', 'jf:CenA', 97842539,
             (105, 109, 112, 116, 120), maps=50000, seeds=JF12_PRECISION_SEEDS),
    ),
)


def refinement_counts(summary):
    """Sample between the two seed brackets, retaining their endpoints."""
    if len(summary) != 2 or not summary.status.eq('bracketed').all():
        return ()
    ends = np.rint(summary[['bracket_low', 'bracket_high']].to_numpy() * OBSERVED_EVENTS).astype(int)
    low, high = int(ends.min()), int(ends.max())
    if not 4 <= high - low <= 60:
        return ()
    middle = np.rint(np.linspace(low, high, 5)).astype(int)
    return tuple(sorted(set(ends.ravel()) | set(middle)))


def completed_run(directory, case, counts, maps, gpu, args):
    marker = directory / 'COMPLETE'
    if not marker.is_file():
        return False
    settings = OmegaConf.load(directory / 'settings.yaml')
    expected_marker = 'input paths checked' if args.check_only else 'completed'
    if (marker.read_text().strip() != expected_marker
            or settings.n_source != maps or list(settings.mc_seeds) != list(case.seeds)
            or list(settings.counts) != list(counts)
            or (not args.check_only and Path(settings.holm_run) != args.holm_run)):
        raise ValueError(f'Existing outputs have a different configuration: {directory}')
    plan = pd.read_csv(directory / 'grid_plan.csv')
    field, source = case.target.split(':')
    if (len(plan) != 1 or plan.iloc[0].kind != case.mode or plan.iloc[0].gmf != field
            or plan.iloc[0].source != source or int(plan.iloc[0].turbulence_seed) != case.turbulence):
        raise ValueError(f'Existing grid plan does not match the requested case: {directory}')
    if not args.check_only and not (directory / 'grid_summary.csv').is_file():
        raise ValueError(f'Missing grid summary in {directory}')
    if not args.check_only and not args.smoke:
        runtime = (directory / 'run.log').read_text()
        visible = "GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]"
        if 'name: NVIDIA GeForce RTX 3090' not in runtime or visible not in runtime:
            raise RuntimeError(f'GPU validation failed for {directory} (requested index {gpu})')
    return True


def run_grid(case, phase, counts, maps, gpu, args):
    case_dir = args.out / case.name
    case_dir.mkdir(exist_ok=True)
    if args.smoke:
        maps = 2
    for directory in sorted(case_dir.glob(f'{phase}-[0-9][0-9][0-9]')):
        if completed_run(directory, case, counts, maps, gpu, args):
            print(f'Reusing {directory}', flush=True)
            return directory
    next_attempt = max((int(p.stem.rsplit('-', 1)[-1])
                        for p in case_dir.glob(f'{phase}-[0-9][0-9][0-9].log')), default=0) + 1
    for attempt in range(next_attempt, next_attempt + 2):
        directory = case_dir / f'{phase}-{attempt:03d}'
        command = [
            sys.executable, '-B', str(ROOT / 'src/validate_flux_crossings.py'),
            '--out', str(directory), '--mode', case.mode, '--target', case.target,
            '--turbulence-seed', str(case.turbulence), '--n-source', str(maps),
        ]
        for seed in case.seeds:
            command.extend(('--mc-seed', str(seed)))
        command.extend(('--counts', *map(str, counts)))
        if args.check_only:
            command.append('--check-only')
        else:
            command.extend(('--holm-run', str(args.holm_run)))
        if args.smoke:
            command.extend(('--simulation-batch-size', '2', '--prediction-batch-size', '1'))
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        print(f'GPU {gpu}: {case.name}/{phase}, {maps} maps × {len(counts)} points × 2 seeds', flush=True)
        with directory.with_suffix('.log').open('x') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0 and completed_run(directory, case, counts, maps, gpu, args):
            return directory
        print(f'{directory}: exit code {result.returncode}; see {directory.with_suffix(".log")}', flush=True)
    raise RuntimeError(f'Failed {case.name}/{phase} after two attempts')


def run_worker(cases, gpu, args):
    directories, failures = [], {}
    for case in cases:
        try:
            counts = (case.counts[0], case.counts[-1]) if args.smoke else case.counts
            broad = run_grid(case, 'grid', counts, case.maps, gpu, args)
            directories.append(broad)
            if case.refine and not args.check_only and not args.smoke:
                refined = refinement_counts(pd.read_csv(broad / 'grid_summary.csv'))
                if refined:
                    directories.append(run_grid(case, 'refine', refined, case.maps, gpu, args))
        except Exception as error:
            print(f'{case.name}: {error}', file=sys.stderr, flush=True)
            failures[case.name] = str(error)
    return directories, failures


def format_bracket(row):
    if row.status != 'bracketed':
        return {
            'no_crossing_in_grid': 'No crossing on the grid',
            'nonmonotone_crossing': 'Ambiguous crossing',
            'not_significant': 'Did not pass Holm selection',
        }[row.status]
    low, high = (round(OBSERVED_EVENTS * f) for f in (row.bracket_low, row.bracket_high))
    return f'{low}–{high} ({100*row.bracket_low:.2f}–{100*row.bracket_high:.2f}%)'


def write_report(directories, failures, summary_dir, args):
    report = args.report or args.out / 'report.md'
    heading = 'Smoke test — diagnostic numbers only' if args.smoke else 'Auger constraint follow-up'
    lines = [
        '# ' + heading, '',
        'Bounds refer to one source in scenario S1 for 2635 events. '
        'Parentheses give percentages of the event sample. Brackets are defined by evaluated grid points. '
        'Monte Carlo reproducibility requires an unambiguous crossing for each seed '
        'and a positive-width overlap of the brackets.', '',
        '| Check | Field and source | Turbulence and role | Maps per point | First MC seed | Second MC seed | Result |',
        '| --- | --- | --- | ---: | --- | --- | --- |',
    ]
    for directory in directories:
        rows = list(pd.read_csv(directory / 'grid_summary.csv').sort_values('mc_seed').itertuples())
        one, two = rows
        stable = (one.status == two.status == 'bracketed'
                  and max(one.bracket_low, two.bracket_low) < min(one.bracket_high, two.bracket_high))
        if stable:
            status = 'Locally reproduced'
        elif one.status == two.status == 'no_crossing_in_grid':
            status = 'No crossing on the grid'
        else:
            status = 'Preliminary'
        if any(getattr(row, 'nonmonotone_score', False) is True for row in rows):
            status += ', nonmonotone trace'
        field = {'jf': 'JF12', 'kstt': 'KST24'}[one.gmf]
        maps = 2 if args.smoke else next(c.maps for worker in args.workers for c in worker if c.name == directory.parent.name)
        cells = [f'{directory.parent.name}/{directory.name}', f'{field}, {one.source}',
                 f'{one.turbulence_seed}, {one.seed_role}', str(maps),
                 f'{one.mc_seed}: {format_bracket(one)}', f'{two.mc_seed}: {format_bracket(two)}', status]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', 'The two turbulence realizations probe sensitivity to the field. '
                  'A separate simulation is needed to establish statistical coverage.'])
    if failures:
        lines.extend(['', '## Failed stages', ''])
        lines.extend(f'- {case} — {error}' for case, error in failures.items())
    if summary_dir:
        lines.extend(['', f'[Summary CSV files and plots]({summary_dir})'])
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holm-run', type=Path, default=BASELINE / 'holm/seed-67108864')
    parser.add_argument('--holm-repeat', type=Path, default=BASELINE / 'holm/seed-67108865')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--profile', choices=('followup', 'jf12-precision'), default='followup')
    parser.add_argument('--gpus', nargs=2, default=('0', '1'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.workers = JF12_PRECISION_WORKERS if args.profile == 'jf12-precision' else WORKERS
    if args.out is None:
        default_out = WEEKLY / args.profile
        suffix = '-preflight' if args.check_only else '-smoke' if args.smoke else ''
        args.out = default_out.with_name(default_out.name + suffix)
    args.out = args.out.resolve()
    args.holm_run = args.holm_run.resolve()
    args.holm_repeat = args.holm_repeat.resolve()
    if not args.check_only:
        for path, seed in zip((args.holm_run, args.holm_repeat), (67108864, 67108865)):
            settings = completed_settings(path)
            if settings['n_isotropic'] != 50000 or settings['isotropic_seed'] != seed or settings.get('jit_compile') is not False:
                parser.error(f'{path}: expected the full Holm calibration with seed {seed} and jit_compile=false')
    if not (args.check_only or args.smoke) and (len(set(args.gpus)) != 2 or
                                                not all(gpu.isdecimal() for gpu in args.gpus)):
        parser.error('Production workers require two distinct numeric GPU indices')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_worker, cases, gpu, args) for cases, gpu in zip(args.workers, args.gpus)]
            results = [future.result() for future in futures]
        directories = [directory for runs, _ in results for directory in runs]
        failures = {case: error for _, errors in results for case, error in errors.items()}
        (args.out / 'pipeline_status.json').write_text(json.dumps({
            'runs': [str(path) for path in directories], 'failures': failures,
            'check_only': args.check_only, 'smoke': args.smoke,
        }, indent=2) + '\n')
        if not args.check_only and directories:
            report_index = 1
            while (args.out / f'tables-{report_index:03d}').exists():
                report_index += 1
            summary_dir = args.out / f'tables-{report_index:03d}'
            command = [
                sys.executable, '-B', str(ROOT / 'src/summarize_flux_validation.py'),
                '--holm-run', str(args.holm_run), '--holm-run', str(args.holm_repeat),
                '--out', str(summary_dir),
            ]
            comparisons = [BASELINE / 'grid-minimum', BASELINE / 'grid-maximum']
            for directory in [*comparisons, *directories]:
                command.extend(('--grid-run', str(directory)))
            subprocess.run(command, cwd=ROOT, check=True)
            write_report(directories, failures, summary_dir, args)
    if failures:
        raise SystemExit('Some cases failed. See pipeline_status.json.')
    print(f'Follow-up output: {args.out}')


if __name__ == '__main__':
    main()
