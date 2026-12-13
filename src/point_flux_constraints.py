import copy
import json
import logging
import math
import os
import runpy
import shutil
from pathlib import Path
import sys
from datetime import datetime, timezone
from time import perf_counter
from itertools import repeat

import hydra
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy import units as u
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)

BOUND_FAILURES = {'above_upper_bound', 'no_crossing_up_to_cap', 'below_lower_bound'}
OBSERVED_PREPROCESSING = 'galactic_healpix_ring_v1'


def limit_key(row):
    return (str(row['gmf']), str(row['turbulence_seed']), int(row['source_id']),
            int(row['mc_seed']), float(row['confidence']))


def read_limits(path):
    return pd.read_csv(path, dtype={'turbulence_seed': str})


def retry_candidates(table, job):
    selected = table.status.isin(BOUND_FAILURES)
    for column, setting in [('gmf', 'magnetic_fields'), ('source', 'sources'),
                            ('turbulence_seed', 'turbulence_seeds'),
                            ('mc_seed', 'mc_seeds'), ('confidence', 'confidences')]:
        values = job.get(setting)
        if values is not None:
            if column == 'turbulence_seed':
                values = list(map(str, values))
            selected &= table[column].isin(values)
    return table.loc[selected].copy()


def redirect_output(path):
    """Capture Python and native output directly, without a worker process."""
    sys.stdout.flush()
    sys.stderr.flush()
    with path.open('ab', buffering=0) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)


def save_table(rows, path):
    """Replace checkpoints atomically; an interrupted write preserves the old table."""
    table = pd.DataFrame(rows)
    temporary = path.with_suffix(path.suffix + '.tmp')
    table.to_csv(temporary, index=False)
    temporary.replace(path)
    return table


def append_record(path, record):
    with path.open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


def read_observed_events(path, data):
    """Read the measured Auger events without resampling or adding noise."""
    if data.exposure != 'Auger':
        raise ValueError('This catalog reader expects Auger data (RA, Dec, E columns)')
    catalog = pd.read_csv(path, sep='\t')
    required = ['RA', 'Dec', 'E']
    if not set(required).issubset(catalog.columns):
        raise ValueError(f'Observed catalog must contain {required}')
    values = catalog[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (catalog.E <= 0).any():
        raise ValueError('Observed coordinates and energies must be finite; energies must be positive')
    if not catalog.Dec.between(-90, 90).all():
        raise ValueError('Observed declinations must lie in [-90, 90] degrees')
    threshold = data.EminData if data.EminData is not None else data.Emin
    selected = catalog.loc[catalog.E >= threshold].copy()
    if len(selected) != data.Neecr:
        raise ValueError(f'Expected {data.Neecr} observed events above {threshold} EeV; got {len(selected)}')
    return selected


def observed_features(events, data):
    """Match the generator's Galactic HEALPix centers and feature convention."""
    import healpy as hp

    galactic = SkyCoord(ra=events.RA.to_numpy()*u.deg,
                        dec=events.Dec.to_numpy()*u.deg, frame='icrs').galactic
    cells = hp.ang2pix(data.Nside, galactic.l.deg, galactic.b.deg, lonlat=True)
    lon, lat = hp.pix2ang(data.Nside, cells, lonlat=True)
    coordinates = SkyCoord(l=lon*u.deg, b=lat*u.deg, frame='galactic')
    xyz = np.asarray(coordinates.cartesian.xyz).T
    features = xyz if data.exclude_energy else np.column_stack((xyz, 1000/events.E.to_numpy()**2))
    return features.astype('float32')[None]


def load_model_config(settings):
    config = OmegaConf.load(settings['model_path'] + '.yaml')
    config.data.data_dir = settings['data_dir']
    config.data.turbulence_samples = True
    return config


def procedure_data(config, job):
    data = copy.deepcopy(config.data)
    data.spectrum_scenario = job.get('spectrum_scenario') or data.spectrum_scenario
    return data


def holm(observed, null, names, confidence, plus_one=True):
    """Right-tail Monte Carlo tests, with the full model source family."""

    counts = np.count_nonzero(null[:, 1:] >= observed[None, 1:], axis=0)
    pvalues = (counts + int(plus_one)) / (len(null) + int(plus_one))
    rows, rejecting, adjusted = [], True, 0.0

    for rank, index in enumerate(np.argsort(pvalues, kind='stable'), 1):
        divisor = len(names) - rank + 1
        alpha = (1 - confidence) / divisor
        rejecting = bool(rejecting and pvalues[index] <= alpha)
        adjusted = max(adjusted, min(1.0, float(pvalues[index] * divisor)))

        rows.append(dict(source_id=int(index + 1), source=names[index],
                         holm_rank=rank, holm_divisor=divisor, critical_alpha=alpha,
                         pvalue=float(pvalues[index]), adjusted_pvalue=adjusted,
                         null_exceedances=int(counts[index]), reject=rejecting))
        
    return pd.DataFrame(rows)


def search(func, n_events, lower, upper, *, hint=None, initial=None,
           factor=5.0, margin=0.005, expansion=2.0, record=lambda row: None):
    """Bracket a decreasing objective, then bisect to adjacent integer counts.

    Monotonicity is an assumption, not guaranteed by finite Monte Carlo samples.
    The returned count is the upper crossing endpoint, matching the notebook.
    """
    lo, cap = math.ceil(n_events * lower), math.floor(n_events * upper)
    if lo >= cap:
        raise ValueError('Search interval must contain at least two integer counts')
    
    proposed = max(factor * hint, hint + margin) if hint is not None else initial

    hi = cap if proposed is None else min(cap, max(lo + 1, math.ceil(n_events * proposed)))
    initial_hi, origin, expansions = hi, lo, 0
    values = {}

    def evaluate(n, phase):
        if n not in values:
            value = float(func(n))
            if not math.isfinite(value):
                raise ValueError(f'Non-finite search objective at source count {n}')
            values[n] = value
            record(dict(n_source=n, f_source=n / n_events, distance=value, phase=phase))
        return values[n]

    if evaluate(lo, 'lower') <= 0:
        status, count, low, high = ('zero_bound' if lo == 0 else 'below_lower_bound'), lo, lo, lo

    else:
        while evaluate(hi, 'upper' if expansions == 0 else 'expand') > 0 and hi < cap:
            lo, hi = hi, min(cap, max(hi + 1, origin + math.ceil((hi - origin) * expansion)))
            expansions += 1
        if values[hi] > 0:
            status, count, low, high = 'above_upper_bound', None, cap, n_events
        else:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if evaluate(mid, 'bisect') <= 0:
                    hi = mid
                else:
                    lo = mid
            status, count, low, high = 'ok', hi, lo, hi

    return dict(status=status, n_source=count,
                f_source=count / n_events if count is not None else np.nan,
                bracket_low=low / n_events, bracket_high=high / n_events,
                initial_upper_fraction=initial_hi / n_events,
                n_bound_expansions=expansions, n_objective_evaluations=len(values),
                trace_nonmonotone=bool(np.any(np.diff([values[n] for n in sorted(values)]) > 1e-7)))


def summarize(table, coverages, maximum=False):
    rows = []
    accepted = {'ok'} if maximum else {'ok', 'zero_bound', 'not_significant'}
    keys = ['gmf', 'source', 'confidence', 'mc_seed']

    for key, group in table.groupby(keys, sort=False):
        usable = group.status.isin(accepted)
        complete = bool(usable.all())
        values = group.loc[usable, 'f_source'].to_numpy()

        row = dict(zip(keys, key), n_seeds=len(group), n_usable=int(usable.sum()),
                   complete=complete, interval_available=complete and len(group) >= 2,
                   median=float(np.median(values)) if complete else np.nan)
        
        for coverage in coverages:
            tail = (1 - coverage) / 2
            low, high = np.quantile(values, [tail, 1-tail]) if row['interval_available'] else (np.nan, np.nan)
            row[f'lower_{100*coverage:g}'], row[f'upper_{100*coverage:g}'] = low, high

        rows.append(row)

    return pd.DataFrame(rows)


class Analysis:
    def __init__(self, settings, out):
        self.s, self.out = settings, out
        self.config = load_model_config(settings)
        self.names = [s.strip() for s in self.config.data.source_id.split(',')]
        self.n = int(self.config.data.Neecr)
        self.nulls = {}
        if settings.get('retry_failed_bounds_from'):
            previous = Path(settings['retry_failed_bounds_from'])
            self.observed = np.load(previous / 'observed_scores.npy')
            self.features = np.load(previous / 'observed_features.npy')
            expected_features = (1, self.n, 3 if self.config.data.exclude_energy else 4)
            if (self.observed.shape != (len(self.names)+1,) or
                    self.features.shape != expected_features or
                    not np.isfinite(self.observed).all() or not np.isfinite(self.features).all()):
                raise ValueError('Invalid saved observed scores or features for retry')
        else:
            self.events = read_observed_events(settings['observed_path'], self.config.data)
            self.features = observed_features(self.events, self.config.data)

    def load_model(self):
        """Import the inference runtime only after input validation succeeds."""
        import tensorflow as tf
        from ml_cr_aniso.src.models import custom_objects
        from ml_cr_aniso.src.generators import SampleGeneratorKeras

        self.Generator = SampleGeneratorKeras
        tf.keras.utils.set_random_seed(self.s['isotropic_seed'])

        self.model = tf.keras.models.load_model(
            self.s['model_path'], custom_objects=custom_objects, compile=False,
            safe_mode=False)
        if self.s.get('jit_compile') is not None:
            self.model.jit_compile = self.s['jit_compile']
        
        LOG.info('TensorFlow %s; GPUs: %s', tf.__version__, tf.config.list_physical_devices('GPU'))
        LOG.info('Keras jit_compile: %s', self.model.jit_compile)

        if self.s.get('retry_failed_bounds_from'):
            previous = Path(self.s['retry_failed_bounds_from'])
            for name in ('observed_scores.npy', 'observed_scores.csv',
                         'observed_features.npy', 'observed_events.csv'):
                shutil.copy2(previous / name, self.out / name)
        else:
            self.observed = self.observe()

    def observe(self):
        save_table(self.events, self.out / 'observed_events.csv')
        np.save(self.out / 'observed_features.npy', self.features)
        scores = np.asarray(self.model.predict(self.features, verbose=0))[0]

        if scores.shape != (len(self.names)+1,) or not np.isfinite(scores).all():
            raise ValueError('Invalid observed score shape or non-finite scores')
        
        np.save(self.out / 'observed_scores.npy', scores)
        save_table([dict(source=name, source_id=i, score=float(scores[i]))
                    for i, name in enumerate(self.names, 1)], self.out / 'observed_scores.csv')
        
        return scores

    def generator(self, data, count, seed, source=None, gmf=None, turbulence=None):
        return self.Generator(args=data, deterministic=True, seed=seed,
                              n_samples=count, batch_size=self.s['simulation_batch_size'],
                              return_frac=True, sources=[] if source is None else [source],
                              add_iso=False, sampler=0 if source is None else repeat((1, self.n - 1)),
                              suffix=self.s['source_sample_suffix'],
                              mfs=[gmf] if gmf else list(self.config.mf.train_mf),
                              turbulence_seeds=None if turbulence is None else [turbulence])

    def predict(self, generator, count, path, source_id=None):
        """Checkpoint each prediction batch; final NPY appears only on completion."""

        shape = (count, len(self.names)+1) if source_id is None else (count,)
        partial = path.with_suffix('.partial.npy')
        scores = np.lib.format.open_memmap(partial, mode='w+', dtype='float32', shape=shape)
        offset = 0

        # The existing generator rounds its batch count: request extra batches if needed.
        for batch in range(math.ceil(count / generator.batch_size)):
            features, _ = generator[batch]
             
            take = min(len(features), count - offset)
            if take == 0:
                raise ValueError('Simulation generator returned an empty batch')
            pred = np.asarray(self.model.predict(np.asarray(features[:take], dtype='float32'),
                                                batch_size=self.s['prediction_batch_size'], verbose=0))
            
            if pred.shape != (take, len(self.names)+1) or not np.isfinite(pred).all():
                raise ValueError('Invalid simulation score shape or non-finite scores')
            
            scores[offset:offset+take] = pred if source_id is None else pred[:, source_id]
            offset += take
            scores.flush()
            append_record(path.parent / 'batches.jsonl', dict(file=path.name, completed=offset, total=count))
            LOG.debug('%s: %d/%d maps', path.name, offset, count)

        if offset != count:
            raise ValueError(f'Expected {count} simulation scores; got {offset}')
        del scores

        partial.replace(path)

        return np.load(path, mmap_mode='r')

    def inventory(self, job, data):
        # Read upstream metadata without running its package's eager ML imports.
        catalog = runpy.run_path(str(ROOT / 'ml_cr_aniso/src/generators/utils.py'))
        get_source_data = catalog['get_source_data']

        fields = job.get('magnetic_fields') or list(self.config.mf.train_mf)
        names = job.get('sources') or self.names
        rows = []

        for gmf in dict.fromkeys(fields):
            root = Path(data.data_dir) / gmf / 'sources' / 'turbulence'
            seeds = job.get('turbulence_seeds')

            if seeds is None:
                seeds = sorted(p.name for p in root.iterdir() if p.is_dir())

                if not seeds:
                    raise ValueError(f'No turbulence seeds found for {gmf}')
                
            for seed in dict.fromkeys(map(str, seeds)):
                for name in dict.fromkeys(names):
                    _, _, distance = get_source_data(name)

                    path = root / seed / str(data.spectrum_scenario) / (
                        f'src_sample_{name}_D{distance}_Emin{data.Emin}_N{data.Nini}'
                        f'_R{data.source_vicinity_radius}_Nside{data.Nside}{self.s["source_sample_suffix"]}.txt.xz')
                    
                    roles = [r for r in ('train', 'validation', 'test')
                             if gmf in list(getattr(self.config.mf, f'{r}_mf', []))
                             and seed in list(map(str, getattr(self.config.mf, f'{r}_turbulence_seeds', [])))]
                    
                    rows.append(dict(gmf=gmf, turbulence_seed=seed, source=name,
                                     source_id=self.names.index(name)+1, seed_role=','.join(roles) or 'other',
                                     available=path.is_file(), sample_path=str(path)))
                    
        return pd.DataFrame(rows)

    def prepare_procedure(self, label, job, retry=None):
        """Validate and save the inputs shared by preflight and inference."""
        out = self.out / label
        out.mkdir()
        data = procedure_data(self.config, job)
        OmegaConf.save(data, out / 'generator_config.yaml')

        banks = None
        if retry:
            candidates = retry['candidates']
            save_table(candidates.assign(retry_fraction_min=job['fraction_min'],
                                         retry_fraction_max=job['fraction_max']), out / 'retry_plan.csv')
            LOG.info('%s: retrying %d bound failures from %s', label, len(candidates), retry['directory'])

        if job['kind'] != 'holm':
            if math.ceil(self.n*job['fraction_min']) >= math.floor(self.n*job['fraction_max']):
                raise ValueError(f'{label}: search interval must contain at least two integer counts')
            inventory_job = job
            if retry:
                inventory_job = dict(job, magnetic_fields=candidates.gmf.unique().tolist(),
                                     turbulence_seeds=candidates.turbulence_seed.unique().tolist(),
                                     sources=candidates.source.unique().tolist())
            banks = self.inventory(inventory_job, data)
            if retry:
                wanted = set(zip(candidates.gmf, candidates.turbulence_seed, candidates.source_id))
                banks = banks.loc[[tuple(r) in wanted for r in
                                   banks[['gmf', 'turbulence_seed', 'source_id']].itertuples(index=False, name=None)]]
            if banks.empty:
                raise ValueError(f'{label}: no source banks selected')
            save_table(banks, out / 'seed_inventory.csv')
            LOG.info('%s: %d/%d source banks available', label, banks.available.sum(), len(banks))
            missing = banks.loc[~banks.available, 'sample_path'].tolist()
            if missing:
                raise FileNotFoundError(f'{label}: missing source banks: {missing}')

        iso_path = Path(data.data_dir) / 'ISO' / 'model_spectra' / data.spectrum_scenario / 'iso1.0'
        if not iso_path.is_file():
            raise FileNotFoundError(iso_path)
        LOG.info('%s: configuration and input-path check complete (no inference)', label)
        return dict(out=out, data=data, banks=banks, retry=retry)

    def run(self, job, plan):
        out, data, retry = (plan[k] for k in ('out', 'data', 'retry'))
        label = out.name
        spectrum = str(data.spectrum_scenario)

        if spectrum not in self.nulls:
            path = self.out / f'isotropic_{len(self.nulls)}.npy'
            if retry:
                original = retry['null_path']
                null = np.load(original, mmap_mode='r')
                if (null.shape != (self.s['n_isotropic'], len(self.names)+1) or
                        not np.isfinite(null).all()):
                    raise ValueError('Saved isotropic scores do not match retry settings')
                shutil.copy2(original, path)
            else:
                null = self.predict(self.generator(data, self.s['n_isotropic'], self.s['isotropic_seed']),
                                    self.s['n_isotropic'], path)
            self.nulls[spectrum] = path, null

        path, null = self.nulls[spectrum]
        (out / 'isotropic_scores.json').write_text(json.dumps(dict(spectrum=spectrum, path=str(path))))
        tables = {}

        if job['kind'] != 'maximum':
            if retry:
                saved = retry['holm']
                tables = {c: saved.loc[saved.confidence == c].drop(columns='confidence')
                          for c in job['confidences']}
            else:
                tables = {c: holm(self.observed, null, self.names, c, self.s['plus_one_pvalues'])
                          for c in job['confidences']}
            
            save_table(pd.concat([t.assign(confidence=c) for c, t in tables.items()]), out / 'holm_diagnostics.csv')

            resolution = [dict(confidence=c, n_isotropic=len(null),
                               minimum_pvalue=int(self.s['plus_one_pvalues'])/(len(null)+int(self.s['plus_one_pvalues'])),
                               first_holm_alpha=(1-c)/len(self.names),
                               expected_null_tail_count=len(null)*(1-c)/len(self.names)) for c in tables]
            
            save_table(resolution, out / 'resolution.csv')

            for r in resolution:
                if r['minimum_pvalue'] > r['first_holm_alpha'] or r['expected_null_tail_count'] < self.s['min_tail_count']:
                    LOG.warning('%s: limited isotropic tail resolution: %s', label, r)

            LOG.info('%s Holm diagnostics:\n%s', label, pd.concat(tables).to_string(index=False))

        if job['kind'] == 'holm':
            return
        
        self.limits(job, plan, tables, null)

    def evaluate_bank(self, job, plan, bank, bank_index, mc, tables, null, previous):
        """Yield one result at a time, sharing score predictions across confidences."""
        out, data, retry = (plan[k] for k in ('out', 'data', 'retry'))
        maximum = job['kind'] == 'maximum'
        scores_dir = out / 'scores'
        prefix = f'bank{bank_index}_mc{mc}'
        retry_keys = retry['keys'] if retry else None
        context = dict(gmf=bank['gmf'], turbulence_seed=bank['turbulence_seed'],
                       source_id=bank['source_id'], mc_seed=mc)
        
        generator = None
        cache = {0: null[:, bank['source_id']]}

        def scores(n):
            nonlocal generator

            if n in cache:
                return cache[n]
            
            path = scores_dir / f'{prefix}_n{n}.npy'

            if generator is None:
                generator = self.generator(data, job['n_source'], mc, bank['source'],
                                           bank['gmf'], bank['turbulence_seed'])
                
            generator.sampler = repeat((n, self.n - n))
            start = perf_counter()
            cache[n] = self.predict(generator, job['n_source'], path, bank['source_id'])

            append_record(out / 'score_cache_log.jsonl', dict(**context, n_source=n,
                          n_maps=len(cache[n]), file=str(path), seconds=perf_counter()-start))
            
            return cache[n]

        for confidence in job['confidences']:
            result_key = limit_key(dict(**context, confidence=confidence))
            if retry_keys is not None and result_key not in retry_keys:
                continue
            test = None if maximum else tables[confidence].loc[bank['source_id']]
            q = 1-confidence if maximum else 1-float(test.critical_alpha)
            row = dict(**bank, mc_seed=mc, confidence=confidence, quantile=q,
                       spectrum_scenario=str(data.spectrum_scenario), status='missing_sample',
                       n_source=np.nan, f_source=np.nan, trace_nonmonotone=False,
                       observed_score=float(self.observed[bank['source_id']]), expected_tail_count=np.nan)
            
            if not maximum:
                row.update(pvalue=float(test.pvalue), reject=bool(test.reject),
                           holm_divisor=int(test.holm_divisor))
                
            key = (bank['gmf'], bank['source_id'], mc, confidence)
            prior = previous.get(key) if job['adaptive'] else None
            row['hint_turbulence_seed'] = prior[0] if prior else None

            if bank['available'] and (maximum or test.reject):
                def record(point):
                    append_record(out / 'search_traces.jsonl', dict(**context, confidence=confidence, **point))

                result = search(lambda n: row['observed_score'] - np.quantile(scores(n), q),
                                self.n, job['fraction_min'], job['fraction_max'],
                                hint=prior[1] if prior else None, initial=job.get('initial_upper'),
                                factor=job['warm_factor'], margin=job['warm_margin'],
                                expansion=job['expansion_factor'], record=record)
                
                row.update(result)

                if maximum:
                    row['status'] = {'zero_bound': 'no_crossing_at_zero',
                                     'above_upper_bound': 'no_crossing_up_to_cap'}.get(row['status'], row['status'])
                    
                    if row['status'] == 'no_crossing_at_zero':
                        row.update(n_source=np.nan, f_source=np.nan)

                if row['status'] in {'ok', 'zero_bound'}:
                    previous[key] = (bank['turbulence_seed'], row['f_source'])
                    values = scores(int(row['n_source']))
                    row.update(simulated_quantile=float(np.quantile(values, q)), n_scores=len(values),
                               expected_tail_count=len(values)*min(q, 1-q))
                    
                    if row['expected_tail_count'] < self.s['min_tail_count']:
                        LOG.warning('Few expected tail samples: %s, %s', context, row['expected_tail_count'])

                if row['trace_nonmonotone']:
                    LOG.warning('Nonmonotone search trace: %s, confidence=%s', context, confidence)

            elif bank['available']:
                row.update(status='not_significant', n_source=0, f_source=0.0)

            yield row

    def limits(self, job, plan, tables, null):
        """Checkpoint fresh results or replace only the planned retry rows."""
        out, banks, retry = (plan[k] for k in ('out', 'banks', 'retry'))
        (out / 'scores').mkdir()
        rows = [dict(row) for row in retry['rows']] if retry else []
        previous, retried = {}, []
        tables = {c: t.set_index('source_id') for c, t in tables.items()}
        if retry:
            save_table(rows, out / 'limits.csv')

        for bank_index, bank in enumerate(banks.to_dict('records')):
            for mc in job['mc_seeds']:
                for row in self.evaluate_bank(job, plan, bank, bank_index, mc, tables, null, previous):
                    if retry:
                        index = retry['row_indices'][limit_key(row)]
                        row['retry_previous_status'] = rows[index]['status']
                        rows[index] = row
                        retried.append(row)
                        save_table(retried, out / 'retried_limits.csv')
                    else:
                        rows.append(row)
                    save_table(rows, out / 'limits.csv')
                    LOG.info('%s %s confidence=%s: %s, fraction=%s', out.name, limit_key(row),
                             row['confidence'], row['status'], row['f_source'])

        save_table(summarize(pd.DataFrame(rows), self.s['interval_coverages'], job['kind'] == 'maximum'),
                   out / 'seed_summary.csv')


def discover_model(run_name):
    """Require an unambiguous full model in a repository results run."""
    if not run_name or Path(run_name).name != run_name or run_name in {'.', '..'}:
        raise ValueError('model_run must be a folder name inside the repository results directory')
    directory = ROOT / 'results' / run_name
    models = sorted(p for p in directory.glob('*.h5')
                    if p.is_file() and not p.name.endswith('.weights.h5'))
    if not models:
        raise FileNotFoundError(f'No full .h5 model found in {directory}')
    if len(models) != 1:
        raise ValueError(f'Expected exactly one full .h5 model in {directory}; found {len(models)}')
    return str(models[0])


def prepare_retry(settings):
    """Read and validate each retry once; keep tables out of saved settings."""

    directory = Path(settings['retry_failed_bounds_from']).expanduser()
    directory = (ROOT / directory).resolve()
    old = OmegaConf.to_container(OmegaConf.load(directory / 'settings.yaml'), resolve=True)
    if old.get('observed_preprocessing') != settings['observed_preprocessing']:
        raise ValueError('Retry requires matching observed preprocessing; start a fresh run for legacy scores')

    if (settings['model_run'] != old['model_run'] or
            Path(settings['model_path']).name != Path(old['model_path']).name):
        raise ValueError('Retry must use the same model_run and model filename')

    for key in ('n_isotropic', 'isotropic_seed', 'plus_one_pvalues',
                'source_sample_suffix', 'simulation_batch_size', 'prediction_batch_size'):
        if settings[key] != old[key]:
            raise ValueError(f'Retry must preserve {key}; use a fresh run to change the experiment')

    if Path(settings['observed_path']).name != Path(old['observed_path']).name:
        raise ValueError('Retry must use the same observed catalog')

    for name in ('observed_scores.npy', 'observed_scores.csv',
                 'observed_features.npy', 'observed_events.csv'):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)

    config = load_model_config(settings)
    n = int(config.data.Neecr)

    selected, plans = {}, {}

    for label, job in settings['procedures'].items():
        if job['kind'] == 'holm':
            continue

        source = directory / label

        if not (source / 'limits.csv').is_file():
            continue

        original = read_limits(source / 'limits.csv')
        candidates = retry_candidates(original, job)

        if candidates.empty:
            continue

        prior = old['procedures'][label]

        for key in ('kind', 'n_source', 'spectrum_scenario'):
            if job.get(key) != prior.get(key):
                raise ValueError(f'{label}: retry must preserve {key}')

        # Compare unresolved data subtrees: they may reference the training YAML.
        data = procedure_data(config, job)
        old_data = OmegaConf.to_container(OmegaConf.load(source / 'generator_config.yaml'), resolve=False)
        new_data = OmegaConf.to_container(data, resolve=False)
        for subtree in (old_data, new_data):
            subtree.pop('data_dir', None)  # Permit moving the run to another machine.
        if old_data != new_data:
            raise ValueError(f'{label}: retry requires the original generator configuration')

        rows = original.to_dict('records')
        row_indices = {limit_key(row): i for i, row in enumerate(rows)}
        if len(row_indices) != len(rows):
            raise ValueError('Duplicate result keys in retry input')

        for row in candidates.to_dict('records'):
            if row['status'] == 'below_lower_bound':
                expanded = math.ceil(n*job['fraction_min']) < math.ceil(n*prior['fraction_min'])
            else:
                expanded = math.floor(n*job['fraction_max']) > math.floor(n*prior['fraction_max'])

            if not expanded:
                raise ValueError(f'{label}: expand the failed search bound by at least one event')

        reference = json.loads((source / 'isotropic_scores.json').read_text())
        if reference['spectrum'] != str(data.spectrum_scenario):
            raise ValueError(f'{label}: saved isotropic spectrum does not match retry settings')
        null_path = directory / Path(reference['path']).name
        if not null_path.is_file():
            raise FileNotFoundError(null_path)

        diagnostics = None
        if job['kind'] == 'minimum':
            diagnostics = pd.read_csv(source / 'holm_diagnostics.csv')
            needed = set(candidates.confidence)

            if not needed.issubset(set(diagnostics.confidence)):
                raise ValueError(f'{label}: missing saved Holm confidence levels')

        selected[label] = dict(job, retry_from=str(source))
        plans[label] = dict(directory=source, rows=rows, row_indices=row_indices,
                            candidates=candidates, keys={limit_key(row) for row in candidates.to_dict('records')},
                            null_path=null_path, holm=diagnostics)

    if not selected:
        raise ValueError('No search-bound failures match the enabled procedures and selectors')

    settings['retry_failed_bounds_from'] = str(directory)
    settings['procedures'] = selected
    return plans


def prepare_settings(config):
    settings = OmegaConf.to_container(config, resolve=True)
    settings['model_path'] = discover_model(settings['model_run'])
    settings['observed_preprocessing'] = OBSERVED_PREPROCESSING

    for key in ('observed_path', 'data_dir', 'result_dir'):
        value = Path(settings[key]).expanduser()
        settings[key] = str((ROOT / value).resolve())

    for key in ('simulation_batch_size', 'prediction_batch_size', 'n_isotropic'):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    
    if not settings['interval_coverages'] or any(not 0 < c < 1 for c in settings['interval_coverages']):
        raise ValueError('interval_coverages must be nonempty and in (0, 1)')
    jobs = {}

    for name, overrides in settings['procedures'].items():
        if not overrides.get('enabled', False):
            continue

        if not name or Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Procedure names must be simple directory names')
        
        job = dict(settings['procedure_defaults'], **overrides)

        if job['kind'] not in {'holm', 'minimum', 'maximum'}:
            raise ValueError(f'{name}: unknown kind')
        
        if not job['confidences'] or any(not 0 < c < 1 for c in job['confidences']):
            raise ValueError(f'{name}: confidences must lie in (0, 1)')
        
        job['confidences'] = list(dict.fromkeys(job['confidences']))

        if job['kind'] != 'holm':
            if type(job['n_source']) is not int or job['n_source'] <= 0:
                raise ValueError(f'{name}: n_source (number of simulated maps) must be a positive integer')
            if not job['mc_seeds']:
                raise ValueError(f'{name}: mc_seeds must not be empty')
            job['mc_seeds'] = list(dict.fromkeys(job['mc_seeds']))
            if not 0 <= job['fraction_min'] < job['fraction_max'] <= 1:
                raise ValueError(f'{name}: invalid fraction interval')
            if not math.isfinite(job['expansion_factor']) or job['expansion_factor'] <= 1:
                raise ValueError(f'{name}: expansion_factor must be finite and greater than 1')
            for key in ('turbulence_seeds', 'sources', 'magnetic_fields'):
                if job.get(key) is not None and (not isinstance(job[key], list) or not job[key]):
                    raise ValueError(f'{name}: {key} must be null or a nonempty list')
                
        jobs[name] = job

    if not jobs:
        raise ValueError('Enable at least one procedure')
    
    settings['procedures'] = jobs
    return settings


@hydra.main(version_base=None, config_path='../config', config_name='point_flux_constraints')
def main(config: DictConfig):
    sys.path.insert(0, str(ROOT))

    settings = prepare_settings(config)
    retries = prepare_retry(settings) if settings.get('retry_failed_bounds_from') else {}

    stamp = settings['run_stamp'] or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')

    if Path(stamp).name != stamp or stamp in {'.', '..'}:
        raise ValueError('run_stamp must be a simple directory name')
    
    out = Path(settings['result_dir']) / stamp
    out.mkdir(parents=True)  # Refuse to overwrite any existing run.
    settings['run_stamp'] = stamp

    redirect_output(out / 'run.log')
    OmegaConf.save(OmegaConf.create(settings), out / 'settings.yaml')

    LOG.info('Results: %s', out)

    check, code = settings['check_only'], 1
    try:
        analysis = Analysis(settings, out)
        failed = []
        plans = {}
        for name, job in settings['procedures'].items():
            try:
                plans[name] = analysis.prepare_procedure(name, job, retries.get(name))
            except Exception:
                LOG.exception('Procedure %s input validation failed', name)
                failed.append(name)

        if not check and plans:
            analysis.load_model()

        for name, plan in plans.items():
            try:
                if not check:
                    analysis.run(settings['procedures'][name], plan)
                (out / name / 'COMPLETE').write_text('input paths checked\n' if check else 'completed\n')
            except Exception:
                LOG.exception('Procedure %s failed; keeping checkpoints and continuing other procedures', name)
                failed.append(name)

        if failed:
            raise RuntimeError(f'Failed procedures: {failed}')
        code = 0

    except KeyboardInterrupt:
        code = 130
        raise
    finally:
        (out / 'status.json').write_text(json.dumps(dict(exit_code=code, check_only=check)))


if __name__ == '__main__':
    main()

