"""Fixed-grid inference. Run 'check' before 'launch'. All times are UTC."""
import fcntl
import hashlib
import json
import lzma
import math
import os
from datetime import datetime, timedelta, timezone
from itertools import repeat
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
import traceback

import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'results/weekly-validation'
OUT = Path(os.environ.get('AUGER_UNIFIED_OUT', BASE / 'unified-limits-12h')).resolve()
H = BASE / 'full.Q7UYzM/holm/seed-67108864'
GRID = [0, 5, 12, 17, 18, 22, 28, 38, 65, 90, 105, 120, 170, 205, 263, 395, 659, 1260, 2635]
NAMES = 'NGC4941 NGC5643 CircinusGalaxy CenA FornaxA M87'.split()
M = 3000
ALPHA = math.erfc(2 / math.sqrt(2)) / 2
SCRIPT = [sys.executable, '-Bu', str(Path(__file__).resolve())]


def read(path):
    return json.loads(path.read_text())


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def log(path, **data):
    with (OUT / path).open('a') as f:
        print(json.dumps(dict(time=time.time(), **data)), file=f)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(value, what):
    if not value:
        raise ValueError(what)


def session():
    s = read(OUT / 'session.json')
    start, stop, end = [datetime.fromisoformat(s[k]).timestamp() for k in ('start','gpu_end','deadline')]
    require(end-start == 43200 and end-stop == 2700, 'deadline')
    return s, stop, end


def score(path, size):
    x = np.load(path, allow_pickle=False)
    require(x.shape == (size, 7) and np.isfinite(x).all(), path)
    return x


def prepare():
    from validate_flux_crossings import completed_settings
    from point_flux_constraints import Analysis, procedure_data, OBSERVED_PREPROCESSING, discover_model
    import pandas as pd
    s = completed_settings(H)
    for key, directory in [('observed_path', ROOT/'data'), ('data_dir', ROOT/'data')]:
        s[key] = str(directory / Path(s[key]).name) if key == 'observed_path' else str(directory)
    model = Path(discover_model(s['model_run']))
    require(s['observed_preprocessing'] == OBSERVED_PREPROCESSING and s['plus_one_pvalues']
            and s['n_isotropic'] == 50000 and s['isotropic_seed'] == 67108864
            and s['model_run'] == 'kstt-jf-auger-sc1-emin32'
            and model.name == Path(s['model_path']).name, 'archive settings')
    s['model_path'] = str(model)
    a = Analysis(s, OUT)
    require(a.names == NAMES and a.n == 2635 and a.config.data.Emin == 32
            and a.config.data.EminData is None and a.features.shape == (1,2635,4), 'model')
    require(a.events.to_csv(index=False) == (H/'observed_events.csv').read_text()
            and np.array_equal(a.features, np.load(H/'observed_features.npy')), 'observations')
    obs = np.load(H/'observed_scores.npy')
    tab = pd.read_csv(H/'observed_scores.csv', float_precision='round_trip')
    require(list(tab.source) == NAMES and list(tab.source_id) == list(range(1,7))
            and obs.shape == (7,) and np.isfinite(obs).all()
            and np.array_equal(obs[1:], tab.score), 'observed order or scores')
    files = [Path(s['observed_path']), Path(s['model_path']), Path(s['model_path']+'.yaml'),
             ROOT/'src/point_flux_constraints.py', ROOT/'ml_cr_aniso/src/generators/base.py',
             ROOT/'ml_cr_aniso/src/generators/utils.py', Path(__file__).resolve(),
             *H.glob('observed_*'), H/'settings.yaml', H/'status.json']
    banks, nulls = [], {}
    for i, label in enumerate(['holm','holm_scenario2'], 1):
        d = H/label
        sc = f'auger_scenario{i}'
        job = s['procedures'][label]
        info = read(d/'isotropic_scores.json')
        path = H/Path(info['path']).name
        data = procedure_data(a.config, job)
        generator_config = OmegaConf.load(d/'generator_config.yaml')
        generator_config.data_dir = data.data_dir
        require((d/'COMPLETE').is_file() and job['kind']=='holm' and
                sc == info['spectrum'] == data.spectrum_scenario
                and OmegaConf.to_container(data, resolve=False) ==
                OmegaConf.to_container(generator_config, resolve=False), label)
        null = score(path, 50000)
        diag = pd.read_csv(d/'holm_diagnostics.csv')
        for j, name in enumerate(NAMES,1):
            rows = diag[(diag.source_id==j) & (diag.source==name)]
            require(len(rows)>0 and (rows.null_exceedances == (null[:,j]>=obs[j]).sum()).all(), name)
        nulls[sc] = str(path)
        iso = Path(data.data_dir)/'ISO/model_spectra'/sc/'iso1.0'
        flux = np.loadtxt(iso)
        require(flux.shape[1] in (57,74) and np.isfinite(flux).all() and (flux[:,0]>0).all(), iso)
        files.extend([iso,path,d/'isotropic_scores.json',d/'generator_config.yaml',d/'holm_diagnostics.csv'])
        fields = ['jf','kstt'] if i==1 else ['kstt']
        plan = dict(magnetic_fields=fields,turbulence_seeds=['87654321','97842539'])
        for b in a.inventory(plan,data).to_dict('records'):
            p = Path(b['sample_path'])
            with lzma.open(p,'rt') as f:
                header = f.readline().strip()
                x = np.loadtxt(f)
            expected = (f"# source={b['source']}, gmf={b['gmf']}, scenario={sc}, "
                        f"turbulent_seed={b['turbulence_seed']}")
            require(header==expected, (p,header))
            x = x[x[:,5]>0]
            require(len(x)>=1318 and x.shape[1]==8 and np.isfinite(x).all()
                    and (x[:,6]>0).all() and (abs(x[:,0])<=90).all(), p)
            files.append(p)
            key = f"{b['gmf']}_S{i}_{b['turbulence_seed']}_{b['source']}"
            seeds = {f'n{n}_r{r}': 120000000+100*len(banks)+2*k+r
                     for k,n in enumerate(GRID[1:]) for r in (1,2)}
            banks.append(dict(b,key=key,scenario=sc,seeds=seeds,valid_events=len(x)))
    require(len(banks)==36 and len(set(nulls.values()))==2, 'inventory')
    manifest = dict(session=session()[0],grid=GRID,maps=M,alpha_ind=ALPHA,alpha_bonf=ALPHA/6,
                    observed=obs.tolist(),names=NAMES,banks=banks,nulls=nulls,
                    archive_settings=s,probe_seeds=[119999998,119999999],
                    sha256={str(p):digest(p) for p in files})
    target = OUT/'manifest.json'
    if target.exists():
        require(read(target)==manifest, 'manifest changed')
    else:
        atomic(target,manifest)
    print('Verified',len(files),'inputs and',len(banks),'banks. Manifest',digest(target))
    return manifest


def generator(a,b):
    from point_flux_constraints import procedure_data
    data = procedure_data(a.config, dict(spectrum_scenario=b['scenario']))
    g = a.generator(data,M,1,b['source'],b['gmf'],b['turbulence_seed'])
    require(g._BaseGenerator__args.spectrum_scenario == b['scenario'] and
            len(g.variants)==1 and len(g.variants[0][0][0])==b['valid_events']
            and g.deterministic and g.batch_size==250, b['key'])
    return g


def worker(gpu, run):
    import tensorflow as tf
    from point_flux_constraints import Analysis
    require(len(tf.config.list_physical_devices('GPU'))==1, 'CUDA')
    m = read(OUT/'manifest.json')
    _, stop, _ = session()
    trial = OUT/run
    trial.mkdir()
    a = Analysis(m['archive_settings'], trial)
    a.load_model()
    np.testing.assert_allclose(a.observed,m['observed'],atol=1e-6,rtol=1e-5)
    require('GPU:0' in tf.matmul(tf.ones((2,2)),tf.ones((2,2))).device, 'GPU placement')
    probe = generator(a,m['banks'][24*gpu])
    probe.seed = m['probe_seeds'][gpu]
    probe.sampler = repeat((90,2545))
    a.predict(probe,32,trial/'warmup.npy')
    start = time.time()
    a.predict(probe,250,trial/'probe.npy')
    dt = time.time()-start
    atomic(trial/'ready.json',dict(seconds=dt,maps=250,gpu=gpu,observed=a.observed.tolist()))
    while not (OUT/run.split('_')[0]/'go').exists():
        if time.time() >= stop-180:
            return
        time.sleep(1)
    estimate = dt*12
    for cycle in range(3):
        failed = False
        for b in m['banks']:
            dest = OUT/b['key']
            dest.mkdir(exist_ok=True)
            with (dest/'lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                g = None
                for task,seed in b['seeds'].items():
                    path = dest/(task+'.npy')
                    if path.exists():
                        score(path,M)
                        continue
                    if time.time()+max(100,2*estimate)+45 >= stop:
                        return
                    n = int(task.split('_')[0][1:])
                    record = dict(run=run,gpu=gpu,file=str(path.relative_to(OUT)),seed=seed)
                    log('attempts.jsonl',event='start',**record)
                    print('start', record)
                    start = time.time()
                    try:
                        if g is None:
                            g = generator(a,b)
                        g.seed = seed
                        g.sampler = repeat((n,2635-n))
                        a.predict(g,M,path)
                        score(path,M)
                        dt = time.time()-start
                        estimate = max(dt,0.95*estimate)
                        log('attempts.jsonl',event='done',seconds=dt,sha256=digest(path),**record)
                        print('done',record,dt)
                    except Exception:
                        traceback.print_exc()
                        log('attempts.jsonl',event='error',error=traceback.format_exc(),**record)
                        failed = True
                        break
        if not failed:
            return
    raise RuntimeError('worker retries exhausted')


def devices():
    result = sp.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu',
                              '--format=csv,noheader,nounits'],text=True,timeout=15)
    apps = sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                            '--format=csv,noheader'],text=True,timeout=15)
    print(result,apps)
    cards = {}
    for line in result.splitlines():
        index,uid,name,used,util = map(str.strip,line.split(','))
        if index in ('0','1'):
            require(int(used)<1024 and int(util)<10 and uid not in apps, line)
            cards[int(index)] = uid
    require(set(cards)=={0,1},'both GPUs required')
    return cards


def stop_groups(processes):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for p in processes:
            if p.poll() is None:
                try:
                    os.killpg(p.pid,sig)
                except ProcessLookupError:
                    pass
        for p in processes:
            try:
                p.wait(timeout=5)
            except sp.TimeoutExpired:
                pass


def missing(m):
    return sum(not (OUT/b['key']/(task+'.npy')).exists()
               for b in m['banks'] for task in b['seeds'])


def compute(m,stop):
    epoch = str(time.time_ns())
    base = OUT/epoch
    base.mkdir()
    children, trials, starts = {}, {}, [0,0]
    cards = None
    while cards is None and time.time()<stop-300:
        try:
            cards = devices()
        except (ValueError,sp.SubprocessError):
            traceback.print_exc()
            time.sleep(60)
    if not cards:
        return 'GPU unavailable'
    def spawn(i):
        starts[i] += 1
        run = f'{epoch}_gpu{i}_{starts[i]}'
        trials[i] = OUT/run/'ready.json'
        with (OUT/f'gpu{i}.log').open('a') as f:
            print(run,cards[i],file=f,flush=True)
            children[i] = sp.Popen(['timeout','-k','10s',f'{max(1,int(stop-time.time()-25))}s',*SCRIPT,'worker',str(i),run],start_new_session=True,
                                   stdout=f,stderr=sp.STDOUT,env=dict(os.environ,
                                   CUDA_VISIBLE_DEVICES=cards[i],TF_FORCE_GPU_ALLOW_GROWTH='true'))
        log('processes.jsonl',run=run,pid=children[i].pid,event='start')
    try:
        for i in cards:
            spawn(i)
        while children and time.time()<stop-35:
            for i,p in list(children.items()):
                code = p.poll()
                if code is None:
                    continue
                log('processes.jsonl',pid=p.pid,event='exit',code=code)
                del children[i]
                if code and starts[i]<5 and time.time()<stop-300:
                    spawn(i)
                elif not (base/'go').exists():
                    return 'GPU probe failed'
            if not (base/'go').exists() and all(p.exists() for p in trials.values()):
                rates = [250/read(p)['seconds'] for p in trials.values()]
                duration = missing(m)*M/sum(rates)
                forecast = dict(rates_per_second=rates,remaining_seconds=duration,
                                fits=time.time()+duration<stop,at=time.time(),epoch=epoch)
                print('forecast',forecast)
                atomic(OUT/'forecast.json',forecast)
                atomic(base/'go','start')
            time.sleep(3)
    finally:
        stop_groups(list(children.values()))
    return 'finished' if not missing(m) else 'incomplete, see GPU logs or time reserve'


def supervise():
    _,stop,end = session()
    def terminate(*_):
        raise InterruptedError('supervisor signal')
    signal.signal(signal.SIGTERM,terminate)
    try:
        m = prepare()
        reason = compute(m,stop)
    except BaseException as exc:
        traceback.print_exc()
        reason = repr(exc)
    atomic(OUT/'status.json',dict(reason=reason,gpu_finished=time.time()))
    print('GPU end',reason)
    if time.time()<end-60:
        sp.run([sys.executable,'-Bu',str(ROOT/'src/unified_report.py')],check=True)
    log('completion.jsonl',reason=reason)


def launch():
    _,stop,end = session()
    require(time.time()<stop-300,'too late')
    with (OUT/'lock').open('a') as lock, (OUT/'run.log').open('a') as f:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        env = dict(os.environ,MPLCONFIGDIR=str(OUT/'mpl'),MPLBACKEND='Agg',
                   PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_PATH=str(OUT/'cuda-cache'),
                   OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
        p = sp.Popen(['timeout','-k','15s',f'{int(end-time.time()-60)}s',*SCRIPT,'supervise'],
                     env=env,cwd=ROOT,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,
                     start_new_session=True,pass_fds=(lock.fileno(),))
        atomic(OUT/'watchdog.json',dict(pid=p.pid,start=time.time(),deadline=end))
        print('watchdog pid',p.pid,flush=True)
        sys.exit(p.wait())


def initialize():
    require(OUT.is_relative_to(ROOT), 'output must be inside the repository')
    OUT.mkdir(parents=True)
    start = datetime.now(timezone.utc).replace(microsecond=0)
    atomic(OUT/'session.json', dict(
        start=start.isoformat(), gpu_end=(start+timedelta(hours=11, minutes=15)).isoformat(),
        deadline=(start+timedelta(hours=12)).isoformat(),
    ))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'worker':
        worker(int(sys.argv[2]),sys.argv[3])
    else:
        {'init':initialize,'launch':launch,'supervise':supervise,'check':prepare}[mode]()
