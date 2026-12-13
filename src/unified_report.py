"""Build and independently audit the one-sided results from saved predictions."""
import argparse
import csv
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from unified_limits import (ROOT, OUT, GRID, ALPHA, M, H, atomic, read, require,
                            score, session, digest, prepare)

TESTS = {f'{tail}_{method}': a for tail in ('lower','upper')
         for method,a in [('ind',ALPHA),('bonf',ALPHA/6)]}



def csvfile(directory,name,rows):
    path = directory/name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    with path.open() as f:
        return list(csv.DictReader(f))


def counts(x,t):
    return int(np.count_nonzero(x>=t)), int(np.count_nonzero(x<=t))


def point(b,n,r,files,seeds,t):
    valid = [p for p in files if p.exists()]
    ok = len(valid)==len(files)
    x = np.concatenate([score(p,M if n else 50000)[:,b['source_id']] for p in valid]) if valid else np.array([])
    p = dict(key=b['key'],n=n,percent=100*n/2635,repeat=r,observed=t,
             files=';'.join(str(f.relative_to(ROOT)) for f in files),
             seeds=';'.join(map(str,seeds)),maps=len(x),status='ok' if ok else 'incomplete')
    for tail,k in zip(('lower','upper'),counts(x,t)):
        p['hits_'+tail] = k if ok else ''
        p['p_'+tail] = (1+k)/(1+len(x)) if ok else ''
    for test,a in TESTS.items():
        p[test] = int(p['p_'+test.split('_')[0]]>a) if ok else ''
    return p


def boundary(bits,lower):
    accepted = [n for n,v in zip(GRID,bits) if v==1]
    changes = [(a,b) for a,b,x,y in zip(GRID,GRID[1:],bits,bits[1:]) if x!='' and y!='' and x!=y]
    returns = [(a,b) for a,b in changes if bits[GRID.index(a)]==int(lower)]
    edge = other = width = pct = ''
    if '' in bits and bits[0 if lower else -1]!=1:
        status = 'incomplete'
    elif not accepted:
        status = 'empty'
    else:
        status = 'ok'
        edge = min(accepted) if lower else max(accepted)
        pct = 100*edge/2635
        if edge != (0 if lower else 2635):
            other = GRID[GRID.index(edge)+(-1 if lower else 1)]
            width = 100*abs(edge-other)/2635
    return dict(status=status,n=edge,percent=pct,excluded=other,resolution_pp=width,
                accepted=json.dumps(accepted),changes=json.dumps(changes),returns=json.dumps(returns))


def format_edge(b):
    if b['status']!='ok':
        return {'incomplete':'incomplete','empty':'∅'}[b['status']]
    s = f"{b['percent']:.3f}"
    if b['excluded']!='':
        s += f" ({b['n']}/{b['excluded']}, Δ{b['resolution_pp']:.3f})"
    return s+(' ↩' if b['returns']!='[]' else '')


def draw(block,path):
    fig,axes = plt.subplots(3,2,figsize=(13,11),layout='constrained')
    for ax,(b,series) in zip(axes.flat,block):
        for tail,color,marker in [('lower','tab:blue','o'),('upper','tab:orange','s')]:
            for r,pts in series.items():
                main = r=='pool'
                ax.plot([p['percent'] for p in pts],[p['p_'+tail] or np.nan for p in pts],
                        color=color,marker=marker,ms=4 if main else 2,alpha=1 if main else .4,
                        lw=1.2 if main else .8,ls={'pool':'-','1':':','2':'-.'}[r],
                        label=tail+' '+r)
        for a,c,label in [(ALPHA,'black','2σ'),(ALPHA/6,'purple','Bonferroni')]:
            ax.axhline(a,color=c,ls='--',lw=1,label=label)
        ax.set(xscale='symlog',yscale='log',ylim=(1e-5,1.3),xlim=(-.04,110),
               title=b['source'],xlabel='Source fraction (%)',ylabel='One-sided p')
        ax.set_xticks([0,0.5,1,2,5,10,25,50,100],['0','.5','1','2','5','10','25','50','100'])
        ax.grid(alpha=.2)
    fig.suptitle(path.stem)
    axes.flat[0].legend(fontsize=7,ncol=2)
    fig.savefig(path,dpi=130)
    plt.close(fig)
    with Image.open(path) as img:
        img.load()
        require(img.width>1000 and np.std(np.asarray(img.convert('L')))>10,path)


def overview(points,limits,directory):
    """Show the entire acceptance set, including gaps between accepted nodes."""
    table = {(p['key'],int(p['n'])):p for p in points if p['repeat'] in ('pool','shared')}
    labels = [f"{'JF12' if row['gmf']=='jf' else 'KST24'} S{row['scenario'][-1]}  "
              f"{row['turbulence_seed']}  {row['source']}" for row in limits]
    fig,axes = plt.subplots(1,4,figsize=(17,12),layout='constrained')
    for i,(ax,test) in enumerate(zip(axes,TESTS)):
        matrix = [[int(table[row['key'],n][test] or '-1') for n in GRID] for row in limits]
        colors = ['#e5a431','#eff2f5','#16649b' if i<2 else '#b84810']
        ax.imshow(matrix,cmap=matplotlib.colors.ListedColormap(colors),vmin=-1,vmax=1,
                  aspect='auto',interpolation='nearest')
        ax.set_title(['Lower · 2σ','Lower · Bonferroni','Upper · 2σ','Upper · Bonferroni'][i])
        ax.set_xticks(range(len(GRID)),GRID,rotation=90)
        ax.set_yticks(range(len(labels)),labels if not i else [])
        ax.set_xlabel('Events from the source')
        ax.set_xticks(np.arange(.5,18),minor=True)
        ax.set_yticks(np.arange(.5,35),minor=True)
        ax.grid(which='minor',color='white',lw=.8)
        ax.tick_params(which='minor',length=0)
        for y in range(6,36,6):
            ax.axhline(y-.5,color='#48515e',lw=1.3)
    fig.suptitle('Retained grid points by test\n'
                 'Blue and red: retained; gray: rejected; yellow: missing',fontsize=15)
    path = directory/'overview.png'
    fig.savefig(path,dpi=140)
    plt.close(fig)
    return path


def audit(m,points,limits,status,replay):
    # Reopen files from CSV and use sorted insertion ranks for both inclusive tails.
    _,stop,end = session()
    start = end-43200
    require(start <= status['gpu_finished'] < stop and (replay or time.time() < end), 'deadline')
    require(len(points)==36*55 and len(limits)==36,'CSV size')
    table = {(p['key'],int(p['n']),p['repeat']):p for p in points}
    require(len(table)==len(points),'duplicate points')
    logs = OUT/'attempts.jsonl'
    attempts = [json.loads(line) for line in logs.read_text().splitlines()] if logs.exists() else []
    completed = {a['file']:a for a in attempts if a['event']=='done'}
    seeds,seen = set(),set()
    obs = np.load(H/'observed_scores.npy')
    for b,row in zip(m['banks'],limits):
        key = b['key']
        require(key==row['key'],key)
        t = float(obs[b['source_id']])
        for r in ['pool','1','2']:
            allowed = {k:[] for k in TESTS}
            gaps = []
            for n in GRID:
                p = table[key,n,r if n else 'shared']
                files = [ROOT/x for x in p['files'].split(';')]
                expected = [OUT/key/f'n{n}_r{i}.npy' for i in (['1','2'] if r=='pool' else [r])]
                require(files==(expected if n else [Path(m['nulls'][b['scenario']])]),files)
                size = left = right = 0
                for f,seed in zip(files,map(int,p['seeds'].split(';')),strict=True):
                    if n:
                        require(seed==b['seeds'][f.stem],seed)
                        seeds.add(seed)
                    if not f.exists():
                        continue
                    if n and f not in seen:
                        done = completed[str(f.relative_to(OUT))]
                        require(done['seed']==seed and done['sha256']==digest(f)
                                and start <= done['time'] <= status['gpu_finished']
                                and (replay or start <= f.stat().st_mtime <= done['time'])
                                and (OUT/f"gpu{done['gpu']}.log").is_file(),f)
                        seen.add(f)
                    arr = np.load(f)
                    require(arr.shape==((3000 if n else 50000),7) and np.isfinite(arr).all(),f)
                    x = np.sort(arr[:,b['source_id']].astype(float))
                    left += len(x)-int(x.searchsorted(t,'left'))
                    right += int(x.searchsorted(t,'right'))
                    size += len(x)
                ok = size==(50000 if not n else 3000*len(files))
                require(int(p['maps'])==size and (p['status']=='ok')==ok and float(p['observed'])==t,p)
                if not ok:
                    gaps.append(n)
                    require(all(p[k]=='' for k in TESTS),p)
                    continue
                for tail,k in [('lower',left),('upper',right)]:
                    val = (k+1)/(size+1)
                    require(int(p['hits_'+tail])==k and float(p['p_'+tail])==val,p)
                    for method,div in [('ind',1),('bonf',6)]:
                        test = tail+'_'+method
                        accept = val*div > (1-math.erf(math.sqrt(2)))/2
                        require(int(p[test])==accept,p)
                        if accept:
                            allowed[test].append(n)
            for test,nodes in allowed.items():
                pre = ('' if r=='pool' else 'r'+r+'_')+test+'_'
                ordered = GRID if test.startswith('lower') else GRID[::-1]
                state = 'incomplete' if gaps and ordered[0] not in nodes else 'empty' if not nodes else 'ok'
                require(row[pre+'status']==state and json.loads(row[pre+'accepted'])==nodes,pre)
                pos = next((i for i,n in enumerate(ordered) if n in nodes),None) if state=='ok' else None
                require(row[pre+'n']==('' if pos is None else str(ordered[pos])) and
                        row[pre+'excluded']==(str(ordered[pos-1]) if pos else ''),pre)
                if pos is not None:
                    require(float(row[pre+'percent'])==100*ordered[pos]/2635,pre)
                if pos:
                    require(float(row[pre+'resolution_pp'])==100*abs(ordered[pos]-ordered[pos-1])/2635,pre)
    require(len(seeds)==1296 and len(seen)==len(completed),'seeds or completions')
    return dict(arrays=len(seen),maps=len(seen)*3000,seeds=len(seeds),points=len(points),
                rows=len(limits),time=time.time(),attempts=len(attempts))


def archived_manifest():
    manifest = read(OUT/'manifest.json')
    require(manifest['grid']==GRID and manifest['maps']==M and len(manifest['banks'])==36,
            'incompatible archived grid')
    require(manifest['observed']==np.load(H/'observed_scores.npy').tolist(), 'observed scores')
    for scenario,original in manifest['nulls'].items():
        path = H/Path(original).name
        require(digest(path)==manifest['sha256'][original], path)
        manifest['nulls'][scenario] = str(path)
    return manifest


def export_tex(directory,limits):
    names = {'NGC4941':'NGC~4941','NGC5643':'NGC~5643','CircinusGalaxy':'Circinus Galaxy',
             'CenA':'Centaurus~A','FornaxA':'Fornax~A','M87':'M87'}
    lines = [r'\begin{tabular}{lrrrr}',
             r'Candidate & Lower ind. & Lower Bonf. & Upper ind. & Upper Bonf. \\ \hline']
    group = None
    for row in limits:
        current = row['gmf'], row['scenario'], row['turbulence_seed']
        if current != group:
            group = current
            field = {'jf':'JF12','kstt':'KST24'}[group[0]]
            lines.append(r'\hline \multicolumn{5}{l}{'+f'{field}/S{group[1][-1]}, {group[2]}'+r'} \\')
        cells = [names[row['source']]]
        for test in TESTS:
            prefix = test+'_'
            status = row[prefix+'status']
            cell = f"{float(row[prefix+'percent']):.2f}" if status == 'ok' else (
                r'$\emptyset$' if status == 'empty' else 'Incomplete')
            mark = ('*' if row[prefix+'sensitive']=='1' else '') + (
                r'\dagger' if row[prefix+'returns']!='[]' else '')
            cells.append(cell + (r'\textsuperscript{$'+mark+'$}' if mark else ''))
        lines.append(' & '.join(cells)+r' \\')
    lines.append(r'\end{tabular}')
    atomic(directory/'limits-table.tex','\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Rebuild from the immutable archived run')
    parser.add_argument('--out', type=Path, help='New destination for replay outputs')
    args = parser.parse_args()
    if args.replay != (args.out is not None):
        parser.error('--replay and --out must be used together')
    if args.replay:
        m = archived_manifest()
        directory = args.out.resolve()
        directory.mkdir(parents=True)
    else:
        m = prepare()
        directory = OUT
    status = read(OUT/'status.json')
    points,limits,block,lines,plots,missing,notes = [],[],[],[],[],[],[]
    for b in m['banks']:
        key = b['key']
        t = m['observed'][b['source_id']]
        zero = point(b,0,'shared',[Path(m['nulls'][b['scenario']])],[67108864],t)
        points.append(zero)
        row = {k:b[k] for k in ['key','source','gmf','scenario','turbulence_seed','seed_role']}
        series,results = {},{}
        for r in ['pool','1','2']:
            pts = [zero]
            for n in GRID[1:]:
                ids = [f'n{n}_r{i}' for i in ('12' if r=='pool' else r)]
                p = point(b,n,r,[OUT/key/(i+'.npy') for i in ids],[b['seeds'][i] for i in ids],t)
                pts.append(p)
                points.append(p)
            series[r] = pts
            gaps = [p['n'] for p in pts if p['status']!='ok']
            row['missing_'+r] = json.dumps(gaps)
            if gaps and r!='pool':
                missing.append(f"- {key}, R{r} — {gaps}")
            for test in TESTS:
                result = boundary([p[test] for p in pts],test.startswith('lower'))
                results[test,r] = result
                prefix = ('' if r=='pool' else 'r'+r+'_')+test+'_'
                row.update({prefix+k:v for k,v in result.items()})
        cells = [b['source'],{'jf':'JF12','kstt':'KST24'}[b['gmf']]+'/S'+b['scenario'][-1],b['turbulence_seed']]
        for test in TESTS:
            a,c = [results[test,r] for r in '12']
            different = (a['status'],a['n'])!=(c['status'],c['n'])
            row[test+'_sensitive'] = int(different)
            cell = format_edge(results[test,'pool'])
            if different:
                cell += ' *'
                notes.append(f"- {key}, {test} — R1 {format_edge(a)}, R2 {format_edge(c)}")
            cells.append(cell)
        lines.append('| '+' | '.join(cells)+' |')
        limits.append(row)
        block.append((b,series))
        if len(block)==6:
            path = directory/(key.rsplit('_',1)[0]+'.png')
            draw(block,path)
            plots.append(path)
            block = []
    points = csvfile(directory,'grid_points.csv',points)
    limits = csvfile(directory,'limits.csv',limits)
    stats = audit(m,points,limits,status,args.replay)
    if args.replay:
        for name in ('grid_points.csv','limits.csv'):
            require((directory/name).read_bytes()==(OUT/name).read_bytes(), f'archived CSV differs: {name}')
    export_tex(directory,limits)
    plots.insert(0,overview(points,limits,directory))
    links = lambda p: f'[{p.name}]({os.path.relpath(p, directory)})'
    artifacts = [OUT/x for x in ['manifest.json','grid_points.csv','limits.csv','run.log',
                                 'processes.jsonl','gpu0.log','gpu1.log','attempts.jsonl','forecast.json','status.json']]
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    finished = datetime.fromtimestamp(status['gpu_finished'],timezone.utc).isoformat(timespec='seconds')
    report = f"""# One-sided source-fraction bounds

Run start: {m['session']['start']}. Deadline: {m['session']['deadline']}.
GPU work ended: {finished}. Audit: {stamp}.
Verified {stats['arrays']} of 1296 arrays and {stats['maps']:,} of 3,888,000 maps.
GPU status: {status['reason']}.

The source fraction is 100 n / 2635 percent for events at or above 32 EeV.
The count grid is {GRID}. Positive nodes pool two 3000-map replicates.
The zero node uses 50,000 stored isotropic maps per scenario.

All candidates are tested without Holm selection. The lower and upper tests
count scores at or above and at or below the observed score, respectively.
Rejection occurs when (k+1)/(M+1) <= alpha. The individual one-sided threshold
is {ALPHA:.10f}; the six-candidate Bonferroni threshold is {ALPHA/6:.10f}.
The two directions are separate one-sided tests.

The table gives the lowest retained node for a lower bound and the highest
retained node for an upper bound. Parentheses give the retained and neighboring
excluded counts and grid resolution in percentage points. The empty-set symbol
means every node was excluded. An arrow marks a return across the threshold.
An asterisk marks differing replicate endpoints. No tests are performed between
grid points.

| Source | Field and spectrum | Turbulence seed | Lower individual | Lower Bonferroni | Upper individual | Upper Bonferroni |
|---|---|---|---:|---:|---:|---:|
""" + '\n'.join(lines)
    if not missing:
        empty = sum(r[k+'_status']=='empty' for r in limits for k in TESTS)
        report += f"\n\n{144-empty} numerical endpoints, {empty} empty sets, and {len(notes)} replicate disagreements.\n"
    report += '\n\n## Replicate disagreements\n\n' + ('\n'.join(notes) or 'None.')
    if missing:
        report += '\n\n## Missing replicate nodes\n\n' + '\n'.join(missing)
    report += '\n\n## Audit and plots\n\n'
    report += ' · '.join(links(p) for p in artifacts+plots+[directory/'limits-table.tex'] if p.exists())+'\n'
    atomic(directory/'audit.json',dict(stats,sha256={p.name:digest(p) for p in plots+[directory/'grid_points.csv',directory/'limits.csv']}))
    atomic(directory/'report.md',report)
    print(stats)


if __name__=='__main__':
    main()
