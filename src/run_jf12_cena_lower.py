"""Resume the fixed-grid Centaurus A lower-limit precision experiment."""

import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import binom


ROOT = Path(__file__).resolve().parents[1]
WEEKLY = ROOT / "results/weekly-validation"
OUT = WEEKLY / "jf12-cena-lower-unattended"
REFERENCE = ROOT / "results/kstt-jf-auger-sc1-emin32/20261123T075012.377619Z"
HOLM = WEEKLY / "full.Q7UYzM/holm/seed-67108864"
PREVIOUS = WEEKLY / "jf12-precision/precision-jf-cena-lower/grid-001"
REPORT = OUT / "report.md"
COUNTS = (17, 18, 20, 21, 22)
STREAMS = {"a": 0, "b": 1}
BLOCK_SIZE = 200_000
Q = 0.9943125
EVENTS = 2635
DURATION = 2 * 86400
MANIFEST = OUT / "manifest.json"
STOP = False


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def dump(path, data):
    atomic(path, json.dumps(data, indent=2) + "\n")


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_for(stream, block):
    return 67108871 + STREAMS[stream] + 2 * (block - 1)


def attempt_path(parent):
    parent.mkdir(parents=True, exist_ok=True)
    previous = sorted({path.stem for path in parent.glob("attempt-*")})
    number = int(previous[-1].split("-")[1]) + 1 if previous else 1
    return parent / f"attempt-{number:06}"


def relative(path):
    return str(path.relative_to(ROOT))


def launch(parent, seed, deadline, lock, gpu=None):
    attempt = attempt_path(parent)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    remaining = max(1, math.ceil(deadline - time.time()))
    command = [
        "timeout", "--kill-after=10s", f"{remaining}s",
        sys.executable, "-B", str(ROOT / "src/validate_flux_crossings.py"),
        "--reference", str(REFERENCE), "--holm-run", str(HOLM),
        "--mode", "minimum", "--target", "jf:CenA", "--turbulence-seed", "97842539",
        "--counts", *map(str, COUNTS), "--n-source", str(BLOCK_SIZE),
        "--mc-seed", str(seed), "--out", str(attempt),
    ]
    if gpu is None:
        command.append("--check-only")
    print(utc(time.time()), "launch", relative(attempt), "GPU", gpu, "seed", seed, flush=True)
    with attempt.with_suffix(".log").open("x") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
            start_new_session=True, pass_fds=(lock.fileno(),),
        )
    dump(attempt.with_suffix(".json"), {
        "started": time.time(), "pid": process.pid, "gpu": gpu, "seed": seed,
    })
    return process, attempt


def wait(jobs, deadline):
    pending = dict(jobs)
    terminated = None
    while pending:
        if STOP or time.time() >= deadline:
            if terminated is None:
                terminated = time.monotonic()
                sig = signal.SIGTERM
            else:
                sig = signal.SIGKILL if time.monotonic() - terminated >= 10 else None
            if sig is not None:
                for process, _ in pending.values():
                    try:
                        os.killpg(process.pid, sig)
                    except ProcessLookupError:
                        pass
        for key, (process, attempt) in list(pending.items()):
            code = process.poll()
            if code is None:
                continue
            metadata = attempt.with_suffix(".json")
            data = json.loads(metadata.read_text())
            dump(metadata, dict(data, finished=time.time(), returncode=code))
            print(utc(time.time()), relative(attempt), "exit", code, flush=True)
            del pending[key]
        if pending:
            time.sleep(2)


def audit(attempt, seed, holm_scores):
    settings = OmegaConf.load(attempt / "settings.yaml")
    require(list(settings.counts) == list(COUNTS) and list(settings.mc_seeds) == [seed]
            and settings.n_source == BLOCK_SIZE and not settings.check_only
            and settings.isotropic_seed == 67108864 and settings.jit_compile is False
            and Path(settings.reference) == REFERENCE and Path(settings.holm_run) == HOLM,
            f"{attempt}: settings mismatch")
    log = (attempt / "run.log").read_text()
    require("TensorFlow 2.22.0; GPUs: [PhysicalDevice" in log and "Keras jit_compile: False" in log,
            f"{attempt}: missing GPU or runtime evidence")
    require(np.array_equal(np.load(attempt / "observed_features.npy"),
                           np.load(HOLM / "observed_features.npy")), f"{attempt}: features differ")
    worker_scores = np.load(attempt / "observed_scores.npy")
    require(worker_scores.shape == holm_scores.shape
            and np.allclose(worker_scores, holm_scores, atol=1e-6, rtol=1e-5),
            f"{attempt}: observed scores differ")
    observed_csv, = [row for row in rows(attempt / "observed_scores.csv") if row["source"] == "CenA"]
    current_observed = float(worker_scores[int(observed_csv["source_id"])])
    require(near(float(observed_csv["score"]), current_observed), f"{attempt}: observed CSV mismatch")
    points = rows(attempt / "grid_points.csv")
    require([int(row["n_source"]) for row in points] == list(COUNTS), f"{attempt}: incorrect CSV grid")
    raw, = attempt.glob(f"*/mc{seed}")
    batches = [json.loads(line) for line in (raw / "batches.jsonl").read_text().splitlines()]
    results = {}
    for count, row in zip(COUNTS, points):
        filename = f"n{count}.npy"
        require(any(batch == {"file": filename, "completed": BLOCK_SIZE, "total": BLOCK_SIZE}
                    for batch in batches), f"{raw}: missing final batch for {filename}")
        scores = np.load(raw / filename)
        require(scores.shape == (BLOCK_SIZE,) and np.isfinite(scores).all(), f"{raw / filename}: invalid scores")
        q_score = float(np.quantile(scores, Q))
        worker_observed = float(row["observed_score"])
        require(int(row["mc_seed"]) == seed and int(row["n_scores"]) == BLOCK_SIZE
                and row["source"] == "CenA" and row["seed_role"] == "other"
                and row["turbulence_seed"] == "97842539" and row["spectrum_scenario"] == "auger_scenario1"
                and row["reject"] == "True" and near(float(row["quantile"]), Q)
                and near(worker_observed, current_observed)
                and near(float(row["simulated_quantile"]), q_score)
                and near(float(row["distance"]), worker_observed - q_score),
                f"{attempt}: CSV mismatch at {count}")
        results[count] = raw / filename
    summary, = rows(attempt / "grid_summary.csv")
    bracket, status = crossing([float(row["distance"]) for row in points])
    require(summary["status"] == status and int(summary["n_grid_points"]) == len(COUNTS)
            and int(summary["mc_seed"]) == seed, f"{attempt}: grid summary mismatch")
    if bracket:
        require(near(float(summary["bracket_low"]), bracket[0] / EVENTS)
                and near(float(summary["bracket_high"]), bracket[1] / EVENTS),
                f"{attempt}: grid summary interval mismatch")
    return results


def near(value, expected):
    return math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)


def crossing(distances):
    pairs = list(zip(distances, distances[1:]))
    down = [(a, b) for a, b, (x, y) in zip(COUNTS, COUNTS[1:], pairs) if x > 0 >= y]
    if any(x <= 0 < y for x, y in pairs) or len(down) > 1:
        return None, "nonmonotone_crossing"
    return (down[0], "bracketed") if down else (None, "no_crossing_in_grid")


def completed(parent):
    return sorted(path.parent for path in parent.glob("attempt-*/COMPLETE")
                  if (path.parent / "settings.yaml").is_file())


def stage(block, arrays, observed):
    k = block.bit_length()
    n = block * BLOCK_SIZE
    alpha = 0.05 / (20 * k * (k + 1))
    directory = OUT / f"stage-{k:03}"
    directory.mkdir(exist_ok=True)
    records, brackets = [], {}
    for stream in STREAMS:
        distances = []
        seeds = [seed_for(stream, j) for j in range(1, block + 1)]
        for count in COUNTS:
            scores = np.concatenate([arrays[stream][j][count] for j in range(1, block + 1)])
            require(scores.size == n, f"{stream}/{count}: incorrect pooled size")
            quantile = float(np.quantile(scores, Q))
            distance = observed - quantile
            distances.append(distance)
            # Compare in float64 to preserve the archived threshold for float32 score arrays.
            scores = scores.astype(np.float64, copy=False)
            below = int(np.count_nonzero(scores < observed))
            at_or_below = int(np.count_nonzero(scores <= observed))
            positive_p = float(binom.sf(below - 1, n, Q))
            negative_p = float(binom.cdf(at_or_below, n, Q))
            sign = "+" if distance > 0 and positive_p <= alpha else (
                "-" if distance < 0 and negative_p <= alpha else "")
            records.append(dict(stage=k, stream=stream, gpu=STREAMS[stream], n_source=count,
                                fraction=count / EVENTS, n_scores=n, mc_seeds=" ".join(map(str, seeds)),
                                q=Q, observed_score=observed, simulated_quantile=quantile, distance=distance,
                                below=below, at_or_below=at_or_below, positive_p=positive_p,
                                negative_p=negative_p, alpha=alpha, confirmed_sign=sign))
        brackets[stream], _ = crossing(distances)
    reproduced = brackets["a"] is not None and brackets["a"] == brackets["b"]
    status = "Reproduced" if reproduced else "Preliminary"
    unresolved = [f'{r["stream"].upper()}/{r["n_source"]}' for r in records if not r["confirmed_sign"]]
    for row in records:
        row["status"] = status
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    csv_path = directory / "grid.csv"
    atomic(csv_path, buffer.getvalue())
    written = rows(csv_path)
    require(len(written) == len(records)
            and all(actual == {key: str(value) for key, value in expected.items()}
                    for actual, expected in zip(written, records)), "Stage CSV round trip failed")
    plot(directory, records, n, alpha)
    result = dict(stage=k, maps_per_node=n, maps_total=2 * len(COUNTS) * n, status=status,
                  brackets=brackets, unresolved=unresolved, stop=reproduced and not unresolved,
                  directory=relative(directory))
    dump(directory / "summary.json", result)
    return result


def plot(directory, records, n, alpha):
    fig, (trace, diagnostic) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for stream, color in zip(STREAMS, ("tab:blue", "tab:orange")):
        selected = [row for row in records if row["stream"] == stream]
        trace.plot(COUNTS, [row["distance"] for row in selected], color=color, marker="o",
                   label=f"Stream {stream.upper()}")
        unresolved = [row for row in selected if not row["confirmed_sign"]]
        trace.scatter([row["n_source"] for row in unresolved], [row["distance"] for row in unresolved],
                      facecolors="white", edgecolors=color, zorder=3)
        node, = [row for row in selected if row["n_source"] == 20]
        diagnostic.scatter(("D > 0", "D < 0"),
                           [max(node[key], 1e-300) for key in ("positive_p", "negative_p")],
                           color=color, marker="o" if stream == "a" else "x")
    trace.axhline(0, color="black", linewidth=1)
    trace.set(xticks=COUNTS, xlabel="Events from Centaurus A", ylabel="D",
              title=f"{n:,} maps per node and stream")
    trace.legend()
    diagnostic.axhline(alpha, color="black", linewidth=1, linestyle="--", label="Stage threshold")
    diagnostic.set(yscale="log", ylabel="One-sided p-value", title="Node 20")
    diagnostic.legend()
    path = directory / "diagnostics.png"
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    require(plt.imread(temporary).shape[1] == 1650, "Invalid stage plot")
    temporary.replace(path)


def interval(pair):
    if pair is None:
        return "no unambiguous crossing"
    a, b = pair
    return f"{a}–{b} ({100*a/EVENTS:.3f}–{100*b/EVENTS:.3f} %)"


def save_report(manifest, state):
    manifest["state"] = state
    dump(MANIFEST, manifest)
    attempts = [json.loads(path.read_text()) for path in OUT.glob("stream-*/block-*/attempt-*.json")]
    gpu_seconds = sum(max(0, item.get("finished", time.time()) - item["started"])
                      for item in attempts if "finished" in item)
    lines = [
        "# Centaurus A — JF12/S1 lower bound", "",
        f"Start {utc(manifest['started'])}. Deadline {utc(manifest['deadline'])}.",
        f"Status — {state}.",
        f"Finished attempts took {gpu_seconds / 3600:.2f} GPU hours in total, including retries.",
        "", "Uses turbulence realization 97842539, 2635 observed events at E >= 32 EeV, "
        "the stored GCN weights, and the saved Holm calibration. The event grid is 17, 18, 20, 21, 22.", "",
    ]
    if not manifest["stages"]:
        lines.extend(["The first formal stage awaits both streams.", ""])
    for result in manifest["stages"]:
        directory = Path(result["directory"]).name
        data = rows(ROOT / result["directory"] / "grid.csv")
        node = ", ".join(f'{r["stream"].upper()} {float(r["distance"]):+.8f}'
                         for r in data if r["n_source"] == "20")
        unresolved = ", ".join(result["unresolved"]) or "none"
        lines.extend([
            f"## Stage {result['stage']}", "",
            f"{result['maps_per_node']:,} maps per node and stream, {result['maps_total']:,} maps total.",
            f"Status under the bracket-overlap criterion — {result['status']}. "
            f"Stream A — {interval(result['brackets']['a'])}. Stream B — {interval(result['brackets']['b'])}.",
            f"D at 20 events — {node}. Unconfirmed signs — {unresolved}.",
            f"[CSV]({directory}/grid.csv) · [Plot]({directory}/diagnostics.png) · [Summary]({directory}/summary.json)", "",
        ])
    lines.append(f"[Manifest and seed assignments]({MANIFEST.name})")
    atomic(REPORT, "\n".join(lines) + "\n")


def run(lock):
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
    else:
        started = time.time()
        manifest = dict(started=started, deadline=started + DURATION, blocks={}, stages=[])
        save_report(manifest, "preparation")
    deadline = manifest["deadline"]
    if manifest["stages"] and manifest["stages"][-1]["stop"]:
        save_report(manifest, "Reproduced, all signs confirmed")
        return
    if time.time() >= deadline:
        save_report(manifest, "two-day deadline reached")
        return
    preflight = OUT / "preflight"
    if not completed(preflight):
        job = launch(preflight, seed_for("a", 1), deadline, lock)
        wait({"preflight": job}, deadline)
        require(job[0].returncode == 0 and completed(preflight), "Input preflight failed")
    observed_row, = [row for row in rows(HOLM / "observed_scores.csv") if row["source"] == "CenA"]
    holm_scores = np.load(HOLM / "observed_scores.npy")
    observed = float(holm_scores[int(observed_row["source_id"])])
    require(near(observed, float(observed_row["score"])), "Holm observed CSV differs from its saved array")
    manifest["observed_score"] = observed
    manifest["quantile"] = Q
    manifest["counts"] = list(COUNTS)
    manifest["block_size"] = BLOCK_SIZE
    arrays = {stream: {} for stream in STREAMS}
    reserved = {67108864, 67108866, 67108869, 67108870}
    block = 1
    while not STOP and time.time() < deadline:
        entry = manifest["blocks"].setdefault(str(block), {})
        prior = {item["seed"] for key, pair in manifest["blocks"].items() if key != str(block)
                 for item in pair.values()}
        for stream, gpu in STREAMS.items():
            seed = seed_for(stream, block)
            require(seed not in reserved | prior and seed < 2**32, f"Duplicate or invalid seed {seed}")
            entry.setdefault(stream, dict(seed=seed, gpu=gpu))
            require(entry[stream]["seed"] == seed and entry[stream]["gpu"] == gpu, "Manifest assignment changed")
        save_report(manifest, f"block {block}")
        parents = {stream: OUT / f"stream-{stream}" / f"block-{block:06}" for stream in STREAMS}
        while True:
            missing = {}
            for stream, parent in parents.items():
                if block in arrays[stream]:
                    continue
                seed = entry[stream]["seed"]
                for attempt in completed(parent):
                    try:
                        arrays[stream][block] = audit(attempt, seed, holm_scores)
                    except (ValueError, OSError) as error:
                        print("Audit failed:", error, flush=True)
                        continue
                    entry[stream]["completed"] = relative(attempt)
                    break
                if block not in arrays[stream]:
                    missing[stream] = parent
            save_report(manifest, f"block {block}")
            if not missing or STOP or time.time() >= deadline:
                break
            jobs = {}
            try:
                for stream, parent in missing.items():
                    jobs[stream] = launch(parent, entry[stream]["seed"], deadline, lock, STREAMS[stream])
            finally:
                wait(jobs, deadline)
            if any(process.returncode for process, _ in jobs.values()) and not STOP and time.time() < deadline:
                time.sleep(15)
        if missing:
            break
        if block & (block - 1) == 0:
            k = block.bit_length()
            if len(manifest["stages"]) < k:
                manifest["stages"].append(stage(block, {
                    stream: {j: {count: np.load(path, mmap_mode="r") for count, path in points.items()}
                             for j, points in blocks.items()}
                    for stream, blocks in arrays.items()
                }, observed))
            result = manifest["stages"][k - 1]
            save_report(manifest, result["status"])
            print(utc(time.time()), result, flush=True)
            if result["stop"]:
                save_report(manifest, "Reproduced, all signs confirmed")
                return
        block += 1
    save_report(manifest, "interrupted" if STOP else "two-day deadline reached")


def request_stop(_signal, _frame):
    global STOP
    STOP = True


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with (OUT / "orchestrator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("An orchestrator or inference worker holds the lock")
        run(lock)
