from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import queue
import subprocess
import sys
import threading
import time
import numpy as np


def stream_process(command, *, cwd, env, log_path, messages, label, timeout=None):
    log = Path(log_path).open('w', encoding='utf-8', buffering=1) if log_path else None
    expired = threading.Event()
    try:
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', bufsize=1) as process:
            def kill_on_timeout():
                if process.poll() is None:
                    expired.set()
                    process.kill()
            timer = threading.Timer(timeout, kill_on_timeout) if timeout else None
            if timer:
                timer.daemon = True
                timer.start()
            try:
                for line in process.stdout:
                    if log:
                        log.write(line)
                    if messages is not None and line.strip():
                        messages.put((label, line.rstrip('\r\n')))
                returncode = process.wait()
            finally:
                if timer:
                    timer.cancel()
                if process.poll() is None:
                    process.kill()
                    process.wait()
    finally:
        if log:
            log.close()
    return returncode, expired.is_set()


def run_streaming_jobs(jobs, worker, *, max_workers, live_output=True,
                       show_progress=True, description='Поиск', unit='задача'):
    messages = queue.Queue() if live_output else None
    progress = None
    if show_progress:
        from tqdm.auto import tqdm
        progress = tqdm(total=len(jobs), desc=description, unit=unit)
    results = {}
    first_error = None
    def drain():
        if messages is None:
            return
        while True:
            try:
                label, line = messages.get_nowait()
            except queue.Empty:
                break
            print(f'[{label}] {line}', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            pending = {pool.submit(worker, job, messages): i for i, job in enumerate(jobs)}
            while pending:
                drain()
                for future, i in list(pending.items()):
                    if not future.done():
                        continue
                    del pending[future]
                    try:
                        results[i] = future.result()
                    except Exception as exc:
                        first_error = first_error or exc
                        print(f'Ошибка задачи {i}: {exc}', flush=True)
                    if progress:
                        progress.update(1)
                if pending:
                    time.sleep(.1)
            drain()
    finally:
        if progress:
            progress.close()
    if first_error:
        raise first_error
    return [results[i] for i in range(len(jobs))]


def _run_one(job, messages):
    folder = Path(job['job_dir']).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'job.json'
    path.write_text(json.dumps(job, ensure_ascii=False,
                              default=lambda a: a.tolist() if isinstance(a, np.ndarray) else int(a)), encoding='utf-8')
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[name] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-u', '-m', 'parallel.swarm_worker', str(path)]
    logging = job.get('logging', {})
    label = f"Робот {job['robot_id']}"
    code, expired = stream_process(command, cwd=root, env=env,
                                   log_path=folder/'worker.log' if logging.get('save_logs', True) else None,
                                   messages=messages, label=label,
                                   timeout=job['search'].get('timeout_seconds', 300))
    if expired or code:
        reason = 'timeout' if expired else f'код возврата {code}'
        raise RuntimeError(f"{label}: {reason}; папка {folder}")
    return json.loads((folder/'result.json').read_text(encoding='utf-8'))


def run_swarm_jobs(jobs, max_workers=1, live_output=True, show_progress=True, save_logs=True):
    for job in jobs:
        job['logging'] = dict(save_logs=save_logs)
    rows = run_streaming_jobs(jobs, _run_one, max_workers=max_workers, live_output=live_output,
                              show_progress=show_progress, description='Роботы', unit='робот')
    return sorted(rows, key=lambda row: row['robot_index'])


def run_parallel_swarm_samples(
    train_local, sample_ids, internal_trial_params, external_trial_params, *,
    n_trials=1, max_workers=1, robot_workers=2,
    output_dir='experiment_results/parallel_swarm', project_root='.',
    run_tedeous=True, tedeous_params=None, forecast_points=21,
    angle_model='linear', live_output=True, show_progress=True, save_logs=True,
    seed=42, timeout_seconds=300, verbose_epde=True, diagnostic=False,
    separate_coordinates=False, evaluation_savgol=None, run_numerical_checks=True,
    project_geometry=False,
):
    from parallel.swarm_api import run_parallel_swarm_samples as run
    return run(
        train_local, sample_ids, internal_trial_params, external_trial_params,
        n_trials=n_trials, max_workers=max_workers, robot_workers=robot_workers,
        output_dir=output_dir, project_root=project_root, run_tedeous=run_tedeous,
        tedeous_params=tedeous_params, forecast_points=forecast_points,
        angle_model=angle_model, live_output=live_output, show_progress=show_progress,
        save_logs=save_logs, seed=seed, timeout_seconds=timeout_seconds,
        verbose_epde=verbose_epde, diagnostic=diagnostic,
        separate_coordinates=separate_coordinates, evaluation_savgol=evaluation_savgol,
        run_numerical_checks=run_numerical_checks, project_geometry=project_geometry,
    )


def load_parallel_swarm_results(sample_ids, *, output_dir='experiment_results/parallel_swarm'):
    from parallel.swarm_api import load_parallel_swarm_results as load
    return load(sample_ids, output_dir=output_dir)

run_parallel_samples = run_parallel_swarm_samples
load_parallel_results = load_parallel_swarm_results
