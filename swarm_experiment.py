
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import platform
import importlib.metadata
import numpy as np
from scipy.signal import savgol_filter
from features.swarm_features import FeatureConfig, observed_tokens, propulsion, revolution_delays, revolution_times
from preprocessor.swarm_preprocessing import SwarmDataLoader, estimate_arena, fit_angle_models, angle_values
from solver.equation_selector import EquationSelector
from solver.swarm_solver import SwarmSystem, SolveSwarmEquations
from parallel.swarm_parallel import run_swarm_jobs


def default_config():
    return {
        'data_path': 'data/swarm/data_N=12_[N=[1,30]_PWM_20_ccw_cw_D_40cm_exp_1].MP4.pickle',
        'time_path': 'data/swarm/time_N=12_[N=[1,30]_PWM_20_ccw_cw_D_40cm_exp_1].MP4.pickle',
        'output_dir': 'experiment_results/swarm_smoke',
        'train_fraction': .6, 'validation_fraction': .2, 'num_segments': 6, 'segment_id': 5,
        'features': FeatureConfig().to_dict(),
        'arena': {'mode': 'manual', 'center': [0., 0.], 'radius': 19.0, 'unit': 'data_unit',
                  'calibration_note': 'Предварительные параметры по диапазону координат. Проверьте геометрию и диаметр 5.0 перед научным экспериментом.'},
        'scaling': {'enabled': False, 'scale': None},
        'search': {'trials': 1, 'epochs': 2, 'population_min': 4, 'population_max': 4,
                   'timeout_seconds': 300, 'terms': 5, 'window_length': 7, 'polyorder': 3, 'boundary': 3, 'include_time': False},
        'max_workers': 1, 'seed': 42,
        'run_tedeous': False,
        'tedeous': {'device': 'cpu', 'epochs': 100, 'neurons': 32, 'lr': .001},
        'forecast_points': 21,
        'angle_model': 'linear',
        'separate_coordinates': False,
        'run_numerical_checks': True,
        'project_geometry': False,
        'evaluation_savgol': {'window_length': 7, 'polyorder': 3},
    }


def prepare_experiment(config, recording=None):
    record = (SwarmDataLoader().load(config['data_path'], config['time_path'])
              if recording is None else recording)
    split = SwarmDataLoader.split(record, config['train_fraction'], config['validation_fraction'], config['num_segments'])
    features = FeatureConfig(**config['features'])
    a = config['arena']
    if a['mode'] == 'estimate_train':
        arena = estimate_arena(record, split['train'])
    elif a['mode'] == 'manual':
        arena = {'center': list(a['center']), 'radius': float(a['radius']),
                 'radius_kind': 'robot_centers', 'source': 'manual', 'unit': a.get('unit', 'data_unit')}
    else:
        raise ValueError('arena.mode: estimate_train или manual')
    if not np.isfinite([*arena['center'], arena['radius']]).all() or arena['radius'] <= 0:
        raise ValueError('Неверная арена')
    physical_arena = copy.deepcopy(arena)
    record, arena, features = SwarmDataLoader.scale(record, arena, features, **config['scaling'])
    segment = split['segments'][config['segment_id']]
    angle_model = config.get('angle_model', 'linear')
    if angle_model == 'linear':
        angles = fit_angle_models(record, segment)
    elif angle_model == 'measured':
        angles = [{'mode': 'measured'} for _ in record.robot_ids]
    else:
        raise ValueError("angle_model: 'linear' или 'measured'")
    history_steps = max(features.history_steps, features.angular_velocity_window or 0)
    indices = segment[segment >= history_steps]
    previous_turn = None
    if features.revolution_displacement and len(indices):
        if angle_model == 'measured':
            previous = revolution_times(record.time[indices], record.time, record.angles)
        else:
            delays = revolution_delays(np.array([model['omega'] for model in angles]))
            previous = record.time[indices, None] - delays
        valid = np.flatnonzero((previous >= record.time[0]-1e-9).all(axis=1))
        # Дифференцирование требует равномерной сетки, в том числе после разворотов.
        blocks = np.split(valid, np.flatnonzero(np.diff(valid) != 1)+1)
        block = max(blocks, key=len)
        indices, previous_turn = indices[block], previous[block]
    # Проверяем только окна методов, которые реально могут быть выбраны.
    search = config['search']
    def options(value):
        return value if isinstance(value, (list, tuple)) else [value]
    modes = options(search.get('smoothing_mode', 'external'))
    methods = options(search.get('derivative_method', 'auto'))
    smoothers = options(search.get('smoothing', 'savgol'))
    windows = [1]
    if ('savgol' in methods or ('auto' in methods and 'external' in modes)
            or ('external' in modes and 'savgol' in smoothers)):
        windows.extend(options(search['window_length']))
    if 'internal' in methods or ('auto' in methods and 'internal' in modes):
        windows.extend(options(search.get('poly_window', 7)))
    if len(indices) < max(windows) + 2:
        detail = ' с полным оборотом для каждого робота' if features.revolution_displacement else ''
        raise ValueError(f'Недостаточно последовательных обучающих кадров{detail} для выбранных окон')
    coefficients = drive = None
    if features.np_in:
        evaluation = config.get('evaluation_savgol', default_config()['evaluation_savgol'])
        coefficients = fit_propulsion(record, indices, angles, arena, features, evaluation)
        phase = training_angles(record, indices, angles)
        drive = np.stack(propulsion(phase, coefficients), axis=-1)
    tokens = observed_tokens(record, indices, arena, features, drive)
    window = features.angular_velocity_window
    if window is not None:
        if angle_model == 'linear':
            tokens['omega_mean'] = np.broadcast_to([model['omega'] for model in angles], (len(indices), len(angles)))
        else:
            tokens['omega_mean'] = (record.angles[indices] - record.angles[indices-window]) / (window*record.dt)
    if previous_turn is not None:
        previous_positions = np.stack([
            np.column_stack([np.interp(previous_turn[:, k], record.time, axis)
                             for axis in record.positions[:, k, :].T])
            for k in range(len(angles))
        ], axis=1)
        delta = record.positions[indices] - previous_positions
        tokens.update(rev_dx=delta[..., 0], rev_dy=delta[..., 1])
    return record, split, indices, angles, tokens, arena, features, physical_arena, coefficients


def training_angles(record, indices, models):
    if models[0].get('mode') == 'measured':
        return record.angles[indices]
    return np.column_stack([angle_values(model, record.time[indices]) for model in models])


def fit_propulsion(record, indices, angles, arena, features, evaluation):
    from dataclasses import replace
    window, degree = evaluation['window_length'], evaluation['polyorder']
    if (type(window) is not int or type(degree) is not int or window % 2 != 1
            or not 1 <= degree < window <= len(indices)):
        raise ValueError('np_in: проверьте окно и степень evaluation_savgol на train')
    target = savgol_filter(record.positions[indices], window, degree, deriv=1, delta=record.dt, axis=0)
    baseline = replace(features, np_in=False, velocity=False, velocity_windows=())
    tokens = observed_tokens(record, indices, arena, baseline)
    # Для угловой части — свои a,b на робота. Геометрия и свободный член общие.
    n = len(angles)
    shared = [name for name, enabled in (('push', features.contacts), ('wall', features.walls)) if enabled]
    A = np.zeros((len(indices), n, 2, 2*n + len(shared) + 2))
    phases = training_angles(record, indices, angles)
    for i, phase in enumerate(phases.T):
        c, s = np.cos(phase), np.sin(phase)
        A[:, i, 0, 2*i] = A[:, i, 1, 2*i+1] = c
        A[:, i, 0, 2*i+1], A[:, i, 1, 2*i] = -s, s
    for j, name in enumerate(shared, start=2*n):
        A[..., 0, j], A[..., 1, j] = tokens[f'{name}_x'], tokens[f'{name}_y']
    A[..., 0, -2] = A[..., 1, -1] = 1.
    half = window // 2
    design = A[half:-half].reshape(-1, A.shape[-1])
    coeff = np.linalg.lstsq(design, target[half:-half].ravel(), rcond=None)[0]
    return coeff[:2*n].reshape(n, 2)


def robot_samples(record, indices, angles, tokens):
    phases = training_angles(record, indices, angles)
    for k, rid in enumerate(record.robot_ids):
        t = record.time[indices]
        phi = phases[:, k]
        data = [t, record.positions[indices, k, 0], record.positions[indices, k, 1],
                phi, np.sin(phi), np.cos(phi)]
        yield k, int(rid), data, {name: value[:, k] for name, value in tokens.items()}


def diagnostic_equations(data, tokens):
    t, x, y, phi = data[:4]
    labels = ['sin_ang', 'cos_ang', *tokens, 'constant']
    A = np.column_stack([np.sin(phi), np.cos(phi), *tokens.values(), np.ones(len(t))])
    texts = []
    for var, pos in (('x', x), ('y', y)):
        target = np.gradient(pos, t, edge_order=2)
        coeff = np.linalg.lstsq(A, target, rcond=1e-8)[0]
        terms = [f'{c:.15g}' if label == 'constant' else f'{c:.15g} * {label}{{power: 1}}'
                 for c, label in zip(coeff, labels)]
        texts.append(' + '.join(terms) + f' = d{var}/dx0{{power: 1}}')
    return texts


def assemble_system(record, indices, angles, tokens, arena, features, rows, initial_index=None,
                    propulsion_coefficients=None, *, forecast_indices=None):
    selectors, candidates = [], []
    for k, rid, data, extra in robot_samples(record, indices, angles, tokens):
        selector = EquationSelector(data, extra_tokens=extra, angle_model=angles[k], boundary=1)
        solution = SimpleNamespace(vals=[SimpleNamespace(text_form=text) for text in rows[k]['equations']],
                                   obj_fun=np.array([]))
        candidate = selector.rank([solution])
        selectors.append(selector); candidates.append(candidate)
    j = int(indices[0] if initial_index is None else initial_index)
    start = 0 if features.revolution_displacement else max(0, j-features.history_steps)
    measured_angles = None
    if angles[0].get('mode') == 'measured':
        if initial_index is not None and forecast_indices is None:
            raise ValueError('Для прогноза по измеренному углу нужна сетка интервала')
        angle_indices = indices if forecast_indices is None else forecast_indices
        angle_start = 0 if features.revolution_displacement else max(0, j-(features.angular_velocity_window or 0))
        angle_slice = slice(angle_start, int(angle_indices[-1])+1)
        measured_angles = record.time[angle_slice], record.angles[angle_slice]
    elif initial_index is not None:
        for k, selector in enumerate(selectors):
            omega = angles[k]['omega']
            selector.set_angle_model(omega, record.angles[j, k] - omega * record.time[j])
    return SwarmSystem(selectors, candidates, arena, features, record.dt,
                       record.time[start:j+1], record.positions[start:j+1],
                       record.time[j], record.positions[j], record.robot_ids, propulsion_coefficients,
                       measured_angles=measured_angles)


def metrics(result, truth, arena, config):
    if not result['success']:
        return {'success': False, 'reason': result['reason']}
    p = result['positions']
    delta = p-truth
    d = np.linalg.norm(p[:, :, None]-p[:, None, :], axis=-1)
    pairs = d[:, np.triu_indices(p.shape[1], 1)[0], np.triu_indices(p.shape[1], 1)[1]]
    radius = np.linalg.norm(p-np.array(arena['center']), axis=-1)
    return {'success': True,
            'rmse': float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)))),
            'rmse_per_robot': np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=0)).tolist(),
            'outside_fraction': float(np.mean(radius > arena['radius'])),
            'minimum_pair_distance': float(pairs.min()) if pairs.size else None,
            'overlap_fraction': float(np.mean(pairs < config.robot_diameter)) if pairs.size else 0.}


def save_json(path, value):
    def default(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.generic): return obj.item()
        raise TypeError(type(obj).__name__)
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, default=default, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def run_experiment(config, diagnostic=False, recording=None):
    config = copy.deepcopy(config)
    measured = config.setdefault('angle_model', 'linear') == 'measured'
    evaluation = config.setdefault('evaluation_savgol', default_config()['evaluation_savgol'])
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    save_json(output/'config.json', config)
    (record, split, indices, angles, tokens, arena, features, original_arena,
     propulsion_coefficients) = prepare_experiment(config, recording)
    project_geometry = config.get('project_geometry', False)
    report = {'status': 'running', 'mode': 'diagnostic_ols_not_epde' if diagnostic else 'epde',
              'recording_id': record.recording_id, 'segment_id': config['segment_id'],
              'robot_ids': record.robot_ids.tolist(), 'dt': record.dt,
              'arena': arena, 'arena_before_scaling': original_arena, 'transform': record.transform,
              'features': features.to_dict(), 'angle_model': config['angle_model'], 'angle_models': angles,
              'velocity_intervals_seconds': [features.near_lag_steps*record.dt, features.far_lag_steps*record.dt],
              'velocity_windows_seconds': {name: [near*record.dt, far*record.dt]
                                           for name, near, far in features.lag_windows},
              'np_in_propulsion_coefficients_ab': (None if propulsion_coefficients is None
                                                  else propulsion_coefficients.tolist()),
              'project_geometry': project_geometry,
              'train_interval': record.time[indices[[0,-1]]].tolist(),
              'python': platform.python_version(), 'versions': {},
              'numerical_checks_enabled': bool(config.get('run_numerical_checks', True)),
              'separate_coordinates': bool(config.get('separate_coordinates', False)),
              'evaluation_savgol': evaluation,
              'evaluation_coordinate_scale': 'original_recording_units'}
    for package in ('numpy', 'scipy', 'sympy', 'torch', 'epde', 'TEDEouS', 'optuna'):
        try: report['versions'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: report['versions'][package] = 'not installed'
    save_json(output/'report.json', report)
    try:
        requested = config.get('forecast_points')
        if requested is not None and (not isinstance(requested, int) or requested < 3):
            raise ValueError('forecast_points: целое >=3 или None')
        forecast_ids = {}
        for name in ('validation', 'test'):
            ids = split[name] if requested is None else split[name][:requested]
            if len(ids) < 3:
                raise ValueError(f'{name}: нужно не менее трёх точек')
            forecast_ids[name] = ids

        reference_ids = {'train': indices, 'validation': split['validation'], 'test': split['test']}
        window = evaluation.get('window_length')
        degree = evaluation.get('polyorder')
        if (set(evaluation) != {'window_length', 'polyorder'}
                or type(window) is not int or type(degree) is not int
                or window % 2 != 1 or not 1 <= degree < window
                or window > min(len(ids) for ids in reference_ids.values())):
            raise ValueError('evaluation_savgol: 1 <= polyorder < нечётное window_length <= длины частей')
        smooth = {
            name: savgol_filter(record.positions[ids], **evaluation, axis=0)
            for name, ids in reference_ids.items()
        }
        scale = record.transform.get('scale', 1.)

        jobs, rows = [], []
        for k, rid, data, extra in robot_samples(record, indices, angles, tokens):
            job = {'recording_id': record.recording_id, 'segment_id': config['segment_id'],
                   'robot_index': k, 'robot_id': rid, 'data': data, 'tokens': extra,
                   'angle_model': angles[k], 'search': config['search'], 'dt': record.dt, 'seed': config['seed']+k,
                   'separate_coordinates': report['separate_coordinates'],
                   'evaluation_savgol': evaluation, 'scale': scale,
                   'job_dir': str((output/'jobs'/f'segment_{config["segment_id"]}_robot_{rid}').resolve())}
            jobs.append(job)
            if diagnostic:
                rows.append({key: job[key] for key in ('recording_id','segment_id','robot_index','robot_id','angle_model')})
                rows[-1]['equations'] = diagnostic_equations(data, extra)
        if not diagnostic:
            print(f'Начинается поиск: {len(jobs)} роботов, сегмент {config["segment_id"]}', flush=True)
            rows = run_swarm_jobs(jobs, config['max_workers'], **config.get('logging', {}))
        report['robots'] = rows
        save_json(output/'equations.json', rows)
        (output/'best_equations.txt').write_text('\n\n'.join(
            f"robot_id={row['robot_id']}\n"+'\n'.join(row['equations']) for row in rows), encoding='utf-8')
        system = assemble_system(record, indices, angles, tokens, arena, features, rows,
                                 propulsion_coefficients=propulsion_coefficients)

        def save_trajectory(prediction, name, ids, filename):
            truth = record.positions[ids]
            smooth_truth = smooth[name][:len(ids)]
            np.savez_compressed(output/filename, t=record.time[ids], robot_ids=record.robot_ids,
                                positions_true=truth, positions_true_savgol=smooth_truth,
                                positions_pred=prediction)
            values = {}
            if np.isfinite(prediction).all():
                for reference_name, reference in (('raw', truth), ('savgol', smooth_truth)):
                    squared_error = ((prediction - reference) * scale)**2
                    values[f'rmse_{reference_name}'] = float(np.sqrt(np.mean(squared_error.sum(axis=-1))))
                    values[f'rmse_{reference_name}_by_coordinate'] = dict(zip(
                        ('x', 'y'), np.sqrt(np.mean(squared_error, axis=(0, 1))).tolist()))
            return values

        def save_numerical(result, name, ids, filename):
            values = metrics(result, record.positions[ids], arena, features)
            values.update(nfev=result['nfev'], actual_points=len(ids), project_geometry=project_geometry,
                          actual_horizon_seconds=float(record.time[ids[-1]] - record.time[ids[0]]))
            if values['success']:
                values.update(save_trajectory(result['positions'], name, ids, filename))
            return values

        report['forecast_angle_models'] = {}
        for name, ids in forecast_ids.items():
            if measured:
                report['forecast_angle_models'][name] = [
                    {'mode': 'measured', 't0': float(record.time[ids[0]]),
                     't_end': float(record.time[ids[-1]])}
                    for _ in record.robot_ids
                ]
            else:
                report['forecast_angle_models'][name] = [
                    {'omega': angles[k]['omega'], 't0': float(record.time[ids[0]]),
                     'phi0': float(record.angles[ids[0], k])}
                    for k in range(len(record.robot_ids))
                ]

        value = system.rollout_euler(record.time[indices], project_geometry=project_geometry)
        report['euler_train'] = save_numerical(
            value, 'train', indices, 'euler_train_prediction.npz'
        )
        report['euler_train']['step_seconds'] = system.euler_step

        if report['numerical_checks_enabled']:
            result = system.rollout(record.time[indices], timeout=60, project_geometry=project_geometry)
            report['numerical_reconstruction'] = save_numerical(
                result, 'train', indices, 'reconstruction.npz'
            )
            report['numerical_forecasts'] = {}

        forecast_systems = {}
        for name, ids in forecast_ids.items():
            forecast_system = assemble_system(
                record, indices, angles, tokens, arena, features, rows, ids[0], propulsion_coefficients,
                forecast_indices=ids,
            )
            if measured and config['run_tedeous']:
                forecast_systems[name] = forecast_system
            initialization = ('observed_history_and_measured_angle_series' if measured
                              else 'observed_history_and_angle_at_forecast_start')
            value = forecast_system.rollout_euler(record.time[ids], project_geometry=project_geometry)
            key = f'euler_{name}'
            report[key] = save_numerical(value, name, ids, f'{key}_prediction.npz')
            report[key].update(
                step_seconds=forecast_system.euler_step,
                requested_points=requested,
                initialization=initialization,
            )

            if report['numerical_checks_enabled']:
                value = forecast_system.rollout(record.time[ids], timeout=60, project_geometry=project_geometry)
                report['numerical_forecasts'][name] = save_numerical(
                    value, name, ids, f'{name}_prediction.npz'
                )
                report['numerical_forecasts'][name]['initialization'] = initialization
        save_json(output/'report.json', report)

        def evaluate_tedeous(prediction, name, ids):
            filename = f'tedeous_{name}_prediction.npz'
            finite = bool(np.isfinite(prediction).all())
            result = {'prediction_finite': finite,
                      'evaluation_status': 'calculated' if finite else 'nonfinite_prediction',
                      'time_interval': record.time[ids[[0,-1]]].tolist(),
                      'actual_points': len(ids),
                      'actual_horizon_seconds': float(record.time[ids[-1]]-record.time[ids[0]])}
            if finite:
                values = metrics({'success': True, 'positions': prediction},
                                 record.positions[ids], arena, features)
                values.pop('success', None)
                result.update(values)
            else:
                result['reason'] = 'Сеть вернула NaN/Inf; конечная RMSE отсутствует'
            result.update(save_trajectory(prediction, name, ids, filename))
            return result

        if config['run_tedeous']:
            print(f'TEDEouS/train: {len(indices)} точек, epochs={config["tedeous"]["epochs"]}', flush=True)
            solver = SolveSwarmEquations(system, record.time[indices], seed=config['seed'], **config['tedeous'])
            model, _ = solver.solve()
            train_pred = solver.predict(model)
            report['tedeous_reconstruction'] = evaluate_tedeous(train_pred, 'train', indices)
            report['tedeous_diagnostics'] = {'train': solver.diagnostics(model)}
            protocol = ('solve_with_measured_angles' if measured else 'frozen_time_network_extrapolation')
            report['tedeous_model'] = {
                'trained_on': 'selected_train_segment',
                'initial_time': float(system.initial_time),
                'train_end_time': float(record.time[indices[-1]]),
                'duration': float(record.time[indices[-1]]-system.initial_time),
                'state_file': 'tedeous_train_network_state.pt',
                'prediction_protocol': protocol,
                'future_equation_residual_enforced': measured}
            import torch
            torch.save(model.net.state_dict(), output/'tedeous_train_network_state.pt')
            save_json(output/'report.json', report)

            report['tedeous_forecasts'] = {}
            for name, ids in forecast_ids.items():
                if measured:
                    print(f'TEDEouS/{name}: решение ДУ с измеренными углами', flush=True)
                    forecast_solver = SolveSwarmEquations(
                        forecast_systems[name], record.time[ids], seed=config['seed'], **config['tedeous']
                    )
                    forecast_model, _ = forecast_solver.solve()
                    prediction = forecast_solver.predict(forecast_model)
                    report['tedeous_diagnostics'][name] = forecast_solver.diagnostics(forecast_model)
                else:
                    print(f'TEDEouS/{name}: фиксированная train-сеть, без переобучения', flush=True)
                    prediction = solver.predict(model, times=record.time[ids], allow_extrapolation=True)
                value = evaluate_tedeous(prediction, name, ids)
                value.update(
                    protocol=protocol,
                    future_observations_used_as_inputs=measured,
                    initialization=('observed_history_and_measured_angle_series' if measured
                                    else 'original_train_initial_state_and_history'),
                    requested_points=requested,
                    lead_time_from_train_end_seconds=float(record.time[ids[0]]-record.time[indices[-1]]),
                    new_training=measured)
                report['tedeous_forecasts'][name] = value
                save_json(output/'report.json', report)
            print('TEDEouS/train:', report['tedeous_reconstruction'], flush=True)
            print('TEDEouS/forecasts:', report['tedeous_forecasts'], flush=True)
            
        report['status'] = 'completed'
        if config['run_tedeous']:
            values = [report['tedeous_reconstruction'], *report['tedeous_forecasts'].values()]
            report['tedeous_prediction_finite'] = all(v['prediction_finite'] for v in values)
        report['quality_note'] = (
            'Прогноз координат условный: измеренные углы заданы на всём горизонте. '
            'TEDEouS решает фиксированные ДУ отдельно на каждом интервале.'
            if measured else 'Оценивайте RMSE и train-невязку отдельно. '
            'Будущее — экстраполяция сети; выполнение уравнений там не обеспечено.'
        )
        save_json(output/'report.json', report)
        print('ИТОГ:', report['status'], flush=True)
        return report
    except Exception as exc:
        report.update(status='error', error=f'{type(exc).__name__}: {exc}')
        save_json(output/'report.json', report)
        raise
