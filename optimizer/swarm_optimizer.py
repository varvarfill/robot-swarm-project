import random
import numpy as np
import optuna
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from solver.equation_selector import EquationSelector
import json
from pathlib import Path


class SwarmOptunaOptimizer:
    def __init__(self, job):
        self.job = job
        self.study_ = None
        self.best_equations_ = None
        self._equations = {}

    @staticmethod
    def _integer(trial, name, value, step=1):
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(f'{name}: целое или [min,max]')
            return trial.suggest_int(name, int(value[0]), int(value[1]), step=step)
        return int(value)

    @staticmethod
    def _choice(trial, name, value):
        if isinstance(value, (list, tuple)):
            return trial.suggest_categorical(name, list(value))
        return value

    @staticmethod
    def _float(trial, name, value):
        if isinstance(value, (list, tuple)):
            return trial.suggest_float(name, float(value[0]), float(value[1]))
        return float(value)

    def prepare_trial_data(self, trial):
        config = self.job['search']
        data = [np.asarray(a, dtype=float).copy() for a in self.job['data']]
        mode = self._choice(trial, 'smoothing_mode', config.get('smoothing_mode', 'external'))
        smoothing = (self._choice(trial, 'smoothing', config.get('smoothing', 'savgol'))
                     if mode == 'external' else 'epde_gaussian')
        method = self._choice(trial, 'derivative_method', config.get('derivative_method', 'auto'))
        if method == 'auto':
            method = 'internal' if mode == 'internal' else 'savgol'
        meta = {'smoothing_mode': mode, 'smoothing': smoothing, 'derivative_method': method}
        boundary = int(config.get('boundary', 0))
        sg_window = sg_degree = None
        if smoothing == 'savgol' or method == 'savgol':
            sg_window = self._integer(trial, 'smooth_window', config['window_length'], step=2)
            sg_degree = self._integer(trial, 'smooth_polyorder', config['polyorder'])
            if not (sg_window % 2 == 1 and 1 <= sg_degree < sg_window <= len(data[0])):
                raise optuna.TrialPruned('Неверное окно/степень Savitzky-Golay')
            boundary = max(boundary, sg_window // 2)
            meta.update(window_length=sg_window, polyorder=sg_degree)
        sigma = 0.
        use_smoothing = False
        if mode == 'internal':
            use_smoothing = self._choice(trial, 'use_smoothing', config.get('use_smoothing', True))
        if smoothing == 'gaussian' or (mode == 'internal' and use_smoothing):
            sigma = self._float(trial, 'sigma' if mode == 'internal' else 'external_sigma',
                                config.get('sigma' if mode == 'internal' else 'external_sigma', 1.))
            if not np.isfinite(sigma) or sigma < 0:
                raise optuna.TrialPruned('sigma должна быть конечной и >= 0')
            use_smoothing = sigma > 0
            meta['sigma'] = sigma
        pipe = None
        if method == 'internal':
            from epde.preprocessing.preprocessor import ConcretePrepBuilder
            from epde.preprocessing.preprocessor_setups import PreprocessorSetup
            window = self._integer(trial, 'poly_window', config.get('poly_window', 7), step=2)
            degree = self._integer(trial, 'poly_order', config.get('poly_order', 2))
            if not (window % 2 == 1 and 1 <= degree < window <= len(data[0])):
                raise optuna.TrialPruned('Неверное окно/степень poly-preprocessor EPDE')
            setup = PreprocessorSetup()
            setup.builder = ConcretePrepBuilder()
            setup.build_poly_diff_preprocessing(
                use_smoothing=mode == 'internal' and use_smoothing,
                sigma=sigma, polynomial_window=window, poly_order=degree,
                include_time=True, mp_poolsize=1)
            pipe = setup.builder.prep_pipeline
            boundary = max(boundary, window // 2 + 1)
            meta.update(poly_window=window, poly_order=degree)
        derivatives = {}
        for name, index in (('x', 1), ('y', 2)):
            raw = data[index].copy()
            if mode == 'external' and smoothing == 'savgol':
                data[index] = savgol_filter(raw, sg_window, sg_degree)
            elif mode == 'external' and smoothing == 'gaussian' and sigma > 0:
                data[index] = gaussian_filter1d(raw, sigma)
            if method == 'internal':
                data[index], value = pipe.run(data[index], grid=[data[0]], max_order=1)
                derivatives[name] = np.asarray(value).reshape(-1)
            else:
                if mode == 'internal' and use_smoothing:
                    from epde.preprocessing.smoothers import GaussianSmoother
                    data[index] = GaussianSmoother()(raw, sigma=sigma, include_time=True)
                # Прежний external+savgol: обе операции от исходного массива,
                # а не повторное сглаживание при вычислении производной.
                source = raw if mode == 'external' and smoothing == 'savgol' else data[index]
                derivatives[name] = savgol_filter(source, sg_window, sg_degree,
                                                  deriv=1, delta=self.job['dt'])
        if 2 * boundary >= len(data[0]):
            raise optuna.TrialPruned('Слишком большая граница')
        if mode == 'internal' and not use_smoothing:
            meta['smoothing'] = None
        meta.update(boundary=boundary, coordinate_smoothing=(
            use_smoothing if mode == 'internal' else smoothing == 'savgol' or
            (smoothing == 'gaussian' and sigma > 0)))
        return data, derivatives, boundary, meta

    def objective(self, trial, variable_names=("x", "y")):
        import torch
        from solver.search_equations import SearchEquations
        job = self.job
        config = job['search']
        seed = job['seed'] + trial.number
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        data, derivatives, boundary, processing = self.prepare_trial_data(trial)
        population = self._integer(trial, 'population_size', config.get(
            'population_size', [config['population_min'], config['population_max']]), step=2)
        terms = self._integer(trial, 'equation_terms_max_number', config['terms'])
        print(f"Trial {trial.number}: робот {job['robot_id']}, epochs={config['epochs']}, "
              f'оси={variable_names}, population={population}, terms={terms}; обработка={processing}', flush=True)
        search = SearchEquations(data, False, [processing.get('poly_window', 7),population,0.,boundary],
                                 config['epochs'], max_deriv_order=(1,),
                                 data_fun_pow=config.get('data_fun_pow', 2),
                                 additional_token_power=config.get('data_fun_pow', 2),
                                 variable_names=variable_names,
                                 equation_factors_max_number={'factors_num': [1, 2], 'probas': [0.3, 0.7]},
                                 sparsity_cls='knee', sparsity_kwargs={'realization': 'knee'},
                                 equation_terms_max_number=terms,
                                 angle_tokens=tuple(config.get('angle_tokens',('sin_ang','cos_ang'))),
                                 include_time=config.get('include_time',False),
                                 derivatives=derivatives, extra_tokens=job['tokens'], seed=seed,
                                 verbose_output=config.get('verbose_epde',True))
        archive,_ = search.search()

        epde_run = search.epde_search_obj_
        final_levels = epde_run.equations(
            only_print=False,
            only_str=False,
            num=None,
        )

        selector = EquationSelector(
            data,
            dx_dt=derivatives['x'],
            dy_dt=derivatives['y'],
            boundary=boundary,
            extra_tokens=job['tokens'],
            angle_model=job['angle_model'],
            variable_names=variable_names,
        )

        candidate = None
        try:
            candidate = selector.rank(archive)
        except ValueError as exc:
            raise optuna.TrialPruned(str(exc)) from exc
        finally:
            ranking_by_solution = {
                id(item.solution): (rank, item)
                for rank, item in enumerate(selector.ranking_, start=1)
            }

            candidates = []
            for level_index, level in enumerate(final_levels):
                for candidate_index, solution in enumerate(level, start=1):
                    row = {
                        'pareto_level': level_index,
                        'candidate_in_level': candidate_index,
                        'equations': [str(eq.text_form) for eq in solution.vals],
                        'epde_obj_fun': [
                            float(value) if np.isfinite(value) else None
                            for value in solution.obj_fun
                        ],
                        'selector': None,
                    }

                    match = ranking_by_solution.get(id(solution))
                    if match is not None:
                        rank, evaluated = match
                        row['selector'] = {
                            'rank': rank,
                            'valid': evaluated.valid,
                            'reason': evaluated.reason,
                            'score': evaluated.score if evaluated.valid else None,
                            'velocity_nrmse': (
                                evaluated.velocity_nrmse if evaluated.valid else None
                            ),
                            'complexity': evaluated.complexity if evaluated.valid else None,
                            'selected': evaluated is candidate,
                        }

                    candidates.append(row)

            axes = ''.join(variable_names)
            archive_path = Path(job['job_dir']) / (
                f'epde_candidates_{axes}_trial_{trial.number:03d}.json'
            )
            archive_path.write_text(
                json.dumps(
                    {
                        'robot_id': job['robot_id'],
                        'trial': trial.number,
                        'axes': axes,
                        'epochs': config['epochs'],
                        'candidates': candidates,
                    },
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                ),
                encoding='utf-8',
            )
        selector.print_ranking(top=config.get('ranking_top',3))
        evaluation = job.get('evaluation_savgol', {'window_length': 7, 'polyorder': 3})
        margin = max(boundary, evaluation['window_length'] // 2)
        interior = slice(margin, len(data[0]) - margin)
        scale = job.get('scale', 1.)
        derivative_metrics = {}
        for col, axis in enumerate(variable_names):
            raw = job['data'][1 if axis == 'x' else 2]
            reference = savgol_filter(raw, **evaluation, deriv=1, delta=job['dt'])[interior] * scale
            predicted = candidate.velocity_prediction[interior, col] * scale
            error = predicted - reference
            r2 = None
            if len(reference) >= 2 and not np.allclose(reference, reference[0], rtol=1e-12, atol=1e-12):
                r2 = float(1. - np.sum(error**2) / np.sum((reference - reference.mean())**2))
            derivative_metrics[axis] = {
                'rmse': float(np.sqrt(np.mean(error**2))) if len(error) else None,
                'mae': float(np.mean(np.abs(error))) if len(error) else None,
                'r2': r2,
                'n_points': len(reference),
            }
        trial.set_user_attr('derivative_metrics', derivative_metrics)
        self._equations[trial.number] = candidate.texts
        trial.set_user_attr('equations',candidate.texts)
        trial.set_user_attr('processing', processing)
        trial.set_user_attr('selection', {'velocity_nrmse': candidate.velocity_nrmse,
            'complexity': candidate.complexity, 'condition_max': candidate.condition_max,
            'min_relative_row_norm': candidate.min_relative_row_norm})
        print(f'Trial {trial.number} завершён: TRAIN score={candidate.score:.6g}',flush=True)
        return candidate.score

    def optuna_study(self, n_trials=None, seed=None, variable_names=("x", "y")):
        import torch
        torch.set_num_threads(1)
        job = self.job
        self.study_ = optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(
            n_startup_trials=5, seed=job['seed'] if seed is None else seed))
        self._equations.clear()
        self.study_.optimize(lambda trial: self.objective(trial, variable_names),
                             n_trials=job['search']['trials'] if n_trials is None else n_trials)
        completed = [t for t in self.study_.trials if t.state==optuna.trial.TrialState.COMPLETE
                     and t.value is not None and np.isfinite(t.value)]
        if not completed:
            raise ValueError(f"Робот {job['robot_id']}: нет допустимых уравнений для {variable_names}; увеличьте бюджет поиска")
        best = min(completed,key=lambda t:t.value)
        self.best_equations_ = self._equations[best.number]
        print('ЛУЧШИЕ ПАРАМЕТРЫ:',best.params,flush=True)
        print('ЛУЧШИЙ TRAIN SCORE:',best.value,flush=True)
        for text in self.best_equations_:
            print(text,flush=True)
        return best.params,float(best.value),self.best_equations_

    def result(self):
        job = self.job
        separate = job.get('separate_coordinates', False)
        axes = (('x',), ('y',)) if separate else (('x', 'y'),)
        studies = {}
        equations = []
        derivative_metrics = {}
        for names in axes:
            params, score, texts = self.optuna_study(variable_names=names)
            best = self.study_.best_trial
            studies[''.join(names)] = {
                'params': params, 'train_score': score,
                'processing': best.user_attrs['processing'],
                'selection': best.user_attrs['selection'],
                'trials': [
                    {'number': t.number, 'state': t.state.name,
                     'value': float(t.value) if t.value is not None and np.isfinite(t.value) else None,
                     'params': t.params, 'processing': t.user_attrs.get('processing'),
                     'selection': t.user_attrs.get('selection')}
                    for t in self.study_.trials
                ],
            }
            equations.extend(texts)
            derivative_metrics.update(best.user_attrs['derivative_metrics'])
        self.best_equations_ = equations
        result = {key: job[key] for key in
                  ('recording_id', 'segment_id', 'robot_id', 'robot_index', 'angle_model')}
        result.update(equations=equations, separate_coordinates=separate,
                      derivative_metrics=derivative_metrics,
                      sampler={'name': 'TPESampler', 'n_startup_trials': 5},
                      score_scope='train_field_plus_complexity')
        if separate:
            result['coordinate_studies'] = studies
        else:
            result.update(studies['xy'])
        return result
