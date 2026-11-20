from pathlib import Path
import copy
import json
import os
import sys
import time
import numpy as np
from preprocessor.swarm_preprocessing import SwarmPreparedData
from swarm_experiment import default_config, save_json, prepare_experiment
from parallel.swarm_parallel import stream_process, run_streaming_jobs


def search_settings(internal, external, n_trials, timeout_seconds):
    allowed_internal = {'population_size','epochs','equation_terms_max_number','boundary',
                        'data_fun_pow','max_deriv_order','max_axis_idx','include_time','angle_tokens',
                        'poly_window','poly_order','sigma','use_smoothing'}
    allowed_external = {'smoothing_mode','smoothing','smoothing_params','derivative_method'}
    if set(internal)-allowed_internal or set(external)-allowed_external:
        raise ValueError(f'Неизвестные настройки: {set(internal)-allowed_internal | (set(external)-allowed_external)}')
    if internal.get('max_deriv_order',1) not in (1, (1,), [1]) or internal.get('max_axis_idx',0)!=0:
        raise ValueError('Рой пока поддерживает ОДУ первого порядка по времени')
    def choices(name, value, allowed):
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        if not values or any(v not in allowed for v in values):
            raise ValueError(f'{name}: допустимы {allowed}')
        return value
    mode = choices('smoothing_mode', external.get('smoothing_mode', 'external'), ('internal','external'))
    smoothing = choices('smoothing', external.get('smoothing', 'savgol'), ('savgol','gaussian',None))
    method = choices('derivative_method', external.get('derivative_method','auto'), ('auto','internal','savgol'))
    choices('use_smoothing', internal.get('use_smoothing', True), (True,False))
    params = external.get('smoothing_params',{})
    if set(params)-{'window_length','polyorder','sigma'}:
        raise ValueError('smoothing_params: window_length, polyorder, sigma')
    population=internal.get('population_size',[4,4])
    bounds=population if isinstance(population,(list,tuple)) else [population,population]
    if len(bounds)!=2 or min(bounds)<2 or bounds[0]>bounds[1]:
        raise ValueError('population_size: целое >=2 или [min,max]')
    if not isinstance(n_trials,int) or n_trials<1:
        raise ValueError('n_trials должно быть целым >=1')
    config={'smoothing_mode':mode,'smoothing':smoothing,'derivative_method':method,
            'poly_window':internal.get('poly_window',7),'poly_order':internal.get('poly_order',2),
            'use_smoothing':internal.get('use_smoothing',True),
            'sigma':internal.get('sigma',1.),'external_sigma':params.get('sigma',1.),
            'trials':n_trials,'epochs':internal.get('epochs',2),
            'population_min':bounds[0],'population_max':bounds[1], 'population_size':population,
            'terms':internal.get('equation_terms_max_number',5),'boundary':internal.get('boundary',3),
            'window_length':params.get('window_length',[7,7]),'polyorder':params.get('polyorder',[3,3]),
            'data_fun_pow':internal.get('data_fun_pow',2),'angle_tokens':internal.get('angle_tokens',['sin_ang','cos_ang']),
            'include_time':internal.get('include_time',False),'timeout_seconds':timeout_seconds,
            'verbose_epde':True,'ranking_top':3}
    if config['data_fun_pow'] not in (1, 2):
        raise ValueError('data_fun_pow: 1 или 2')
    if not isinstance(config['epochs'],int) or config['epochs']<1:
        raise ValueError('epochs должно быть целым >=1')
    return config


def _run_segment(task, messages):
    root=Path(task['project_root'])
    env=os.environ.copy()
    env['PYTHONUNBUFFERED']='1'
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env[key]='1'
    command=[sys.executable,'-u','-m','parallel.swarm_segment_worker',task['task_file']]
    label=f"Сегмент {task['sample_id']}"
    code,expired=stream_process(command,cwd=root,env=env,log_path=task['log_path'],
                                messages=messages,label=label)
    report_path=Path(task['result_dir'])/'report.json'
    if report_path.exists():
        report=json.loads(report_path.read_text(encoding='utf-8'))
    else:
        report={'status':'worker_crashed','error':'Процесс не создал report.json'}
    report.update(sample_id=task['sample_id'],returncode=code)
    if code and report['status'] not in ('error','worker_crashed'):
        report['status']='worker_failed'
    report_path.parent.mkdir(parents=True,exist_ok=True)
    save_json(report_path,report)
    return report


def run_parallel_swarm_samples(train_local, sample_ids, internal_trial_params, external_trial_params, *,
                               n_trials=1, max_workers=1, robot_workers=2,
                               output_dir='experiment_results/parallel_swarm', project_root='.',
                               run_tedeous=True, tedeous_params=None, forecast_points=21,
                               angle_model='linear', live_output=True, show_progress=True, save_logs=True,
                               seed=42, timeout_seconds=300, verbose_epde=True, diagnostic=False,
                               separate_coordinates=False, evaluation_savgol=None,
                               run_numerical_checks=True, project_geometry=False):
    if not isinstance(train_local,SwarmPreparedData):
        raise TypeError('train_local получается из SwarmPipeline.run_w_raw_data()')
    if not isinstance(separate_coordinates, bool):
        raise ValueError('separate_coordinates: True или False')
    if not isinstance(project_geometry, bool):
        raise ValueError('project_geometry: True или False')
    if angle_model not in ('linear', 'measured'):
        raise ValueError("angle_model: 'linear' или 'measured'")
    if any(not isinstance(v,int) or v<1 for v in (max_workers,robot_workers)):
        raise ValueError('max_workers и robot_workers должны быть положительными целыми')
    ids=list(sample_ids)
    if not ids:
        return []
    if (len(set(ids))!=len(ids) or any(not isinstance(i,int) or not 0<=i<train_local.num_splits for i in ids)):
        raise ValueError('sample_ids: уникальные номера train-сегментов в допустимом диапазоне')
    if forecast_points is not None and (not isinstance(forecast_points,int) or forecast_points<3):
        raise ValueError('forecast_points: целое >=3 или None')
    if not np.isfinite(timeout_seconds) or timeout_seconds<=0:
        raise ValueError('timeout_seconds должно быть положительным')
    root=Path(project_root).expanduser().resolve()
    if not (root/'parallel/swarm_segment_worker.py').exists():
        raise FileNotFoundError(f'project_root не содержит новый проект: {root}')
    output=(root/Path(output_dir)).resolve()
    if not output.is_relative_to(root):
        raise ValueError('output_dir должен находиться внутри project_root')
    for i in ids:
        if (output/f'sample_{i}').exists():
            raise FileExistsError(f'{output}/sample_{i} уже существует. Задайте новую папку для нового эксперимента.')
    settings=search_settings(internal_trial_params,external_trial_params,n_trials,timeout_seconds)
    settings['verbose_epde']=verbose_epde
    base=default_config()
    base.update(train_fraction=train_local.train_fraction,validation_fraction=train_local.validation_fraction,
                num_segments=train_local.num_splits,features=copy.deepcopy(train_local.features),
                arena=copy.deepcopy(train_local.arena),scaling=copy.deepcopy(train_local.scaling),
                search=settings,max_workers=robot_workers,seed=seed,run_tedeous=run_tedeous,
                forecast_points=forecast_points, angle_model=angle_model, separate_coordinates=separate_coordinates,
                run_numerical_checks=run_numerical_checks,project_geometry=project_geometry,
                logging={'live_output':True,'show_progress':show_progress,'save_logs':save_logs})
    if evaluation_savgol is not None:
        base['evaluation_savgol'] = dict(evaluation_savgol)
    base['tedeous'].update({} if tedeous_params is None else tedeous_params)
    for i in ids:
        prepare_experiment(dict(base,segment_id=i),recording=train_local.recording)
    output.mkdir(parents=True,exist_ok=True)
    inputs=output/'input';inputs.mkdir(exist_ok=True)
    record=train_local.recording
    data_path=inputs/'recording.npz'
    np.savez_compressed(data_path,time=record.time,positions=record.positions,angles=record.angles,
                        robot_ids=record.robot_ids)
    save_json(inputs/'recording_info.json',{'recording_id':record.recording_id,'transform':record.transform})
    save_json(output/'config.json',{'internal_trial_params':internal_trial_params,
                                   'external_trial_params':external_trial_params,
                                   'n_trials':n_trials,'sample_ids':ids,'effective_config':base})
    tasks=[]
    for i in ids:
        folder=output/f'sample_{i}'
        config=dict(base,segment_id=i,output_dir=str(folder),data_path=None,time_path=None)
        task_file=inputs/f'task_{i}.json'
        save_json(task_file,{'config':config,'recording_file':str(data_path),
                             'recording_info':str(inputs/'recording_info.json'),'diagnostic':diagnostic})
        tasks.append({'sample_id':i,'task_file':str(task_file),'project_root':str(root),
                      'result_dir':str(folder),'log_path':str(output/f'sample_{i}.log') if save_logs else None})
    print(f'Запись: {record.recording_id}; роботов: {len(record.robot_ids)}; сегменты: {ids}',flush=True)
    search_scope = 'отдельно для x и y' if separate_coordinates else 'совместно для x и y'
    print(f'Optuna: {n_trials} trials на study ({search_scope}); TEDEouS: {run_tedeous}', flush=True)
    print(f'Режим угла: {angle_model}', flush=True)
    print(f'Процессов сегментов: {max_workers}; роботов внутри сегмента: {robot_workers}',flush=True)
    print(f'Результаты: {output}',flush=True)
    if forecast_points is not None:
        print(f'Горизонт: {forecast_points} точек, {(forecast_points-1)*record.dt:g} с (если часть достаточно длинная)',flush=True)
    return run_streaming_jobs(tasks,_run_segment,max_workers=max_workers,live_output=live_output,
                               show_progress=show_progress,description='Сегменты роя',unit='сегмент')


def load_parallel_swarm_results(sample_ids, *, output_dir='experiment_results/parallel_swarm'):
    result={}
    for i in sample_ids:
        folder=Path(output_dir)/f'sample_{i}'
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        report['predictions']={}
        for label,filename in [('train','reconstruction.npz'),('validation','validation_prediction.npz'),
                               ('test','test_prediction.npz'),('tedeous','tedeous_prediction.npz'),
                               ('euler_validation','euler_validation_prediction.npz'),
                               ('euler_train', 'euler_train_prediction.npz'),
                               ('euler_test', 'euler_test_prediction.npz'),
                               ('tedeous_train','tedeous_train_prediction.npz'),
                               ('tedeous_validation','tedeous_validation_prediction.npz'),
                               ('tedeous_test','tedeous_test_prediction.npz')]:
            path=folder/filename
            if path.exists():
                with np.load(path,allow_pickle=False) as arrays:
                    report['predictions'][label]={name:arrays[name].copy() for name in arrays.files}
        result[int(i)]=report
    return result
