# Отчёт: exp_velocity_np_in_revolution_displacement_include_time_20261124_135615_140982

## Найденные уравнения

### Сегмент 0

**Статус:** error  
**Время выполнения:** 49.14 с

**Ошибка:** Traceback (most recent call last):
  File "/home/fill/Python-projects/NIR/parallel/swarm_segment_worker.py", line 21, in main
    report=run_experiment(config,diagnostic=task['diagnostic'],recording=record)
  File "/home/fill/Python-projects/NIR/swarm_experiment.py", line 303, in run_experiment
    rows = run_swarm_jobs(jobs, config['max_workers'], **config.get('logging', {}))
  File "/home/fill/Python-projects/NIR/parallel/swarm_parallel.py", line 119, in run_swarm_jobs
    rows = run_streaming_jobs(jobs, _run_one, max_workers=max_workers, live_output=live_output,
           ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                              show_progress=show_progress, description='Роботы', unit='робот')
                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/fill/Python-projects/NIR/parallel/swarm_parallel.py", line 88, in run_streaming_jobs
    raise first_error
  File "/home/fill/Python-projects/NIR/parallel/swarm_parallel.py", line 75, in run_streaming_jobs
    results[i] = future.result()
                 ~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/concurrent/futures/_base.py", line 443, in result
    return self.__get_result()
           ~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/concurrent/futures/_base.py", line 395, in __get_result
    raise self._exception
  File "/usr/lib/python3.14/concurrent/futures/thread.py", line 86, in run
    result = ctx.run(self.task)
  File "/usr/lib/python3.14/concurrent/futures/thread.py", line 73, in run
    return fn(*args, **kwargs)
  File "/home/fill/Python-projects/NIR/parallel/swarm_parallel.py", line 112, in _run_one
    raise RuntimeError(f"{label}: {reason}; папка {folder}")
RuntimeError: Робот 0: код возврата 1; папка /home/fill/Python-projects/NIR/token_experiments_results/exp_velocity_np_in_revolution_displacement_include_time_20261124_135615_140982/sample_0/jobs/segment_0_robot_0


## Метрики восстановления производных

_Нет данных._

## Метрики прогнозирования

_Нет данных._
