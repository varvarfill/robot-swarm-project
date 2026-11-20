import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from preprocessor.swarm_preprocessing import SwarmRecording
from swarm_experiment import run_experiment,save_json


def main():
    task=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    config=task['config']
    start=time.perf_counter()
    try:
        info=json.loads(Path(task['recording_info']).read_text(encoding='utf-8'))
        with np.load(task['recording_file'],allow_pickle=False) as a:
            record=SwarmRecording(a['time'].copy(),a['positions'].copy(),a['angles'].copy(),
                                  a['robot_ids'].copy(),info['recording_id'],info['transform'])
        print(f"Запуск сегмента {config['segment_id']}: PID={__import__('os').getpid()}",flush=True)
        report=run_experiment(config,diagnostic=task['diagnostic'],recording=record)
        report.update(sample_id=config['segment_id'],duration_seconds=round(time.perf_counter()-start,2))
        save_json(Path(config['output_dir'])/'report.json',report)
        print(f"Сегмент завершён: {report['status']}, {report['duration_seconds']} с",flush=True)
        return 0
    except Exception:
        folder=Path(config['output_dir']);folder.mkdir(parents=True,exist_ok=True)
        path=folder/'report.json'
        report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        report.update(status='error',sample_id=config['segment_id'],error=traceback.format_exc(),
                      duration_seconds=round(time.perf_counter()-start,2))
        save_json(path,report)
        traceback.print_exc()
        return 1


if __name__=='__main__':
    sys.exit(main())
