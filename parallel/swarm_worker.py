import json
from pathlib import Path
import sys
import numpy as np


def discover_robot(job):
    from optimizer.swarm_optimizer import SwarmOptunaOptimizer
    print(f"Запись {job['recording_id']}, сегмент {job['segment_id']}, робот {job['robot_id']}",flush=True)
    print('Модель угла:',job['angle_model'],flush=True)
    print('Дополнительные токены:',list(job['tokens']),flush=True)
    return SwarmOptunaOptimizer(job).result()


def main():
    path=Path(sys.argv[1])
    job=json.loads(path.read_text(encoding='utf-8'))
    job['data']=[np.asarray(a,dtype=float) for a in job['data']]
    job['tokens']={name:np.asarray(a,dtype=float) for name,a in job['tokens'].items()}
    result=discover_robot(job)
    (path.parent/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
