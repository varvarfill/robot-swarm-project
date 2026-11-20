from dataclasses import dataclass, replace
from pathlib import Path
import io
import pickle
import numpy as np


class ScientificUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray'):
            if name in ('scalar', '_reconstruct'):
                core = np._core if hasattr(np, '_core') else np.core
                return getattr(core.multiarray, name)
        if module == 'numpy' and name in ('dtype', 'ndarray'):
            return getattr(np, name)
        if module in ('numpy.core.numeric', 'numpy._core.numeric') and name == '_frombuffer':
            core = np._core if hasattr(np, '_core') else np.core
            return core.numeric._frombuffer
        raise ValueError(f'Неподдерживаемый объект pickle: {module}.{name}')


def read_scientific_pickle(path):
    return ScientificUnpickler(io.BytesIO(Path(path).read_bytes())).load()


@dataclass
class SwarmRecording:
    time: np.ndarray
    positions: np.ndarray
    angles: np.ndarray
    robot_ids: np.ndarray
    recording_id: str
    transform: dict

    @property
    def dt(self):
        delta = np.diff(self.time)
        if not np.allclose(delta, delta[0], rtol=1e-5, atol=1e-10):
            raise ValueError('Для текущей реализации задержек нужна равномерная временная сетка')
        return float(delta[0])


class SwarmDataLoader:
    def load(self, data_path, time_path):
        frames = read_scientific_pickle(data_path)
        t = np.asarray(read_scientific_pickle(time_path), dtype=float).reshape(-1)
        if len(t) != len(frames) or len(t) < 8 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Неверное время или несовпадение числа кадров')
        ids = np.array(sorted(int(e[0]) for e in frames[0]))
        if len(ids) != len(set(ids)):
            raise ValueError('Повтор ID в первом кадре')
        column = {rid: k for k, rid in enumerate(ids)}
        positions = np.empty((len(t), len(ids), 2))
        angles = np.empty((len(t), len(ids)))
        for n, frame in enumerate(frames):
            if len(frame) != len(ids) or sorted(int(e[0]) for e in frame) != ids.tolist():
                raise ValueError(f'Кадр {n}: пропущен, повторён или изменился ID. Заполнение пропусков не включено.')
            for rid, angle, xy in frame:
                k = column[int(rid)]
                positions[n, k] = xy
                angles[n, k] = angle
        angles = np.unwrap(np.deg2rad(angles), axis=0)
        if not np.isfinite(positions).all() or not np.isfinite(angles).all():
            raise ValueError('NaN/Inf в траектории')
        record = SwarmRecording(t - t[0], positions, angles, ids, Path(data_path).stem,
                                {'center': [0., 0.], 'scale': 1.})
        _ = record.dt
        return record

    @staticmethod
    def split(recording, train_fraction=.6, validation_fraction=.2, num_segments=1):
        if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
                and train_fraction + validation_fraction < 1):
            raise ValueError('Нужны положительные train/validation/test')
        n = len(recording.time)
        a, b = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
        if a < 8 or b-a < 3 or n-b < 3 or not 1 <= num_segments <= a//8:
            raise ValueError('Слишком короткие части или слишком много сегментов')
        return {'train': np.arange(a), 'validation': np.arange(a, b), 'test': np.arange(b, n),
                'segments': np.array_split(np.arange(a), num_segments)}

    @staticmethod
    def scale(recording, arena, config, enabled=False, scale=None):
        from dataclasses import replace as dc_replace
        if not enabled:
            return recording, dict(arena), config
        s = float(arena['radius'] if scale is None else scale)
        if not np.isfinite(s) or s <= 0:
            raise ValueError('scale должен быть конечным > 0')
        transformed = replace(recording, positions=recording.positions / s,
                              transform={'center': [0., 0.], 'scale': s})
        geometry = dict(arena, center=(np.asarray(arena['center']) / s).tolist(), radius=arena['radius']/s)
        return transformed, geometry, dc_replace(config, robot_diameter=config.robot_diameter/s)


def estimate_arena(recording, train_indices):
    p = recording.positions[train_indices].reshape(-1, 2)
    center = (p.min(0) + p.max(0)) / 2
    for _ in range(3):
        relative = p - center
        theta, r = np.arctan2(relative[:, 1], relative[:, 0]), np.linalg.norm(relative, axis=1)
        edge = []
        bins = np.linspace(-np.pi, np.pi, 37)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (theta >= lo) & (theta < hi)
            if mask.sum() >= 3:
                angle = (lo+hi)/2
                edge.append(center + np.quantile(r[mask], .995)*np.array([np.cos(angle), np.sin(angle)]))
        if len(edge) < 6:
            raise ValueError('Недостаточно покрытия арены: задайте центр и радиус вручную')
        edge = np.array(edge)
        c = np.linalg.lstsq(np.column_stack([edge, np.ones(len(edge))]), (edge**2).sum(1), rcond=None)[0]
        center = c[:2]/2
        radius = np.sqrt(c[2] + center@center)
    return {'center': center.tolist(), 'radius': float(radius), 'radius_kind': 'robot_centers',
            'source': 'train_envelope', 'unit': 'data_unit'}


def fit_angle_models(recording, indices):
    t = recording.time[indices]
    models = []
    for k in range(len(recording.robot_ids)):
        y = recording.angles[indices, k]
        omega, phi0 = np.polyfit(t-t[0], y, 1)
        models.append({'t0': float(t[0]), 'omega': float(omega), 'phi0': float(phi0),
                       'train_rmse': float(np.sqrt(np.mean((y-phi0-omega*(t-t[0]))**2)))})
    return models


def angle_values(model, time):
    return model['phi0'] + model['omega'] * (time-model['t0'])


@dataclass
class SwarmPreparedData:
    recording: SwarmRecording
    train_fraction: float
    validation_fraction: float
    num_splits: int
    arena: dict
    features: dict
    scaling: dict

    @property
    def split(self):
        return SwarmDataLoader.split(self.recording, self.train_fraction,
                                     self.validation_fraction, self.num_splits)

    def __getitem__(self, key):
        r = self.recording
        if key == 'robot_ids':
            return r.robot_ids
        values = {'t': r.time, 'x': r.positions[...,0], 'y': r.positions[...,1], 'u': r.angles}
        if key not in values:
            raise KeyError(key)
        return [values[key][idx] for idx in self.split['segments']]

    def describe(self):
        split = self.split
        print(f'Запись: {self.recording.recording_id}')
        print(f'Форма: {self.recording.positions.shape}, ID: {self.recording.robot_ids.tolist()}')
        print(f'dt={self.recording.dt:g} с, сегментов train: {self.num_splits}')
        for name in ('train', 'validation', 'test'):
            idx = split[name]
            print(f'{name}: {len(idx)} точек, {self.recording.time[idx[0]]:g}–{self.recording.time[idx[-1]]:g} с')
        return self


class SwarmPipeline:
    def __init__(self):
        self.loader = SwarmDataLoader()
        self.data_ = None
        self.samples_ = None

    def run_w_raw_data(self, data, *, train_fraction=.6, validation_fraction=.2,
                       num_splits=6, center=False, scaler=None,
                       arena_params=None, token_params=None):
        from features.swarm_features import FeatureConfig
        if not isinstance(data, SwarmRecording):
            raise TypeError('data должен быть SwarmRecording из SwarmDataLoader.load()')
        if center:
            raise ValueError('Для этого режима роя center=False: общая геометрия сохраняется')
        if scaler not in (None, False, 'isotropic'):
            raise ValueError("scaler=None или 'isotropic': независимый min-max для роя не используется")
        if arena_params is None:
            raise ValueError('Укажите arena_params: центр, радиус центров и единицы либо mode=estimate_train')
        if data.transform.get('scale', 1.) != 1.:
            raise ValueError('Передайте исходную запись: масштабирование выполняется один раз внутри эксперимента')
        tokens = FeatureConfig(**({} if token_params is None else token_params)).to_dict()
        geometry = dict(arena_params)
        if geometry.get('mode') == 'manual':
            kind = geometry.pop('radius_kind', 'centers')
            if kind not in ('centers', 'arena'):
                raise ValueError("radius_kind: 'centers' либо 'arena'")
            if kind == 'arena':
                geometry['physical_arena_radius_input'] = float(geometry['radius'])
                geometry['radius'] = float(geometry['radius']) - tokens['robot_diameter']/2
                if geometry['radius'] <= 0:
                    raise ValueError('Робот не помещается в арену')
        self.data_ = data
        self.samples_ = SwarmPreparedData(data, train_fraction, validation_fraction, num_splits,
                                          geometry, tokens,
                                          {'enabled': scaler == 'isotropic', 'scale': None})
        _ = self.samples_.split
        return self.samples_

    def run(self, data_path, time_path, **kwargs):
        return self.run_w_raw_data(self.loader.load(data_path, time_path), **kwargs)
