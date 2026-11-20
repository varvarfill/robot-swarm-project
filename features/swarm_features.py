from dataclasses import dataclass, asdict
import numpy as np

TOKEN_NAMES = ('vel_lag_x', 'vel_lag_y', 'push_x', 'push_y', 'wall_x', 'wall_y')


@dataclass
class FeatureConfig:
    velocity: bool = True
    contacts: bool = True
    walls: bool = True
    near_lag_steps: int = 2
    far_lag_steps: int = 3
    robot_diameter: float = 5.0
    contact_factor: float = 1.1
    wall_band_factor: float = 0.25
    source: str = 'raw'
    np_in: bool = False
    velocity_windows: tuple = ()  # Дополнительные пары (ближний лаг, дальний лаг) в кадрах.
    revolution_displacement: bool = False
    angular_velocity_window: int | None = None  # Длина прошлого окна в кадрах.

    def __post_init__(self):
        if not isinstance(self.revolution_displacement, bool):
            raise ValueError('revolution_displacement: True или False')
        if self.angular_velocity_window is not None and (
                type(self.angular_velocity_window) is not int or self.angular_velocity_window < 1):
            raise ValueError('angular_velocity_window: положительное число кадров или None')
        if not (isinstance(self.near_lag_steps, int) and isinstance(self.far_lag_steps, int)
                and 0 < self.near_lag_steps < self.far_lag_steps):
            raise ValueError('Нужны целые 0 < near_lag_steps < far_lag_steps')
        windows = self.velocity_windows
        if not isinstance(windows, (list, tuple)) or any(
                not isinstance(window, (list, tuple)) or len(window) != 2
                or any(type(step) is not int for step in window) or not 0 <= window[0] < window[1]
                for window in windows):
            raise ValueError('velocity_windows: пары целых лагов (near, far), 0 <= near < far')
        self.velocity_windows = tuple(tuple(window) for window in windows)
        all_windows = [(near, far) for _, near, far in self.lag_windows]
        if len(set(all_windows)) != len(all_windows):
            raise ValueError('Окна средних скоростей должны различаться')
        if (not np.isfinite([self.robot_diameter, self.contact_factor, self.wall_band_factor]).all()
                or min(self.robot_diameter, self.contact_factor, self.wall_band_factor) <= 0):
            raise ValueError('Параметры геометрии должны быть положительными')
        if self.source != 'raw':
            raise ValueError('Пока поддержан только source=raw. Место для причинного фильтра оставлено явно.')

    def to_dict(self):
        return asdict(self)

    @property
    def lag_windows(self):
        windows = [('vel_lag', self.near_lag_steps, self.far_lag_steps)] if self.velocity else []
        windows.extend((f'vel_mean_{near}_{far}', near, far) for near, far in self.velocity_windows)
        return windows

    @property
    def history_steps(self):
        return max((far for _, _, far in self.lag_windows), default=0)

    @property
    def minimum_delay_steps(self):
        return min((step for _, near, far in self.lag_windows for step in (near, far) if step), default=None)

    @property
    def names(self):
        return ([f'{name}_{axis}' for name, _, _ in self.lag_windows for axis in 'xy']
                + (list(TOKEN_NAMES[2:4]) if self.contacts else [])
                + (list(TOKEN_NAMES[4:]) if self.walls else [])
                + (['np_in_x', 'np_in_y'] if self.np_in else [])
                + (['rev_dx', 'rev_dy'] if self.revolution_displacement else [])
                + (['omega_mean'] if self.angular_velocity_window is not None else []))


def revolution_delays(omega):
    speed = np.abs(omega)
    return np.divide(2*np.pi, speed, out=np.full_like(speed, np.inf, dtype=float), where=speed > 0)


def revolution_times(query, angle_time, angles):
    query = np.asarray(query, dtype=float)
    previous = np.full((query.size, angles.shape[1]), np.nan)
    turn = 2*np.pi
    for row, time in enumerate(query.flat):
        end = np.searchsorted(angle_time, time, side='left')
        if end == 0:
            continue
        if end == len(angle_time) or angle_time[end] == time:
            phase = angles[min(end, len(angle_time)-1)]
        else:
            w = (time-angle_time[end-1])/(angle_time[end]-angle_time[end-1])
            phase = angles[end-1] + w*(angles[end]-angles[end-1])
        distance = angles[:end] - phase
        separated = np.abs(distance) >= turn - 1e-12
        robots = np.flatnonzero(separated.any(axis=0))
        left = end-1 - separated[::-1, robots].argmax(axis=0)
        right = left + 1
        knots = right < end
        next_time = np.where(knots, angle_time[np.minimum(right, len(angle_time)-1)], time)
        next_angle = np.where(knots, angles[np.minimum(right, len(angle_time)-1), robots], phase[robots])
        left_angle = angles[left, robots]
        target = phase[robots] + np.copysign(turn, distance[left, robots])
        fraction = np.clip((target-left_angle)/(next_angle-left_angle), 0., 1.)
        previous[row, robots] = angle_time[left] + fraction*(next_time-angle_time[left])
    return previous.reshape(query.shape + (angles.shape[1],))


def contact_numpy(positions, config):
    p = np.asarray(positions, dtype=float)
    d = p[..., :, None, :] - p[..., None, :, :]
    distance = np.linalg.norm(d, axis=-1)
    eye = np.eye(p.shape[-2], dtype=bool)
    contact = (distance < config.contact_factor * config.robot_diameter) & ~eye
    if (config.contacts or config.np_in) and np.any((distance < 1e-12) & ~eye):
        raise ValueError('Совпали центры разных роботов: направление контакта не определено')
    return d / np.maximum(distance[..., None], 1e-12), contact


def propulsion(angles, coefficients, sin=np.sin, cos=np.cos):
    a, b = coefficients[..., 0], coefficients[..., 1]
    c, s = cos(angles), sin(angles)
    return a*c - b*s, b*c + a*s


def neighbour_inward(unit, contact, drive):
    component = (unit * drive[..., None, :, :]).sum(-1).clip(0, None)
    return ((contact * component)[..., None] * unit).sum(-2)


def geometry_numpy(positions, arena, config):
    p = np.asarray(positions, dtype=float)
    unit, contact = contact_numpy(p, config)
    push = (contact[..., None] * unit).sum(axis=-2)
    relative = p - np.asarray(arena['center'])
    radius = np.linalg.norm(relative, axis=-1)
    on_wall = radius > arena['radius'] - config.wall_band_factor * config.robot_diameter
    wall = -relative / np.maximum(radius[..., None], 1e-12) * on_wall[..., None]
    return push, wall


def contact_torch(positions, config):
    import torch
    p = positions
    d = p[..., :, None, :] - p[..., None, :, :]
    # Норма диагонали с epsilon: исключает NaN-градиент нормы в нуле.
    squared = (d * d).sum(-1)
    distance = torch.sqrt(squared.clamp_min(1e-24))
    eye = torch.eye(p.shape[-2], device=p.device, dtype=torch.bool)
    contact = (distance < config.contact_factor * config.robot_diameter) & ~eye
    if (config.contacts or config.np_in) and bool(((squared < 1e-24) & ~eye).any()):
        raise ValueError('Совпали центры разных роботов')
    return d / distance[..., None], contact


def geometry_torch(positions, arena, config):
    import torch
    p = positions
    unit, contact = contact_torch(p, config)
    push = (contact[..., None] * unit).sum(-2)
    relative = p - p.new_tensor(arena['center'])
    radius = torch.sqrt((relative * relative).sum(-1).clamp_min(1e-24))
    on_wall = radius > arena['radius'] - config.wall_band_factor * config.robot_diameter
    wall = -relative / radius[..., None] * on_wall[..., None]
    return push, wall


def interpolate_positions(query, times, positions):
    q = np.asarray(query, dtype=float)
    if np.min(q) < times[0] - 1e-9 or np.max(q) > times[-1] + 1e-9:
        raise ValueError('Недостаточная история: экстраполяция координат запрещена')
    flat = positions.reshape(len(times), -1)
    return np.stack([np.interp(q, times, flat[:, j]) for j in range(flat.shape[1])], -1).reshape(
        q.shape + positions.shape[1:])


def observed_tokens(recording, indices, arena, config, drive=None):
    indices = np.asarray(indices, dtype=int)
    p = recording.positions[indices]
    out = {}
    if config.history_steps and indices.min() < config.history_steps:
        raise ValueError('Первые точки без истории нужно исключить, а не заполнять нулями')
    for name, near, far in config.lag_windows:
        a, b = indices - near, indices - far
        velocity = (recording.positions[a] - recording.positions[b]) / (
            recording.time[a] - recording.time[b])[:, None, None]
        out.update({f'{name}_x': velocity[..., 0], f'{name}_y': velocity[..., 1]})
    out.update(spatial_tokens(p, arena, config, drive))
    return out


def spatial_tokens(positions, arena, config, drive=None):
    out = {}
    if config.contacts or config.walls:
        push, wall = geometry_numpy(positions, arena, config)
        if config.contacts:
            out.update(push_x=push[..., 0], push_y=push[..., 1])
        if config.walls:
            out.update(wall_x=wall[..., 0], wall_y=wall[..., 1])
    if config.np_in:
        if drive is None:
            raise ValueError('np_in требует предварительно оценённую тягу соседей')
        unit, contact = contact_numpy(positions, config)
        inward = neighbour_inward(unit, contact, drive)
        out.update(np_in_x=inward[..., 0], np_in_y=inward[..., 1])
    return out


def state_tokens(time, positions, history, arena, config, dt, drive=None):
    out = {}
    for name, near, far in config.lag_windows:
        recent = history(time - near*dt) if near else positions
        velocity = (recent - history(time - far*dt)) / ((far - near)*dt)
        out.update({f'{name}_x': velocity[..., 0], f'{name}_y': velocity[..., 1]})
    out.update(spatial_tokens(positions, arena, config, drive))
    return out
