
import time as clock
import numpy as np
from features.swarm_features import (
    state_tokens, interpolate_positions, geometry_torch, contact_torch, propulsion, neighbour_inward,
    revolution_delays, revolution_times,
)
from solver.equation_selector import T, X, Y, PHI, SIN_ANG, COS_ANG, parse_equation, VX, VY
import sympy as sp


def project_positions(positions, arena, core, iterations=30):
    center = np.asarray(arena['center'])
    radius = arena['radius']
    diagonal = np.eye(len(positions), dtype=bool)
    tolerance = 1e-6 * core
    for _ in range(iterations):
        difference = positions[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(difference, axis=-1)
        distance[diagonal] = np.inf
        overlap = np.maximum(core - distance, 0.)
        relative = positions - center
        if overlap.max() <= tolerance and np.max(np.linalg.norm(relative, axis=-1)) <= radius:
            break
        direction = difference / np.maximum(distance[..., None], np.finfo(float).tiny)
        coincident = distance == 0.
        i, j = np.where(coincident)
        direction[i, j, 0] = np.sign(i - j)
        positions = positions + 0.5 * (overlap[..., None] * direction).sum(axis=1)
        relative = positions - center
        radial = np.linalg.norm(relative, axis=-1)
        outside = radial > radius
        inner_radius = radius * (1. - 8*np.finfo(float).eps)
        positions[outside] = center + relative[outside] * (inner_radius / radial[outside, None])
    return positions


class SwarmSystem:
    def __init__(self, selectors, candidates, arena, feature_config, dt,
                 history_time, history_positions, initial_time, initial_positions, robot_ids=None,
                 propulsion_coefficients=None, *, measured_angles=None):
        self.selectors, self.candidates = selectors, candidates
        self.arena, self.config, self.dt = dict(arena), feature_config, float(dt)
        self.history_time = np.asarray(history_time, float)
        self.history_positions = np.asarray(history_positions, float)
        self.initial_time = float(initial_time)
        self.initial_positions = np.asarray(initial_positions, float)
        self.n = len(self.initial_positions)
        self.robot_ids = list(range(self.n)) if robot_ids is None else list(map(int, robot_ids))
        if len(selectors) != self.n or len(candidates) != self.n or not all(c.valid for c in candidates):
            raise ValueError('Нужно по одной допустимой системе на каждого робота')
        if self.history_positions.shape != (len(self.history_time), self.n, 2):
            raise ValueError('История должна иметь форму (T_history,N,2)')
        if np.any(np.diff(self.history_time) <= 0) or self.history_time[-1] > self.initial_time + 1e-9:
            raise ValueError('История должна быть возрастающей и не заходить в будущее')
        if self.history_time[-1] < self.initial_time - 1e-9:
            raise ValueError('История должна доходить до начального момента')
        if self.history_time[0] > self.initial_time-self.config.history_steps*self.dt+1e-9:
            raise ValueError('Недостаточная длина начальной истории')
        self.propulsion_coefficients = None
        if self.config.np_in:
            coeff = np.asarray(propulsion_coefficients, dtype=float)
            if coeff.shape != (self.n, 2) or not np.isfinite(coeff).all():
                raise ValueError('np_in требует двух конечных коэффициентов тяги на робота')
            self.propulsion_coefficients = coeff
        self.measured_angles = None
        if measured_angles is None:
            self.omega = np.array([selector.omega for selector in selectors])
            self.phi0 = np.array([selector.phi0 for selector in selectors])
        else:
            angle_time, angles = (np.asarray(a, dtype=float) for a in measured_angles)
            if (angle_time.ndim != 1 or len(angle_time) < 2
                    or angles.shape != (len(angle_time), self.n)
                    or not np.isfinite(angle_time).all() or not np.isfinite(angles).all()
                    or np.any(np.diff(angle_time) <= 0)
                    or angle_time[0] > self.initial_time+1e-9
                    or angle_time[-1] < self.initial_time-1e-9):
                raise ValueError('Нужны измеренные углы всех роботов на сетке, включающей initial_time')
            self.measured_angles = angle_time, angles
        self.revolution_min_delay = np.inf
        if self.config.revolution_displacement:
            if self.measured_angles is None:
                self.revolution_delay = revolution_delays(self.omega)
                self.revolution_min_delay = self.revolution_delay.min()
            else:
                speed = np.diff(angles, axis=0) / np.diff(angle_time)[:, None]
                self.revolution_min_delay = float(revolution_delays(np.max(np.abs(speed))))
        self.euler_step = min(0.02, self.revolution_min_delay)
        self.operators = []
        for selector, candidate in zip(selectors, candidates):
            expr = [parse_equation(s, selector.symbols) for s in candidate.texts]
            self.operators.append(sp.linear_eq_to_matrix(expr, [VX, VY]))
        # lambdify создаётся один раз, а не внутри каждой оценки RHS.
        self.numpy_functions = []
        for selector, (M, b) in zip(selectors, self.operators):
            args = (T, X, Y, PHI, SIN_ANG, COS_ANG, *selector.token_symbols.values())
            self.numpy_functions.append(([sp.lambdify(args, e, 'numpy') for e in M],
                                         [sp.lambdify(args, e, 'numpy') for e in b]))

    def rates(self, time, positions, history):
        if self.measured_angles is None:
            phi = self.omega*time + self.phi0
        else:
            angle_time, angles = self.measured_angles
            phi = interpolate_positions(time, angle_time, angles)
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)
        drive = None
        if self.config.np_in:
            drive = np.stack(propulsion(phi, self.propulsion_coefficients), axis=-1)
        tokens = state_tokens(time, positions, history, self.arena, self.config, self.dt, drive)
        window = self.config.angular_velocity_window
        if window is not None:
            if self.measured_angles is None:
                tokens['omega_mean'] = self.omega
            else:
                duration = window*self.dt
                earlier = interpolate_positions(time-duration, angle_time, angles)
                tokens['omega_mean'] = (phi-earlier) / duration
        if self.config.revolution_displacement:
            earlier = (time-self.revolution_delay if self.measured_angles is None
                       else revolution_times(time, angle_time, angles))
            if not np.isfinite(earlier).all():
                raise ValueError(f'Недостаточно истории полного оборота при t={time:g}')
            delta = positions - np.stack([history(past)[i] for i, past in enumerate(earlier)])
            tokens.update(rev_dx=delta[:, 0], rev_dy=delta[:, 1])
        result = np.empty_like(positions)
        for i, selector in enumerate(self.selectors):
            args = (time, *positions[i], phi[i], sin_phi[i], cos_phi[i],
                    *(tokens[name][i] for name in selector.extra_tokens))
            m_fn, b_fn = self.numpy_functions[i]
            M = np.array([f(*args) for f in m_fn], dtype=float).reshape(2, 2)
            b = np.array([f(*args) for f in b_fn], dtype=float)
            norms = np.linalg.norm(M, axis=1)
            if np.min(norms) < 1e-12 or np.linalg.cond(M / norms[:, None]) > selector.condition_limit:
                raise ValueError(f'Вырождение матрицы робота {self.robot_ids[i]} на прогнозе')
            result[i] = np.linalg.solve(M, b)
        if not np.isfinite(result).all():
            raise ValueError('Не конечная скорость на прогнозе')
        return result

    def rollout(self, times, rtol=1e-5, atol=1e-7, max_steps=100000, timeout=120, max_radius_factor=10, project_geometry=False):
        from scipy.integrate import solve_ivp
        times = np.asarray(times, float)
        if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or abs(times[0]-self.initial_time) > 1e-8):
            raise ValueError('Сетка прогноза должна возрастать и начинаться в initial_time')
        pieces = []
        projected_endpoints = {}
        start_clock = clock.monotonic()
        count = 0

        def history(query):
            q = float(query)
            if q <= self.initial_time + 1e-10:
                return interpolate_positions(min(q, self.initial_time), self.history_time, self.history_positions)
            if q in projected_endpoints:
                return projected_endpoints[q]
            for a, b, solution in reversed(pieces):
                if project_geometry and abs(q - b) < 1e-10:
                    return projected_endpoints[b]
                if a-1e-9 <= q <= b+1e-9:
                    return solution(np.clip(q, a, b)).reshape(self.n, 2)
            raise ValueError('Запрошена ещё не рассчитанная история')

        def rhs(t, flat):
            nonlocal count
            count += 1
            if count > max_steps or clock.monotonic()-start_clock > timeout:
                raise ValueError('Превышен бюджет интегрирования (жёсткость/неустойчивость закона)')
            positions = flat.reshape(self.n, 2)
            if (max_radius_factor is not None and np.max(np.linalg.norm(
                    positions-np.asarray(self.arena['center']), axis=-1)) > max_radius_factor*self.arena['radius']):
                raise ValueError('Траектория разлетелась: превышен контрольный радиус интегрирования')
            return self.rates(t, positions, history).ravel()

        try:
            state = self.initial_positions.ravel().copy()
            t0 = times[0]
            delay = self.config.minimum_delay_steps
            width = delay*self.dt if delay is not None else times[-1]-times[0]
            width = min(width, self.revolution_min_delay)
            if project_geometry:
                width = min(width, self.dt)
            while t0 < times[-1]-1e-12:
                t1 = min(t0+width, times[-1])
                if project_geometry:
                    # Проекция выполняется также в каждом запрошенном моменте.
                    next_output = np.searchsorted(times, t0 + 1e-12, side='right')
                    if next_output < len(times) and times[next_output] <= t1 + 1e-12:
                        t1 = times[next_output]
                sol = solve_ivp(rhs, (t0, t1), state, dense_output=True,
                                rtol=rtol, atol=atol, max_step=min(self.dt, t1-t0))
                if not sol.success or not np.isfinite(sol.y).all():
                    raise ValueError(sol.message)
                pieces.append((t0, t1, sol.sol))
                state = sol.y[:, -1]
                if project_geometry:
                    corrected = project_positions(state.reshape(self.n, 2), self.arena,
                                                  self.config.robot_diameter)
                    projected_endpoints[t1] = corrected
                    state = corrected.ravel()
                t0 = t1
            prediction = np.stack([history(t) for t in times])
            return {'success': True, 'time': times, 'positions': prediction, 'nfev': count}
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            return {'success': False, 'reason': str(exc), 'nfev': count}


    def rollout_euler(self, times, max_radius_factor=10, project_geometry=False):
        times = np.asarray(times, dtype=float)
        if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or abs(times[0] - self.initial_time) > 1e-8):
            raise ValueError('Сетка прогноза должна возрастать и начинаться в initial_time')
        h = self.euler_step
        duration = times[-1] - self.initial_time
        # Последний шаг может быть короче на записи с другим шагом кадров.
        count = int(np.ceil(duration / h - 1e-10))
        grid = self.initial_time + h * np.arange(max(1, count) + 1)
        grid[-1] = times[-1]
        if project_geometry:
            # На обычной сетке записи точки уже совпадают с шагами Эйлера.
            idx = np.searchsorted(grid, times).clip(1, len(grid) - 1)
            missing = np.minimum(abs(times-grid[idx]), abs(times-grid[idx-1])) > 1e-10
            grid = np.sort(np.r_[grid, times[missing]])
        offset = len(self.history_time) - 1
        history_time = np.r_[self.history_time[:-1], grid]
        history_positions = np.empty((len(history_time), self.n, 2))
        history_positions[:offset] = self.history_positions[:-1]
        history_positions[offset] = self.initial_positions
        center = np.asarray(self.arena['center'])
        nfev = 0
        try:
            for j in range(offset, len(history_time) - 1):
                def history(query):
                    end = int(np.searchsorted(history_time[:j + 1], query, side='left'))
                    left = max(0, end - 1)
                    right = min(j + 1, end + 1)
                    return interpolate_positions(query, history_time[left:right],
                                                 history_positions[left:right])

                rate = self.rates(history_time[j], history_positions[j], history)
                nfev += 1
                state = history_positions[j] + (history_time[j + 1] - history_time[j]) * rate
                if not np.isfinite(state).all():
                    raise ValueError('Эйлер: NaN/Inf в траектории')
                if (max_radius_factor is not None and np.max(np.linalg.norm(state - center, axis=-1))
                        > max_radius_factor * self.arena['radius']):
                    raise ValueError('Эйлер: превышен контрольный радиус интегрирования')
                if project_geometry:
                    state = project_positions(state, self.arena, self.config.robot_diameter)
                history_positions[j + 1] = state
            prediction = interpolate_positions(times, grid, history_positions[offset:])
            return {'success': True, 'time': times, 'positions': prediction, 'nfev': nfev}
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            return {'success': False, 'reason': str(exc), 'nfev': nfev}


def torch_interpolate(query, times, values):
    """Линейная интерполяция фиксированной истории без разрыва градиента по query."""
    import torch
    q = query.reshape(-1)
    if bool((q < times[0]-1e-6).any()) or bool((q > times[-1]+1e-6).any()):
        raise ValueError('Запрос за пределами начальной истории')
    j = torch.searchsorted(times, q.contiguous()).clamp(1, len(times)-1)
    weight = ((q-times[j-1])/(times[j]-times[j-1])).reshape(-1, 1, 1)
    return values[j-1] + weight*(values[j]-values[j-1])


def make_network(system, duration, neurons=32):
    import torch
    class TrajectoryNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('initial', torch.tensor(system.initial_positions.ravel(), dtype=torch.float32))
            self.register_buffer('duration', torch.tensor(float(duration)))
            self.core = torch.nn.Sequential(torch.nn.Linear(1, neurons), torch.nn.Tanh(),
                                            torch.nn.Linear(neurons, neurons), torch.nn.Tanh(),
                                            torch.nn.Linear(neurons, 2*system.n))
            torch.nn.init.zeros_(self.core[-1].weight)
            torch.nn.init.zeros_(self.core[-1].bias)
        def forward(self, local_time):
            return self.initial + local_time*self.core(local_time/self.duration)
    return TrajectoryNetwork()


class TorchContext:
    def __init__(self, system, net):
        import torch
        self.system, self.net = system, net
        par = next(net.parameters())
        self.history_time = torch.as_tensor(system.history_time-system.initial_time, device=par.device, dtype=par.dtype)
        self.history_positions = torch.as_tensor(system.history_positions, device=par.device, dtype=par.dtype)
        if system.measured_angles is not None:
            angle_time, angles = system.measured_angles
            self.angle_time = par.new_tensor(angle_time-system.initial_time)
            self.angles = par.new_tensor(angles[..., None])
            if system.config.angular_velocity_window is not None:
                self.omega_time = self.angle_time.double()
                self.omega_angles = par.new_tensor(angles[..., None], dtype=torch.float64)
            if system.config.revolution_displacement:
                self.angle_times_numpy = self.angle_time.detach().cpu().numpy().astype(float)
        self.turn_grid = self.turn_queries = None

    def positions(self, local_time):
        import torch
        t = local_time.reshape(-1, 1)
        future = self.net(t.clamp_min(0)).reshape(-1, self.system.n, 2)
        if bool((t < 0).any()):
            hist = torch_interpolate(t.clamp_max(0), self.history_time, self.history_positions)
            return torch.where((t < 0).reshape(-1, 1, 1), hist, future)
        return future

    def values(self, grid, robot):
        import torch
        system = self.system
        p = self.positions(grid)
        tok = {}
        for name, near, far in system.config.lag_windows:
            recent = self.positions(grid - near*system.dt) if near else p
            v = (recent - self.positions(grid - far*system.dt)) / ((far - near)*system.dt)
            tok.update({f'{name}_x': v[..., 0], f'{name}_y': v[..., 1]})
        if system.config.contacts or system.config.walls:
            push, wall = geometry_torch(p, system.arena, system.config)
            if system.config.contacts:
                tok.update(push_x=push[..., 0], push_y=push[..., 1])
            if system.config.walls:
                tok.update(wall_x=wall[..., 0], wall_y=wall[..., 1])
        t = grid[:, 0:1] + system.initial_time
        if system.measured_angles is None:
            phase = t*p.new_tensor(system.omega) + p.new_tensor(system.phi0)
        else:
            phase = torch_interpolate(grid[:, 0], self.angle_time, self.angles).squeeze(-1)
        window = system.config.angular_velocity_window
        if window is not None:
            if system.measured_angles is None:
                tok['omega_mean'] = torch.ones_like(phase)*p.new_tensor(system.omega)
            else:
                duration = window*system.dt
                now = grid[:, 0].double()
                current = torch_interpolate(now, self.omega_time, self.omega_angles).squeeze(-1)
                past = torch_interpolate(now-duration, self.omega_time, self.omega_angles).squeeze(-1)
                tok['omega_mean'] = ((current-past)/duration).to(p.dtype)
        if system.config.np_in:
            drive = torch.stack(propulsion(phase, p.new_tensor(system.propulsion_coefficients),
                                           torch.sin, torch.cos), dim=-1)
            unit, contact = contact_torch(p, system.config)
            inward = neighbour_inward(unit, contact, drive)
            tok.update(np_in_x=inward[..., 0], np_in_y=inward[..., 1])
        phi = phase[:, robot:robot+1]
        selector = system.selectors[robot]
        extra = {name: value[:, robot:robot+1] for name, value in tok.items()}
        if system.config.revolution_displacement:
            query = grid[:, 0].detach().cpu().numpy().astype(float)
            if not np.array_equal(query, self.turn_grid):
                earlier = (query[:, None]-system.revolution_delay if system.measured_angles is None
                           else revolution_times(query, self.angle_times_numpy, system.measured_angles[1]))
                if not np.isfinite(earlier).all():
                    raise ValueError('TEDEouS: недостаточно истории полного оборота')
                self.turn_grid = query
                self.turn_queries = p.new_tensor(earlier)
            delta = p[:, robot] - self.positions(self.turn_queries[:, robot])[:, robot]
            extra.update(rev_dx=delta[:, 0:1], rev_dy=delta[:, 1:2])
        return (t, p[:, robot, 0:1], p[:, robot, 1:2], phi, torch.sin(phi), torch.cos(phi),
                *(extra[name] for name in selector.extra_tokens))


def build_dynamic_operators(system, net):
    import torch
    context = TorchContext(system, net)
    operators = []
    for robot, (selector, (matrix, vector)) in enumerate(zip(system.selectors, system.operators)):
        args = (T, X, Y, PHI, SIN_ANG, COS_ANG, *selector.token_symbols.values())
        def coefficient(expr, robot=robot, args=args):
            function = sp.lambdify(args, expr, modules=[{'sin': torch.sin, 'cos': torch.cos, 'exp': torch.exp}])
            def evaluate(grid):
                value = function(*context.values(grid, robot))
                return value*torch.ones_like(grid[:, 0:1])
            return evaluate
        for component in range(2):
            equation = {}
            for j in range(2):
                if matrix[component, j] != 0:
                    equation[f'derivative_{j}'] = {'coeff': coefficient(matrix[component, j]),
                                                   'term': [0], 'pow': 1, 'var': 2*robot+j}
            equation['right_part'] = {'coeff': coefficient(-vector[component, 0]),
                                      'term': [None], 'pow': 0, 'var': 2*robot}
            operators.append(equation)
    return operators


class SolveSwarmEquations:
    def __init__(self, system, times, device='cpu', epochs=1000, neurons=32, lr=1e-3, seed=42, info_string_every=100):
        self.system = system
        self.times = np.asarray(times, float)
        self.device, self.epochs, self.neurons, self.lr, self.seed = device, epochs, neurons, lr, seed
        self.info_string_every = info_string_every
        if len(self.times) < 3 or np.any(np.diff(self.times) <= 0) or abs(self.times[0]-system.initial_time) > 1e-8:
            raise ValueError('Нужна возрастающая сетка из >=3 точек от initial_time')

    def solve(self):
        import torch
        from tedeous.device import solver_device
        from tedeous.data import Domain, Conditions, Equation
        from tedeous.model import Model
        from tedeous.optimizers.optimizer import Optimizer
        solver_device(self.device)
        torch.manual_seed(self.seed)
        local = self.times-self.system.initial_time
        net = make_network(self.system, local[-1], self.neurons).to(self.device)
        domain = Domain()
        domain.variable('t', torch.as_tensor(local, dtype=torch.float32, device=self.device), len(local), dtype='float32')
        conditions = Conditions()
        for k, value in enumerate(self.system.initial_positions.ravel()):
            conditions.dirichlet({'t': 0.}, value=float(value), var=k)
        equations = Equation()
        from converter.converter_fixes import swarm_to_tedeous
        for operator in swarm_to_tedeous(self.system, net):
            equations.add(operator)
        model = Model(net, domain, equations, conditions)
        model.compile('autograd', lambda_operator=1, lambda_bound=1)

        from tedeous.callbacks.callback import Callback
        frequency = self.info_string_every
        class TrainingLog(Callback):
            def on_epoch_end(self, logs=None):
                step = int(self.model.t)
                if frequency and (step == 1 or step % frequency == 0):
                    loss = self.model.cur_loss
                    value = float(loss.detach().cpu()) if isinstance(loss, torch.Tensor) else float(loss)
                    print(f'TEDEouS: эпоха {step}, loss={value:.8g}', flush=True)
            def on_train_end(self, logs=None):
                loss = self.model.cur_loss
                value = float(loss.detach().cpu()) if isinstance(loss, torch.Tensor) else float(loss)
                print(f'TEDEouS завершён: шаг {self.model.t}, loss={value:.8g}', flush=True)
        callbacks = [TrainingLog()] if frequency else []
        model.train(Optimizer('Adam', {'lr': self.lr}), self.epochs, save_model=False, callbacks=callbacks)
        self.model_ = model
        return model, {'time': self.system.initial_time, 'positions': self.system.initial_positions.tolist()}

    def predict(self, model=None, times=None, allow_extrapolation=False):
        import torch
        if model is None:
            if not hasattr(self, 'model_'):
                raise RuntimeError('Сначала вызовите solve() или передайте обученный model')
            model = self.model_
        query = self.times if times is None else np.asarray(times, dtype=float)
        if query.ndim != 1 or len(query) == 0 or not np.isfinite(query).all():
            raise ValueError('times: непустой конечный одномерный массив')
        if np.any(np.diff(query) <= 0):
            raise ValueError('times должны строго возрастать')
        if query[0] < self.times[0] - 1e-9:
            raise ValueError('Запрос до начала train-задачи не поддержан')
        if query[-1] > self.times[-1] + 1e-9 and not allow_extrapolation:
            raise ValueError('Время вне train: явно задайте allow_extrapolation=True')
        net = model.net
        par = next(net.parameters())

        grid = torch.as_tensor(query-self.system.initial_time,
                               dtype=par.dtype, device=par.device).reshape(-1, 1)
        net.eval()
        with torch.no_grad():
            prediction = net(grid).reshape(len(grid), self.system.n, 2)
        return prediction.cpu().numpy()


    def diagnostics(self, model=None):
        import torch
        net = (self.model_ if model is None else model).net
        par = next(net.parameters())
        grid = torch.as_tensor(self.times-self.system.initial_time, dtype=par.dtype, device=par.device).reshape(-1, 1)
        grid.requires_grad_(True)
        output = net(grid)
        derivatives = [torch.autograd.grad(output[:, k].sum(), grid, create_graph=True)[0]
                       for k in range(2*self.system.n)]
        operators = build_dynamic_operators(self.system, net)
        residuals = []
        for eq in operators:
            residual = eq['right_part']['coeff'](grid)
            for name, term in eq.items():
                if name != 'right_part':
                    residual = residual + term['coeff'](grid)*derivatives[term['var']]
            residuals.append(residual)
        residual = torch.cat(residuals, dim=1).detach().cpu().numpy()
        initial_error = float(np.max(np.abs(output[0].detach().cpu().numpy()-self.system.initial_positions.ravel())))
        return {'residual_rmse': float(np.sqrt(np.mean(residual**2))),
                'residual_rmse_per_equation': np.sqrt(np.mean(residual**2, axis=0)).tolist(),
                'initial_condition_max_error': initial_error,
                'epochs_requested': self.epochs}
