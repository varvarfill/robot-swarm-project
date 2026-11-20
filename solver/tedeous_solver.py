from tedeous.data import Domain, Conditions, Equation
from tedeous.model import Model
from tedeous.callbacks import early_stopping, adaptive_lambda
from tedeous.optimizers.optimizer import Optimizer
from tedeous.device import solver_device
import numpy as np
import torch
from converter.converter_fixes import make_time_dependent_coefficients, prepare_coefficients

class SolveEquations:
    def __init__(self, data, equations, device="cuda", epochs=5000, save_model=False):
        self.data = data
        self.equations = equations
        self.device = device
        self.epochs = epochs
        self.save_model = save_model
        self.grid_ = None
        self.time_offset_ = None


    def solve(self):
        solver_device(self.device)
        if len(self.equations) != 2:
            raise ValueError("Для сети x,y требуется ровно два уравнения")

        domain = Domain()
    # Исходное абсолютное время
        t_data_absolute = np.asarray(self.data[0], dtype=float).reshape(-1)

    # Локальное время: начинаем каждый интервал с 0
        if (len(t_data_absolute) < 3 or not np.all(np.isfinite(t_data_absolute))
                or np.any(np.diff(t_data_absolute) <= 0)):
            raise ValueError("Нужно >= 3 конечных возрастающих времён")
        if any(len(self.data[i]) != len(t_data_absolute) for i in (1, 2)):
            raise ValueError("Длины t, x, y должны совпадать")
        t_data = t_data_absolute - t_data_absolute[0]
        self.time_offset_ = float(t_data_absolute[0])

        t_start = float(t_data[0])       # 0
        t_end = float(t_data[-1])        # 7.96

        domain.variable(
            't',
            torch.as_tensor(t_data, dtype=torch.float32),
            len(t_data),
            dtype='float32'
        )

        grid = domain.variable_dict['t'].reshape(-1, 1)
        self.grid_ = grid

        print('DOMAIN GRID:', grid.shape)
        print('TIME:', t_data[0], '->', t_data[-1])

        equations = prepare_coefficients(
            self.equations, grid, time_offset=float(t_data_absolute[0])
        )
    
    # задаем условия
        x0 = float(self.data[1][0])
        y0 = float(self.data[2][0])

        bound = Conditions()

        bound.dirichlet(
            {"t": t_start},
            value=x0,
            var=0,
        )

        bound.dirichlet(
            {"t": t_start},
            value=y0,
            var=1,
        )
        start_conditions = {
            "t": t_start,
            "x": x0,
            "y": y0,
            }
    # задаем уравнение 
        equation = Equation()

        u = equations[0]
        v = equations[1]
    
        equation.add(u)
        equation.add(v)

        # архитектура нейронной сети
        neurons = 50

        net = torch.nn.Sequential(
            torch.nn.Linear(1, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, neurons),
            torch.nn.Tanh(),
            torch.nn.Linear(neurons, 2)
        )

        for m in net.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_normal_(m.weight)
                torch.nn.init.zeros_(m.bias)

        print("GRID:", grid.shape)

        for i, eq in enumerate(equations):
            print(f"\nEQUATION {i}")
            for name, term in eq.items():
                print(name)
                print(term)
                print("coeff type:", type(term['coeff']))
                if isinstance(term['coeff'], torch.Tensor):
                    print("coeff shape:", term['coeff'].shape)

        model = Model(net, domain, equation, bound)

        model.compile('autograd', lambda_operator=1, lambda_bound=1000)

        cb_es = early_stopping.EarlyStopping(eps=1e-5,
                                     loss_window=100,
                                     no_improvement_patience=1000,
                                     patience=10,
                                     info_string_every=5,
                                     randomize_parameter=1e-5)

        cb_lambda = adaptive_lambda.AdaptiveLambda(sampling_N=2)

        optimizer = Optimizer('Adam', {'lr': 1e-5})

        model.train(optimizer, self.epochs, save_model=self.save_model, callbacks=[cb_es, cb_lambda])
        return model, start_conditions

from solver.swarm_solver import SolveSwarmEquations
