
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp


# Набор символов для разбора уравнений, а не выходы EPDE.
T, X, Y, PHI, SIN_ANG, COS_ANG = sp.symbols(
    "t x y phi sin_ang cos_ang", real=True
)
VX, VY = sp.symbols("vx vy", real=True)
SYMBOLS = {
    "t": T, "x": X, "y": Y, "phi": PHI,
    "sin_ang": SIN_ANG, "cos_ang": COS_ANG,
    "vx": VX, "vy": VY,
    "pi": sp.pi,
}
FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp}

# Например: dx/dx0{power: 1.0} -> (vx**(1.0));
# x{power: 2} -> (x**(2)). Другие параметры токенов пока запрещены.
TOKEN_WITH_PARAMS = re.compile(
    r"(?P<name>d[A-Za-z_]\w*/dx\d+|[A-Za-z_]\w*)\{(?P<params>[^{}]*)\}"
)


def _prepare_text(source: str) -> str:
    def replace_token(match: re.Match) -> str:
        name = match.group("name")
        raw = match.group("params")
        properties = {}
        for item in raw.split(","):
            if ":" not in item:
                raise ValueError(f"Неизвестный параметр токена: {item!r}")
            key, value = map(str.strip, item.split(":", 1))
            properties[key] = value
        if set(properties) != {"power"}:
            raise ValueError(
                f"У токена {name!r} параметры {properties}; "
                "селектор понимает только power."
            )
        try:
            power = float(properties["power"])
        except ValueError as exc:
            raise ValueError(f"Некорректная степень: {properties['power']}") from exc
        if not np.isfinite(power):
            raise ValueError("Не конечная степень токена")
        return f"({name}**({properties['power']}))"

    text = TOKEN_WITH_PARAMS.sub(replace_token, source)
    # Неизвестные токены с фигурными скобками и прочая нотация не проходят молча.
    if "{" in text or "}" in text:
        raise ValueError(f"Не удалось разобрать токены EPDE: {text}")
    text = re.sub(r"\bdx/dx0\b", "vx", text)
    text = re.sub(r"\bdy/dx0\b", "vy", text)
    if re.search(r"\bd[A-Za-z_]\w*/dx\d+\b", text):
        raise ValueError("Есть неподдерживаемая производная (требуется только x', y')")
    return text


def _safe_expression(source: str, symbols=None) -> sp.Expr:
    symbols = SYMBOLS if symbols is None else symbols
    operators = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a ** b,
    }

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Точное чтение числа (1.0 -> 1) важно для sp.linear_eq_to_matrix.
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id in symbols:
            return symbols[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return visit(node.operand)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1
                and not node.keywords):
            return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError(f"Неподдерживаемое выражение EPDE: {ast.dump(node)}")

    try:
        return visit(ast.parse(_prepare_text(source).strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError) as exc:
        raise ValueError(f"Не удалось разобрать {source!r}: {exc}") from exc


def parse_equation(text: str, symbols=None) -> sp.Expr:
    """Для 'левая = правая' вернуть F = левая - правая = 0."""
    if not isinstance(text, str) or text.count("=") != 1:
        raise ValueError(f"Ожидается одно равенство: {text!r}")
    left, right = text.split("=")
    return sp.expand(_safe_expression(left, symbols) - _safe_expression(right, symbols))


def _unwrap_archive(archive):
    for level in archive:
        if hasattr(level, "vals"):
            yield level
        else:
            for solution in level:
                if not hasattr(solution, "vals"):
                    raise ValueError("Элемент архива не имеет solution.vals")
                yield solution


@dataclass
class Candidate:
    solution: object
    texts: list[str]
    valid: bool = False
    reason: str = "не проверено"
    matrix: object = None           #
    rhs: object = None              
    condition_max: float = np.inf
    min_relative_row_norm: float = 0.0
    velocity_prediction: np.ndarray | None = None
    velocity_rmse: float = np.inf
    velocity_nrmse: float = np.inf
    complexity: int = 0
    score: float = np.inf
    obj_fun_raw: np.ndarray = field(default_factory=lambda: np.array([]))
    epde_q: np.ndarray = field(default_factory=lambda: np.array([]))
    epde_c: np.ndarray = field(default_factory=lambda: np.array([]))


class EquationSelector:
    def __init__(
        self,
        data,
        *,
        dx_dt=None,
        dy_dt=None,
        complexity_weight=0, #0.005
        condition_max=1e6,
        min_relative_row_norm=1e-3,
        min_speed_scale=1e-8,
        grid_factor=4,
        boundary=1,
        extra_tokens=None,
        angle_model=None,
        allow_token_derivative_products=True,
        variable_names=("x", "y"),
    ):
        
        if len(data) < 4:
            raise ValueError("Ожидаются как минимум [t, x, y, phi]")
        self.t, self.x, self.y, self.phi = (
            np.asarray(v, dtype=float).reshape(-1) for v in data[:4]
        )
        n = len(self.t)
        if n < 4 or any(len(a) != n or not np.all(np.isfinite(a))
                        for a in (self.t, self.x, self.y, self.phi)):
            raise ValueError("Все массивы должны иметь одинаковую длину >= 4 и быть конечными")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("Моменты времени должны строго возрастать")
        if boundary < 0 or 2 * boundary >= n:
            raise ValueError("Неправильная ширина исключаемой границы")
        self.variable_names = tuple(variable_names)
        if self.variable_names not in (("x", "y"), ("x",), ("y",)):
            raise ValueError("variable_names: ('x', 'y'), ('x',) или ('y',)")
        self.rate_symbols = tuple({"x": VX, "y": VY}[name] for name in self.variable_names)
        self.boundary = int(boundary)
        self.grid_factor = max(1, int(grid_factor))
        self.complexity_weight = float(complexity_weight)
        self.condition_limit = float(condition_max)
        self.relative_row_limit = float(min_relative_row_norm)
        self.min_speed_scale = float(min_speed_scale)
        self.vx_ref = (np.gradient(self.x, self.t, edge_order=2) if dx_dt is None
                       else np.asarray(dx_dt, dtype=float).reshape(-1))
        self.vy_ref = (np.gradient(self.y, self.t, edge_order=2) if dy_dt is None
                       else np.asarray(dy_dt, dtype=float).reshape(-1))
        for v in (self.vx_ref, self.vy_ref):
            if len(v) != n or not np.all(np.isfinite(v)):
                raise ValueError("Неверная длина или значения производных")
        self.extra_tokens = {} if extra_tokens is None else {
            name: np.asarray(value, dtype=float).reshape(-1) for name, value in extra_tokens.items()}
        for name, value in self.extra_tokens.items():
            if not name.isidentifier() or name in SYMBOLS or len(value) != n or not np.isfinite(value).all():
                raise ValueError(f"Неправильный дополнительный токен: {name}")
        self.token_symbols = {name: sp.Symbol(name, real=True) for name in self.extra_tokens}
        self.symbols = dict(SYMBOLS, **self.token_symbols)
        self.allow_token_derivative_products = allow_token_derivative_products
        self.use_measured_angle = angle_model is not None and angle_model.get('mode') == 'measured'
        if angle_model is None:
            # np.unwrap нужен, если экспериментальный угол записан в [-pi, pi].
            self.omega, self.phi0 = np.polyfit(self.t, np.unwrap(self.phi), 1)
        elif not self.use_measured_angle:
            self.set_angle_model(angle_model['omega'], angle_model['phi0'] - angle_model['omega']*angle_model['t0'])
        self.ranking_: list[Candidate] = []

    def set_angle_model(self, omega: float, phi0: float):
        self.omega, self.phi0 = float(omega), float(phi0)
        if not np.isfinite([self.omega, self.phi0]).all():
            raise ValueError("Неверные параметры угла")
        self.use_measured_angle = False

    def _evaluate(self, expr: sp.Expr, t, x, y, token_values=None):
        t, x, y = np.broadcast_arrays(t, x, y)
        if self.use_measured_angle:
            if np.min(t) < self.t[0]-1e-9 or np.max(t) > self.t[-1]+1e-9:
                raise ValueError('Запрос измеренного угла вне заданного интервала')
            phi = np.interp(t, self.t, self.phi)
        else:
            phi = self.omega * t + self.phi0
        values = []
        for name, array in self.extra_tokens.items():
            if token_values is None:
                if np.min(t) < self.t[0]-1e-9 or np.max(t) > self.t[-1]+1e-9:
                    raise ValueError("Вне train нужны токены из текущего состояния, а не наблюдаемого будущего")
                values.append(np.interp(t, self.t, array))
            else:
                values.append(token_values[name])
        fn = sp.lambdify(
            (T, X, Y, PHI, SIN_ANG, COS_ANG, *self.token_symbols.values()), expr, modules="numpy"
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = np.asarray(fn(t, x, y, phi, np.sin(phi), np.cos(phi), *values),
                                dtype=float)
        return np.broadcast_to(result, t.shape)

    def _matrix_values(self, matrix, vec, t, x, y, token_values=None):
        M = np.stack([
            np.stack([self._evaluate(matrix[i, j], t, x, y, token_values)
                      for j in range(matrix.cols)], axis=-1)
            for i in range(matrix.rows)
        ], axis=-2)
        b = np.stack([self._evaluate(vec[i, 0], t, x, y, token_values)
                      for i in range(vec.rows)], axis=-1)
        return M, b

    def _evaluate_candidate(self, candidate: Candidate):
        try:
            expressions = [parse_equation(s, self.symbols) for s in candidate.texts]
            # sp.linear_eq_to_matrix отклоняет vx**2, vx*vy, sin(vx), ...
            M, b = sp.linear_eq_to_matrix(expressions, self.rate_symbols)
            if any(value.has(VX, VY) for value in (*M, *b)):
                raise ValueError("Уравнение зависит от производной другой координаты")
            if (not self.allow_token_derivative_products and self.token_symbols
                    and any(value.has(*self.token_symbols.values()) for value in M)):
                raise ValueError("Новые токены разрешены только без умножения на текущие производные")
            if sp.simplify(M.det()) == 0:
                raise ValueError("Матрица при производных тождественно вырождена: det(M)=0")
            candidate.matrix = M

            # Проверка НЕ ТОЛЬКО на узлах, но и между ними на сгущённой сетке.
            n_dense = max(len(self.t), self.grid_factor * len(self.t))
            td = np.unique(np.r_[self.t, np.linspace(self.t[0], self.t[-1], n_dense)])
            xd = np.interp(td, self.t, self.x)
            yd = np.interp(td, self.t, self.y)
            M_dense, b_dense = self._matrix_values(M, b, td, xd, yd)
            if not np.isfinite(M_dense).all() or not np.isfinite(b_dense).all():
                raise ValueError("Не конечные коэффициенты M или b на траектории")

            # Измерение изменения величины строк M по времени.
            norms = np.linalg.norm(M_dense, axis=-1)
            if np.any(norms < 1e-12):
                raise ValueError("Почти нулевая строка матрицы M")
            relative_norms = norms / norms.max(axis=0, keepdims=True)
            candidate.min_relative_row_norm = float(relative_norms.min())
            if candidate.min_relative_row_norm < self.relative_row_limit:
                raise ValueError("Строка M почти зануляется на рассматриваемом интервале")

            # Условное число оценивается после нормирования строк, чтобы
            # не путать произвольное масштабирование уравнений с вырождением.
            M_normalized = M_dense / norms[..., None]
            singular_values = np.linalg.svd(M_normalized, compute_uv=False)
            smin = singular_values[:, -1]
            smax = singular_values[:, 0]
            candidate.condition_max = float(np.max(smax / np.maximum(smin, 1e-30)))
            if candidate.condition_max > self.condition_limit:
                raise ValueError("Матрица M близка к вырожденной (большое cond(M))")

            # Быстрая оценка векторного поля: M*v = b в узлах измерений.
            M_nodes, b_nodes = self._matrix_values(M, b, self.t, self.x, self.y)
            prediction = np.linalg.solve(M_nodes, b_nodes[..., None])[..., 0]
            if not np.isfinite(prediction).all():
                raise ValueError("Вычисленные скорости не конечны")
            margin = slice(self.boundary, len(self.t) - self.boundary or None)
            refs = {"x": self.vx_ref, "y": self.vy_ref}
            reference = np.stack([refs[name] for name in self.variable_names], axis=-1)[margin]
            delta = prediction[margin] - reference
            candidate.velocity_prediction = prediction
            candidate.velocity_rmse = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
            reference_speed = float(np.sqrt(np.mean(np.sum(reference ** 2, axis=1))))
            candidate.velocity_nrmse = candidate.velocity_rmse / max(
                reference_speed, self.min_speed_scale
            )
            candidate.complexity = int(sum(sp.count_ops(expr) for expr in expressions))
            candidate.score = (
                candidate.velocity_nrmse + self.complexity_weight * candidate.complexity
            )
            # Явная форма нужна для передачи в решатель, однако даже если
            # она упрощается, НЕЛЬЗЯ пропускать проверку первоначальной M.
            candidate.rhs = M.inv() * b
            candidate.valid = True
            candidate.reason = "OK"
        except (ValueError, TypeError, ArithmeticError, sp.PolynomialError,
                np.linalg.LinAlgError, NotImplementedError) as exc:
            candidate.valid = False
            candidate.reason = str(exc)

    def rank(self, archive):
        self.ranking_ = []
        for sol in _unwrap_archive(archive):
            equations = list(sol.vals)
            if len(equations) != len(self.variable_names):
                raise ValueError(f"Ожидалось уравнений: {len(self.variable_names)}")
            candidate = Candidate(
                solution=sol,
                texts=[str(eq.text_form) for eq in equations],
            )

            raw = np.asarray(sol.obj_fun, dtype=float).reshape(-1)
            candidate.obj_fun_raw = raw
            if len(raw) == 4:
                candidate.epde_q = raw[0::2]
                candidate.epde_c = raw[1::2]
            self._evaluate_candidate(candidate)
            self.ranking_.append(candidate)
        self.ranking_.sort(key=lambda c: (not c.valid, c.score))
        if not self.ranking_ or not self.ranking_[0].valid:
            reasons = [c.reason for c in self.ranking_[:5]]
            raise ValueError(f"Нет пригодных систем. Причины: {reasons}")
        return self.ranking_[0]

    def rollout(self, candidate: Candidate, *, t=None, x=None, y=None, joint_system=None):
        from scipy.integrate import solve_ivp

        if joint_system is not None:
            return joint_system.rollout(t)
        if self.variable_names != ("x", "y"):
            raise ValueError("Для прогноза соберите уравнения обеих координат")
        if self.extra_tokens:
            raise ValueError("Для токенов роя передайте joint_system: свободный прогноз требует всех роботов и истории")
        if not candidate.valid or candidate.matrix is None:
            raise ValueError("Нужно передать прошедший структурную проверку Candidate")
        tt = self.t if t is None else np.asarray(t, dtype=float).reshape(-1)
        xx = self.x if x is None else np.asarray(x, dtype=float).reshape(-1)
        yy = self.y if y is None else np.asarray(y, dtype=float).reshape(-1)
        if not (len(tt) >= 2 and len(tt) == len(xx) == len(yy)):
            raise ValueError("t,x,y должны иметь одинаковую длину >= 2")
        if not np.all(np.isfinite([tt, xx, yy])) or np.any(np.diff(tt) <= 0):
            raise ValueError("Неправильный временной ряд")
        # Берём b из F = M*v-b = 0, восстанавливая по исходным уравнениям.
        equations = [parse_equation(s, self.symbols) for s in candidate.texts]
        matrix, vec = sp.linear_eq_to_matrix(equations, [VX, VY])

        def field(t_now, state):
            M_now, b_now = self._matrix_values(
                matrix, vec,
                np.array([t_now]), np.array([state[0]]), np.array([state[1]])
            )
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                rate = np.linalg.solve(M_now[0], b_now[0])
            if not np.all(np.isfinite(rate)):
                raise ValueError("Не конечное поле скоростей при интегрировании")
            return rate

        try:
            result = solve_ivp(
                field, (float(tt[0]), float(tt[-1])),
                [float(xx[0]), float(yy[0])], t_eval=tt,
                rtol=1e-6, atol=1e-8,
            )
            if not result.success or result.y.shape != (2, len(tt)):
                raise ValueError(f"Интегрирование не завершилось: {result.message}")
            delta = result.y.T - np.stack([xx, yy], axis=-1)
            rmse = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
            displacement = np.stack([xx - xx[0], yy - yy[0]], axis=-1)
            scale = float(np.sqrt(np.mean(np.sum(displacement ** 2, axis=1))))
            nrmse = rmse / max(scale, 1e-8)
            # Матрица может вырождаться на вычисленном пути, хотя на
            # измеренном пути была регулярной.
            M_path, _ = self._matrix_values(matrix, vec, tt, result.y[0], result.y[1])
            norms = np.linalg.norm(M_path, axis=-1)
            if np.any(norms < 1e-12):
                raise ValueError("Матрица вырождается на рассчитанной траектории")
            sigmas = np.linalg.svd(M_path / norms[..., None], compute_uv=False)
            condition_on_rollout = float(np.max(sigmas[:, 0] /
                                                 np.maximum(sigmas[:, 1], 1e-30)))
            if condition_on_rollout > self.condition_limit:
                raise ValueError("Плохая обусловленность на рассчитанной траектории")
            return {
                "success": True,
                "rmse": rmse,
                "nrmse": nrmse,
                "condition_max": condition_on_rollout,
                "x_pred": result.y[0],
                "y_pred": result.y[1],
            }
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            return {"success": False, "rmse": np.inf, "nrmse": np.inf,
                    "reason": str(exc)}

    def print_ranking(self, top=10):
        for rank, c in enumerate(self.ranking_[:top], start=1):
            print(f"{rank:2d}. valid={c.valid}, score={c.score:.5g}, "
                  f"vNRMSE={c.velocity_nrmse:.5g}, complexity={c.complexity}, "
                  f"cond_max={c.condition_max:.3g}; {c.reason}")
            for text in c.texts:
                print("     ", text)
