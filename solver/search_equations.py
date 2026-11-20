import torch
import re
import numpy as np
import epde
import os
import sys
from contextlib import redirect_stdout, nullcontext
from tqdm.auto import tqdm



class SearchEquations:
    FIRST_DERIVATIVES = ("dx/dx0", "dy/dx0")

    def __init__(
        self,
        data,
        set_preprocessor: bool,
        parameters: list,
        epochs: int,
        max_axis_idx: int = 0,
        max_deriv_order=(1,),
        data_fun_pow: int = 2,
        equation_terms_max_number: int = 6,
        angle_tokens: tuple = (),
        include_time: bool = False,
        variable_names=("x", "y"),
        derivatives=None,
        extra_tokens=None,
        seed=None,
        verbose_output=False,
        equation_factors_max_number=None,
        sparsity_cls=None,
        sparsity_kwargs=None,
        additional_token_power=1,
    ):
        # По умолчанию прежний поиск системы; для отдельного — ("x",) или ("y",).
        self.variable_names = tuple(variable_names)
        if self.variable_names not in (("x", "y"), ("x",), ("y",)):
            raise ValueError("variable_names: ('x', 'y'), ('x',) или ('y',)")
        self.FIRST_DERIVATIVES = tuple(f"d{name}/dx0" for name in self.variable_names)
        # Входные данные и настройки
        self.data = data
        self.set_preprocessor = set_preprocessor
        self.parameters = parameters
        self.epochs = epochs
        self.max_axis_idx = max_axis_idx
        self.max_deriv_order = max_deriv_order
        self.data_fun_pow = data_fun_pow
        self.equation_terms_max_number = equation_terms_max_number
        self.angle_tokens = angle_tokens
        self.include_time = include_time
        # Готовые первые производные: {"x": dx_dt, "y": dy_dt}.
        self.extra_tokens = {} if extra_tokens is None else dict(extra_tokens)
        self.seed = seed
        self.verbose_output = verbose_output
        self.equation_factors_max_number = equation_factors_max_number
        self.sparsity_cls = sparsity_cls
        self.sparsity_kwargs = sparsity_kwargs
        self.additional_token_power = additional_token_power
        self.input_derivatives = derivatives
        # Результаты, которые появятся после поиска
        self.epde_search_obj_ = None
        self.equations_ = None
        self.derivatives_ = None

        # Результаты выбора лучшей системы
        self.best_equation_ = None
        self.best_score_ = None
        self.ranking_ = None

    def search(self):

        if self.seed is not None:
            import random
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
        device = 'cpu'#"cuda" if torch.cuda.is_available() else "cpu"
        # if torch.cuda.is_available():
        #    torch.cuda.set_per_process_memory_fraction(
         #       0.7,
         #       device=0,
         #       )

        # Сбрасываем результаты предыдущего поиска
        self.equations_ = None
        self.derivatives_ = None
        self.epde_search_obj_ = None
        self.best_equation_ = None
        self.best_score_ = None
        self.ranking_ = None

        poly_window, popsize, sigma, bnd = self.parameters
        if len(self.data) != 6:
            raise ValueError("Ожидаются [t, x, y, phi, sin_phi, cos_phi]")
        self.data = [np.asarray(v, dtype=float).reshape(-1) for v in self.data]
        n = len(self.data[0])
        if n < 3 or any(len(v) != n or not np.all(np.isfinite(v)) for v in self.data):
            raise ValueError("Нужны конечные массивы одинаковой длины >= 3")
        if np.any(np.diff(self.data[0]) <= 0):
            raise ValueError("Время должно строго возрастать")
        if not isinstance(bnd, (int, np.integer)) or bnd < 0 or 2 * bnd >= n:
            raise ValueError("boundary должен оставлять внутренние точки")
        if self.set_preprocessor and (poly_window % 2 != 1 or poly_window > n):
            raise ValueError("poly_window должен быть нечётным и <= длины данных")
        unknown = set(self.angle_tokens) - {"phi", "sin_ang", "cos_ang"}
        if unknown:
            raise ValueError(f"Неизвестные угловые токены: {unknown}")

        fit_derivatives = None
        if self.input_derivatives is not None:
            if self.set_preprocessor:
                raise ValueError("Готовые производные требуют set_preprocessor=False")
            orders = np.asarray(self.max_deriv_order).reshape(-1)
            if self.max_axis_idx != 0 or orders.size != 1 or orders[0] != 1:
                raise ValueError("Готовые производные поддержаны для ОДУ первого порядка")
            fit_derivatives = []
            for name in self.variable_names:
                value = np.asarray(self.input_derivatives[name], dtype=float)
                if value.shape not in ((n,), (n, 1)) or not np.isfinite(value).all():
                    raise ValueError(f"Производная {name}: нужен конечный массив (n,) или (n, 1)")
                fit_derivatives.append(value.reshape(n, 1).copy())

        quiet_params = {
            "show_iter_idx": True,        # Номера эпох и секторов
            "show_iter_fitness": True,    # Значения fitness и уравнения
            "show_iter_stats": False,      # Статистика итераций
            "show_ann_loss": False,        # Ошибка обучения нейросети
            "candidate_objectives": False,
            "plot_DE_solutions": False,
            "show_warnings": True,         # Предупреждения оставляем видимыми
        }


        sparsity = {} if self.sparsity_cls is None else {"sparsity_cls": self.sparsity_cls}
        if self.sparsity_kwargs is not None:
            sparsity["sparsity_kwargs"] = self.sparsity_kwargs
        search_obj = epde.EpdeSearch(
            device=device,
            use_solver=False,
            coordinate_tensors=[self.data[0]],
            multiobjective_mode=True,
            boundary=bnd,
            verbose_params=quiet_params,
            **sparsity,
        )
        if self.set_preprocessor:
            search_obj.set_preprocessor(
                default_preprocessor_type="poly",
                preprocessor_kwargs={
                    "use_smoothing": sigma > 0,
                    "sigma": sigma,
                    "polynomial_window": poly_window
                }
            )

        factors_max_number = self.equation_factors_max_number
        if factors_max_number is None:
            factors_max_number = {"factors_num": [1, 2], "probas": [0.8, 0.2]}

        available_angle_tokens = {
            "phi": self.data[3],
            "sin_ang": self.data[4],
            "cos_ang": self.data[5]
        }

        selected_angle_tokens = {
            name: available_angle_tokens[name]
            for name in self.angle_tokens
        }

        additional_tokens = []

        if selected_angle_tokens:
            angle_token = epde.CacheStoredTokens(
                token_type="angle",
                token_labels=list(selected_angle_tokens),
                token_tensors=selected_angle_tokens,
                params_ranges={"power": (1, self.additional_token_power)},
                params_equality_ranges=None,
                meaningful=True
            )

            additional_tokens.append(angle_token)

        if self.extra_tokens:
            reserved = {"x", "y", "t", "phi", "sin_ang", "cos_ang"}
            arrays = {}
            for name, values in self.extra_tokens.items():
                if not name.isidentifier() or name in reserved:
                    raise ValueError(f"Недопустимое имя дополнительного токена: {name}")
                values = np.asarray(values, dtype=float).reshape(-1)
                if len(values) != n or not np.isfinite(values).all():
                    raise ValueError(f"Токен {name}: нужен конечный массив длины {n}")
                # Нулевой контактный токен не добавляем в поиск; его формула остаётся в конфигурации
                if np.linalg.norm(values) > 1e-12:
                    arrays[name] = values
            if arrays:
                additional_tokens.append(epde.CacheStoredTokens(
                    token_type="swarm_context", token_labels=list(arrays), token_tensors=arrays,
                    params_ranges={"power": (1, self.additional_token_power)}, params_equality_ranges=None,
                    meaningful=True))

        if self.include_time:
            additional_tokens.append(epde.CacheStoredTokens(
                token_type="time", token_labels=["t"], token_tensors={"t": self.data[0]},
                params_ranges={"power": (1, self.additional_token_power)},
                params_equality_ranges=None, meaningful=True,
            ))

        other_coordinates = {
            name: self.data[index]
            for name, index in (("x", 1), ("y", 2))
            if name not in self.variable_names
        }
        if other_coordinates:
            additional_tokens.append(epde.CacheStoredTokens(
                token_type="other_coordinate",
                token_labels=list(other_coordinates),
                token_tensors=other_coordinates,
                params_ranges={"power": (1, self.data_fun_pow)},
                params_equality_ranges=None,
                meaningful=True,
            ))
        selected_indices = [
            0 if name == "x" else 1
            for name in self.variable_names
        ]

        # Создаём полосу прогресса
        with tqdm(
            total=self.epochs,
            desc="Поиск уравнений",
            unit="эпоха",
            file=sys.stderr,
        ) as progress:

            # EPDE вызывает эту функцию после каждой эпохи
            def update_progress(snapshot, epoch_idx):
                progress.update(1)
                return False

            # Настраиваем оптимизатор и подключаем callback
            search_obj.set_moeadd_params(
                population_size=popsize,
                training_epochs=self.epochs,
                early_stopping_callback=update_progress,
            )

            # Подавляем обычные print() во время поиска
            with open(os.devnull, "w") as sink:
                with (nullcontext() if self.verbose_output else redirect_stdout(sink)):

            
                    search_obj.fit(
                        data=[
                            self.data[index + 1]
                            for index in selected_indices
                        ],
                        derivs=fit_derivatives,
                        variable_names=list(self.variable_names),
                        max_deriv_order=self.max_deriv_order,
                        equation_terms_max_number=(
                            self.equation_terms_max_number
                        ),
                        data_fun_pow=self.data_fun_pow,
                        additional_tokens=additional_tokens,
                        equation_factors_max_number=factors_max_number,
                        **({"eq_sparsity_interval": (1e-6, 1)} if self.sparsity_cls is None else {}),
                    )

        # Сохраняем результаты в атрибутах объекта
        self.equations_ = search_obj.equations(
            only_print=False,
            only_str=False,
            num=4,
        )

        self.derivatives_ = (self.input_derivatives if self.input_derivatives is not None
                             else search_obj.saved_derivaties)
        self.epde_search_obj_ = search_obj

        return self.equations_, self.derivatives_

        
    @staticmethod
    def inspect_term(term_text):
        factors = []
        numeric_coefficient = 1.0

        for factor_text in term_text.split("*"):
            factor_text = factor_text.strip()

            factor_name = re.sub(
                r"\{[^}]*\}", "", factor_text
            ).strip()

            try:
                numeric_coefficient *= float(factor_name)
                continue
            except ValueError:
                pass

            power_match = re.search(
                r"power\s*:\s*([^,}]+)",
                factor_text
            )

            power = (
                float(power_match.group(1))
                if power_match
                else 1.0
            )

            if power != 0:
                factors.append((factor_name, power))

        if numeric_coefficient == 0:
            return set(), False

        derivatives = {
            name
            for name, power in factors
            if name in SearchEquations.FIRST_DERIVATIVES
        }

        derivative_power = any(
            name in SearchEquations.FIRST_DERIVATIVES
            and power != 1
            for name, power in factors
        )

        derivative_product = (
            bool(derivatives) and len(factors) > 1
        )

        return derivatives, (
            derivative_product or derivative_power
        )

    def select_best(
        self,
        product_weight=30.0,
        missing_weight=100.0,
        verbose=True
    ):


        if self.equations_ is None:
            raise RuntimeError(
                "Уравнения ещё не найдены. "
                "Сначала вызовите search()."
            )

        solutions = [
            solution
            for level in self.equations_
            for solution in level
        ]

        candidates = []
        var_num = len(self.FIRST_DERIVATIVES)

        for solution in solutions:
            equations = list(solution.vals)

            if len(equations) != var_num:
                raise ValueError(
                    f"Ожидалось {var_num} уравнения, "
                    f"получено {len(equations)}."
                )

            obj = np.asarray(
                solution.obj_fun, dtype=float
            ).reshape(-1)

            if obj.size < var_num:
                raise ValueError(
                    "В obj_fun недостаточно значений."
                )

            quality_values = obj[:var_num]

            if not np.all(np.isfinite(quality_values)):
                continue

            quality = float(np.sum(quality_values))

            equations_text = []
            missing_count = 0
            bad_terms = []

            for equation_index, equation in enumerate(equations):
                text = equation.text_form

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        "Не удалось получить текст уравнения."
                    )

                equations_text.append(text)
                found_derivatives = set()

                for side in text.split("="):
                    terms = re.split(r"\s+\+\s+", side.strip())

                    for term_text in terms:
                        derivatives, penalize = (
                            self.inspect_term(term_text)
                        )

                        found_derivatives.update(derivatives)

                        if penalize:
                            bad_terms.append(
                                (equation_index, term_text.strip())
                            )

                required = self.FIRST_DERIVATIVES[
                    equation_index
                ]

                if required not in found_derivatives:
                    missing_count += 1

            derivative_penalty = (
                missing_weight * missing_count
            )

            product_penalty = (
                product_weight * len(bad_terms)
            )

            score = (
                quality
                + derivative_penalty
                + product_penalty
            )

            candidates.append({
                "solution": solution,
                "texts": equations_text,
                "quality_values": quality_values.copy(),
                "quality": quality,
                "derivative_penalty": derivative_penalty,
                "product_penalty": product_penalty,
                "bad_terms": bad_terms,
                "score": score
            })

        if not candidates:
            raise ValueError(
                "Нет кандидатов с конечными значениями качества."
            )

        candidates.sort(
            key=lambda candidate: candidate["score"]
        )

        # Сохраняем результаты отбора
        self.ranking_ = candidates
        self.best_score_ = candidates[0]["score"]
        self.best_equation_ = candidates[0]["solution"].vals

        if verbose:
            self.print_ranking()

        return self.best_equation_

    def print_ranking(self):

        if self.ranking_ is None:
            raise RuntimeError(
                "Сначала вызовите select_best()."
            )

        print("\n========== РЕЙТИНГ ==========")

        for i, candidate in enumerate(self.ranking_):
            print(
                f"{i}: "
                f"errors={candidate['quality_values']}, "
                f"quality={candidate['quality']:.6g}, "
                f"missing_penalty="
                f"{candidate['derivative_penalty']:.6g}, "
                f"product_penalty="
                f"{candidate['product_penalty']:.6g}, "
                f"score={candidate['score']:.6g}"
            )

        best = self.ranking_[0]

        print("\n========== ВЫБРАННАЯ СИСТЕМА ==========")

        for equation_text in best["texts"]:
            print(equation_text)

        print("\nШтрафуемые члены выбранной системы:")

        if best["bad_terms"]:
            for equation_index, term_text in best["bad_terms"]:
                print(
                    f"Уравнение {equation_index}: {term_text}"
                )
        else:
            print("Нет.")


