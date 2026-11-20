
import re
import torch
import numpy as np

def prepare_coefficients(equations, grid, time_offset=0.0):
    return [make_time_dependent_coefficients(eq, time_offset=time_offset)
            for eq in equations]

def make_time_dependent_coefficients(ode, time_offset=0.0):
    from copy import deepcopy
    result = deepcopy(ode)
    for term in result.values():
        time_power = term.pop('time_power', None)
        time_functions = term.pop('time_functions', [])
        if time_power is None and not time_functions:
            continue
        coefficient = term['coeff']

        def coeff_function(grid, coefficient=coefficient,
                           time_power=time_power, time_functions=tuple(time_functions),
                           time_offset=float(time_offset)):
            # Сеть получает локальное время
            time = grid[:, 0:1] + time_offset
            base = coefficient(grid) if callable(coefficient) else coefficient
            value = base * torch.ones_like(time)
            if time_power is not None:
                value = value * time ** time_power
            for function in time_functions:
                value = value * function(time)
            return value

        term['coeff'] = coeff_function
    return result

def extract_power(factor):

    match = re.search(
        r'\{power:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)',
        factor
    )

    if match is None:
        raise ValueError(
            f'Не удалось найти power в факторе:\n{factor}'
        )

    return float(match.group(1))

def extract_factor_name(factor):

    match = re.match(
        r'^(.+?)\{',
        factor.strip()
    )

    if match is None:
        return factor.strip()

    return match.group(1).strip()

def parse_factor(factor):

    VARIABLES = {
        'x': 0,
        'y': 1
    }

    factor = factor.strip()

    name = extract_factor_name(factor)
    power = extract_power(factor)

    # =========================================
    # x, y, u
    # =========================================

    if name in VARIABLES:

        return {
            'name': name,
            'term': [None],
            'pow': power,
            'var': VARIABLES[name],
            'type': 'variable'
        }

    # =========================================
    # t
    # =========================================

    if name == 't':

        dim_match = re.search(
            r'dim:\s*([-+]?\d+(?:\.\d+)?)',
            factor
        )

        dim = float(dim_match.group(1)) if dim_match else 0.0

        return {
            'name': 't',
            'term': [None],
            'pow': power,
            'var': None,
            'dim': dim,
            'type': 'time'
        }

    # =========================================
    # dx/dx0, dy/dx0, du/dx0
    # =========================================

    match = re.fullmatch(
        r'd([xy])/dx0',
        name
    )

    if match:

        variable = match.group(1)

        return {
            'name': f'd{variable}/dt',
            'term': [0],
            'pow': power,
            'var': VARIABLES[variable],
            'type': 'derivative'
        }

    # =========================================
    # d2x/dx0^2
    # =========================================

    match = re.fullmatch(
        r'd(?:\^2|2)([xy])/dx0\^2',
        name
    )

    if match:

        variable = match.group(1)

        return {
            'name': f'd2{variable}/dt2',
            'term': [0, 0],
            'pow': power,
            'var': VARIABLES[variable],
            'type': 'derivative'
        }

    # =========================================
    # sin(t)
    # =========================================

    if name == 'sin':

        freq_match = re.search(
            r'freq:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)',
            factor
        )

        freq = (
            float(freq_match.group(1))
            if freq_match
            else 1.0
        )

        return {
            'name': 'sin',
            'term': [None],
            'pow': power,
            'var': None,
            'freq': freq,
            'type': 'trig'
        }

    # =========================================
    # cos(t)
    # =========================================

    if name == 'cos':

        freq_match = re.search(
            r'freq:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)',
            factor
        )

        freq = (
            float(freq_match.group(1))
            if freq_match
            else 1.0
        )

        return {
            'name': 'cos',
            'term': [None],
            'pow': power,
            'var': None,
            'freq': freq,
            'type': 'trig'
        }

    raise ValueError(
        f'Неизвестный EPDE-фактор:\n{factor}'
    )

def parse_product(term, known_functions=None):
    factors = [factor.strip() for factor in term.split('*') if factor.strip()]
    parsed = []
    time_power = None
    time_functions = []
    known_functions = (
            {} if known_functions is None else known_functions
        )
    
    for factor in factors:
        factor_name = extract_factor_name(factor)
        if factor_name in known_functions:
            function = known_functions[factor_name]
            power = extract_power(factor)
            time_functions.append(
                lambda time, function=function, power=power: function(time) ** power
            )
            continue
        if factor_name in ('t', 'sin', 'cos'):
            dim_match = re.search(r'dim:\s*([-+]?\d+(?:\.\d+)?)', factor)
            if dim_match and float(dim_match.group(1)) != 0:
                raise ValueError('Поддерживатеся одна координата: время, dim=0.')

        if factor_name == 't':
            power = extract_power(factor)
            time_power = power if time_power is None else time_power + power
            continue

        if factor_name in ('sin', 'cos'):
            freq_match = re.search(
                r'freq\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', factor
            )
            if freq_match is None:
                raise ValueError(f'Не удалось найти freq в факторе: {factor}')
            freq = float(freq_match.group(1))
            power = extract_power(factor)
            # Аргументы по умолчанию сохраняют параметры ИМЕННО этого фактора.
            if factor_name == 'sin':
                time_functions.append(
                    lambda grid, freq=freq, power=power: torch.sin(freq * grid) ** power
                )
            else:
                time_functions.append(
                    lambda grid, freq=freq, power=power: torch.cos(freq * grid) ** power
                )
            continue

        parsed.append(parse_factor(factor))

    common = {'time_power': time_power, 'time_functions': time_functions}
    if not parsed:
        return dict(name='constant', term=[None], pow=0, var=None, **common)
    if len(parsed) == 1:
        factor = parsed[0]
        return dict(name=factor['name'], term=factor['term'],
                    pow=factor['pow'], var=factor['var'], **common)
    return dict(name=' * '.join(f['name'] for f in parsed),
                term=[f['term'] for f in parsed],
                pow=[f['pow'] for f in parsed],
                var=[f['var'] for f in parsed], **common)

NUMBER_PATTERN = (
    r'[-+]?(?:'
    r'\d+(?:\.\d*)?'
    r'|'
    r'\.\d+'
    r')'
    r'(?:[eE][-+]?\d+)?'
)


def split_coefficient(term):

    term = term.strip()

    match = re.match(
        rf'^({NUMBER_PATTERN})\s*\*\s*(.*)$',
        term
    )

    if match:

        return (
            float(match.group(1)),
            match.group(2).strip()
        )

    return 1.0, term

def clean_equation_text(text):

    text = str(text).strip()

    text = text.lstrip('/|\\').strip()

    return text

def split_equation(text):

    text = clean_equation_text(text)

    if '=' not in text:

        raise ValueError(
            f'В уравнении нет "=":\n{text}'
        )

    left, right = text.split(
        '=',
        maxsplit=1
    )

    return left.strip(), right.strip()

def split_sum(expression):
    

    expression = expression.strip()

    # Убираем начальный служебный '+'
    if expression.startswith('+'):
        expression = expression[1:].strip()

    # Нормализуем '+ -...' → '- ...'
    expression = expression.replace('+ -', '- ')

    terms = []

    # Ищем '+' или '-' с пробелами вокруг.
    matches = list(
        re.finditer(
            r'\s([+-])\s',
            expression
        )
    )

    if not matches:
        return [expression]

    # Первый term
    first_term = expression[:matches[0].start()].strip()

    if first_term:
        terms.append(first_term)

    # Остальные terms
    for i, match in enumerate(matches):

        sign = match.group(1)

        start = match.end()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
            body = expression[start:end].strip()
        else:
            body = expression[start:].strip()

        if body:
            terms.append(f'{sign} {body}')

    return terms

def parse_equation_term(term, side_sign=1, known_functions=None):
    term = term.strip()
    number_term = term.replace(' ', '')
    if re.fullmatch(NUMBER_PATTERN, number_term):
        return {'name': 'constant', 'data': {
            'coeff': float(number_term) * side_sign, 'term': [None], 'pow': 0
        }}

    sign = 1
    if term.startswith('-'):
        sign = -1
        term = term[1:].strip()
    elif term.startswith('+'):
        term = term[1:].strip()

    coefficient, structure = split_coefficient(term)
    coefficient *= sign * side_sign
    parsed = parse_product(structure, known_functions=known_functions)

    if parsed['name'] == 'constant':
        data = {'coeff': coefficient, 'term': [None], 'pow': 0}
    else:
        data = {'coeff': coefficient, 'term': parsed['term'],
                'pow': parsed['pow'], 'var': parsed['var']}

    # Эти метаданные нужны также для отдельного cos(t), sin(t) или t².
    if parsed['time_power'] is not None:
        data['time_power'] = parsed['time_power']
    if parsed.get('time_functions'):
        data['time_functions'] = parsed['time_functions']
    return {'name': parsed['name'], 'data': data}

def convert_equation(text, known_functions=None):
    left, right = split_equation(text)
    ode = {}

    for side, expression, side_sign in (
        ('lhs', left, 1),
        ('rhs', right, -1),
    ):
        for index, term in enumerate(split_sum(expression)):
            parsed = parse_equation_term(term, side_sign=side_sign, known_functions=known_functions)
            # Метка уникальна даже для u, u² и t*u.
            # Математический смысл задаёт data, а не название ключа.
            label = f"{side}_{index:03d}_{parsed['name']}"
            ode[label] = parsed['data']

    return ode

def epde_to_tedeous(equations, known_functions=None):

    if len(equations) != 2:
        raise ValueError(
            f'Ожидалось 2 уравнения (x и y), '
            f'получено {len(equations)}'
        )

    result = []

    for eq in equations:

        # EPDE Equation object -> текстовое представление
        if hasattr(eq, 'text_form'):
            text = eq.text_form
        else:
            text = str(eq)

        print("\nEPDE equation:")
        print(text)

        result.append(convert_equation(text, known_functions=known_functions))

    return result

def remove_zero_terms(equations, tol=0.0):


    result = []

    for equation in equations:

        filtered = {}

        for name, data in equation.items():

            coeff = data['coeff']

            if isinstance(coeff, (int, float, np.number)):

                if abs(coeff) > tol:
                    filtered[name] = data

            else:
                filtered[name] = data

        result.append(filtered)

    return result


def swarm_to_tedeous(system, net):
    from solver.swarm_solver import build_dynamic_operators
    return build_dynamic_operators(system, net)
