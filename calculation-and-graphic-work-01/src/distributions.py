"""Генерация случайных величин на основе ЛКГ и математических функций Python."""

from math import comb, exp, isfinite, lgamma, log, log1p, pi, sin, sqrt, tan


DISCRETE_DISTRIBUTIONS = {"binomial", "poisson", "geometric"}
DISTRIBUTION_NAMES = {
    "binomial": "Биномиальное распределение",
    "poisson": "Распределение Пуассона",
    "geometric": "Геометрическое распределение",
    "normal": "Нормальное распределение",
    "uniform": "Равномерное распределение",
    "gamma": "Гамма-распределение",
    "cauchy": "Распределение Коши",
    "laplace": "Распределение Лапласа",
    "exponential": "Экспоненциальное распределение",
}
PARAMETER_NAMES = {
    "trials": "число испытаний",
    "probability": "вероятность",
    "rate": "интенсивность",
    "mean": "математическое ожидание",
    "standard_deviation": "среднеквадратичное отклонение",
    "lower": "нижняя граница",
    "upper": "верхняя граница",
    "shape": "параметр формы",
    "scale": "параметр масштаба",
    "location": "параметр положения",
}
SUPPORTED_DISTRIBUTIONS = {
    "binomial",
    "poisson",
    "geometric",
    "normal",
    "uniform",
    "gamma",
    "cauchy",
    "laplace",
    "exponential",
}


def format_parameters(parameters):
    """Сформировать строку параметров с русскими названиями."""
    return ", ".join(
        f"{PARAMETER_NAMES.get(name, name)} = {value}"
        for name, value in parameters.items()
    )


def _validate_size(size):
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("Объём выборки должен быть положительным целым числом")


def _open_unit(rng):
    """Ограничить аргумент обратного преобразования интервалом (0, 1)."""
    lower = 1 / rng.modulus
    return min(1 - lower, max(lower, rng.random()))


def _validate_finite(name, value):
    if not isfinite(value):
        raise ValueError(f"Параметр «{name}» должен быть конечным числом")


def _binomial(rng, trials, probability):
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 0:
        raise ValueError("Число испытаний должно быть неотрицательным целым числом")
    if not 0 <= probability <= 1:
        raise ValueError("Вероятность должна принадлежать отрезку [0, 1]")
    if probability == 0:
        return 0
    if probability == 1:
        return trials
    if probability > 0.5:
        return trials - _binomial(rng, trials, 1 - probability)

    initial_probability = (1 - probability) ** trials
    if initial_probability == 0:
        # При переполнении начальной вероятности используем прямые испытания.
        return sum(rng.random() < probability for _ in range(trials))

    def probability_ratio(value):
        return (
            (trials - value) * probability
            / ((value + 1) * (1 - probability))
        )

    return _inverse_discrete(
        rng,
        start_value=0,
        initial_probability=initial_probability,
        probability_ratio=probability_ratio,
        maximum_value=trials,
    )


def _inverse_discrete(
    rng,
    start_value,
    initial_probability,
    probability_ratio,
    maximum_value=None,
):
    """Получить дискретную величину рекуррентным обращением функции распределения."""
    uniform = rng.random()
    value = start_value
    probability = initial_probability
    cumulative_probability = probability

    while uniform >= cumulative_probability:
        if maximum_value is not None and value >= maximum_value:
            return value
        probability *= probability_ratio(value)
        value += 1
        cumulative_probability += probability
    return value


def _poisson(rng, rate):
    _validate_finite("интенсивность распределения Пуассона", rate)
    if rate < 0:
        raise ValueError("Интенсивность распределения Пуассона должна быть неотрицательной")
    if rate == 0:
        return 0

    if rate <= 50:
        return _inverse_discrete(
            rng,
            start_value=0,
            initial_probability=exp(-rate),
            probability_ratio=lambda value: rate / (value + 1),
        )

    # При больших интенсивностях начальная вероятность может округлиться до нуля.
    log_product = 0.0
    events = 0
    threshold = -rate
    while log_product > threshold:
        log_product += log(_open_unit(rng))
        events += 1
    return events - 1


def _geometric(rng, probability):
    _validate_finite("вероятность геометрического распределения", probability)
    if not 0 < probability <= 1:
        raise ValueError("Вероятность должна принадлежать интервалу (0, 1]")
    if probability == 1:
        return 1
    return int(log1p(-_open_unit(rng)) / log1p(-probability)) + 1


def _normal(rng, mean, standard_deviation):
    _validate_finite("математическое ожидание нормального распределения", mean)
    _validate_finite(
        "среднеквадратичное отклонение нормального распределения",
        standard_deviation,
    )
    if standard_deviation <= 0:
        raise ValueError("Среднеквадратичное отклонение должно быть положительным")
    return mean + standard_deviation * rng.normal_standard()


def _uniform(rng, lower, upper):
    _validate_finite("нижняя граница равномерного распределения", lower)
    _validate_finite("верхняя граница равномерного распределения", upper)
    if lower >= upper:
        raise ValueError("Нижняя граница должна быть меньше верхней")
    return lower + (upper - lower) * rng.random()


def _gamma(rng, shape, scale):
    _validate_finite("параметр формы гамма-распределения", shape)
    _validate_finite("параметр масштаба гамма-распределения", scale)
    if shape <= 0 or scale <= 0:
        raise ValueError("Параметры формы и масштаба должны быть положительными")

    if shape < 1:
        return _gamma(rng, shape + 1, scale) * _open_unit(rng) ** (1 / shape)

    adjusted_shape = shape - 1 / 3
    adjustment = 1 / sqrt(9 * adjusted_shape)
    while True:
        normal = rng.normal_standard()
        candidate = 1 + adjustment * normal
        if candidate <= 0:
            continue
        cube = candidate * candidate * candidate
        uniform = _open_unit(rng)
        if uniform < 1 - 0.0331 * normal**4:
            return scale * adjusted_shape * cube
        if log(uniform) < 0.5 * normal**2 + adjusted_shape * (1 - cube + log(cube)):
            return scale * adjusted_shape * cube


def _cauchy(rng, location, scale):
    _validate_finite("параметр положения распределения Коши", location)
    _validate_finite("параметр масштаба распределения Коши", scale)
    if scale <= 0:
        raise ValueError("Параметр масштаба должен быть положительным")
    return location + scale * tan(pi * (_open_unit(rng) - 0.5))


def _laplace(rng, location, scale):
    _validate_finite("параметр положения распределения Лапласа", location)
    _validate_finite("параметр масштаба распределения Лапласа", scale)
    if scale <= 0:
        raise ValueError("Параметр масштаба должен быть положительным")
    uniform = _open_unit(rng)
    if uniform < 0.5:
        return location + scale * log(2 * uniform)
    return location - scale * log(2 * (1 - uniform))


def _exponential(rng, scale):
    _validate_finite("параметр масштаба экспоненциального распределения", scale)
    if scale <= 0:
        raise ValueError("Параметр масштаба должен быть положительным")
    return -scale * log1p(-_open_unit(rng))


def generate_sample(distribution, rng, size, parameters):
    """Сгенерировать выборку для распределения и заданных параметров."""
    _validate_size(size)
    if distribution not in SUPPORTED_DISTRIBUTIONS:
        name = DISTRIBUTION_NAMES.get(distribution, distribution)
        raise ValueError(f"Неподдерживаемое распределение: {name}")

    samplers = {
        "binomial": lambda: _binomial(
            rng, parameters["trials"], parameters["probability"]
        ),
        "poisson": lambda: _poisson(rng, parameters["rate"]),
        "geometric": lambda: _geometric(rng, parameters["probability"]),
        "normal": lambda: _normal(
            rng, parameters["mean"], parameters["standard_deviation"]
        ),
        "uniform": lambda: _uniform(rng, parameters["lower"], parameters["upper"]),
        "gamma": lambda: _gamma(rng, parameters["shape"], parameters["scale"]),
        "cauchy": lambda: _cauchy(rng, parameters["location"], parameters["scale"]),
        "laplace": lambda: _laplace(rng, parameters["location"], parameters["scale"]),
        "exponential": lambda: _exponential(rng, parameters["scale"]),
    }
    try:
        sampler = samplers[distribution]
        return [sampler() for _ in range(size)]
    except KeyError as error:
        parameter_name = PARAMETER_NAMES.get(error.args[0], error.args[0])
        raise ValueError(
            f"Не задан параметр «{parameter_name}» для "
            f"{DISTRIBUTION_NAMES[distribution].lower()}"
        ) from error


def probability_mass_or_density(distribution, value, parameters):
    """Вычислить теоретическую вероятность или плотность в заданной точке."""
    if distribution == "binomial":
        trials = parameters["trials"]
        probability = parameters["probability"]
        if value < 0 or value > trials or value != int(value):
            return 0.0
        if probability == 0:
            return float(value == 0)
        if probability == 1:
            return float(value == trials)
        return (
            comb(trials, int(value))
            * probability**value
            * (1 - probability) ** (trials - value)
        )
    if distribution == "poisson":
        rate = parameters["rate"]
        if value < 0 or value != int(value):
            return 0.0
        if rate == 0:
            return float(value == 0)
        return exp(-rate + value * log(rate) - lgamma(value + 1))
    if distribution == "geometric":
        probability = parameters["probability"]
        if value < 1 or value != int(value):
            return 0.0
        return probability * (1 - probability) ** (value - 1)

    if distribution == "normal":
        mean = parameters["mean"]
        deviation = parameters["standard_deviation"]
        z_score = (value - mean) / deviation
        return exp(-0.5 * z_score**2) / (deviation * sqrt(2 * pi))
    if distribution == "uniform":
        lower = parameters["lower"]
        upper = parameters["upper"]
        return 1 / (upper - lower) if lower <= value <= upper else 0.0
    if distribution == "gamma":
        shape = parameters["shape"]
        scale = parameters["scale"]
        if value <= 0:
            return 0.0
        return exp(
            (shape - 1) * log(value)
            - value / scale
            - lgamma(shape)
            - shape * log(scale)
        )
    if distribution == "cauchy":
        location = parameters["location"]
        scale = parameters["scale"]
        return scale / (pi * (scale**2 + (value - location) ** 2))
    if distribution == "laplace":
        location = parameters["location"]
        scale = parameters["scale"]
        return exp(-abs(value - location) / scale) / (2 * scale)
    if distribution == "exponential":
        scale = parameters["scale"]
        return exp(-value / scale) / scale if value >= 0 else 0.0
    name = DISTRIBUTION_NAMES.get(distribution, distribution)
    raise ValueError(f"Неподдерживаемое распределение: {name}")