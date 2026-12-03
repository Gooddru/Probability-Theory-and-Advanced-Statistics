"""Линейный конгруэнтный генератор с максимальным периодом 10 000."""

from dataclasses import dataclass, field
from math import cos, gcd, log, pi, sin, sqrt
from typing import Optional


MODULUS = 10_000
MULTIPLIER = 21
INCREMENT = 1
DEFAULT_SEED = 1


def _prime_factors(number):
    factors = set()
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            factors.add(divisor)
            while number % divisor == 0:
                number //= divisor
        divisor += 1
    if number > 1:
        factors.add(number)
    return factors


def has_full_period(multiplier, increment, modulus):
    """Проверить условия Халла — Добелла для смешанного генератора."""
    if modulus < 2 or gcd(increment, modulus) != 1:
        return False
    if any((multiplier - 1) % factor != 0 for factor in _prime_factors(modulus)):
        return False
    if modulus % 4 == 0 and (multiplier - 1) % 4 != 0:
        return False
    return True


@dataclass
class LinearCongruentialGenerator:
    """Генератор, выдающий равномерные значения с четырьмя знаками."""

    seed: int = DEFAULT_SEED
    multiplier: int = MULTIPLIER
    increment: int = INCREMENT
    modulus: int = MODULUS
    _normal_spare: Optional[float] = None
    state: int = field(init=False)

    def __post_init__(self):
        if self.modulus < 2:
            raise ValueError("Модуль должен быть не меньше 2")
        if not 0 <= self.seed < self.modulus:
            raise ValueError("Начальное состояние должно принадлежать [0, модуль)")
        self.state = self.seed

    def next_int(self):
        self.state = (
            self.multiplier * self.state + self.increment
        ) % self.modulus
        return self.state

    def random(self):
        """Вернуть следующее число из [0, 1) с шагом 0,0001 по умолчанию."""
        return self.next_int() / self.modulus

    def normal_standard(self):
        """Сгенерировать стандартную нормальную величину методом Бокса — Мюллера."""
        if self._normal_spare is not None:
            result = self._normal_spare
            self._normal_spare = None
            return result

        lower = 1 / self.modulus
        first = max(self.random(), lower)
        second = max(self.random(), lower)
        radius = sqrt(-2.0 * log(first))
        angle = 2.0 * pi * second
        self._normal_spare = radius * sin(angle)
        return radius * cos(angle)


def period_report(seed=DEFAULT_SEED, multiplier=MULTIPLIER,
                  increment=INCREMENT, modulus=MODULUS):
    """Вернуть период, первое повторившееся состояние и номера его появлений."""
    if not 0 <= seed < modulus:
        raise ValueError("Начальное состояние должно принадлежать [0, модуль)")

    first_seen = {}
    state = seed
    iteration = 0
    while True:
        state = (multiplier * state + increment) % modulus
        iteration += 1
        if state in first_seen:
            first_index = first_seen[state]
            return {
                "period": iteration - first_index,
                "repeat_value": state,
                "first_index": first_index,
                "repeat_index": iteration,
                "unique_values": len(first_seen),
            }
        first_seen[state] = iteration


if not has_full_period(MULTIPLIER, INCREMENT, MODULUS):
    raise RuntimeError("Выбранные параметры генератора не дают максимальный период")