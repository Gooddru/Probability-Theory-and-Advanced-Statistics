"""Описательная статистика и построение графиков выборок."""

from math import ceil, fsum, isfinite, log, log2, sqrt

from distributions import (
    DISCRETE_DISTRIBUTIONS,
    DISTRIBUTION_NAMES,
    format_parameters,
    probability_mass_or_density,
)


def quantile(values, probability):
    """Вычислить квантиль выборки линейной интерполяцией."""
    if not values:
        raise ValueError("Для вычисления квантиля нужна непустая выборка")
    if not 0 <= probability <= 1:
        raise ValueError("Вероятность квантиля должна принадлежать [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def describe(values, distribution=None):
    """Вычислить выборочные характеристики и моменты непустой выборки."""
    if not values:
        raise ValueError("Для вычисления статистик нужна непустая выборка")
    if any(not isfinite(value) for value in values):
        raise ValueError("Все значения выборки должны быть конечными числами")

    count = len(values)
    mean = fsum(values) / count
    central = [value - mean for value in values]
    second_moment = fsum(value * value for value in central) / count
    third_moment = fsum(value**3 for value in central) / count
    fourth_moment = fsum(value**4 for value in central) / count

    if distribution in DISCRETE_DISTRIBUTIONS:
        frequencies = {}
        for value in values:
            frequencies[value] = frequencies.get(value, 0) + 1
        largest_frequency = max(frequencies.values())
        modes = sorted(
            value for value, frequency in frequencies.items()
            if frequency == largest_frequency
        )
        mode_method = "точные значения"
    else:
        minimum = min(values)
        maximum = max(values)
        if minimum == maximum:
            modes = [minimum]
            mode_method = "точное значение"
        else:
            number_of_bins = max(1, int(ceil(1 + log2(count))))
            width = (maximum - minimum) / number_of_bins
            frequencies = [0] * number_of_bins
            for value in values:
                index = min(int((value - minimum) / width), number_of_bins - 1)
                frequencies[index] += 1
            largest_frequency = max(frequencies)
            modes = [
                minimum + (index + 0.5) * width
                for index, frequency in enumerate(frequencies)
                if frequency == largest_frequency
            ]
            mode_method = "середины модальных интервалов (оценка)"

    return {
        "count": count,
        "mean": mean,
        "sample_variance": (
            fsum(value * value for value in central) / (count - 1)
            if count > 1 else 0.0
        ),
        "mean_squared_deviation": second_moment,
        "rms_deviation": sqrt(second_moment),
        "mean_absolute_deviation": fsum(abs(value) for value in central) / count,
        "modes": modes,
        "mode_method": mode_method,
        "median": quantile(values, 0.5),
        "q1": quantile(values, 0.25),
        "q3": quantile(values, 0.75),
        "skewness": (
            third_moment / second_moment**1.5 if second_moment else 0.0
        ),
        "excess": (
            fourth_moment / second_moment**2 - 3 if second_moment else 0.0
        ),
    }


def format_statistics(statistics):
    """Сформировать компактный блок с результатами статистики."""
    modes = statistics["modes"]
    mode_text = (
        ", ".join(f"{value:.6g}" for value in modes)
        + f" ({statistics['mode_method']})"
    )
    fields = (
        ("Объём выборки", str(statistics["count"])),
        ("Выборочное среднее", f"{statistics['mean']:.6g}"),
        ("Выборочная дисперсия (n - 1)", f"{statistics['sample_variance']:.6g}"),
        ("Средний квадрат отклонений (делитель n)",
         f"{statistics['mean_squared_deviation']:.6g}"),
        ("Среднеквадратичное отклонение",
         f"{statistics['rms_deviation']:.6g}"),
        ("Среднее абсолютное отклонение",
         f"{statistics['mean_absolute_deviation']:.6g}"),
        ("Мода", mode_text),
        ("Медиана", f"{statistics['median']:.6g}"),
        ("Квантиль 1/4", f"{statistics['q1']:.6g}"),
        ("Квантиль 3/4", f"{statistics['q3']:.6g}"),
        ("Асимметрия", f"{statistics['skewness']:.6g}"),
        ("Эксцесс", f"{statistics['excess']:.6g}"),
    )
    return "\n".join(f"{label}: {value}" for label, value in fields)


def plot_histogram(sample, distribution, parameters, ax=None, bins=None):
    """Построить гистограмму без зазоров и эмпирическую огибающую."""
    if not sample:
        raise ValueError("Для построения гистограммы нужна непустая выборка")
    if bins is not None and bins < 1:
        raise ValueError("Количество интервалов должно быть положительным")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    if distribution in DISCRETE_DISTRIBUTIONS:
        if distribution == "binomial":
            lower, upper = 0, parameters["trials"]
        elif distribution == "poisson":
            rate = parameters["rate"]
            lower = 0
            upper = max(max(sample), int(ceil(rate + 4 * sqrt(rate) + 1)))
        else:
            probability = parameters["probability"]
            lower = 1
            upper = max(
                max(sample),
                int(ceil(-log(0.01) / probability)) if probability < 1 else 1,
            )

        edges = [value - 0.5 for value in range(lower, upper + 2)]
        density, _, _ = ax.hist(
            sample,
            bins=edges,
            density=True,
            rwidth=1.0,
            edgecolor="black",
            linewidth=0.5,
            color="steelblue",
            label="Эмпирическая вероятность",
        )
        support = list(range(lower, upper + 1))
        theoretical = [
            probability_mass_or_density(distribution, value, parameters)
            for value in support
        ]
        ax.plot(
            support,
            theoretical,
            color="darkorange",
            marker="o",
            markersize=3,
            label="Теоретическая вероятность",
        )
        ax.set_xlabel("Значение")
        ax.set_ylabel("Вероятность")
        ax.set_xlim(edges[0], edges[-1])
    else:
        minimum = min(sample)
        maximum = max(sample)
        if minimum == maximum:
            minimum -= 0.5
            maximum += 0.5

        plot_minimum = minimum
        plot_maximum = maximum
        clipped_count = 0
        if distribution == "cauchy":
            plot_minimum = quantile(sample, 0.01)
            plot_maximum = quantile(sample, 0.99)
            clipped_count = sum(
                value < plot_minimum or value > plot_maximum
                for value in sample
            )

        if plot_minimum == plot_maximum:
            padding = max(abs(plot_minimum) * 0.05, 0.5)
            plot_minimum -= padding
            plot_maximum += padding

        if bins is None:
            interquartile_range = quantile(sample, 0.75) - quantile(sample, 0.25)
            bin_width = (
                2 * interquartile_range / len(sample) ** (1 / 3)
                if interquartile_range > 0 else 0
            )
            bins = (
                max(1, int(ceil((plot_maximum - plot_minimum) / bin_width)))
                if bin_width > 0
                else max(1, int(ceil(1 + log2(len(sample)))))
            )

        counts, edges, bars = ax.hist(
            sample,
            bins=bins,
            range=(plot_minimum, plot_maximum),
            density=False,
            rwidth=1.0,
            edgecolor="black",
            linewidth=0.5,
            color="steelblue",
            label="Эмпирическая плотность",
        )
        density = [
            count / (len(sample) * (right - left))
            for count, left, right in zip(counts, edges, edges[1:])
        ]
        for bar, height in zip(bars, density):
            bar.set_height(height)
        density_maximum = max(density, default=0)
        ax.set_ylim(0, density_maximum * 1.15 if density_maximum else 1.0)

        centers = [
            (left + right) / 2 for left, right in zip(edges, edges[1:])
        ]
        ax.plot(
            centers,
            density,
            color="darkorange",
            marker="o",
            markersize=3,
            label="Огибающая по серединам столбцов",
        )
        ax.set_xlabel("Значение")
        ax.set_ylabel("Эмпирическая плотность")
        ax.set_xlim(edges[0], edges[-1])
        if clipped_count:
            ax.text(
                0.02,
                0.98,
                f"Показан диапазон 1–99%; вне него: "
                f"{clipped_count} из {len(sample)}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )

    ax.set_title(
        f"{DISTRIBUTION_NAMES[distribution]}\n{format_parameters(parameters)}",
        fontsize=10,
        pad=10,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=8, frameon=False)
    return ax