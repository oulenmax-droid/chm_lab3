from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.datasets import load_iris

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=150)
    plt.close(fig)


# 1. Подготовка данных
rng = np.random.default_rng(67)
a = rng.normal(0, 1, 1000)
b = rng.uniform(-3, 3, 1000)
c1 = rng.normal(-2, 0.5, 500)
c2 = rng.normal(2, 0.5, 500)
c = np.concatenate([c1, c2])
rng.shuffle(c)
samples = pd.DataFrame({"A": a, "B": b, "C": c})
samples.to_csv(out / "samples.csv", index=False)

data = load_iris(as_frame=True)
iris = data.data.copy()
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris.columns = features
names = data.target_names
species = []
for number in data.target:
    species.append(names[number])
iris["species"] = species
counts = iris["species"].value_counts()[names]
print(iris.head())
print("Размер:", iris.shape)
print(iris.dtypes)
print("Пропуски:", iris.isna().sum())
print(counts)


# 2. Характеристики выборок
def summary(table):
    result = pd.DataFrame()
    result["count"] = table.count()
    result["mean"] = table.mean()
    result["std"] = table.std()
    result["min"] = table.min()
    result["25%"] = table.quantile(0.25)
    result["median"] = table.median()
    result["75%"] = table.quantile(0.75)
    result["max"] = table.max()
    result["R"] = result["max"] - result["min"]
    result["IQR"] = result["75%"] - result["25%"]
    return result


stats = summary(samples)
iris_stats = summary(iris[features])
lengths = {}
for name in names:
    group = iris[iris["species"] == name]
    lengths[name] = group["petal_length"].tolist()

by_species = summary(pd.DataFrame(lengths))
print(stats.round(4).to_string())
print(iris_stats.round(4).to_string())
print(by_species.round(4).to_string())

stats.to_csv(out / "samples_stats.csv")
iris_stats.to_csv(out / "iris_stats.csv")
by_species.to_csv(out / "petal_length.csv")

ordered = np.sort(a)
print("Начало и конец ряда A:", ordered[:5], ordered[-5:])
print("Наибольшее стандартное отклонение:", stats["std"].idxmax())
print("Наибольший IQR:", iris_stats["IQR"].idxmax())

# 3.1. Общие границы для всех трех выборок
edges = np.linspace(min(a.min(), b.min(), c.min()), max(a.max(), b.max(), c.max()), 21)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Распределения выборок A, B и C")
for i in range(3):
    ax = axes[i]
    name = samples.columns[i]
    x = samples[name]
    ax.hist(x, bins=edges, edgecolor="white")
    ax.axvline(x.mean(), color="darkred", lw=3, label="Среднее")
    ax.axvline(x.median(), color="gold", ls="--", lw=2, label="Медиана")
    ax.set(title=name, xlabel="Значение (безразмерное)", ylabel="Число наблюдений")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=2, fontsize=9)
    ax.margins(y=0.25)
save(fig, "hist")

# 3.2. Меняем только число интервалов
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Выборка C при разном числе интервалов")
intervals = [5, 15, 40]
for i in range(3):
    ax = axes[i]
    k = intervals[i]
    ax.hist(c, bins=k, range=(c.min(), c.max()), edgecolor="white")
    ax.set(title=f"Интервалов — {k}", xlabel="Значение (безразмерное)",
           ylabel="Число наблюдений")
save(fig, "bins")

# 3.3. Число растений каждого вида
labels = []
for n in counts:
    percent = round(n / len(iris) * 100, 1)
    labels.append(f"{n} ({percent}%)")
title = "Число растений по видам"
fig, ax = plt.subplots()
bars = ax.bar(names, counts)
ax.bar_label(bars, labels=labels, padding=4)
ax.set(title=title, xlabel="Вид", ylabel="Число растений", ylim=(0, 60))
save(fig, "species")

chart = go.Figure(go.Bar(x=names.tolist(), y=counts.tolist(),
                         text=labels, textposition="outside"))
chart.update_layout(title=title, xaxis_title="Вид", yaxis_title="Число растений",
                    yaxis_range=[0, 60])
chart.write_html(out / "species.html", include_plotlyjs=True)

# 3.4. Ящики с усами
fig, ax = plt.subplots()
ax.boxplot(list(lengths.values()), whis=1.5)
ax.set_xticks([1, 2, 3], names)
ax.set(title="Длина лепестка по видам", xlabel="Вид", ylabel="Длина лепестка, см")
save(fig, "box")

# 3.5. Диаграмма рассеяния
title = "Связь длины и ширины лепестка"
fig, ax = plt.subplots(figsize=(8, 5))
chart = go.Figure()
for name in names:
    group = iris[iris["species"] == name]
    x = group["petal_length"]
    y = group["petal_width"]
    ax.scatter(x, y, label=name, alpha=0.75)
    chart.add_trace(go.Scatter(x=x.tolist(), y=y.tolist(), mode="markers", name=name))
ax.set(title=title, xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
ax.legend()
save(fig, "scatter")
chart.update_layout(title=title, xaxis_title="Длина лепестка, см",
                    yaxis_title="Ширина лепестка, см")
chart.write_html(out / "scatter.html", include_plotlyjs=True)

# 3.6–3.7. Корреляция Пирсона
corr = iris[features].corr(method="pearson")
print(corr.round(3))
chart = go.Figure(go.Heatmap(x=features, y=features, z=corr.values.tolist(),
                            zmin=-1, zmax=1, colorscale="RdBu", texttemplate="%{z:.2f}",
                            colorbar_title="r"))
chart.update_layout(title="Корреляции Пирсона между измерениями Iris",
                    xaxis_title="Признак (см)", yaxis_title="Признак (см)",
                    yaxis_autorange="reversed", margin=dict(l=130, b=110))
chart.write_html(out / "corr.html", include_plotlyjs=True)

best = 0
for i in range(len(features)):
    for j in range(i + 1, len(features)):
        r = corr.iloc[i, j]
        if abs(r) > abs(best):
            best = r
            pair = features[i], features[j]
print("Самая сильная связь:", pair, best)

# 3.8. Эмпирические функции распределения
def ecdf(groups, title, xlabel, filename):
    fig, ax = plt.subplots(figsize=(9, 5))
    all_values = []
    for name in groups:
        all_values.extend(groups[name])
    left = min(all_values) - 0.2
    right = max(all_values) + 0.2

    ax.axhline(0.5, color="gray", ls="--")
    if filename == "ecdf_iris":
        ax.axvline(4, color="gray", ls=":")
    for name in groups:
        values = sorted(groups[name])
        n = len(values)
        median = np.median(values)

        # До первого значения доля равна 0. Каждый элемент добавляет 1/n.
        x = [left]
        y = [0]
        for i in range(n):
            x.append(values[i])
            y.append((i + 1) / n)
        x.append(right)
        y.append(1)

        label = f"{name}, медиана {median:.3f}"
        lines = ax.step(x, y, where="post", label=label)
        color = lines[0].get_color()
        ax.scatter(median, 0.5, color=color, edgecolor="black", zorder=4)

    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля",
           xlim=(left, right), ylim=(0, 1), yticks=np.linspace(0, 1, 11))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, filename)


ecdf(samples, "Эмпирические функции распределения A, B и C",
     "Значение (безразмерное)", "ecdf_samples")
ecdf(lengths, "Распределение длины лепестка по видам", "Длина лепестка, см", "ecdf_iris")
for name in names:
    count = 0
    for length in lengths[name]:
        if length <= 4:
            count += 1
    n = len(lengths[name])
    print(name, "до 4 см включительно:", count, "из", n, count / n)

# 4. Наблюдения и гипотеза приведены в README.md.

# 5. Бутстреп для versicolor
x = lengths["versicolor"]
n = len(x)
original = [np.mean(x), np.median(x)]
print("Исходные среднее и медиана:", original[0], original[1])
rows = []
for i in range(1000):
    # Одно и то же значение можно выбрать несколько раз.
    sample = rng.choice(x, size=n, replace=True)
    rows.append([np.mean(sample), np.median(sample)])
boot = pd.DataFrame(rows, columns=["mean", "median"])
boot.to_csv(out / "bootstrap.csv", index=False)
print("Стандартные отклонения оценок:", boot.std())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
fig.suptitle("Длина лепестка versicolor. Результаты 1000 повторов")
left = min(boot["mean"].min(), boot["median"].min())
right = max(boot["mean"].max(), boot["median"].max())
edges = np.linspace(left, right, 21)
titles = ["Среднее", "Медиана"]
for i in range(2):
    ax = axes[i]
    title = titles[i]
    column = boot.columns[i]
    ax.hist(boot[column], bins=edges, edgecolor="white")
    ax.axvline(original[i], color="darkred", label=f"Исходное значение {original[i]:.2f}")
    ax.set(xlabel=title + ", см", ylabel="Число повторов")
    ax.margins(y=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01))
save(fig, "bootstrap")
