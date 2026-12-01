"""Gráficos estáticos (matplotlib/seaborn) usados no tour."""
import io
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .data import NUMERIC, SPECIES, TARGET, dados_limpos  # noqa: E402

PALETTE = {"Adelie": "#bd93f9", "Chinstrap": "#ff79c6", "Gentoo": "#50fa7b"}
CHART_SIZE = (7.5, 4.5)
DPI = 110


def cor_texto(tema):
    return "#282a36" if tema == "light" else "#f8f8f2"


def estilizar(fig, ax, tema):
    cor = cor_texto(tema)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.tick_params(colors=cor)
    ax.xaxis.label.set_color(cor)
    ax.yaxis.label.set_color(cor)
    ax.title.set_color(cor)
    for spine in ax.spines.values():
        spine.set_edgecolor("#d1d1d1" if tema == "light" else "#44475a")


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", transparent=True, dpi=DPI)
    return buf.getvalue()


def barras(tema):
    df = dados_limpos()
    fig = Figure(figsize=CHART_SIZE)
    ax = fig.subplots()
    sns.countplot(data=df, x=TARGET, hue=TARGET, order=SPECIES, palette=PALETTE, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, color=cor_texto(tema), fontweight="bold")
    ax.set(title="Volume Amostral por Espécie", xlabel="", ylabel="Registros")
    estilizar(fig, ax, tema)
    return png(fig)


def dispersao(tema):
    df = dados_limpos()
    cor = cor_texto(tema)
    with sns.axes_style("whitegrid", {"axes.facecolor": "none", "figure.facecolor": "none"}):
        g = sns.pairplot(df, vars=NUMERIC, hue=TARGET, hue_order=SPECIES, palette=PALETTE,
                         height=1.6, aspect=1.25, plot_kws={"s": 14, "alpha": 0.8})
    try:
        for ax in g.axes.flatten():
            if ax is None:
                continue
            ax.tick_params(colors=cor, labelsize=7)
            ax.xaxis.label.set_color(cor)
            ax.yaxis.label.set_color(cor)
            ax.patch.set_alpha(0)
        if g.legend:
            for t in g.legend.get_texts():
                t.set_color(cor)
            g.legend.get_title().set_color(cor)
        return png(g.figure)
    finally:
        plt.close(g.figure)  # pairplot usa pyplot: fechar evita vazamento de memória


def heatmap(tema):
    df = dados_limpos()
    dummies = pd.get_dummies(df[TARGET], prefix="is").astype(float)
    corr = pd.concat([df[NUMERIC], dummies], axis=1).corr()
    fig = Figure(figsize=CHART_SIZE)
    ax = fig.subplots()
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, center=0,
                cmap="magma" if tema == "dark" else "coolwarm", ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlação de Pearson (features + espécies one-hot)", fontweight="bold", pad=16)
    estilizar(fig, ax, tema)
    ax.collections[0].colorbar.ax.tick_params(colors=cor_texto(tema))
    return png(fig)


CHARTS = {"barras": barras, "dispersao": dispersao, "heatmap": heatmap}


@lru_cache(maxsize=16)
def render(tipo, tema):
    return CHARTS[tipo](tema)
