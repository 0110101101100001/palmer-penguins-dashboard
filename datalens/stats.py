"""Perfil de dados, estatística inferencial e aprendizado não supervisionado."""
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import CATEGORICAL, LABELS, NUMERIC, SPECIES, TARGET, dados_brutos, dados_limpos, normalizar, to_py

ALPHA = 0.05


def _sig(p):
    return bool(p < ALPHA)


# --------------------------------------------------------------------------- #
# Perfil de dados (data profiling)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def perfil():
    raw = normalizar(dados_brutos())
    n = len(raw)
    colunas = []
    for col in raw.columns:
        s = raw[col]
        info = {
            "coluna": col,
            "rotulo": LABELS.get(col, col),
            "tipo": "numérica" if pd.api.types.is_numeric_dtype(s) else "categórica",
            "nulos": int(s.isna().sum()),
            "pct_nulos": float(s.isna().mean()),
            "unicos": int(s.nunique()),
        }
        if info["tipo"] == "numérica":
            v = s.dropna()
            q1, q3 = v.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            z = (v - v.mean()) / v.std()
            info.update(
                media=v.mean(), dp=v.std(), cv=v.std() / v.mean(), minimo=v.min(), q1=q1,
                mediana=v.median(), q3=q3, maximo=v.max(), assimetria=v.skew(), curtose=v.kurt(),
                outliers_iqr=int(((v < lo) | (v > hi)).sum()), limites_iqr=[lo, hi],
                outliers_z=int((z.abs() > 3).sum()),
                normalidade_p=stats.shapiro(v).pvalue,
            )
        else:
            freq = s.value_counts()
            info.update(moda=freq.index[0], frequencias=freq.to_dict())
        colunas.append(info)

    linhas_incompletas = int(raw.isna().any(axis=1).sum())
    return to_py({
        "linhas": n,
        "colunas": len(raw.columns),
        "linhas_incompletas": linhas_incompletas,
        "duplicadas": int(raw.duplicated().sum()),
        "completude": float(1 - raw.isna().sum().sum() / raw.size),
        "variaveis": colunas,
    })


@lru_cache(maxsize=4)
def correlacao(metodo="pearson"):
    df = dados_limpos()
    c = df[NUMERIC].corr(method=metodo)
    # p-valores para a matriz
    fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[metodo]
    p = pd.DataFrame(np.zeros_like(c), index=NUMERIC, columns=NUMERIC)
    for a, b in combinations(NUMERIC, 2):
        p.loc[a, b] = p.loc[b, a] = fn(df[a], df[b])[1]
    return to_py({"metodo": metodo, "variaveis": NUMERIC, "r": c.values, "p": p.values})


# --------------------------------------------------------------------------- #
# Testes de hipótese
# --------------------------------------------------------------------------- #
def _eta2(grupos):
    todos = np.concatenate(grupos)
    media = todos.mean()
    ss_between = sum(len(g) * (g.mean() - media) ** 2 for g in grupos)
    ss_total = ((todos - media) ** 2).sum()
    return ss_between / ss_total


def _cohen_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


@lru_cache(maxsize=1)
def testes():
    df = dados_limpos()

    anova = []
    for col in NUMERIC:
        grupos = [df.loc[df[TARGET] == s, col].to_numpy() for s in SPECIES]
        f = stats.f_oneway(*grupos)
        k = stats.kruskal(*grupos)
        lev = stats.levene(*grupos)
        tukey = stats.tukey_hsd(*grupos)
        pares = [
            {"par": f"{SPECIES[i]} × {SPECIES[j]}", "diferenca": grupos[i].mean() - grupos[j].mean(),
             "p": tukey.pvalue[i, j], "significativo": _sig(tukey.pvalue[i, j])}
            for i, j in combinations(range(len(SPECIES)), 2)
        ]
        anova.append({
            "variavel": col, "rotulo": LABELS[col],
            "f": f.statistic, "p": f.pvalue, "eta2": _eta2(grupos),
            "kruskal_h": k.statistic, "kruskal_p": k.pvalue,
            "levene_p": lev.pvalue,
            "shapiro_p": {s: stats.shapiro(g).pvalue for s, g in zip(SPECIES, grupos)},
            "tukey": pares,
            "significativo": _sig(f.pvalue),
        })

    qui = []
    for col in CATEGORICAL:
        tab = pd.crosstab(df[col], df[TARGET])
        r = stats.chi2_contingency(tab)
        v = np.sqrt(r.statistic / (tab.values.sum() * (min(tab.shape) - 1)))
        qui.append({
            "variavel": col, "rotulo": LABELS[col], "chi2": r.statistic, "gl": r.dof, "p": r.pvalue,
            "cramer_v": v, "tabela": {"linhas": tab.index.tolist(), "colunas": tab.columns.tolist(), "valores": tab.values},
            "significativo": _sig(r.pvalue),
        })

    dimorfismo = []
    for s in SPECIES:
        sub = df[df[TARGET] == s]
        for col in NUMERIC:
            m = sub.loc[sub["sex"] == "MALE", col].to_numpy()
            fe = sub.loc[sub["sex"] == "FEMALE", col].to_numpy()
            t = stats.ttest_ind(m, fe, equal_var=False)
            dimorfismo.append({
                "especie": s, "variavel": col, "rotulo": LABELS[col],
                "media_m": m.mean(), "media_f": fe.mean(), "t": t.statistic, "p": t.pvalue,
                "cohen_d": _cohen_d(m, fe), "significativo": _sig(t.pvalue),
            })

    return to_py({"alpha": ALPHA, "anova": anova, "qui_quadrado": qui, "dimorfismo": dimorfismo})


# --------------------------------------------------------------------------- #
# Não supervisionado
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _padronizado():
    df = dados_limpos()
    return StandardScaler().fit_transform(df[NUMERIC])


@lru_cache(maxsize=1)
def _pca_fit():
    return PCA().fit(_padronizado())


@lru_cache(maxsize=1)
def pca():
    df = dados_limpos()
    model = _pca_fit()
    scores = model.transform(_padronizado())
    return to_py({
        "variaveis": NUMERIC,
        "componentes": [f"PC{i + 1}" for i in range(model.n_components_)],
        "variancia": model.explained_variance_ratio_,
        "acumulada": np.cumsum(model.explained_variance_ratio_),
        "autovalores": model.explained_variance_,
        "cargas": model.components_.T,  # variáveis × componentes
        "pc1": scores[:, 0], "pc2": scores[:, 1],
        "especie": df[TARGET].tolist(),
    })


@lru_cache(maxsize=1)
def _cotovelo():
    X = _padronizado()
    ks = list(range(1, 9))
    inercia, silhueta = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        inercia.append(km.inertia_)
        silhueta.append(silhouette_score(X, km.labels_) if k > 1 else None)
    return ks, inercia, silhueta


@lru_cache(maxsize=8)
def kmeans(k=3):
    df = dados_limpos()
    X = _padronizado()
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    labels = km.labels_
    scores = _pca_fit().transform(X)
    tab = pd.crosstab(pd.Series(labels, name="cluster"), df[TARGET]).reindex(columns=SPECIES, fill_value=0)
    centroides = pd.DataFrame(km.cluster_centers_, columns=NUMERIC)
    centroides = df[NUMERIC].std(ddof=0) * centroides + df[NUMERIC].mean()  # volta à escala original
    ks, inercia, silhueta = _cotovelo()
    return to_py({
        "k": k,
        "labels": labels, "pc1": scores[:, 0], "pc2": scores[:, 1], "especie": df[TARGET].tolist(),
        "silhueta": silhouette_score(X, labels),
        "ari": adjusted_rand_score(df[TARGET], labels),
        "tabela": {"linhas": [f"C{i}" for i in tab.index], "colunas": SPECIES, "valores": tab.values},
        "centroides": {"variaveis": NUMERIC, "valores": centroides.values},
        "cotovelo": {"k": ks, "inercia": inercia, "silhueta": silhueta},
    })
