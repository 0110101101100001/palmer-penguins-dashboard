import io
import os
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from flask import Flask, jsonify, render_template, request, send_file  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "penguins.csv")

NUMERIC = ["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["island", "sex"]
TARGET = "species"
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]
ISLANDS = ["Biscoe", "Dream", "Torgersen"]
SEXES = ["MALE", "FEMALE"]

LABELS = {
    "culmen_length_mm": "Comprimento do Bico (mm)",
    "culmen_depth_mm": "Profundidade do Bico (mm)",
    "flipper_length_mm": "Comprimento da Nadadeira (mm)",
    "body_mass_g": "Massa Corporal (g)",
    "island": "Ilha",
    "sex": "Sexo",
}

PALETTE = {"Adelie": "#bd93f9", "Chinstrap": "#ff79c6", "Gentoo": "#50fa7b"}
CHART_SIZE = (7.5, 4.5)
DPI = 110
MAX_UPLOAD_MB = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.json.sort_keys = False  # preserva a ordem das importâncias


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
MARCADORES_NULOS = {"", ".", "NA", "N/A", "NaN", "nan", "null", "NULL", "None", "-", "?"}


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Converte marcadores textuais de ausência ('.', '', 'NA'...) em NaN."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col].str.strip()
        df[col] = s.mask(s.isin(MARCADORES_NULOS))
    return df


@lru_cache(maxsize=1)
def dados_brutos() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


@lru_cache(maxsize=1)
def dados_limpos() -> pd.DataFrame:
    return normalizar(dados_brutos()).dropna().reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def novo_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


@lru_cache(maxsize=1)
def modelo():
    """Treina o modelo e calcula métricas via validação cruzada (5 folds)."""
    df = dados_limpos()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(novo_pipeline(), X, y, cv=cv)
    acertos = (y_pred == y.to_numpy())
    folds = [acertos[test].mean() for _, test in cv.split(X, y)]

    pipe = novo_pipeline().fit(X, y)

    nomes = pipe.named_steps["pre"].get_feature_names_out()
    importancias = {}
    for nome, imp in zip(nomes, pipe.named_steps["clf"].feature_importances_):
        base = nome.split("__", 1)[1]
        for cat in CATEGORICAL:
            if base.startswith(cat + "_"):
                base = cat
        importancias[base] = importancias.get(base, 0.0) + float(imp)

    metricas = {
        "algoritmo": "RandomForestClassifier (200 árvores) + StandardScaler + OneHotEncoder",
        "amostras": int(len(df)),
        "acuracia": float(np.mean(folds)),
        "acuracia_std": float(np.std(folds)),
        "classes": SPECIES,
        "matriz_confusao": confusion_matrix(y, y_pred, labels=SPECIES).tolist(),
        "importancias": dict(sorted(importancias.items(), key=lambda kv: -kv[1])),
    }
    return pipe, metricas


# --------------------------------------------------------------------------- #
# Helpers de gráfico
# --------------------------------------------------------------------------- #
def cor_texto(tema: str) -> str:
    return "#282a36" if tema == "light" else "#f8f8f2"


def estilizar(fig, ax, tema: str) -> None:
    cor = cor_texto(tema)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.tick_params(colors=cor)
    ax.xaxis.label.set_color(cor)
    ax.yaxis.label.set_color(cor)
    ax.title.set_color(cor)
    for spine in ax.spines.values():
        spine.set_edgecolor("#d1d1d1" if tema == "light" else "#44475a")


def png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", transparent=True, dpi=DPI)
    return buf.getvalue()


def chart_barras(tema):
    df = dados_limpos()
    fig = Figure(figsize=CHART_SIZE)
    ax = fig.subplots()
    sns.countplot(data=df, x=TARGET, hue=TARGET, order=SPECIES, palette=PALETTE, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, color=cor_texto(tema), fontweight="bold")
    ax.set(title="Volume Amostral por Espécie", xlabel="", ylabel="Registros")
    estilizar(fig, ax, tema)
    return png(fig)


def chart_dispersao(tema):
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


def chart_heatmap(tema):
    df = dados_limpos()
    dummies = pd.get_dummies(df[TARGET], prefix="is").astype(float)
    corr = pd.concat([df[NUMERIC], dummies], axis=1).corr()
    fig = Figure(figsize=CHART_SIZE)
    ax = fig.subplots()
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, center=0,
                cmap="magma" if tema == "dark" else "coolwarm", ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Correlação de Pearson (features + espécies one-hot)", fontweight="bold", pad=16)
    estilizar(fig, ax, tema)
    ax.collections[0].colorbar.ax.tick_params(colors=cor_texto(tema))
    return png(fig)


def chart_confusao(tema):
    _, m = modelo()
    fig = Figure(figsize=CHART_SIZE)
    ax = fig.subplots()
    sns.heatmap(np.array(m["matriz_confusao"]), annot=True, fmt="d", cbar=False,
                xticklabels=SPECIES, yticklabels=SPECIES,
                cmap="RdPu" if tema == "light" else "magma", ax=ax, annot_kws={"size": 14})
    ax.set(xlabel="Previsto", ylabel="Real")
    ax.set_title(f"Matriz de Confusão (CV 5-fold) | acurácia {m['acuracia']:.1%}", fontweight="bold", pad=16)
    estilizar(fig, ax, tema)
    return png(fig)


CHARTS = {
    "barras": chart_barras,
    "dispersao": chart_dispersao,
    "heatmap": chart_heatmap,
    "confusao": chart_confusao,
}


@lru_cache(maxsize=16)
def chart_cache(tipo: str, tema: str) -> bytes:
    return CHARTS[tipo](tema)


# --------------------------------------------------------------------------- #
# Rotas
# --------------------------------------------------------------------------- #
def tabela(df: pd.DataFrame, **kw) -> str:
    return df.to_html(classes="table-data", border=0, na_rep="NaN", **kw)


def tabela_nulos(df: pd.DataFrame) -> str:
    nulos = df.isna().sum().rename("Nulos").rename_axis("Variável").reset_index()
    return tabela(nulos, index=False)


@app.route("/")
def index():
    raw, limpo = dados_brutos(), dados_limpos()
    _, m = modelo()

    corr = limpo[NUMERIC].corr().abs().where(~np.eye(len(NUMERIC), dtype=bool)).stack()
    (a, b), valor = corr.idxmax(), corr.max()

    resumo = {
        "brutos": len(raw),
        "limpos": len(limpo),
        "removidos": len(raw) - len(limpo),
        "especies": limpo[TARGET].nunique(),
        "ilhas": limpo["island"].nunique(),
        "acuracia": m["acuracia"],
        "top_corr": f"{LABELS[a]} × {LABELS[b]}",
        "top_corr_valor": valor,
        "top_feature": LABELS.get(next(iter(m["importancias"])), "-"),
    }

    return render_template(
        "index.html",
        resumo=resumo,
        labels=LABELS,
        numeric=NUMERIC,
        islands=ISLANDS,
        preview_table=tabela(raw.head(8), index=False),
        stats_table=tabela(limpo.describe().T.round(2)),
        null_before=tabela_nulos(normalizar(raw)),
        null_after=tabela_nulos(limpo),
    )


@app.route("/download")
def download_bruto():
    return send_file(CSV_PATH, as_attachment=True, download_name="penguins_bruto.csv")


@app.route("/download/limpo")
def download_limpo():
    buf = io.BytesIO(dados_limpos().to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="penguins_limpo.csv")


@app.route("/api/data")
def api_data():
    return jsonify(dados_limpos().to_dict(orient="records"))


@app.route("/api/model")
def api_model():
    _, m = modelo()
    return jsonify(m)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    entrada, erros = {}, []

    for col in NUMERIC:
        try:
            v = float(data.get(col))
            if not np.isfinite(v) or v <= 0:
                raise ValueError
            entrada[col] = v
        except (TypeError, ValueError):
            erros.append(f"{LABELS[col]} deve ser um número positivo.")

    island = data.get("island")
    sex = str(data.get("sex", "")).upper()
    if island not in ISLANDS:
        erros.append(f"Ilha inválida (use {', '.join(ISLANDS)}).")
    if sex not in SEXES:
        erros.append("Sexo inválido (use MALE ou FEMALE).")
    if erros:
        return jsonify({"error": erros}), 400

    entrada.update(island=island, sex=sex)
    pipe, m = modelo()
    proba = pipe.predict_proba(pd.DataFrame([entrada]))[0]
    probs = {c: float(p) for c, p in zip(pipe.classes_, proba)}
    especie = max(probs, key=probs.get)

    df = dados_limpos()
    avisos = [
        f"{LABELS[c]} = {entrada[c]:g} está fora da faixa observada ({df[c].min():g}–{df[c].max():g})."
        for c in NUMERIC
        if not df[c].min() <= entrada[c] <= df[c].max()
    ]

    return jsonify({
        "especie": especie,
        "confianca": probs[especie],
        "probabilidades": probs,
        "avisos": avisos,
        "acuracia_modelo": m["acuracia"],
    })


@app.route("/limpar-dataset", methods=["POST"])
def limpar_dataset():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Nenhum arquivo enviado."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Formato inválido: envie um arquivo .csv."}), 400

    try:
        # dtype=str preserva a formatação original (evita 1 -> 1.0 em colunas com nulos)
        df = pd.read_csv(file, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        return jsonify({"error": f"Não foi possível ler o CSV: {exc}"}), 400

    antes = len(df)
    df = normalizar(df)
    nulos = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    duplicadas = 0
    if request.form.get("dedup") == "1":
        duplicadas = int(df.duplicated().sum())
        df = df.drop_duplicates()

    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    resp = send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name=f"{os.path.splitext(file.filename)[0]}_limpo.csv")
    resp.headers.update({
        "X-Rows-Before": str(antes),
        "X-Rows-After": str(len(df)),
        "X-Rows-Null": str(nulos),
        "X-Rows-Dup": str(duplicadas),
        "Access-Control-Expose-Headers": "X-Rows-Before, X-Rows-After, X-Rows-Null, X-Rows-Dup",
    })
    return resp


@app.errorhandler(413)
def arquivo_grande(_):
    return jsonify({"error": f"Arquivo excede {MAX_UPLOAD_MB} MB."}), 413


@app.route("/chart/<tipo>")
def chart(tipo):
    if tipo not in CHARTS:
        return jsonify({"error": "Gráfico inexistente."}), 404
    tema = "light" if request.args.get("tema") == "light" else "dark"
    resp = send_file(io.BytesIO(chart_cache(tipo, tema)), mimetype="image/png")
    resp.cache_control.max_age = 3600
    return resp


# Treina no boot do worker para a primeira requisição não pagar o custo.
modelo()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
