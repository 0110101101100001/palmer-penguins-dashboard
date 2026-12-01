import io
import os

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from datalens import charts, stats
from datalens.data import (
    CSV_PATH, FEATURES, ISLANDS, LABELS, NUMERIC, SEXES, SPECIES, TARGET,
    dados_brutos, dados_limpos, normalizar, to_py,
)
from datalens.models import ParametroInvalido, catalogo_publico, studio, validar

MAX_UPLOAD_MB = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.json.sort_keys = False


@app.before_request
def _garantir_studio():
    # Garante o treino em cada worker (o fork do gunicorn não herda threads).
    studio.iniciar()


# --------------------------------------------------------------------------- #
# Páginas e downloads
# --------------------------------------------------------------------------- #
def tabela(df, **kw):
    return df.to_html(classes="table-data", border=0, na_rep="NaN", **kw)


def tabela_nulos(df):
    nulos = df.isna().sum().rename("Nulos").rename_axis("Variável").reset_index()
    return tabela(nulos, index=False)


@app.route("/")
def index():
    raw, limpo = dados_brutos(), dados_limpos()
    corr = limpo[NUMERIC].corr().abs().where(~np.eye(len(NUMERIC), dtype=bool)).stack()
    (a, b), valor = corr.idxmax(), corr.max()
    resumo = {
        "brutos": len(raw),
        "limpos": len(limpo),
        "removidos": len(raw) - len(limpo),
        "especies": limpo[TARGET].nunique(),
        "ilhas": limpo["island"].nunique(),
        "top_corr": f"{LABELS[a]} × {LABELS[b]}",
        "top_corr_valor": valor,
    }
    return render_template(
        "index.html",
        resumo=resumo,
        labels=LABELS,
        numeric=NUMERIC,
        features=FEATURES,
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


@app.route("/chart/<tipo>")
def chart(tipo):
    if tipo not in charts.CHARTS:
        return jsonify({"error": "Gráfico inexistente."}), 404
    tema = "light" if request.args.get("tema") == "light" else "dark"
    resp = send_file(io.BytesIO(charts.render(tipo, tema)), mimetype="image/png")
    resp.cache_control.max_age = 3600
    return resp


# --------------------------------------------------------------------------- #
# API: dados e estatística
# --------------------------------------------------------------------------- #
@app.route("/api/data")
def api_data():
    return jsonify(dados_limpos().to_dict(orient="records"))


@app.route("/api/perfil")
def api_perfil():
    return jsonify(stats.perfil())


@app.route("/api/correlacao")
def api_correlacao():
    metodo = request.args.get("metodo", "pearson")
    if metodo not in ("pearson", "spearman", "kendall"):
        return jsonify({"error": "Método inválido."}), 400
    return jsonify(stats.correlacao(metodo))


@app.route("/api/testes")
def api_testes():
    return jsonify(stats.testes())


@app.route("/api/pca")
def api_pca():
    return jsonify(stats.pca())


@app.route("/api/kmeans")
def api_kmeans():
    k = request.args.get("k", 3, type=int)
    if not 2 <= k <= 8:
        return jsonify({"error": "k deve estar entre 2 e 8."}), 400
    return jsonify(stats.kmeans(k))


# --------------------------------------------------------------------------- #
# API: modelagem
# --------------------------------------------------------------------------- #
@app.route("/api/catalogo")
def api_catalogo():
    return jsonify(catalogo_publico())


@app.route("/api/studio")
def api_studio():
    return jsonify(studio.resumo()), (200 if studio.pronto else 202)


@app.route("/api/lab", methods=["POST"])
def api_lab():
    body = request.get_json(silent=True) or {}
    features = body.get("features") or FEATURES
    if not isinstance(features, list) or any(f not in FEATURES for f in features):
        return jsonify({"error": "Feature desconhecida."}), 400
    try:
        r = validar(body.get("modelo"), body.get("params"), features, body.get("folds", 5))
    except ParametroInvalido as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(to_py(r))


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

    if not studio.aguardar(timeout=20):
        return jsonify({"error": "Modelos ainda em treinamento. Tente novamente em instantes."}), 503

    entrada.update(island=island, sex=sex)
    probs, ensemble = studio.prever(entrada)
    escolhido = data.get("modelo") or studio.campeao
    if escolhido != "ensemble" and escolhido not in probs:
        return jsonify({"error": "Modelo inválido."}), 400
    p = ensemble if escolhido == "ensemble" else probs[escolhido]

    df = dados_limpos()
    avisos = [
        f"{LABELS[c]} = {entrada[c]:g} está fora da faixa observada ({df[c].min():g}–{df[c].max():g})."
        for c in NUMERIC
        if not df[c].min() <= entrada[c] <= df[c].max()
    ]
    votos = pd.Series([pr.idxmax() for pr in probs.values()]).value_counts()

    return jsonify(to_py({
        "modelo": escolhido,
        "campeao": studio.campeao,
        "especie": p.idxmax(),
        "confianca": p.max(),
        "probabilidades": p.to_dict(),
        "por_modelo": {k: {"especie": v.idxmax(), "confianca": v.max()} for k, v in probs.items()},
        "ensemble": {"especie": ensemble.idxmax(), "confianca": ensemble.max()},
        "votos": votos.reindex(SPECIES, fill_value=0).to_dict(),
        "avisos": avisos,
    }))


# --------------------------------------------------------------------------- #
# Limpeza de CSV enviado pelo usuário
# --------------------------------------------------------------------------- #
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


# Começa a treinar já no import (dev server / gunicorn sem --preload).
studio.iniciar()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
