import io

import pytest

from app import app
from datalens import charts, stats
from datalens.data import ISLANDS, NUMERIC, dados_brutos, dados_limpos
from datalens.models import CATALOGO, ParametroInvalido, resolver_params, studio, validar

GENTOO = dict(culmen_length_mm=47.5, culmen_depth_mm=15.0, flipper_length_mm=217,
              body_mass_g=5200, island="Biscoe", sex="MALE")


@pytest.fixture(scope="session", autouse=True)
def treino():
    studio.iniciar()
    assert studio.aguardar(timeout=180), studio.erro


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ----------------------------------------------------------------- dados
def test_limpeza_remove_nulos_e_ponto():
    df = dados_limpos()
    assert df.isna().sum().sum() == 0
    assert set(df["sex"]) == {"MALE", "FEMALE"}
    assert len(df) == 333
    assert len(dados_brutos()) == 344


# ----------------------------------------------------------------- estatística
def test_perfil():
    p = stats.perfil()
    assert p["linhas"] == 344 and p["linhas_incompletas"] == 11
    sex = next(v for v in p["variaveis"] if v["coluna"] == "sex")
    assert sex["nulos"] == 11


def test_testes_de_hipotese():
    t = stats.testes()
    assert all(a["significativo"] for a in t["anova"])  # espécies diferem em todas as medidas
    ilha = next(c for c in t["qui_quadrado"] if c["variavel"] == "island")
    assert ilha["cramer_v"] > 0.5
    assert len(t["dimorfismo"]) == 12


def test_pca_e_kmeans():
    p = stats.pca()
    assert abs(sum(p["variancia"]) - 1) < 1e-9
    assert p["variancia"][0] > 0.6
    k = stats.kmeans(3)
    assert 0.5 < k["ari"] <= 1
    assert sum(map(sum, k["tabela"]["valores"])) == 333


# ----------------------------------------------------------------- modelos
def test_studio_treina_todos():
    s = studio.resumo()
    assert s["status"] == "pronto"
    assert s["progresso"] == len(CATALOGO)
    assert s["campeao"] in CATALOGO
    for m in s["modelos"]:
        assert m["metricas"]["accuracy"]["media"] > 0.9, m["chave"]
        assert sum(map(sum, m["matriz_confusao"])) == 333


def test_validar_parametros():
    assert resolver_params("knn", {"n_neighbors": "7"})["n_neighbors"] == 7
    with pytest.raises(ParametroInvalido):
        resolver_params("knn", {"n_neighbors": 500})
    with pytest.raises(ParametroInvalido):
        resolver_params("tree", {"criterion": "xpto"})
    with pytest.raises(ParametroInvalido):
        resolver_params("inexistente")


def test_overfitting_detectavel():
    livre = validar("tree", {"max_depth": 0, "min_samples_leaf": 1}, importancia=False)
    assert livre["treino_accuracy"] == 1.0


# ----------------------------------------------------------------- rotas
def test_index(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Model Studio" in r.get_data(as_text=True)


@pytest.mark.parametrize("url", ["/api/data", "/api/perfil", "/api/testes", "/api/pca", "/api/kmeans?k=4",
                                 "/api/correlacao?metodo=spearman", "/api/catalogo", "/api/studio"])
def test_apis(client, url):
    r = client.get(url)
    assert r.status_code == 200
    assert r.get_json()


@pytest.mark.parametrize("url", ["/api/kmeans?k=20", "/api/correlacao?metodo=xpto"])
def test_apis_invalidas(client, url):
    assert client.get(url).status_code == 400


def test_lab(client):
    r = client.post("/api/lab", json={"modelo": "knn", "params": {"n_neighbors": 3}, "features": NUMERIC[:2], "folds": 3})
    assert r.status_code == 200
    d = r.get_json()
    assert d["features"] == NUMERIC[:2] and d["folds"] == 3
    assert len(d["por_fold"]["accuracy"]) == 3


@pytest.mark.parametrize("body", [{"modelo": "xpto"}, {"modelo": "knn", "features": ["foo"]},
                                  {"modelo": "knn", "folds": 50}, {"modelo": "svm", "params": {"C": -1}}])
def test_lab_invalido(client, body):
    assert client.post("/api/lab", json=body).status_code == 400


@pytest.mark.parametrize("tipo", list(charts.CHARTS))
@pytest.mark.parametrize("tema", ["dark", "light"])
def test_charts(client, tipo, tema):
    r = client.get(f"/chart/{tipo}?tema={tema}")
    assert r.status_code == 200
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_chart_inexistente(client):
    assert client.get("/chart/nada").status_code == 404


@pytest.mark.parametrize("modelo", [None, "ensemble", *CATALOGO])
def test_predict_gentoo(client, modelo):
    d = client.post("/predict", json={**GENTOO, "modelo": modelo}).get_json()
    assert d["especie"] == "Gentoo"
    assert abs(sum(d["probabilidades"].values()) - 1) < 1e-6
    assert len(d["por_modelo"]) == len(CATALOGO)
    assert d["avisos"] == []


def test_predict_aviso_fora_da_faixa(client):
    d = client.post("/predict", json={**GENTOO, "flipper_length_mm": 400}).get_json()
    assert len(d["avisos"]) == 1


@pytest.mark.parametrize("payload", [
    {},
    {"culmen_length_mm": "abc"},
    {**GENTOO, "island": "Atlantis"},
    {**GENTOO, "culmen_length_mm": -1},
    {**GENTOO, "island": ISLANDS[0], "modelo": "xpto"},
])
def test_predict_invalido(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert r.get_json()["error"]


def test_limpar_dataset(client):
    csv = b"a,b\n1,2\n1,2\n,3\n4,.\n5,6\n"
    r = client.post("/limpar-dataset", data={"file": (io.BytesIO(csv), "x.csv"), "dedup": "1"},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    assert r.headers["X-Rows-Before"] == "5"
    assert r.headers["X-Rows-After"] == "2"
    assert r.headers["X-Rows-Dup"] == "1"
    assert r.data.decode().strip().splitlines() == ["a,b", "1,2", "5,6"]


def test_limpar_dataset_erros(client):
    assert client.post("/limpar-dataset").status_code == 400
    r = client.post("/limpar-dataset", data={"file": (io.BytesIO(b"x"), "x.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    r = client.post("/limpar-dataset", data={"file": (io.BytesIO(b""), "x.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_downloads(client):
    assert client.get("/download").status_code == 200
    r = client.get("/download/limpo")
    assert r.status_code == 200
    assert len(r.data.decode().strip().splitlines()) == 334
