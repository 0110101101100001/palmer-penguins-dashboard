import io

import pytest

import app as app_module
from app import ISLANDS, NUMERIC, app, dados_brutos, dados_limpos, modelo


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_limpeza_remove_nulos_e_ponto():
    df = dados_limpos()
    assert df.isna().sum().sum() == 0
    assert set(df["sex"]) == {"MALE", "FEMALE"}
    assert len(df) == 333
    assert len(dados_brutos()) == 344


def test_modelo_acuracia_razoavel():
    _, m = modelo()
    assert m["acuracia"] > 0.95
    assert sum(map(sum, m["matriz_confusao"])) == m["amostras"]
    assert abs(sum(m["importancias"].values()) - 1) < 1e-6


def test_index(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "DataLens" in r.get_data(as_text=True)


def test_api_data(client):
    data = client.get("/api/data").get_json()
    assert len(data) == 333
    assert set(NUMERIC) <= set(data[0])


@pytest.mark.parametrize("tipo", list(app_module.CHARTS))
@pytest.mark.parametrize("tema", ["dark", "light"])
def test_charts(client, tipo, tema):
    r = client.get(f"/chart/{tipo}?tema={tema}")
    assert r.status_code == 200
    assert r.mimetype == "image/png"
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_chart_inexistente(client):
    assert client.get("/chart/nada").status_code == 404


def test_predict_gentoo(client):
    payload = dict(culmen_length_mm=47.5, culmen_depth_mm=15.0, flipper_length_mm=217,
                   body_mass_g=5200, island="Biscoe", sex="MALE")
    d = client.post("/predict", json=payload).get_json()
    assert d["especie"] == "Gentoo"
    assert abs(sum(d["probabilidades"].values()) - 1) < 1e-6
    assert d["avisos"] == []


def test_predict_aviso_fora_da_faixa(client):
    payload = dict(culmen_length_mm=39, culmen_depth_mm=18, flipper_length_mm=400,
                   body_mass_g=3700, island="Torgersen", sex="FEMALE")
    d = client.post("/predict", json=payload).get_json()
    assert len(d["avisos"]) == 1


@pytest.mark.parametrize("payload", [
    {},
    {"culmen_length_mm": "abc"},
    dict(culmen_length_mm=40, culmen_depth_mm=18, flipper_length_mm=190, body_mass_g=3700,
         island="Atlantis", sex="MALE"),
    dict(culmen_length_mm=-1, culmen_depth_mm=18, flipper_length_mm=190, body_mass_g=3700,
         island=ISLANDS[0], sex="MALE"),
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
