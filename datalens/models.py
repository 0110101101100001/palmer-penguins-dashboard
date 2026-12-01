"""Catálogo de modelos, avaliação por validação cruzada e "Model Studio".

O Model Studio treina todos os modelos do catálogo em segundo plano,
compara as métricas e elege um campeão (maior F1 macro).
"""
import os
import threading
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, auc, balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, FEATURES, NUMERIC, SPECIES, to_py, xy

SEED = 42
FOLDS = 5


def _p(nome, rotulo, tipo, default, **kw):
    return {"nome": nome, "rotulo": rotulo, "tipo": tipo, "default": default, **kw}


def _none_if_zero(v):
    return None if not v else int(v)


# Cada entrada: nome, família, conceito, hiperparâmetros (schema p/ o front) e construtor.
CATALOGO = {
    "logreg": {
        "nome": "Regressão Logística",
        "familia": "Linear",
        "descricao": "Modelo linear que estima log-odds de cada classe (softmax). Interpretável; C controla a regularização L2 (menor C = mais regularização).",
        "params": [_p("C", "C (inverso da regularização)", "float", 1.0, min=0.001, max=100, log=True)],
        "build": lambda p: LogisticRegression(C=float(p["C"]), max_iter=2000),
    },
    "lda": {
        "nome": "Análise Discriminante Linear",
        "familia": "Estatístico",
        "descricao": "Assume classes gaussianas com covariância comum e projeta os dados nos eixos que maximizam a separação entre classes (Fisher).",
        "params": [_p("solver", "Solver", "choice", "svd", options=["svd", "lsqr"])],
        "build": lambda p: LinearDiscriminantAnalysis(solver=p["solver"]),
    },
    "nb": {
        "nome": "Naive Bayes Gaussiano",
        "familia": "Probabilístico",
        "descricao": "Aplica o Teorema de Bayes assumindo independência condicional e features gaussianas. As dummies de ilha violam essa hipótese (variância ~0 dentro da classe); a suavização compensa. Teste var_smoothing = 1e-9 no laboratório para ver o efeito.",
        "params": [_p("var_smoothing", "Suavização da variância", "float", 0.1, min=1e-12, max=1, log=True)],
        "build": lambda p: GaussianNB(var_smoothing=float(p["var_smoothing"])),
    },
    "knn": {
        "nome": "K-Vizinhos Mais Próximos",
        "familia": "Baseado em instância",
        "descricao": "Classifica pela votação dos k vizinhos mais próximos no espaço padronizado. k pequeno = alta variância; k grande = alto viés.",
        "params": [
            _p("n_neighbors", "k (vizinhos)", "int", 5, min=1, max=50),
            _p("weights", "Pesos", "choice", "uniform", options=["uniform", "distance"]),
        ],
        "build": lambda p: KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), weights=p["weights"]),
    },
    "tree": {
        "nome": "Árvore de Decisão",
        "familia": "Árvore",
        "descricao": "Particiona o espaço com regras se/então que minimizam a impureza (Gini/entropia). Interpretável, mas tende a overfitting sem poda.",
        "params": [
            _p("max_depth", "Profundidade máx. (0 = livre)", "int", 4, min=0, max=20),
            _p("min_samples_leaf", "Mín. amostras por folha", "int", 2, min=1, max=30),
            _p("criterion", "Critério", "choice", "gini", options=["gini", "entropy"]),
        ],
        "build": lambda p: DecisionTreeClassifier(
            max_depth=_none_if_zero(p["max_depth"]), min_samples_leaf=int(p["min_samples_leaf"]),
            criterion=p["criterion"], random_state=SEED),
    },
    "rf": {
        "nome": "Random Forest",
        "familia": "Ensemble (bagging)",
        "descricao": "Média de muitas árvores treinadas em amostras bootstrap e subconjuntos de features. Reduz a variância de uma árvore isolada.",
        "params": [
            _p("n_estimators", "Nº de árvores", "int", 100, min=10, max=300),
            _p("max_depth", "Profundidade máx. (0 = livre)", "int", 0, min=0, max=20),
            _p("max_features", "Features por divisão", "choice", "sqrt", options=["sqrt", "log2", "all"]),
        ],
        "build": lambda p: RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=_none_if_zero(p["max_depth"]),
            max_features=None if p["max_features"] == "all" else p["max_features"], random_state=SEED),
    },
    "gb": {
        "nome": "Gradient Boosting",
        "familia": "Ensemble (boosting)",
        "descricao": "Árvores rasas adicionadas em sequência, cada uma corrigindo os resíduos da anterior. A taxa de aprendizado controla o tamanho de cada passo.",
        "params": [
            _p("n_estimators", "Nº de estágios", "int", 100, min=10, max=300),
            _p("learning_rate", "Taxa de aprendizado", "float", 0.1, min=0.01, max=1, log=True),
            _p("max_depth", "Profundidade", "int", 2, min=1, max=6),
        ],
        "build": lambda p: GradientBoostingClassifier(
            n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]), random_state=SEED),
    },
    "svm": {
        "nome": "Máquina de Vetores de Suporte",
        "familia": "Kernel",
        "descricao": "Busca a fronteira de margem máxima; o kernel RBF permite fronteiras não lineares. C troca margem larga por menos erros de treino.",
        "params": [
            _p("C", "C", "float", 1.0, min=0.01, max=100, log=True),
            _p("kernel", "Kernel", "choice", "rbf", options=["rbf", "linear", "poly"]),
        ],
        "build": lambda p: SVC(C=float(p["C"]), kernel=p["kernel"], probability=True, random_state=SEED),
    },
    "mlp": {
        "nome": "Rede Neural (MLP)",
        "familia": "Rede neural",
        "descricao": "Perceptron multicamadas com ativação ReLU treinado por backpropagation (Adam). alpha é a penalidade L2 contra overfitting.",
        "params": [
            _p("hidden", "Neurônios na camada oculta", "int", 16, min=2, max=128),
            _p("alpha", "alpha (L2)", "float", 1e-3, min=1e-5, max=1, log=True),
        ],
        "build": lambda p: MLPClassifier(
            hidden_layer_sizes=(int(p["hidden"]),), alpha=float(p["alpha"]), max_iter=1500, random_state=SEED),
    },
}

METRICAS = {
    "accuracy": "Acurácia",
    "balanced_accuracy": "Acurácia balanceada",
    "f1_macro": "F1 macro",
    "precision_macro": "Precisão macro",
    "recall_macro": "Recall macro",
    "roc_auc": "ROC AUC (OvR)",
    "log_loss": "Log loss",
}


class ParametroInvalido(ValueError):
    pass


def resolver_params(chave, params=None):
    """Valida e completa hiperparâmetros com os defaults do catálogo."""
    if chave not in CATALOGO:
        raise ParametroInvalido(f"Modelo desconhecido: {chave}")
    params = params or {}
    final = {}
    for spec in CATALOGO[chave]["params"]:
        v = params.get(spec["nome"], spec["default"])
        if spec["tipo"] == "choice":
            if v not in spec["options"]:
                raise ParametroInvalido(f"{spec['rotulo']}: opção inválida.")
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ParametroInvalido(f"{spec['rotulo']}: valor numérico inválido.") from None
            if not spec["min"] <= v <= spec["max"]:
                raise ParametroInvalido(f"{spec['rotulo']}: use entre {spec['min']:g} e {spec['max']:g}.")
            if spec["tipo"] == "int":
                v = int(round(v))
        final[spec["nome"]] = v
    return final


def pipeline(chave, params=None, features=None):
    params = resolver_params(chave, params)
    features = list(features or FEATURES)
    num = [f for f in features if f in NUMERIC]
    cat = [f for f in features if f in CATEGORICAL]
    transf = []
    if num:
        transf.append(("num", StandardScaler(), num))
    if cat:
        transf.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    pre = ColumnTransformer(transf)
    return Pipeline([("pre", pre), ("clf", CATALOGO[chave]["build"](params))])


def _metricas(y_true, y_pred, proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba, multi_class="ovr", labels=SPECIES),
        "log_loss": log_loss(y_true, proba, labels=SPECIES),
    }


def validar(chave, params=None, features=None, folds=FOLDS, importancia=True):
    """Validação cruzada estratificada com predições out-of-fold.

    Retorna métricas por fold (média/desvio), acurácia de treino (para diagnosticar
    overfitting), matriz de confusão e curvas ROC a partir das predições OOF e
    importância por permutação medida nos folds de validação.
    """
    params = resolver_params(chave, params)
    features = list(features or FEATURES)
    if not features:
        raise ParametroInvalido("Selecione ao menos uma feature.")
    try:
        folds = int(folds)
    except (TypeError, ValueError):
        raise ParametroInvalido("Folds inválidos.") from None
    if not 2 <= folds <= 10:
        raise ParametroInvalido("Folds devem estar entre 2 e 10.")
    X, y = xy(features)
    cv = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=SEED)

    oof_pred = np.empty(len(y), dtype=object)
    oof_proba = np.zeros((len(y), len(SPECIES)))
    por_fold, treino, tempos = [], [], []
    imp = {f: [] for f in features}

    for tr, te in cv.split(X, y):
        pipe = pipeline(chave, params, features)
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], y.iloc[tr])
        tempos.append(time.perf_counter() - t0)
        proba = pd.DataFrame(pipe.predict_proba(X.iloc[te]), columns=pipe.classes_).reindex(columns=SPECIES, fill_value=0).to_numpy()
        pred = np.array(SPECIES)[proba.argmax(axis=1)]
        oof_pred[te], oof_proba[te] = pred, proba
        por_fold.append(_metricas(y.iloc[te], pred, proba))
        treino.append(accuracy_score(y.iloc[tr], pipe.predict(X.iloc[tr])))
        if importancia:
            r = permutation_importance(pipe, X.iloc[te], y.iloc[te], n_repeats=3, random_state=SEED, scoring="accuracy")
            for f, v in zip(features, r.importances_mean):
                imp[f].append(v)

    df_fold = pd.DataFrame(por_fold)
    roc = {}
    y_bin = pd.get_dummies(y).reindex(columns=SPECIES, fill_value=0).to_numpy()
    for i, s in enumerate(SPECIES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], oof_proba[:, i])
        roc[s] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
    fpr, tpr, _ = roc_curve(y_bin.ravel(), oof_proba.ravel())
    roc["micro"] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}

    return {
        "chave": chave,
        "params": params,
        "features": features,
        "folds": int(folds),
        "metricas": {m: {"media": df_fold[m].mean(), "dp": df_fold[m].std()} for m in METRICAS},
        "por_fold": df_fold.to_dict(orient="list"),
        "treino_accuracy": float(np.mean(treino)),
        "tempo_treino": float(np.mean(tempos)),
        "matriz_confusao": confusion_matrix(y, oof_pred.astype(str), labels=SPECIES),
        "roc": roc,
        "importancia": {f: {"media": float(np.mean(v)), "dp": float(np.std(v))} for f, v in imp.items()} if importancia else None,
    }


def curva_aprendizado(chave, params=None):
    X, y = xy()
    sizes, tr, va = learning_curve(
        pipeline(chave, params), X, y, train_sizes=np.linspace(0.1, 1.0, 6),
        cv=StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED), scoring="accuracy",
        shuffle=True, random_state=SEED,  # o CSV é ordenado por espécie
    )
    return {"tamanhos": sizes, "treino_media": tr.mean(1), "treino_dp": tr.std(1),
            "validacao_media": va.mean(1), "validacao_dp": va.std(1)}


# --------------------------------------------------------------------------- #
# Model Studio: treino em segundo plano de todo o catálogo
# --------------------------------------------------------------------------- #
class Studio:
    def __init__(self):
        self._lock = threading.Lock()
        self._pid = None
        self.reset()

    def reset(self):
        self.status = "parado"
        self.progresso = 0
        self.atual = None
        self.resultados = {}
        self.finais = {}
        self.campeao = None
        self.curva = None
        self.erro = None
        self.inicio = self.fim = None

    def iniciar(self):
        """Inicia o treino (uma vez por processo; seguro após fork do gunicorn)."""
        with self._lock:
            if self._pid == os.getpid():
                return
            self.reset()
            self._pid = os.getpid()
            self.status = "treinando"
            threading.Thread(target=self._treinar, daemon=True, name="model-studio").start()

    def _treinar(self):
        self.inicio = time.time()
        try:
            X, y = xy()
            for chave in CATALOGO:
                self.atual = chave
                self.resultados[chave] = validar(chave)
                self.finais[chave] = pipeline(chave).fit(X, y)
                self.progresso += 1
            self.campeao = max(
                self.resultados,
                key=lambda k: (self.resultados[k]["metricas"]["f1_macro"]["media"],
                               -self.resultados[k]["metricas"]["log_loss"]["media"]),
            )
            self.atual = "curva de aprendizado"
            self.curva = curva_aprendizado(self.campeao)
            self.status = "pronto"
        except Exception as exc:  # pragma: no cover - exibido no front
            self.erro = repr(exc)
            self.status = "erro"
        finally:
            self.atual = None
            self.fim = time.time()

    def aguardar(self, timeout=None):
        t0 = time.time()
        while self.status == "treinando":
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(0.1)
        return self.status == "pronto"

    @property
    def pronto(self):
        return self.status == "pronto"

    def resumo(self):
        modelos = []
        for chave, info in CATALOGO.items():
            item = {k: info[k] for k in ("nome", "familia", "descricao")}
            item["chave"] = chave
            if chave in self.resultados:
                item.update(self.resultados[chave])
            modelos.append(item)
        return to_py({
            "status": self.status,
            "progresso": self.progresso,
            "total": len(CATALOGO),
            "atual": self.atual,
            "erro": self.erro,
            "duracao": (self.fim or time.time()) - self.inicio if self.inicio else None,
            "folds": FOLDS,
            "metricas": METRICAS,
            "criterio": "f1_macro",
            "campeao": self.campeao,
            "curva_aprendizado": self.curva,
            "modelos": modelos,
        })

    def prever(self, entrada: dict):
        X = pd.DataFrame([entrada])[FEATURES]
        probs = {}
        for chave, pipe in self.finais.items():
            p = pd.Series(pipe.predict_proba(X)[0], index=pipe.classes_).reindex(SPECIES, fill_value=0)
            probs[chave] = p
        ensemble = pd.concat(probs, axis=1).mean(axis=1)
        return probs, ensemble


studio = Studio()


def catalogo_publico():
    return to_py({k: {"nome": v["nome"], "familia": v["familia"], "descricao": v["descricao"], "params": v["params"]}
                  for k, v in CATALOGO.items()})
