# Palmer Penguins | DataLens Dashboard v2.0

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.1-green.svg)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)
![UI](https://img.shields.io/badge/UI-Dracula%20Theme-bd93f9.svg)

Dashboard web de análise exploratória e classificação de espécies sobre o dataset
[Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (Gorman et al., 2014).

## Funcionalidades

| Módulo | O que faz |
|---|---|
| **Início** | KPIs do dataset (registros brutos/válidos, espécies, ilhas) e acurácia do modelo. |
| **Tour** | 11 slides: ingestão, estatística descritiva, auditoria de nulos, limpeza, distribuição de classes, pairplot, pipeline, correlação e avaliação do modelo. Navegação por teclado (← →). |
| **Analisador** | Gráficos interativos (Plotly): boxplot, violino, histograma e dispersão, com filtros de ilha e sexo e tabela-resumo por espécie (n, média, mediana, desvio padrão). |
| **Predição** | Classificador Random Forest com as 4 medidas + ilha + sexo. Retorna probabilidade por espécie, avisa quando a entrada está fora da faixa observada e plota a amostra sobre o dataset. Botão de exemplo aleatório. |
| **Limpar CSV** | Upload de qualquer CSV (até 5 MB): remove linhas com nulos (`""`, `NA`, `.`, `null`, `?`…) e, opcionalmente, duplicatas. Mostra o relatório e baixa o arquivo limpo. |
| **Dicionário** | Descrição de cada variável. |

Tema claro/escuro persistente (localStorage), layout responsivo com menu retrátil e console de eventos.

## Modelo

- `Pipeline`: `StandardScaler` (numéricas) + `OneHotEncoder` (`island`, `sex`) + `RandomForestClassifier(n_estimators=200)`.
- Avaliação: validação cruzada estratificada de 5 folds (≈ 99% de acurácia).
- Limpeza: o valor inválido `"."` em `sex` é tratado como nulo; linhas incompletas são removidas (344 → 333).
- Treinado no boot do servidor (~3 s); gráficos matplotlib são cacheados em memória por tema.

## API

| Rota | Método | Descrição |
|---|---|---|
| `/api/data` | GET | Dataset limpo em JSON. |
| `/api/model` | GET | Métricas: acurácia, matriz de confusão, importâncias. |
| `/predict` | POST | JSON com `culmen_length_mm`, `culmen_depth_mm`, `flipper_length_mm`, `body_mass_g`, `island`, `sex`. |
| `/limpar-dataset` | POST | `multipart/form-data` com `file` (e `dedup=1` opcional). |
| `/chart/<barras\|dispersao\|heatmap\|confusao>?tema=dark\|light` | GET | PNG dos gráficos do tour. |
| `/download`, `/download/limpo` | GET | CSV bruto / limpo. |

## Como rodar

```bash
git clone https://github.com/0110101101100001/palmer-penguins-dashboard.git
cd palmer-penguins-dashboard
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5000
```

Produção (ex.: Render):

```bash
gunicorn app:app
```

Testes:

```bash
pip install -r requirements-dev.txt
pytest
```

## Stack

Flask · pandas · NumPy · scikit-learn · matplotlib/seaborn (gráficos do tour) · Plotly.js (gráficos interativos) · HTML/CSS/JS sem framework.

## Autor

**Kaíque Nunes**, estudante de Ciência de Dados e desenvolvedor.
[LinkedIn](https://www.linkedin.com/in/kaique-nunes-vasconcelos-fraga-580867286/) · [GitHub](https://github.com/0110101101100001) · kaiquenvf@gmail.com
