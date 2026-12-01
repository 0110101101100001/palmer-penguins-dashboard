# Palmer Penguins | DataLens Dashboard v3.0

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.1-green.svg)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)
![UI](https://img.shields.io/badge/UI-Dracula%20Theme-bd93f9.svg)

Plataforma web de ciência de dados sobre o dataset
[Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (Gorman et al., 2014), inspirada em
ferramentas de AutoML como o SAS Viya Model Studio: do perfil dos dados à comparação de modelos e escolha do campeão.

## Módulos

| Grupo | Módulo | Conteúdo |
|---|---|---|
| | **Início / Tour** | KPIs e 11 slides do pipeline (ingestão → limpeza → EDA → correlação → modelo campeão). |
| Dados | **Perfil** | Completude, duplicatas, estatísticas por variável (CV, assimetria, curtose), outliers (IQR e z-score), Shapiro-Wilk, histograma com normal ajustada, Q-Q plot, correlação Pearson/Spearman/Kendall com p-valores. |
| | **Visualizar** | Boxplot, violino, histograma e dispersão (com reta de regressão por espécie), filtros e tabela-resumo. |
| | **Limpar CSV** | Upload de qualquer CSV: remove nulos (`""`, `NA`, `.`, `null`, `?`…) e duplicatas. |
| Análise | **Estatística** | ANOVA + η², Kruskal-Wallis, Levene, Shapiro por grupo, post-hoc de Tukey, qui-quadrado + V de Cramér, teste t de Welch + d de Cohen (dimorfismo sexual). |
| | **Clusters & PCA** | Scree plot, biplot com cargas, K-Means (k = 2–8) com cotovelo, silhueta, ARI vs espécie, centróides e tabela cluster × espécie. |
| Modelagem | **Model Studio** | Treina 9 algoritmos em segundo plano com o mesmo pipeline e a mesma CV estratificada; tabela comparativa ordenável, ranking por métrica, ROC micro-média, diagnóstico de overfitting (treino × validação), curva de aprendizado do campeão, matriz de confusão, ROC por classe e importância por permutação de cada modelo. |
| | **Laboratório** | Ajuste de hiperparâmetros, seleção de features e nº de folds; diagnóstico automático (bom ajuste / overfitting / underfitting) e histórico de experimentos. |
| | **Predição** | Escolha do modelo (campeão, qualquer um dos 9 ou ensemble por soft voting), probabilidades, votação entre modelos e aviso de extrapolação. |
| Referência | **Conceitos** | Dicionário de variáveis e glossário pesquisável (leakage, CV, viés-variância, ROC/AUC, log loss, PCA, ARI…). |

## Modelos

Regressão Logística · Análise Discriminante Linear · Naive Bayes Gaussiano · KNN · Árvore de Decisão ·
Random Forest · Gradient Boosting · SVM · Rede Neural (MLP).

- Pipeline: `StandardScaler` (numéricas) + `OneHotEncoder` (`island`, `sex`) + classificador, tudo dentro de um `Pipeline` (sem data leakage).
- Avaliação: CV estratificada 5-fold com predições out-of-fold; métricas: acurácia, acurácia balanceada, F1/precisão/recall macro, ROC AUC (OvR) e log loss.
- Campeão: maior F1 macro; desempate pelo menor log loss.
- O treino roda numa thread ao subir o servidor (~15 s); a interface mostra o progresso e a predição espera o fim.

## Estrutura

```
app.py              rotas Flask
datalens/data.py    carga, normalização e metadados
datalens/stats.py   perfil, testes de hipótese, PCA, K-Means
datalens/models.py  catálogo de modelos, validação cruzada, Model Studio
datalens/charts.py  gráficos estáticos do tour (matplotlib/seaborn)
static/js/          core, eda, ml, main (Plotly.js, sem framework)
tests/              pytest
```

## API

| Rota | Método | Descrição |
|---|---|---|
| `/api/data` | GET | Dataset limpo. |
| `/api/perfil` | GET | Perfil de qualidade e distribuição. |
| `/api/correlacao?metodo=pearson\|spearman\|kendall` | GET | Matriz de correlação e p-valores. |
| `/api/testes` | GET | ANOVA, Kruskal, Tukey, qui², Welch. |
| `/api/pca`, `/api/kmeans?k=3` | GET | Redução de dimensionalidade e clustering. |
| `/api/catalogo` | GET | Modelos e esquema de hiperparâmetros. |
| `/api/studio` | GET | Resultados do Model Studio (`202` enquanto treina). |
| `/api/lab` | POST | `{modelo, params, features, folds}` → métricas de CV. |
| `/predict` | POST | Medidas + `island`, `sex` e `modelo` opcional (`ensemble` ou chave do catálogo). |
| `/limpar-dataset` | POST | `multipart/form-data` com `file` (e `dedup=1`). |
| `/chart/<barras\|dispersao\|heatmap>` | GET | PNG dos gráficos do tour. |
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
