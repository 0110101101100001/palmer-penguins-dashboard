'use strict';

/* Análise exploratória: perfil de dados, visualizador, estatística inferencial e não supervisionado. */
(() => {
    const { $, el, table, fmt, pct, fmtP, badge, kpis, plot, heatmap, log, data, cached, views, SPECIES, COLORS, SERIES, LABELS, SHORT, NUMERIC } = DL;

    /* ------------------------------------------------------------------ */
    /* Utilitários numéricos                                               */
    /* ------------------------------------------------------------------ */
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
    function quantile(sorted, q) {
        const pos = (sorted.length - 1) * q;
        const lo = Math.floor(pos);
        const hi = Math.ceil(pos);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    }
    // Inversa da normal padrão (aproximação de Acklam).
    function probit(p) {
        const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
        const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
        const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
        const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
        const pl = 0.02425;
        let q; let r;
        if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
        if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
        q = p - 0.5; r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }

    /* ------------------------------------------------------------------ */
    /* Perfil de dados                                                     */
    /* ------------------------------------------------------------------ */
    views.perfil = async () => {
        const [p, rows] = await Promise.all([cached('/api/perfil'), data()]);
        kpis($('#perfil-kpis'), [
            [p.linhas, 'linhas'],
            [p.colunas, 'colunas'],
            [pct(p.completude), 'completude', 'accent'],
            [p.linhas_incompletas, 'linhas incompletas'],
            [p.duplicadas, 'duplicadas'],
        ]);

        const num = p.variaveis.filter((v) => v.tipo === 'numérica');
        const cat = p.variaveis.filter((v) => v.tipo !== 'numérica');
        $('#perfil-tabela').replaceChildren(
            table(
                ['variável', 'nulos', 'únicos', 'média', 'dp', 'CV', 'mín', 'mediana', 'máx', 'assimetria', 'curtose', 'outliers IQR', '|z|>3', 'Shapiro p', 'normal?'],
                num.map((v) => [el('code', {}, v.coluna), `${v.nulos} (${pct(v.pct_nulos)})`, v.unicos, fmt(v.media, 1), fmt(v.dp, 1),
                    pct(v.cv), fmt(v.minimo, 1), fmt(v.mediana, 1), fmt(v.maximo, 1), fmt(v.assimetria, 2), fmt(v.curtose, 2),
                    v.outliers_iqr, v.outliers_z, fmtP(v.normalidade_p), badge(v.normalidade_p >= 0.05)]),
            ),
            table(
                ['variável categórica', 'nulos', 'únicos', 'moda', 'frequências'],
                cat.map((v) => [el('code', {}, v.coluna), `${v.nulos} (${pct(v.pct_nulos)})`, v.unicos, v.moda,
                    Object.entries(v.frequencias).map(([k, n]) => `${k}: ${n}`).join(' · ')]),
            ),
        );

        renderDistribuicao(rows);
        await renderCorr();
        plot('#plot-nulos', [{
            type: 'bar', orientation: 'h',
            y: p.variaveis.map((v) => v.coluna), x: p.variaveis.map((v) => v.nulos),
            text: p.variaveis.map((v) => (v.nulos ? `${v.nulos} (${pct(v.pct_nulos)})` : '')),
            textposition: 'outside', marker: { color: p.variaveis.map((v) => (v.nulos ? '#ff5555' : '#50fa7b')) },
        }], { xaxis: { title: 'valores ausentes' }, margin: { t: 16, r: 60, b: 48, l: 130 } });
    };

    function renderDistribuicao(rows) {
        const col = $('#perfil-var').value;
        const vals = rows.map((r) => r[col]).sort((a, b) => a - b);
        const m = mean(vals);
        const s = sd(vals);
        const n = vals.length;
        const bins = 20;
        const w = (vals[n - 1] - vals[0]) / bins;
        const xs = Array.from({ length: 100 }, (_, i) => vals[0] + (i / 99) * (vals[n - 1] - vals[0]));
        const pdf = xs.map((x) => (n * w * Math.exp(-((x - m) ** 2) / (2 * s * s))) / (s * Math.sqrt(2 * Math.PI)));
        plot('#plot-perfil-hist', [
            { type: 'histogram', x: vals, nbinsx: bins, name: 'observado', marker: { color: '#bd93f9', line: { width: 1, color: 'rgba(0,0,0,.3)' } }, opacity: 0.8 },
            { type: 'scatter', mode: 'lines', x: xs, y: pdf, name: 'normal ajustada', line: { color: '#ffb86c', width: 2.5 } },
        ], { xaxis: { title: LABELS[col] }, yaxis: { title: 'frequência' }, bargap: 0.05 });

        const teor = vals.map((_, i) => probit((i + 0.5) / n));
        const zs = vals.map((v) => (v - m) / s);
        plot('#plot-perfil-qq', [
            { type: 'scatter', mode: 'markers', x: teor, y: zs, name: 'quantis', marker: { color: '#8be9fd', size: 5 } },
            { type: 'scatter', mode: 'lines', x: [-3, 3], y: [-3, 3], name: 'referência', line: { color: '#ff79c6', dash: 'dash' } },
        ], { xaxis: { title: 'quantis teóricos N(0,1)' }, yaxis: { title: 'quantis amostrais (z)' }, showlegend: false });
    }

    async function renderCorr() {
        const c = await cached(`/api/correlacao?metodo=${$('#corr-metodo').value}`);
        const names = c.variaveis.map((v) => SHORT[v]);
        plot('#plot-corr', [{
            type: 'heatmap', z: c.r, x: names, y: names, zmin: -1, zmax: 1, zmid: 0,
            colorscale: 'RdBu', reversescale: true,
            text: c.r.map((row) => row.map((v) => v.toFixed(2))), texttemplate: '%{text}',
            customdata: c.p.map((row) => row.map(fmtP)),
            hovertemplate: '%{y} × %{x}<br>r = %{z:.3f}<br>p = %{customdata}<extra></extra>',
        }], { margin: { t: 16, r: 10, b: 70, l: 100 }, yaxis: { autorange: 'reversed' } });
    }

    $('#perfil-var').addEventListener('change', async () => renderDistribuicao(await data()));
    $('#corr-metodo').addEventListener('change', () => renderCorr().then(() => log(`Correlação: ${$('#corr-metodo').value}.`)));

    /* ------------------------------------------------------------------ */
    /* Visualizador                                                        */
    /* ------------------------------------------------------------------ */
    views.dinamico = async () => {
        const all = await data();
        const tipo = $('#sel-tipo').value;
        const y = $('#sel-metrica').value;
        const x = $('#sel-x').value;
        const ilha = $('#sel-ilha').value;
        const sexo = $('#sel-sexo').value;
        $('#x-wrap').hidden = tipo !== 'scatter';

        const rows = all.filter((r) => (!ilha || r.island === ilha) && (!sexo || r.sex === sexo));
        const bySp = Object.fromEntries(SPECIES.map((s) => [s, rows.filter((r) => r.species === s)]));
        const present = SPECIES.filter((s) => bySp[s].length);
        const titulo = `${ilha || 'todas as ilhas'} · ${sexo ? (sexo === 'MALE' ? 'machos' : 'fêmeas') : 'ambos os sexos'}`;
        let traces;
        let lay;

        if (tipo === 'scatter') {
            traces = present.flatMap((s) => {
                const xs = bySp[s].map((r) => r[x]);
                const ys = bySp[s].map((r) => r[y]);
                const pts = { type: 'scatter', mode: 'markers', name: s, x: xs, y: ys, marker: { color: COLORS[s], size: 8, opacity: 0.8 } };
                if (xs.length < 3) return [pts];
                // reta de regressão por mínimos quadrados
                const mx = mean(xs); const my = mean(ys);
                const b = xs.reduce((a, v, i) => a + (v - mx) * (ys[i] - my), 0) / xs.reduce((a, v) => a + (v - mx) ** 2, 0);
                const lo = Math.min(...xs); const hi = Math.max(...xs);
                return [pts, { type: 'scatter', mode: 'lines', x: [lo, hi], y: [my + b * (lo - mx), my + b * (hi - mx)], line: { color: COLORS[s], width: 2 }, showlegend: false, hoverinfo: 'skip' }];
            });
            lay = { title: `${LABELS[y]} × ${LABELS[x]} · ${titulo}`, xaxis: { title: LABELS[x] }, yaxis: { title: LABELS[y] } };
        } else if (tipo === 'hist') {
            traces = present.map((s) => ({ type: 'histogram', name: s, x: bySp[s].map((r) => r[y]), marker: { color: COLORS[s] }, opacity: 0.65 }));
            lay = { title: `${LABELS[y]} · ${titulo}`, barmode: 'overlay', xaxis: { title: LABELS[y] }, yaxis: { title: 'contagem' } };
        } else {
            traces = present.map((s) => ({
                type: tipo, name: s, y: bySp[s].map((r) => r[y]), marker: { color: COLORS[s] }, line: { color: COLORS[s] },
                ...(tipo === 'violin' ? { box: { visible: true }, meanline: { visible: true }, points: 'all', jitter: 0.3 } : { boxpoints: 'all', jitter: 0.3 }),
            }));
            lay = { title: `${LABELS[y]} · ${titulo}`, yaxis: { title: LABELS[y] }, showlegend: false };
        }

        const node = $('#plot-dinamico');
        if (!rows.length) {
            if (window.Plotly) Plotly.purge(node);
            node.textContent = 'Nenhum registro para esse filtro.';
        } else {
            if (!node.classList.contains('js-plotly-plot')) node.textContent = '';
            plot(node, traces, lay);
        }

        $('#resumo-filtro').replaceChildren(table(['espécie', 'n', 'média', 'mediana', 'dp'], SPECIES.map((s) => {
            const v = bySp[s].map((r) => r[y]).sort((a, b) => a - b);
            return [s, v.length, fmt(v.length ? mean(v) : NaN, 1), fmt(v.length ? quantile(v, 0.5) : NaN, 1), fmt(v.length > 1 ? sd(v) : NaN, 1)];
        })));
        log(`Visualizador: ${tipo} de ${y} (${rows.length} registros).`);
    };

    ['#sel-tipo', '#sel-metrica', '#sel-x', '#sel-ilha', '#sel-sexo'].forEach((id) =>
        $(id).addEventListener('change', () => DL.render('dinamico')));

    /* ------------------------------------------------------------------ */
    /* Estatística inferencial                                             */
    /* ------------------------------------------------------------------ */
    const efeitoEta = (e) => (e >= 0.14 ? 'grande' : e >= 0.06 ? 'médio' : e >= 0.01 ? 'pequeno' : 'desprezível');
    const efeitoD = (d) => { const a = Math.abs(d); return a >= 0.8 ? 'grande' : a >= 0.5 ? 'médio' : a >= 0.2 ? 'pequeno' : 'desprezível'; };
    const efeitoV = (v) => (v >= 0.5 ? 'forte' : v >= 0.3 ? 'moderada' : v >= 0.1 ? 'fraca' : 'desprezível');

    views.estatistica = async () => {
        const t = await cached('/api/testes');
        $('#tab-anova').replaceChildren(table(
            ['variável', 'F', 'p (ANOVA)', 'η²', 'efeito', 'Kruskal H', 'p (Kruskal)', 'Levene p', ...SPECIES.map((s) => `Shapiro ${s}`), 'rejeita H₀?'],
            t.anova.map((a) => [a.rotulo, fmt(a.f, 1), fmtP(a.p), fmt(a.eta2, 3), efeitoEta(a.eta2), fmt(a.kruskal_h, 1), fmtP(a.kruskal_p),
                fmtP(a.levene_p), ...SPECIES.map((s) => fmtP(a.shapiro_p[s])), badge(a.significativo)]),
        ));
        renderTukey(t);

        $('#tab-chi').replaceChildren(table(
            ['variável', 'χ²', 'gl', 'p', 'V de Cramér', 'associação', 'rejeita H₀?'],
            t.qui_quadrado.map((c) => [c.rotulo, fmt(c.chi2, 1), c.gl, fmtP(c.p), fmt(c.cramer_v, 3), efeitoV(c.cramer_v), badge(c.significativo)]),
        ));
        const ilha = t.qui_quadrado.find((c) => c.variavel === 'island');
        heatmap('#plot-chi', ilha.tabela.valores, ilha.tabela.colunas, ilha.tabela.linhas, { xTitle: 'espécie', yTitle: 'ilha' });

        $('#tab-dimorfismo').replaceChildren(table(
            ['espécie', 'variável', 'média ♂', 'média ♀', 't', 'p', 'd de Cohen', 'efeito', 'diferença?'],
            t.dimorfismo.map((d) => [d.especie, d.rotulo, fmt(d.media_m, 1), fmt(d.media_f, 1), fmt(d.t, 2), fmtP(d.p), fmt(d.cohen_d, 2), efeitoD(d.cohen_d), badge(d.significativo)]),
        ));
    };

    function renderTukey(t) {
        const a = t.anova.find((x) => x.variavel === $('#tukey-var').value);
        $('#tab-tukey').replaceChildren(table(['par', 'diferença de médias', 'p ajustado', 'significativo?'],
            a.tukey.map((p) => [p.par, fmt(p.diferenca, 2), fmtP(p.p), badge(p.significativo)])));
    }
    $('#tukey-var').addEventListener('change', async () => renderTukey(await cached('/api/testes')));

    /* ------------------------------------------------------------------ */
    /* PCA e K-Means                                                       */
    /* ------------------------------------------------------------------ */
    const SYMBOLS = { Adelie: 'circle', Chinstrap: 'diamond', Gentoo: 'square' };

    views.cluster = async () => {
        const p = await cached('/api/pca');
        plot('#plot-scree', [
            { type: 'bar', x: p.componentes, y: p.variancia, name: 'individual', marker: { color: '#bd93f9' }, text: p.variancia.map((v) => pct(v)), textposition: 'outside' },
            { type: 'scatter', mode: 'lines+markers', x: p.componentes, y: p.acumulada, name: 'acumulada', line: { color: '#50fa7b' } },
        ], { yaxis: { title: 'variância explicada', tickformat: '.0%', range: [0, 1.1] } });

        const escala = Math.max(...p.pc1.map(Math.abs)) * 0.9;
        const arrows = p.variaveis.map((v, i) => ({
            type: 'scatter', mode: 'lines+text', x: [0, p.cargas[i][0] * escala], y: [0, p.cargas[i][1] * escala],
            text: ['', SHORT[v]], textposition: 'top center', line: { color: '#ffb86c', width: 2 }, showlegend: false, hoverinfo: 'skip',
            textfont: { color: '#ffb86c' },
        }));
        plot('#plot-biplot', [
            ...SPECIES.map((s) => {
                const idx = p.especie.map((e, i) => (e === s ? i : -1)).filter((i) => i >= 0);
                return { type: 'scatter', mode: 'markers', name: s, x: idx.map((i) => p.pc1[i]), y: idx.map((i) => p.pc2[i]), marker: { color: COLORS[s], size: 6, opacity: 0.7 } };
            }),
            ...arrows,
        ], { xaxis: { title: `PC1 (${pct(p.variancia[0])})` }, yaxis: { title: `PC2 (${pct(p.variancia[1])})` } });

        await renderKmeans();
    };

    async function renderKmeans() {
        const k = Number($('#km-k').value);
        $('#km-k-val').textContent = k;
        const r = await cached(`/api/kmeans?k=${k}`);
        kpis($('#km-kpis'), [
            [k, 'clusters'],
            [fmt(r.silhueta, 3), 'silhueta média'],
            [fmt(r.ari, 3), 'ARI vs espécie', 'accent'],
        ]);
        plot('#plot-km', Array.from({ length: k }, (_, c) => {
            const idx = r.labels.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0);
            return {
                type: 'scatter', mode: 'markers', name: `C${c}`, x: idx.map((i) => r.pc1[i]), y: idx.map((i) => r.pc2[i]),
                text: idx.map((i) => r.especie[i]), hovertemplate: 'C' + c + ' · %{text}<extra></extra>',
                marker: { color: SERIES[c], size: 7, opacity: 0.8, symbol: idx.map((i) => SYMBOLS[r.especie[i]]) },
            };
        }), { xaxis: { title: 'PC1' }, yaxis: { title: 'PC2' } });

        plot('#plot-elbow', [
            { type: 'scatter', mode: 'lines+markers', x: r.cotovelo.k, y: r.cotovelo.inercia, name: 'inércia', line: { color: '#bd93f9' } },
            { type: 'scatter', mode: 'lines+markers', x: r.cotovelo.k, y: r.cotovelo.silhueta, name: 'silhueta', yaxis: 'y2', line: { color: '#50fa7b' } },
        ], {
            xaxis: { title: 'k', dtick: 1 }, yaxis: { title: 'inércia (SSE)' },
            yaxis2: { title: 'silhueta', overlaying: 'y', side: 'right', showgrid: false },
            shapes: [{ type: 'line', x0: k, x1: k, yref: 'paper', y0: 0, y1: 1, line: { color: '#ff79c6', dash: 'dot' } }],
            margin: { t: 16, r: 56, b: 48, l: 64 },
        });

        $('#km-tabela').replaceChildren(table(['cluster', ...r.tabela.colunas],
            r.tabela.linhas.map((l, i) => [l, ...r.tabela.valores[i]])));
        $('#km-centroides').replaceChildren(table(['cluster', ...r.centroides.variaveis.map((v) => SHORT[v])],
            r.centroides.valores.map((row, i) => [`C${i}`, ...row.map((v) => fmt(v, 1))])));
    }

    let kmTimer;
    $('#km-k').addEventListener('input', () => {
        $('#km-k-val').textContent = $('#km-k').value;
        clearTimeout(kmTimer);
        kmTimer = setTimeout(() => renderKmeans().then(() => log(`K-Means com k = ${$('#km-k').value}.`)), 150);
    });
})();
