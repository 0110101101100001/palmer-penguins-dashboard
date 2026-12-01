'use strict';

/* Modelagem: Model Studio, laboratório de hiperparâmetros e predição. */
(() => {
    const { $, $$, el, table, fmt, pct, kpis, plot, heatmap, barRow, log, data, cached, getJSON, views, state, SPECIES, COLORS, SERIES, LABELS, SHORT, NUMERIC } = DL;

    const listeners = [];
    const onStudio = (fn) => listeners.push(fn);
    const nomeModelo = (k) => state.studio?.modelos.find((m) => m.chave === k)?.nome || k;
    const corModelo = (k) => SERIES[state.studio.modelos.findIndex((m) => m.chave === k) % SERIES.length];
    const MS = (s) => `${(s * 1000).toFixed(0)} ms`;

    /* ------------------------------------------------------------------ */
    /* Polling do treino                                                   */
    /* ------------------------------------------------------------------ */
    let anterior = -1;
    async function poll() {
        try {
            const s = await getJSON('/api/studio');
            const mudou = s.progresso !== anterior || s.status !== state.studio?.status;
            state.studio = s;
            if (mudou) {
                anterior = s.progresso;
                if (s.status === 'treinando' && s.atual) log(`Model Studio: treinando ${nomeModelo(s.atual)} (${s.progresso}/${s.total}).`, 'model');
                if (s.status === 'pronto') log(`Model Studio concluído em ${s.duracao.toFixed(1)} s. Campeão: ${nomeModelo(s.campeao)}.`, 'model');
                if (s.status === 'erro') log(`Model Studio falhou: ${s.erro}`, 'error');
                listeners.forEach((fn) => fn(s));
            }
            if (s.status === 'treinando') setTimeout(poll, 800);
        } catch (err) {
            log(`Falha ao consultar o Model Studio: ${err.message}`, 'error');
            setTimeout(poll, 3000);
        }
    }

    const pronto = () => state.studio?.status === 'pronto';
    const campeao = () => state.studio.modelos.find((m) => m.chave === state.studio.campeao);

    /* ------------------------------------------------------------------ */
    /* Home e slide do campeão                                             */
    /* ------------------------------------------------------------------ */
    onStudio((s) => {
        if (s.status === 'treinando') {
            $('#kpi-campeao').textContent = `${s.progresso}/${s.total}`;
            $('#kpi-campeao-label').textContent = 'modelos treinados';
            return;
        }
        if (!pronto()) return;
        const c = campeao();
        $('#kpi-campeao').textContent = pct(c.metricas.f1_macro.media);
        $('#kpi-campeao-label').textContent = `F1 do campeão: ${c.nome}`;

        const sel = $('#in-modelo');
        sel.replaceChildren(
            el('option', { value: '' }, `campeão: ${c.nome}`),
            el('option', { value: 'ensemble' }, 'ensemble (média dos 9)'),
            ...s.modelos.map((m) => el('option', { value: m.chave }, m.nome)),
        );
        if (state.view === 'slides') renderSlideCampeao();
        if (state.view === 'studio') views.studio();
    });

    function renderSlideCampeao() {
        if (!pronto()) return;
        const c = campeao();
        const ord = [...state.studio.modelos].sort((a, b) => b.metricas.f1_macro.media - a.metricas.f1_macro.media);
        $('#slide-campeao-texto').replaceChildren(
            `${state.studio.total} algoritmos avaliados com validação cruzada estratificada de ${state.studio.folds} folds. Campeão: `,
            el('strong', {}, c.nome), ` (F1 macro ${pct(c.metricas.f1_macro.media)} ± ${pct(c.metricas.f1_macro.dp)}). `,
            `Desafiante: ${ord[1].nome} (${pct(ord[1].metricas.f1_macro.media)}).`,
        );
        const box = $('#importancias');
        box.replaceChildren(el('h4', {}, 'importância por permutação'));
        const imp = Object.entries(c.importancia).sort((a, b) => b[1].media - a[1].media);
        const max = Math.max(...imp.map(([, v]) => v.media), 1e-9);
        imp.forEach(([f, v]) => box.append(barRow(LABELS[f], v.media / max, 'var(--accent)', fmt(v.media, 3))));
        heatmap('#plot-slide-cm', c.matriz_confusao, SPECIES, SPECIES, { xTitle: 'previsto', yTitle: 'real' });
    }
    DL.renderSlideCampeao = renderSlideCampeao;

    /* ------------------------------------------------------------------ */
    /* Model Studio                                                        */
    /* ------------------------------------------------------------------ */
    const studioUI = { sortCol: 'f1_macro', sortDir: -1, selecionado: null, manual: false, metrica: 'f1_macro' };

    function renderFlow(s) {
        const atual = s.atual;
        const node = (titulo, sub, cls = '') => el('div', { class: `flow-node ${cls}` }, el('strong', {}, titulo), el('span', {}, sub));
        const arrow = () => el('div', { class: 'flow-arrow' }, '→');
        const feitos = s.modelos.filter((m) => m.metricas).length;
        $('#flow').replaceChildren(
            el('div', { class: 'flow-row' },
                node('dados', '333 linhas · 6 features', 'done'), arrow(),
                node('partição', `CV estratificada ${s.folds}-fold`, 'done'), arrow(),
                node('pré-processamento', 'scaler + one-hot', 'done'), arrow(),
                node('modelagem', `${feitos}/${s.total} algoritmos`, feitos === s.total ? 'done' : 'running'), arrow(),
                node('comparação', 'F1 macro · log loss', s.status === 'pronto' ? 'done' : 'pending'), arrow(),
                node('campeão', s.campeao ? nomeModelo(s.campeao) : '…', s.campeao ? 'champion' : 'pending')),
            el('div', { class: 'flow-models' }, s.modelos.map((m) => {
                const cls = m.chave === s.campeao ? 'champion' : m.metricas ? 'done' : m.chave === atual ? 'running' : 'pending';
                return el('div', { class: `flow-model ${cls}`, title: m.descricao, onclick: () => selecionar(m.chave, true) },
                    el('span', { class: 'dot' }), el('span', {}, m.nome),
                    m.metricas ? el('em', {}, pct(m.metricas.f1_macro.media)) : null);
            })),
        );
        const prog = $('#studio-progress');
        prog.hidden = s.status === 'pronto';
        $('.progress-fill', prog).style.width = `${(s.progresso / s.total) * 100}%`;
        $('.progress-label', prog).textContent = s.status === 'erro' ? `erro: ${s.erro}` : `treinando ${s.atual ? nomeModelo(s.atual) : ''} · ${s.progresso}/${s.total}`;
    }

    const COLS = [
        ['nome', 'modelo'], ['familia', 'família'], ['accuracy', 'acurácia'], ['balanced_accuracy', 'acc. bal.'], ['f1_macro', 'F1'],
        ['precision_macro', 'precisão'], ['recall_macro', 'recall'], ['roc_auc', 'AUC'], ['log_loss', 'log loss'],
        ['treino', 'acc. treino'], ['gap', 'gap'], ['tempo', 'tempo/fit'],
    ];

    function valorCol(m, c) {
        if (c === 'nome' || c === 'familia') return m[c];
        if (c === 'treino') return m.treino_accuracy;
        if (c === 'gap') return m.treino_accuracy - m.metricas.accuracy.media;
        if (c === 'tempo') return m.tempo_treino;
        return m.metricas[c].media;
    }

    function renderTabela(s) {
        const modelos = s.modelos.filter((m) => m.metricas);
        modelos.sort((a, b) => {
            const va = valorCol(a, studioUI.sortCol);
            const vb = valorCol(b, studioUI.sortCol);
            return (typeof va === 'string' ? va.localeCompare(vb) : va - vb) * studioUI.sortDir;
        });
        const melhores = {};
        Object.keys(s.metricas).forEach((k) => {
            const vals = modelos.map((m) => m.metricas[k].media);
            melhores[k] = k === 'log_loss' ? Math.min(...vals) : Math.max(...vals);
        });
        const cell = (m, k) => {
            const v = m.metricas[k];
            const txt = k === 'log_loss' ? fmt(v.media, 3) : pct(v.media);
            return el('span', { class: v.media === melhores[k] ? 'best' : '', title: `± ${k === 'log_loss' ? fmt(v.dp, 3) : pct(v.dp)}` }, txt);
        };
        const headers = COLS.map(([k, l]) => `${l}${studioUI.sortCol === k ? (studioUI.sortDir > 0 ? ' ▲' : ' ▼') : ''}`);
        $('#studio-tabela').replaceChildren(table(headers, modelos.map((m) => {
            const gap = m.treino_accuracy - m.metricas.accuracy.media;
            return [
                el('span', {}, m.chave === s.campeao ? el('span', { class: 'crown', title: 'campeão' }, '★ ') : null, m.nome),
                el('span', { class: 'muted' }, m.familia),
                ...['accuracy', 'balanced_accuracy', 'f1_macro', 'precision_macro', 'recall_macro', 'roc_auc', 'log_loss'].map((k) => cell(m, k)),
                pct(m.treino_accuracy),
                el('span', { class: gap > 0.03 ? 'warn-text' : '' }, pct(gap)),
                MS(m.tempo_treino),
            ];
        }), {
            onSort: (i) => {
                const col = COLS[i][0];
                studioUI.sortDir = studioUI.sortCol === col ? -studioUI.sortDir : (col === 'log_loss' || col === 'gap' || col === 'tempo' ? 1 : -1);
                studioUI.sortCol = col;
                renderTabela(state.studio);
            },
            rowAttrs: (i) => ({
                class: `${modelos[i].chave === studioUI.selecionado ? 'selected' : ''} ${modelos[i].chave === s.campeao ? 'champion-row' : ''}`,
                onclick: () => selecionar(modelos[i].chave, true),
            }),
        }));
    }

    function renderRanking(s) {
        const k = studioUI.metrica;
        const asc = k === 'log_loss';
        const ms = s.modelos.filter((m) => m.metricas).sort((a, b) => (a.metricas[k].media - b.metricas[k].media) * (asc ? -1 : 1));
        plot('#plot-ranking', [{
            type: 'bar', orientation: 'h',
            y: ms.map((m) => m.nome), x: ms.map((m) => m.metricas[k].media),
            error_x: { type: 'data', array: ms.map((m) => m.metricas[k].dp), color: '#6272a4' },
            marker: { color: ms.map((m) => (m.chave === s.campeao ? '#50fa7b' : '#bd93f9')) },
            text: ms.map((m) => (asc ? fmt(m.metricas[k].media, 3) : pct(m.metricas[k].media))), textposition: 'inside', insidetextanchor: 'start', textfont: { color: '#282a36' },
            hovertemplate: '%{y}: %{x:.4f}<extra></extra>',
        }], { margin: { t: 10, r: 20, b: 40, l: 190 }, xaxis: { title: s.metricas[k], range: asc ? undefined : [Math.max(0, Math.min(...ms.map((m) => m.metricas[k].media)) - 0.05), 1.005] } });
    }

    function renderRocAll(s) {
        const ms = s.modelos.filter((m) => m.roc);
        plot('#plot-roc-all', [
            ...ms.map((m) => ({
                type: 'scatter', mode: 'lines', name: `${m.nome} (${fmt(m.roc.micro.auc, 3)})`,
                x: m.roc.micro.fpr, y: m.roc.micro.tpr, line: { color: corModelo(m.chave), width: m.chave === s.campeao ? 3.5 : 1.5 },
            })),
            { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], line: { dash: 'dash', color: '#6272a4' }, showlegend: false, hoverinfo: 'skip' },
        ], { xaxis: { title: 'taxa de falsos positivos', range: [0, 1] }, yaxis: { title: 'taxa de verdadeiros positivos', range: [0, 1.02] }, legend: { orientation: 'v', x: 1.02, y: 0, font: { size: 9 } }, margin: { t: 10, r: 10, b: 48, l: 56 } });
    }

    function renderOverfit(s) {
        const ms = s.modelos.filter((m) => m.metricas);
        const lo = Math.min(...ms.map((m) => m.metricas.accuracy.media), ...ms.map((m) => m.treino_accuracy)) - 0.02;
        plot('#plot-overfit', [
            { type: 'scatter', mode: 'lines', x: [lo, 1], y: [lo, 1], line: { dash: 'dash', color: '#6272a4' }, hoverinfo: 'skip', showlegend: false },
            ...ms.map((m) => ({
                type: 'scatter', mode: 'markers', name: m.nome, x: [m.treino_accuracy], y: [m.metricas.accuracy.media],
                marker: { size: m.chave === s.campeao ? 16 : 11, color: corModelo(m.chave), symbol: m.chave === s.campeao ? 'star' : 'circle', line: { width: 1, color: '#282a36' } },
                hovertemplate: `${m.nome}<br>treino %{x:.3f} · validação %{y:.3f}<extra></extra>`,
            })),
        ], { xaxis: { title: 'acurácia de treino', range: [lo, 1.005] }, yaxis: { title: 'acurácia de validação (CV)', range: [lo, 1.005] }, legend: { orientation: 'v', x: 1.02, y: 0, font: { size: 9 } }, margin: { t: 10, r: 10, b: 48, l: 56 } });
    }

    function renderLearning(s) {
        const c = s.curva_aprendizado;
        if (!c) return;
        const band = (m, d, color, name) => [
            { type: 'scatter', mode: 'lines', x: c.tamanhos, y: m.map((v, i) => v + d[i]), line: { width: 0 }, showlegend: false, hoverinfo: 'skip' },
            { type: 'scatter', mode: 'lines', x: c.tamanhos, y: m.map((v, i) => v - d[i]), line: { width: 0 }, fill: 'tonexty', fillcolor: `${color}33`, showlegend: false, hoverinfo: 'skip' },
            { type: 'scatter', mode: 'lines+markers', x: c.tamanhos, y: m, name, line: { color } },
        ];
        plot('#plot-learning', [...band(c.treino_media, c.treino_dp, '#ff79c6', 'treino'), ...band(c.validacao_media, c.validacao_dp, '#50fa7b', 'validação')],
            { title: { text: nomeModelo(s.campeao), font: { size: 12 } }, xaxis: { title: 'amostras de treino' }, yaxis: { title: 'acurácia' } });
    }

    function renderDetalhe(s) {
        const m = s.modelos.find((x) => x.chave === studioUI.selecionado);
        if (!m?.metricas) return;
        $('#studio-modelo').value = m.chave;
        $('#detalhe-titulo').textContent = `Detalhes: ${m.nome}${m.chave === s.campeao ? ' ★' : ''}`;
        $('#detalhe-descricao').textContent = `${m.familia}. ${m.descricao} Hiperparâmetros: ${Object.entries(m.params).map(([k, v]) => `${k}=${v}`).join(', ')}.`;
        heatmap('#plot-cm', m.matriz_confusao, SPECIES, SPECIES, { xTitle: 'previsto', yTitle: 'real' });
        plot('#plot-roc', [
            ...SPECIES.map((sp) => ({ type: 'scatter', mode: 'lines', name: `${sp} (${fmt(m.roc[sp].auc, 3)})`, x: m.roc[sp].fpr, y: m.roc[sp].tpr, line: { color: COLORS[sp], width: 2 } })),
            { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], line: { dash: 'dash', color: '#6272a4' }, showlegend: false, hoverinfo: 'skip' },
        ], { xaxis: { title: 'FPR' }, yaxis: { title: 'TPR' }, margin: { t: 10, r: 10, b: 40, l: 48 }, legend: { orientation: 'h', y: -0.3, font: { size: 9 } } });
        const imp = Object.entries(m.importancia).sort((a, b) => a[1].media - b[1].media);
        plot('#plot-imp', [{
            type: 'bar', orientation: 'h', y: imp.map(([f]) => SHORT[f]), x: imp.map(([, v]) => v.media),
            error_x: { type: 'data', array: imp.map(([, v]) => v.dp), color: '#6272a4' }, marker: { color: '#ffb86c' },
        }], { xaxis: { title: 'queda de acurácia' }, margin: { t: 10, r: 10, b: 40, l: 90 } });
    }

    function selecionar(chave, manual = false) {
        studioUI.selecionado = chave;
        studioUI.manual = studioUI.manual || manual;
        if (!state.studio) return;
        renderTabela(state.studio);
        renderDetalhe(state.studio);
        $('.detail').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    views.studio = () => {
        const s = state.studio;
        if (!s) return;
        renderFlow(s);
        if (!s.modelos.some((m) => m.metricas)) return;
        const sel = $('#studio-metrica');
        if (!sel.options.length) {
            sel.append(...Object.entries(s.metricas).map(([k, l]) => el('option', { value: k }, l)));
            sel.value = studioUI.metrica;
        }
        const ms = $('#studio-modelo');
        ms.replaceChildren(...s.modelos.filter((m) => m.metricas).map((m) => el('option', { value: m.chave }, m.nome)));
        if (!studioUI.manual || !s.modelos.find((m) => m.chave === studioUI.selecionado)?.metricas) {
            studioUI.selecionado = s.campeao || s.modelos.find((m) => m.metricas).chave;
        }
        renderTabela(s);
        renderRanking(s);
        renderRocAll(s);
        renderOverfit(s);
        renderLearning(s);
        renderDetalhe(s);
    };

    onStudio(() => { if (state.view === 'studio') views.studio(); });
    $('#studio-metrica').addEventListener('change', (e) => { studioUI.metrica = e.target.value; renderRanking(state.studio); });
    $('#studio-modelo').addEventListener('change', (e) => selecionar(e.target.value, true));

    /* ------------------------------------------------------------------ */
    /* Laboratório                                                         */
    /* ------------------------------------------------------------------ */
    const HIST_KEY = 'datalens-lab-historico';
    let catalogo = null;
    let historico = JSON.parse(localStorage.getItem(HIST_KEY) || '[]');

    function fmtParam(v) {
        if (typeof v !== 'number') return v;
        if (v !== 0 && (Math.abs(v) < 0.01 || Math.abs(v) >= 1000)) return v.toExponential(1);
        return Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, '');
    }

    function campoParam(p, valor) {
        const id = `lab-p-${p.nome}`;
        if (p.tipo === 'choice') {
            return el('div', {}, el('label', { for: id }, p.rotulo),
                el('select', { id, 'data-param': p.nome }, p.options.map((o) => el('option', { value: o, selected: o === valor }, o))));
        }
        const out = el('span', { class: 'mono accent-text' }, fmtParam(valor));
        const attrs = p.log
            ? { min: Math.log10(p.min), max: Math.log10(p.max), step: 0.01, value: Math.log10(valor) }
            : { min: p.min, max: p.max, step: p.tipo === 'int' ? 1 : (p.max - p.min) / 100, value: valor };
        const input = el('input', { type: 'range', id, 'data-param': p.nome, 'data-log': p.log ? '1' : null, 'data-int': p.tipo === 'int' ? '1' : null, ...attrs });
        input.addEventListener('input', () => { out.textContent = fmtParam(lerParam(input)); });
        return el('div', {}, el('label', { for: id }, `${p.rotulo}: `, out), input);
    }

    function lerParam(input) {
        if (input.tagName === 'SELECT') return input.value;
        let v = Number(input.value);
        if (input.dataset.log) v = 10 ** v;
        if (input.dataset.int) v = Math.round(v);
        return input.dataset.log ? Number(v.toPrecision(3)) : v;
    }

    function montarParams(reset = false) {
        const chave = $('#lab-modelo').value;
        const m = catalogo[chave];
        $('#lab-descricao').textContent = `${m.familia}. ${m.descricao}`;
        $('#lab-params').replaceChildren(...m.params.map((p) => campoParam(p, reset ? p.default : p.default)));
    }

    views.lab = async () => {
        if (!catalogo) {
            catalogo = await cached('/api/catalogo');
            $('#lab-modelo').replaceChildren(...Object.entries(catalogo).map(([k, m]) => el('option', { value: k }, m.nome)));
            $('#lab-modelo').value = 'tree';
            montarParams();
        }
        renderHistorico();
    };

    $('#lab-modelo').addEventListener('change', () => montarParams());
    $('#lab-reset').addEventListener('click', () => montarParams(true));
    $('#lab-folds').addEventListener('input', (e) => { $('#lab-folds-val').textContent = e.target.value; });

    $('#form-lab').addEventListener('submit', async (e) => {
        e.preventDefault();
        const btn = $('#form-lab button[type=submit]');
        const erro = $('#lab-erro');
        erro.textContent = '';
        const modelo = $('#lab-modelo').value;
        const params = Object.fromEntries($$('[data-param]', $('#lab-params')).map((i) => [i.dataset.param, lerParam(i)]));
        const features = $$('input[name=feature]:checked').map((i) => i.value);
        const folds = Number($('#lab-folds').value);
        btn.disabled = true;
        btn.textContent = 'treinando…';
        const t0 = performance.now();
        try {
            const r = await getJSON('/api/lab', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ modelo, params, features, folds }),
            });
            renderLab(r);
            historico.unshift({
                quando: new Date().toLocaleTimeString('pt-BR'), modelo, nome: catalogo[modelo].nome, params: r.params, features: r.features, folds,
                acc: r.metricas.accuracy.media, acc_dp: r.metricas.accuracy.dp, f1: r.metricas.f1_macro.media, auc: r.metricas.roc_auc.media,
                gap: r.treino_accuracy - r.metricas.accuracy.media, segundos: (performance.now() - t0) / 1000,
            });
            historico = historico.slice(0, 30);
            localStorage.setItem(HIST_KEY, JSON.stringify(historico));
            renderHistorico();
            log(`Laboratório: ${catalogo[modelo].nome} → F1 ${pct(r.metricas.f1_macro.media)}.`, 'model');
        } catch (err) {
            erro.textContent = err.message;
            log(`Laboratório: ${err.message}`, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = 'treinar';
        }
    });

    function renderLab(r) {
        const gap = r.treino_accuracy - r.metricas.accuracy.media;
        const diag = gap > 0.05 ? ['overfitting', 'warn'] : r.metricas.accuracy.media < 0.9 ? ['underfitting', 'warn'] : ['bom ajuste', 'accent'];
        kpis($('#lab-kpis'), [
            [pct(r.metricas.accuracy.media), `acurácia ± ${pct(r.metricas.accuracy.dp)}`],
            [pct(r.metricas.f1_macro.media), 'F1 macro'],
            [fmt(r.metricas.roc_auc.media, 3), 'ROC AUC'],
            [fmt(r.metricas.log_loss.media, 3), 'log loss'],
            [pct(r.treino_accuracy), 'acurácia de treino'],
            [diag[0], `gap ${pct(gap)}`, diag[1]],
        ]);
        const folds = r.por_fold.accuracy.map((_, i) => `fold ${i + 1}`);
        plot('#plot-lab-folds', [
            { type: 'bar', name: 'acurácia', x: folds, y: r.por_fold.accuracy, marker: { color: '#bd93f9' } },
            { type: 'bar', name: 'F1 macro', x: folds, y: r.por_fold.f1_macro, marker: { color: '#50fa7b' } },
        ], { barmode: 'group', yaxis: { range: [Math.max(0, Math.min(...r.por_fold.accuracy, ...r.por_fold.f1_macro) - 0.1), 1] }, margin: { t: 10, r: 10, b: 60, l: 48 } });
        heatmap('#plot-lab-cm', r.matriz_confusao, SPECIES, SPECIES, { xTitle: 'previsto', yTitle: 'real' });
    }

    function renderHistorico() {
        const box = $('#lab-historico');
        if (!historico.length) {
            box.replaceChildren(el('p', { class: 'note' }, 'Nenhum experimento ainda.'));
            return;
        }
        const best = Math.max(...historico.map((h) => h.f1));
        box.replaceChildren(table(['hora', 'modelo', 'hiperparâmetros', 'features', 'folds', 'acurácia', 'F1', 'AUC', 'gap'],
            historico.map((h) => [
                h.quando, h.nome,
                el('code', {}, Object.entries(h.params).map(([k, v]) => `${k}=${fmtParam(v)}`).join(' ')),
                h.features.length === 6 ? 'todas' : h.features.map((f) => SHORT[f]).join(', '),
                h.folds, `${pct(h.acc)} ± ${pct(h.acc_dp)}`,
                el('span', { class: h.f1 === best ? 'best' : '' }, pct(h.f1)), fmt(h.auc, 3),
                el('span', { class: h.gap > 0.05 ? 'warn-text' : '' }, pct(h.gap)),
            ])));
    }

    $('#lab-limpar').addEventListener('click', () => {
        historico = [];
        localStorage.removeItem(HIST_KEY);
        renderHistorico();
    });

    /* ------------------------------------------------------------------ */
    /* Predição                                                            */
    /* ------------------------------------------------------------------ */
    let ultimaEntrada = null;

    views.predict = async () => {
        const rows = await data();
        const traces = SPECIES.map((s) => {
            const r = rows.filter((x) => x.species === s);
            return { type: 'scatter', mode: 'markers', name: s, x: r.map((x) => x.flipper_length_mm), y: r.map((x) => x.culmen_length_mm), marker: { color: COLORS[s], size: 7, opacity: 0.55 } };
        });
        if (ultimaEntrada) {
            traces.push({
                type: 'scatter', mode: 'markers', name: 'sua amostra', x: [ultimaEntrada.flipper_length_mm], y: [ultimaEntrada.culmen_length_mm],
                marker: { color: '#ffb86c', size: 18, symbol: 'star', line: { color: '#282a36', width: 1.5 } },
            });
        }
        plot('#plot-predict', traces, { title: 'Nadadeira × Bico', xaxis: { title: LABELS.flipper_length_mm }, yaxis: { title: LABELS.culmen_length_mm } });
    };

    $('#form-predict').addEventListener('submit', async (e) => {
        e.preventDefault();
        const res = $('#res');
        const payload = { island: $('#in-island').value, sex: $('#in-sex').value, modelo: $('#in-modelo').value || null };
        NUMERIC.forEach((c) => { payload[c] = $(`#in-${c}`).value; });
        if (NUMERIC.some((c) => payload[c] === '')) {
            res.className = 'result error';
            res.textContent = 'Preencha todas as medidas.';
            return;
        }
        res.className = 'result';
        res.textContent = pronto() ? 'classificando…' : 'aguardando o fim do treino dos modelos…';
        try {
            const d = await getJSON('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
            const nome = d.modelo === 'ensemble' ? 'Ensemble (soft voting)' : nomeModelo(d.modelo);
            res.replaceChildren(
                el('div', { class: 'note' }, `modelo: ${nome}${d.modelo === d.campeao ? ' ★' : ''}`),
                el('div', { class: 'result-head', style: `color:${COLORS[d.especie]}` }, `${d.especie} · ${pct(d.confianca)}`),
                el('div', { class: 'bars' }, SPECIES.map((s) => barRow(s, d.probabilidades[s] || 0, COLORS[s]))),
                ...d.avisos.map((a) => el('p', { class: 'warn' }, `⚠ ${a}`)),
            );
            const concordam = d.votos[d.ensemble.especie];
            $('#votos').hidden = false;
            $('#tab-votos').replaceChildren(
                el('p', { class: 'note' }, `${concordam} de ${Object.keys(d.por_modelo).length} modelos votam em ${d.ensemble.especie}; ensemble: ${d.ensemble.especie} (${pct(d.ensemble.confianca)}).`),
                table(['modelo', 'previsão', 'confiança'], Object.entries(d.por_modelo)
                    .sort((a, b) => b[1].confianca - a[1].confianca)
                    .map(([k, v]) => [`${k === d.campeao ? '★ ' : ''}${nomeModelo(k)}`, el('span', { style: `color:${COLORS[v.especie]}` }, v.especie), pct(v.confianca)])),
            );
            ultimaEntrada = Object.fromEntries(NUMERIC.map((c) => [c, Number(payload[c])]));
            views.predict();
            log(`Predição (${nome}): ${d.especie} (${pct(d.confianca)}).`, 'model');
        } catch (err) {
            res.className = 'result error';
            res.textContent = err.message;
            log(`Erro na predição: ${err.message}`, 'error');
        }
    });

    $('#btn-exemplo').addEventListener('click', async () => {
        const rows = await data();
        const r = rows[Math.floor(Math.random() * rows.length)];
        NUMERIC.forEach((c) => { $(`#in-${c}`).value = r[c]; });
        $('#in-island').value = r.island;
        $('#in-sex').value = r.sex;
        log(`Exemplo carregado (espécie real: ${r.species}).`);
    });

    DL.pollStudio = poll;
})();
