'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const SPECIES = ['Adelie', 'Chinstrap', 'Gentoo'];
const COLORS = { Adelie: '#bd93f9', Chinstrap: '#ff79c6', Gentoo: '#50fa7b' };
const LABELS = {
    culmen_length_mm: 'Comprimento do Bico (mm)',
    culmen_depth_mm: 'Profundidade do Bico (mm)',
    flipper_length_mm: 'Comprimento da Nadadeira (mm)',
    body_mass_g: 'Massa Corporal (g)',
};

const state = { view: 'home', slide: 0, data: null, model: null, lastInput: null };

/* ------------------------------------------------------------------ */
/* Console                                                             */
/* ------------------------------------------------------------------ */
const consoleEl = $('#console');

function log(message, type = 'info') {
    const line = document.createElement('div');
    line.className = `log-${type}`;
    const time = document.createElement('span');
    time.className = 'log-time';
    time.textContent = new Date().toLocaleTimeString('pt-BR', { hour12: false });
    line.append(time, ` [${type.toUpperCase()}] ${message}`);
    consoleEl.append(line);
    while (consoleEl.childElementCount > 200) consoleEl.firstElementChild.remove();
    consoleEl.scrollTop = consoleEl.scrollHeight;
}

/* ------------------------------------------------------------------ */
/* Tema                                                                */
/* ------------------------------------------------------------------ */
const isLight = () => document.documentElement.classList.contains('light-mode');
const tema = () => (isLight() ? 'light' : 'dark');

function refreshCharts() {
    $$('.chart-img').forEach((img) => {
        if (img.closest('.slide.active') || img.dataset.loaded) {
            img.src = `/chart/${img.dataset.chart}?tema=${tema()}`;
            img.dataset.loaded = '1';
        }
    });
    if (state.view === 'dinamico') renderDinamico();
    if (state.view === 'predict') renderPredictPlot();
}

$('#theme-toggle').addEventListener('click', () => {
    document.documentElement.classList.toggle('light-mode');
    localStorage.setItem('tema', tema());
    refreshCharts();
    log(`Tema alterado para ${isLight() ? 'claro' : 'escuro'}.`, 'system');
});

/* ------------------------------------------------------------------ */
/* Navegação                                                           */
/* ------------------------------------------------------------------ */
const menu = $('.nav-menu');
const overlay = $('#menu-overlay');
const menuBtn = $('#menu-toggle');

function setMenu(open) {
    menu.classList.toggle('active', open);
    overlay.classList.toggle('active', open);
    menuBtn.setAttribute('aria-expanded', String(open));
}
menuBtn.addEventListener('click', () => setMenu(!menu.classList.contains('active')));
overlay.addEventListener('click', () => setMenu(false));

function showView(view) {
    if (!$(`#view-${view}`)) return;
    state.view = view;
    $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${view}`));
    $$('.nav-btn[data-view]').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
    setMenu(false);
    if (location.hash !== `#${view}`) history.replaceState(null, '', `#${view}`);

    if (view === 'slides') goSlide(state.slide);
    if (view === 'dinamico') withData(renderDinamico);
    if (view === 'predict') withData(renderPredictPlot);
    log(`Módulo ${view} carregado.`);
}

$$('.nav-btn[data-view]').forEach((b) => b.addEventListener('click', () => showView(b.dataset.view)));
$$('[data-goto]').forEach((b) => b.addEventListener('click', () => showView(b.dataset.goto)));

/* ------------------------------------------------------------------ */
/* Slides                                                              */
/* ------------------------------------------------------------------ */
const slides = $$('.slide');

function goSlide(i) {
    state.slide = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle('active', k === state.slide));
    $('#prev').disabled = state.slide === 0;
    $('#next').disabled = state.slide === slides.length - 1;
    $('#slide-counter').textContent = `${state.slide + 1} / ${slides.length}`;

    const img = $('.chart-img', slides[state.slide]);
    if (img) {
        const src = `/chart/${img.dataset.chart}?tema=${tema()}`;
        if (!img.src.endsWith(src)) img.src = src;
        img.dataset.loaded = '1';
    }
    if ($('#importancias', slides[state.slide])) withModel(renderImportancias);
}

$('#prev').addEventListener('click', () => goSlide(state.slide - 1));
$('#next').addEventListener('click', () => goSlide(state.slide + 1));

document.addEventListener('keydown', (e) => {
    if (state.view !== 'slides' || e.target.matches('input, select, textarea')) return;
    if (e.key === 'ArrowRight') goSlide(state.slide + 1);
    if (e.key === 'ArrowLeft') goSlide(state.slide - 1);
});

/* ------------------------------------------------------------------ */
/* Dados e modelo (carregados sob demanda)                             */
/* ------------------------------------------------------------------ */
async function getJSON(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
}

async function withData(fn) {
    try {
        if (!state.data) {
            state.data = await getJSON('/api/data');
            log(`Dataset carregado: ${state.data.length} registros válidos.`);
        }
        fn();
    } catch (err) {
        log(`Falha ao carregar dados: ${err.message}`, 'error');
    }
}

async function withModel(fn) {
    try {
        if (!state.model) state.model = await getJSON('/api/model');
        fn();
    } catch (err) {
        log(`Falha ao carregar métricas: ${err.message}`, 'error');
    }
}

function renderImportancias() {
    const box = $('#importancias');
    if (box.childElementCount) return;
    const nomes = { ...LABELS, island: 'Ilha', sex: 'Sexo' };
    Object.entries(state.model.importancias).sort((a, b) => b[1] - a[1]).forEach(([k, v]) => {
        box.append(barRow(nomes[k] || k, v, 'var(--accent)'));
    });
}

function barRow(label, value, color) {
    const row = document.createElement('div');
    row.className = 'bar-row';
    const name = document.createElement('span');
    name.textContent = label;
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${(value * 100).toFixed(1)}%`;
    fill.style.background = color;
    track.append(fill);
    const pct = document.createElement('span');
    pct.className = 'mono';
    pct.textContent = `${(value * 100).toFixed(1)}%`;
    row.append(name, track, pct);
    return row;
}

/* ------------------------------------------------------------------ */
/* Plotly                                                              */
/* ------------------------------------------------------------------ */
function plotLayout(extra = {}) {
    const fg = isLight() ? '#282a36' : '#f8f8f2';
    const grid = isLight() ? '#e3e3e3' : '#44475a';
    return {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { family: 'JetBrains Mono, monospace', color: fg, size: 11 },
        margin: { t: 40, r: 20, b: 50, l: 60 },
        legend: { orientation: 'h', y: -0.18 },
        xaxis: { gridcolor: grid, zerolinecolor: grid },
        yaxis: { gridcolor: grid, zerolinecolor: grid },
        ...extra,
    };
}

const PLOT_CONFIG = { responsive: true, displaylogo: false };

function plot(el, traces, layout) {
    if (!window.Plotly) {
        el.textContent = 'Plotly não carregou (verifique a conexão).';
        return;
    }
    Plotly.react(el, traces, plotLayout(layout), PLOT_CONFIG);
}

/* ------------------------------------------------------------------ */
/* Analisador                                                          */
/* ------------------------------------------------------------------ */
['#sel-tipo', '#sel-metrica', '#sel-x', '#sel-ilha', '#sel-sexo'].forEach((id) =>
    $(id).addEventListener('change', () => withData(renderDinamico)),
);

function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function renderDinamico() {
    if (!state.data) return;
    const tipo = $('#sel-tipo').value;
    const y = $('#sel-metrica').value;
    const x = $('#sel-x').value;
    const ilha = $('#sel-ilha').value;
    const sexo = $('#sel-sexo').value;
    $('#x-wrap').hidden = tipo !== 'scatter';

    const rows = state.data.filter((r) => (!ilha || r.island === ilha) && (!sexo || r.sex === sexo));
    const bySp = Object.fromEntries(SPECIES.map((s) => [s, rows.filter((r) => r.species === s)]));
    const present = SPECIES.filter((s) => bySp[s].length);

    let traces;
    let layout;
    const titulo = `${LABELS[y]} | ${ilha || 'todas as ilhas'} | ${sexo ? (sexo === 'MALE' ? 'machos' : 'fêmeas') : 'ambos os sexos'}`;

    if (tipo === 'scatter') {
        traces = present.map((s) => ({
            type: 'scatter', mode: 'markers', name: s,
            x: bySp[s].map((r) => r[x]), y: bySp[s].map((r) => r[y]),
            marker: { color: COLORS[s], size: 8, opacity: 0.8 },
        }));
        layout = { title: `${LABELS[y]} × ${LABELS[x]}`, xaxis: { title: LABELS[x] }, yaxis: { title: LABELS[y] } };
    } else if (tipo === 'hist') {
        traces = present.map((s) => ({
            type: 'histogram', name: s, x: bySp[s].map((r) => r[y]),
            marker: { color: COLORS[s] }, opacity: 0.65,
        }));
        layout = { title: titulo, barmode: 'overlay', xaxis: { title: LABELS[y] }, yaxis: { title: 'Contagem' } };
    } else {
        traces = present.map((s) => ({
            type: tipo, name: s, y: bySp[s].map((r) => r[y]),
            marker: { color: COLORS[s] }, line: { color: COLORS[s] },
            ...(tipo === 'violin' ? { box: { visible: true }, meanline: { visible: true }, points: 'all', jitter: 0.3 } : { boxpoints: 'all', jitter: 0.3 }),
        }));
        layout = { title: titulo, yaxis: { title: LABELS[y] }, showlegend: false };
    }

    const el = $('#plot-dinamico');
    if (!rows.length) {
        if (window.Plotly) Plotly.purge(el);
        el.textContent = 'Nenhum registro para esse filtro.';
    } else {
        if (!el.classList.contains('js-plotly-plot')) el.textContent = '';
        plot(el, traces, layout);
    }
    renderResumo(bySp, y);
    log(`Analisador: ${tipo} de ${y} (${rows.length} registros).`);
}

function renderResumo(bySp, col) {
    const table = document.createElement('table');
    table.className = 'table-data';
    table.innerHTML = '<thead><tr><th>Espécie</th><th>n</th><th>média</th><th>mediana</th><th>dp</th></tr></thead>';
    const tbody = document.createElement('tbody');
    SPECIES.forEach((s) => {
        const vals = bySp[s].map((r) => r[col]).sort((a, b) => a - b);
        const n = vals.length;
        const mean = n ? vals.reduce((a, b) => a + b, 0) / n : NaN;
        const sd = n > 1 ? Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / (n - 1)) : NaN;
        const fmt = (v) => (Number.isFinite(v) ? v.toFixed(1) : '–');
        const tr = document.createElement('tr');
        [s, n, fmt(mean), fmt(n ? quantile(vals, 0.5) : NaN), fmt(sd)].forEach((v) => {
            const td = document.createElement('td');
            td.textContent = v;
            tr.append(td);
        });
        tbody.append(tr);
    });
    table.append(tbody);
    $('#resumo-filtro').replaceChildren(table);
}

/* ------------------------------------------------------------------ */
/* Predição                                                            */
/* ------------------------------------------------------------------ */
const NUMERIC = Object.keys(LABELS);

function renderPredictPlot() {
    if (!state.data) return;
    const traces = SPECIES.map((s) => {
        const rows = state.data.filter((r) => r.species === s);
        return {
            type: 'scatter', mode: 'markers', name: s,
            x: rows.map((r) => r.flipper_length_mm), y: rows.map((r) => r.culmen_length_mm),
            marker: { color: COLORS[s], size: 7, opacity: 0.55 },
        };
    });
    if (state.lastInput) {
        traces.push({
            type: 'scatter', mode: 'markers', name: 'sua amostra',
            x: [state.lastInput.flipper_length_mm], y: [state.lastInput.culmen_length_mm],
            marker: { color: '#ffb86c', size: 18, symbol: 'star', line: { color: '#282a36', width: 1.5 } },
        });
    }
    plot($('#plot-predict'), traces, {
        title: 'Nadadeira × Bico',
        xaxis: { title: LABELS.flipper_length_mm },
        yaxis: { title: LABELS.culmen_length_mm },
    });
}

$('#form-predict').addEventListener('submit', async (e) => {
    e.preventDefault();
    const res = $('#res');
    const payload = { island: $('#in-island').value, sex: $('#in-sex').value };
    for (const col of NUMERIC) payload[col] = $(`#in-${col}`).value;

    if (NUMERIC.some((c) => payload[c] === '')) {
        res.className = 'result error';
        res.textContent = 'Preencha todas as medidas.';
        return;
    }

    try {
        const r = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const d = await r.json();
        if (!r.ok) throw new Error([].concat(d.error).join(' '));

        res.className = 'result';
        const head = document.createElement('div');
        head.className = 'result-head';
        head.style.color = COLORS[d.especie];
        head.textContent = `${d.especie} · ${(d.confianca * 100).toFixed(1)}%`;
        const bars = document.createElement('div');
        bars.className = 'bars';
        SPECIES.forEach((s) => bars.append(barRow(s, d.probabilidades[s] || 0, COLORS[s])));
        res.replaceChildren(head, bars);
        d.avisos.forEach((a) => {
            const w = document.createElement('p');
            w.className = 'warn';
            w.textContent = `⚠ ${a}`;
            res.append(w);
        });

        state.lastInput = Object.fromEntries(NUMERIC.map((c) => [c, Number(payload[c])]));
        withData(renderPredictPlot);
        log(`Predição: ${d.especie} (${(d.confianca * 100).toFixed(1)}%).`, 'model');
    } catch (err) {
        res.className = 'result error';
        res.textContent = err.message;
        log(`Erro na predição: ${err.message}`, 'error');
    }
});

$('#btn-exemplo').addEventListener('click', () =>
    withData(() => {
        const r = state.data[Math.floor(Math.random() * state.data.length)];
        NUMERIC.forEach((c) => { $(`#in-${c}`).value = r[c]; });
        $('#in-island').value = r.island;
        $('#in-sex').value = r.sex;
        log(`Exemplo carregado (espécie real: ${r.species}).`);
    }),
);

/* ------------------------------------------------------------------ */
/* Limpeza de CSV                                                      */
/* ------------------------------------------------------------------ */
$('#csv-file').addEventListener('change', (e) => {
    const f = e.target.files[0];
    $('#file-name').textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : 'nenhum arquivo selecionado';
    if (f) log(`Arquivo selecionado: ${f.name}`);
});

$('#form-limpeza').addEventListener('submit', async (e) => {
    e.preventDefault();
    const out = $('#limpeza-res');
    const file = $('#csv-file').files[0];
    if (!file) {
        out.className = 'result error';
        out.textContent = 'Selecione um arquivo .csv primeiro.';
        return;
    }

    const body = new FormData();
    body.append('file', file);
    body.append('dedup', $('#chk-dedup').checked ? '1' : '0');

    try {
        const r = await fetch('/limpar-dataset', { method: 'POST', body });
        if (!r.ok) {
            const d = await r.json().catch(() => ({}));
            throw new Error(d.error || `HTTP ${r.status}`);
        }
        const h = (k) => Number(r.headers.get(k));
        const blob = await r.blob();
        const url = URL.createObjectURL(blob);
        const a = Object.assign(document.createElement('a'), {
            href: url, download: file.name.replace(/\.csv$/i, '') + '_limpo.csv',
        });
        a.click();
        URL.revokeObjectURL(url);

        out.className = 'result';
        out.textContent =
            `${h('X-Rows-Before')} → ${h('X-Rows-After')} linhas ` +
            `(${h('X-Rows-Null')} com nulos, ${h('X-Rows-Dup')} duplicadas removidas).`;
        log(`Limpeza concluída: ${out.textContent}`, 'system');
    } catch (err) {
        out.className = 'result error';
        out.textContent = err.message;
        log(`Erro na limpeza: ${err.message}`, 'error');
    }
});

/* ------------------------------------------------------------------ */
/* Boot                                                                */
/* ------------------------------------------------------------------ */
log('Dashboard pronto.', 'system');
showView(location.hash.slice(1) || 'home');
window.addEventListener('hashchange', () => showView(location.hash.slice(1) || 'home'));
