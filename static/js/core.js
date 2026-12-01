'use strict';

/* Núcleo compartilhado: helpers de DOM, console, tema, navegação, dados e Plotly. */
const DL = (() => {
    const $ = (sel, root = document) => root.querySelector(sel);
    const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

    const SPECIES = ['Adelie', 'Chinstrap', 'Gentoo'];
    const COLORS = { Adelie: '#bd93f9', Chinstrap: '#ff79c6', Gentoo: '#50fa7b' };
    const SERIES = ['#bd93f9', '#ff79c6', '#50fa7b', '#8be9fd', '#ffb86c', '#f1fa8c', '#ff5555', '#6272a4', '#e3a8ff', '#a4ffc7'];
    const LABELS = {
        culmen_length_mm: 'Comprimento do Bico (mm)',
        culmen_depth_mm: 'Profundidade do Bico (mm)',
        flipper_length_mm: 'Comprimento da Nadadeira (mm)',
        body_mass_g: 'Massa Corporal (g)',
        island: 'Ilha',
        sex: 'Sexo',
        species: 'Espécie',
    };
    const SHORT = {
        culmen_length_mm: 'bico (comp.)',
        culmen_depth_mm: 'bico (prof.)',
        flipper_length_mm: 'nadadeira',
        body_mass_g: 'massa',
        island: 'ilha',
        sex: 'sexo',
    };
    const NUMERIC = ['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g'];

    const state = { view: 'home', data: null, studio: null };
    const views = {};
    const cache = {};

    /* ---------------- DOM ---------------- */
    function el(tag, attrs = {}, ...children) {
        const node = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            if (v == null || v === false) continue;
            if (k === 'class') node.className = v;
            else if (k === 'style') node.style.cssText = v;
            else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
            else node.setAttribute(k, v === true ? '' : v);
        }
        node.append(...children.flat().filter((c) => c != null).map((c) => (c instanceof Node ? c : String(c))));
        return node;
    }

    function table(headers, rows, opts = {}) {
        const thead = el('thead', {}, el('tr', {}, headers.map((h, i) =>
            el('th', opts.onSort ? { class: 'sortable', onclick: () => opts.onSort(i) } : {}, h))));
        const tbody = el('tbody', {}, rows.map((r, i) =>
            el('tr', opts.rowAttrs ? opts.rowAttrs(i) : {}, r.map((c) => el('td', {}, c)))));
        return el('table', { class: 'table-data' }, thead, tbody);
    }

    const fmt = (v, d = 3) => (v == null || !Number.isFinite(v) ? '–' : Number(v).toFixed(d));
    const pct = (v, d = 1) => (v == null || !Number.isFinite(v) ? '–' : `${(v * 100).toFixed(d)}%`);
    const fmtP = (p) => (p == null ? '–' : p < 0.001 ? '< 0,001' : p.toFixed(3).replace('.', ','));
    const badge = (ok, sim = 'sim', nao = 'não') => el('span', { class: `badge ${ok ? 'ok' : 'no'}` }, ok ? sim : nao);

    function kpis(container, items) {
        container.replaceChildren(...items.map(([v, l, cls]) =>
            el('div', { class: `kpi ${cls || ''}` }, el('span', { class: 'kpi-value' }, v), el('span', { class: 'kpi-label' }, l))));
    }

    /* ---------------- Console ---------------- */
    const consoleEl = $('#console');
    function log(message, type = 'info') {
        const time = el('span', { class: 'log-time' }, new Date().toLocaleTimeString('pt-BR', { hour12: false }));
        consoleEl.append(el('div', { class: `log-${type}` }, time, ` [${type.toUpperCase()}] ${message}`));
        while (consoleEl.childElementCount > 200) consoleEl.firstElementChild.remove();
        consoleEl.scrollTop = consoleEl.scrollHeight;
    }

    /* ---------------- Tema ---------------- */
    const isLight = () => document.documentElement.classList.contains('light-mode');
    const tema = () => (isLight() ? 'light' : 'dark');

    /* ---------------- Fetch ---------------- */
    async function getJSON(url, opts) {
        const r = await fetch(url, opts);
        const body = await r.json().catch(() => ({}));
        if (!r.ok && r.status !== 202) throw new Error([].concat(body.error || `HTTP ${r.status}`).join(' '));
        return body;
    }

    async function cached(url) {
        if (!cache[url]) cache[url] = getJSON(url).catch((e) => { delete cache[url]; throw e; });
        return cache[url];
    }

    async function data() {
        if (!state.data) {
            state.data = await cached('/api/data');
            log(`Dataset carregado: ${state.data.length} registros válidos.`);
        }
        return state.data;
    }

    /* ---------------- Plotly ---------------- */
    function layout(extra = {}) {
        const fg = isLight() ? '#282a36' : '#f8f8f2';
        const grid = isLight() ? '#e3e3e3' : '#44475a';
        const axis = { gridcolor: grid, zerolinecolor: grid, automargin: true };
        return {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { family: 'JetBrains Mono, monospace', color: fg, size: 11 },
            margin: { t: 36, r: 16, b: 48, l: 56 },
            legend: { orientation: 'h', y: -0.2 },
            hoverlabel: { font: { family: 'JetBrains Mono, monospace' } },
            ...extra,
            xaxis: { ...axis, ...(extra.xaxis || {}) },
            yaxis: { ...axis, ...(extra.yaxis || {}) },
        };
    }

    function plot(target, traces, lay = {}) {
        const node = typeof target === 'string' ? $(target) : target;
        if (!node) return;
        if (!window.Plotly) {
            node.textContent = 'Plotly não carregou (verifique a conexão).';
            return;
        }
        Plotly.react(node, traces, layout(lay), { responsive: true, displaylogo: false });
    }

    function heatmap(target, z, x, y, opts = {}) {
        const light = isLight();
        plot(target, [{
            type: 'heatmap', z, x, y,
            colorscale: opts.colorscale || (light ? 'RdPu' : 'Magma'),
            zmin: opts.zmin, zmax: opts.zmax, zmid: opts.zmid,
            showscale: opts.showscale ?? false,
            text: z.map((r) => r.map((v) => (opts.format ? opts.format(v) : v))),
            texttemplate: '%{text}',
            textfont: { size: opts.fontSize || 13 },
            hovertemplate: opts.hover || '%{y} × %{x}: %{text}<extra></extra>',
        }], {
            margin: { t: 16, r: 10, b: 60, l: 80 },
            xaxis: { title: opts.xTitle, side: 'bottom' },
            yaxis: { title: opts.yTitle, autorange: 'reversed' },
            ...(opts.layout || {}),
        });
    }

    function barRow(label, value, color, text) {
        const fill = el('div', { class: 'bar-fill', style: `width:${Math.max(0, Math.min(1, value)) * 100}%;background:${color}` });
        return el('div', { class: 'bar-row' }, el('span', {}, label), el('div', { class: 'bar-track' }, fill),
            el('span', { class: 'mono' }, text ?? pct(value)));
    }

    /* ---------------- Navegação ---------------- */
    const menu = $('.nav-menu');
    const overlay = $('#menu-overlay');
    const menuBtn = $('#menu-toggle');

    function setMenu(open) {
        menu.classList.toggle('active', open);
        overlay.classList.toggle('active', open);
        menuBtn.setAttribute('aria-expanded', String(open));
    }

    function render(view) {
        const fn = views[view];
        if (!fn) return;
        Promise.resolve(fn()).catch((err) => log(`Erro em ${view}: ${err.message}`, 'error'));
    }

    function show(view) {
        if (!$(`#view-${view}`)) view = 'home';
        state.view = view;
        $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${view}`));
        $$('.nav-btn[data-view]').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
        setMenu(false);
        if (location.hash !== `#${view}`) history.replaceState(null, '', `#${view}`);
        render(view);
        log(`Módulo ${view} carregado.`);
    }

    function init() {
        menuBtn.addEventListener('click', () => setMenu(!menu.classList.contains('active')));
        overlay.addEventListener('click', () => setMenu(false));
        $$('.nav-btn[data-view]').forEach((b) => b.addEventListener('click', () => show(b.dataset.view)));
        document.addEventListener('click', (e) => {
            const b = e.target.closest('[data-goto]');
            if (b) show(b.dataset.goto);
        });
        $('#theme-toggle').addEventListener('click', () => {
            document.documentElement.classList.toggle('light-mode');
            localStorage.setItem('tema', tema());
            document.dispatchEvent(new Event('tema'));
            render(state.view);
            log(`Tema alterado para ${isLight() ? 'claro' : 'escuro'}.`, 'system');
        });
        window.addEventListener('hashchange', () => show(location.hash.slice(1) || 'home'));
    }

    return {
        $, $$, el, table, fmt, pct, fmtP, badge, kpis, log, isLight, tema, getJSON, cached, data,
        plot, heatmap, barRow, show, init, render,
        SPECIES, COLORS, SERIES, LABELS, SHORT, NUMERIC, state, views,
    };
})();
