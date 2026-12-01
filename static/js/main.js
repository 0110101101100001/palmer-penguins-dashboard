'use strict';

/* Tour, limpeza de CSV, glossário e inicialização. */
(() => {
    const { $, $$, el, log, tema, views, state } = DL;

    /* ---------------- Slides ---------------- */
    const slides = $$('.slide');
    let atual = 0;

    function goSlide(i) {
        atual = Math.max(0, Math.min(slides.length - 1, i));
        slides.forEach((s, k) => s.classList.toggle('active', k === atual));
        $('#prev').disabled = atual === 0;
        $('#next').disabled = atual === slides.length - 1;
        $('#slide-counter').textContent = `${atual + 1} / ${slides.length}`;
        const img = $('.chart-img', slides[atual]);
        if (img) {
            const src = `/chart/${img.dataset.chart}?tema=${tema()}`;
            if (!img.src.endsWith(src)) img.src = src;
        }
        if ($('#plot-slide-cm', slides[atual])) DL.renderSlideCampeao();
    }

    views.slides = () => goSlide(atual);
    $('#prev').addEventListener('click', () => goSlide(atual - 1));
    $('#next').addEventListener('click', () => goSlide(atual + 1));
    document.addEventListener('keydown', (e) => {
        if (state.view !== 'slides' || e.target.matches('input, select, textarea')) return;
        if (e.key === 'ArrowRight') goSlide(atual + 1);
        if (e.key === 'ArrowLeft') goSlide(atual - 1);
    });

    /* ---------------- Limpeza de CSV ---------------- */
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
            const url = URL.createObjectURL(await r.blob());
            el('a', { href: url, download: `${file.name.replace(/\.csv$/i, '')}_limpo.csv` }).click();
            URL.revokeObjectURL(url);
            out.className = 'result';
            out.textContent = `${h('X-Rows-Before')} → ${h('X-Rows-After')} linhas (${h('X-Rows-Null')} com nulos, ${h('X-Rows-Dup')} duplicadas removidas).`;
            log(`Limpeza concluída: ${out.textContent}`, 'system');
        } catch (err) {
            out.className = 'result error';
            out.textContent = err.message;
            log(`Erro na limpeza: ${err.message}`, 'error');
        }
    });

    /* ---------------- Glossário ---------------- */
    $('#glossario-busca').addEventListener('input', (e) => {
        const q = e.target.value.trim().toLowerCase();
        $$('#glossario .concept-card').forEach((c) => { c.hidden = q && !c.textContent.toLowerCase().includes(q); });
    });

    /* ---------------- Boot ---------------- */
    document.addEventListener('tema', () => {
        $$('.chart-img').forEach((img) => { if (img.getAttribute('src')) img.src = `/chart/${img.dataset.chart}?tema=${tema()}`; });
    });

    DL.init();
    log('Dashboard pronto.', 'system');
    DL.show(location.hash.slice(1) || 'home');
    DL.pollStudio();
})();
