"""Two-gate blind vote harness comparing rpv-restore2x-anime-v3 against v2 (no AnimeJaNai required).

    vote_v3.py build --v3 MODEL.rpvnn [--v2 V2.rpvnn] --out DIR [--seed 2026]

Gate 1 (line/detail): side-by-side 3x pixel-exact crops (NEAREST), 2 versions (A vs B) per row.
Gate 2 (whole-picture): blind 2560x1440 full frames in both 480p and 720p classes, plus 2 swapped
repeat rows for consistency checking. Answer key is written only to DIR/key.json (outside HTML).
"""
import argparse
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import eval as lab_eval  # noqa: E402
import medida480  # noqa: E402
import rpvnn  # noqa: E402

DEFAULT_V2 = ROOT / "packaging/models/rpv-restore2x-anime-v2.rpvnn"
SCENES_720 = (
    ("s720_01", "/media/SSD/Animes/Bokurano/Bokurano 18 - Realidade.mkv", 520.5, (1280, 720), "1/1"),
    ("s720_02", "/run/media/pedro/LaCIE NTFS/Animes/[Shinkai] Arslan Senki/[Shinkai] Arslan Senki - 01 [BD 1080p].mkv", 739.6, (1280, 720), "1/1"),
)
CROP_SIZE = 160
CROP_ZOOM = 3


def pick_detail_box(rgb: np.ndarray, size: int = CROP_SIZE) -> tuple[int, int, int, int]:
    """Choose the highest-edge crop of `size x size` inside `rgb`."""
    h, w = rgb.shape[:2]
    s = min(size, h, w)
    luma = rgb.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    edge = gx + gy
    best_score, best_xy = -1.0, (0, 0)
    step = max(1, s // 4)
    for y in range(0, h - s + 1, step):
        for x in range(0, w - s + 1, step):
            score = float(edge[y:y + s, x:x + s].mean())
            if score > best_score:
                best_score, best_xy = score, (x, y)
    x0, y0 = best_xy
    return x0, y0, x0 + s, y0 + s


def save_crop_3x(rgb: np.ndarray, box: tuple[int, int, int, int], path: Path, zoom: int = CROP_ZOOM) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    scaled = crop.resize((crop.width * zoom, crop.height * zoom), Image.Resampling.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled.save(path)
    return scaled.size


_STYLE = """
*{box-sizing:border-box;}
html,body{margin:0;padding:0;background:#111113;color:#f1f1f3;font:15px/1.45 system-ui,-apple-system,sans-serif;}
body{padding:20px 20px 92px;max-width:1680px;margin:0 auto;}
h1{margin:0 0 4px;font-size:22px;font-weight:600;letter-spacing:-0.01em;}
p.lead{margin:0 0 20px;color:#b8b8c2;font-size:14px;}
h2{margin:26px 0 12px;font-size:16px;font-weight:600;border-bottom:1px solid #2b2b33;padding-bottom:6px;color:#e4e4ea;}
.row{margin:0 0 20px;padding:12px;background:#18181c;border:1px solid #2b2b33;border-radius:10px;transition:border-color .15s;}
.row.voted{border-color:#3a4a63;}
.row.missing{border-color:#d97706;}
.row-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:0 0 10px;}
.row-title{font-size:13px;color:#b8b8c2;font-weight:500;}
.row-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.choices{display:inline-flex;background:#111113;border:1px solid #2b2b33;border-radius:8px;padding:2px;gap:2px;}
button{font:inherit;font-size:13px;color:#e4e4ea;background:#222229;border:1px solid #32323c;border-radius:6px;padding:6px 12px;cursor:pointer;min-height:32px;line-height:1.1;}
button:hover:not(:disabled){background:#2c2c36;border-color:#444452;}
button:disabled{opacity:.55;cursor:not-allowed;}
button.choice-btn{background:transparent;border-color:transparent;color:#c9c9d4;padding:5px 12px;min-height:28px;font-weight:500;}
button.choice-btn:hover:not(:disabled){background:#25252e;color:#fff;}
button.choice-btn.active{background:#2563eb;border-color:#3b82f6;color:#fff;}
button.fs-btn{background:#222229;border-color:#32323c;color:#e4e4ea;font-weight:500;}
button.submit-btn{background:#2563eb;border-color:#3b82f6;color:#fff;font-weight:600;padding:8px 16px;}
button.submit-btn:hover:not(:disabled){background:#1d4ed8;}
button.seg-btn{background:transparent;border-color:transparent;color:#c9c9d4;padding:5px 10px;min-height:28px;}
button.seg-btn.active{background:#32323f;color:#fff;}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px;width:100%;}
figure{margin:0;min-width:0;}
figcaption{margin:0 0 5px;font-size:12px;color:#d6d6de;font-weight:600;}
.pair img{display:block;width:100%;height:auto;border:1px solid #2e2e38;border-radius:6px;image-rendering:pixelated;cursor:zoom-in;background:#09090b;}
.full .pair img{image-rendering:auto;}
.vote-bar{position:fixed;bottom:0;left:0;right:0;z-index:50;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:12px 20px;background:rgba(17,17,19,.95);backdrop-filter:blur(8px);border-top:1px solid #2b2b33;}
.vote-bar-info{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13px;color:#d4d4dc;}
.vote-bar-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.status-pill{font-size:12px;padding:4px 8px;border-radius:6px;background:#222229;color:#d4d4dc;border:1px solid #32323c;}
.status-pill:empty{display:none;}
.status-pill.ok{background:#14532d;border-color:#22c55e;color:#dcfce7;}
.status-pill.warn{background:#78350f;border-color:#f59e0b;color:#fef3c7;}
.status-pill.err{background:#7f1d1d;border-color:#ef4444;color:#fee2e2;}
.lightbox{position:fixed;inset:0;z-index:9999;background:#0a0a0c;display:none;flex-direction:column;}
.lightbox.open{display:flex;}
.lb-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:10px 14px;background:#141418;border-bottom:1px solid #2b2b33;flex:0 0 auto;}
.lb-bar.bottom{border-bottom:none;border-top:1px solid #2b2b33;}
.lb-group{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.lb-title{font-size:13px;font-weight:600;color:#f1f1f3;white-space:nowrap;}
.lb-stage{position:relative;flex:1 1 auto;min-height:0;overflow:auto;padding:8px;display:flex;background:#0a0a0c;}
.lb-toggle-wrap{position:relative;margin:auto;display:flex;align-items:center;justify-content:center;width:100%;height:100%;max-width:100%;max-height:100%;}
.lb-toggle-wrap.zoom{width:auto;height:auto;max-width:none;max-height:none;}
.lb-toggle-img{display:block;width:100%;height:100%;max-width:100%;max-height:100%;object-fit:contain;cursor:pointer;border:1px solid #2b2b33;background:#000;}
.lb-toggle-wrap.zoom .lb-toggle-img{width:auto;height:auto;max-width:none;max-height:none;cursor:pointer;}
.lb-side-badge{position:absolute;top:12px;left:14px;z-index:10;padding:4px 10px;border-radius:6px;background:rgba(17,17,19,.88);border:1px solid #444452;color:#fff;font-size:13px;font-weight:700;pointer-events:none;}
.lb-sbs{margin:auto;display:grid;grid-template-columns:1fr 1fr;gap:8px;width:100%;max-height:100%;align-items:center;}
.lb-sbs.zoom{width:auto;max-height:none;align-items:start;}
.lb-sbs figure{display:flex;flex-direction:column;min-width:0;max-height:100%;}
.lb-sbs figcaption{margin:0 0 4px;font-size:12px;font-weight:700;color:#e4e4ea;text-align:center;}
.lb-sbs img{display:block;width:100%;max-height:calc(100vh - 148px);height:auto;object-fit:contain;border:1px solid #2b2b33;background:#000;}
.lb-sbs.zoom img{width:auto;max-width:none;max-height:none;}
.pixelated{image-rendering:pixelated !important;}
.hidden{display:none !important;}
@media (max-width:680px){
  body{padding:12px 10px 108px;}
  h1{font-size:18px;}
  p.lead{font-size:13px;margin-bottom:14px;}
  .row{padding:10px;}
  .pair{gap:6px;}
  button{min-height:36px;padding:6px 10px;font-size:13px;}
  button.choice-btn{min-height:34px;padding:6px 10px;}
  .vote-bar{padding:10px 12px;gap:8px;}
  .lb-bar{padding:8px 10px;gap:6px;}
  .lb-toggle-img{max-height:calc(100vh - 190px);}
  .lb-sbs{gap:6px;}
  .lb-sbs img{max-height:calc(100vh - 210px);}
}
"""

_SCRIPT = r"""
(function(){
  const cfg = JSON.parse(document.getElementById('vote-meta').textContent);
  const VOTE_ID = cfg.vote_id;
  const ROWS = cfg.rows;
  const STORE_KEY = 'rpv-vote-' + VOTE_ID;
  const LEGACY_STORE_KEY = cfg.legacy_store_key || '';
  const picks = {};
  let locked = false;

  let lbOpen = false;
  let lbIndex = 0;
  let lbMode = 'toggle';
  let lbSide = 'A';
  let lbZoom = false;

  const rowEls = ROWS.map(r => document.querySelector("[data-row='" + r.id + "']"));
  const lb = document.querySelector('[data-lightbox]');
  const lbTitle = document.querySelector('[data-lb-title]');
  const lbToggleWrap = document.querySelector('[data-lb-toggle-wrap]');
  const lbToggleImg = document.querySelector('[data-lb-toggle-img]');
  const lbSideBadge = document.querySelector('[data-lb-side-badge]');
  const lbSideGroup = document.querySelector('[data-lb-side-group]');
  const lbSbs = document.querySelector('[data-lb-sbs]');
  const lbSbsA = document.querySelector('[data-lb-sbs-a]');
  const lbSbsB = document.querySelector('[data-lb-sbs-b]');
  const lbZoomBtn = document.querySelector('[data-lb-zoom]');
  const lbNativeBtn = document.querySelector('[data-lb-native]');
  const lbPrevBtn = document.querySelector('[data-lb-prev]');
  const lbNextBtn = document.querySelector('[data-lb-next]');
  const lbJumpBtn = document.querySelector('[data-jump-missing]');

  if (!lb.requestFullscreen) {
    lbNativeBtn.classList.add('hidden');
  }

  function loadSaved(){
    try {
      let raw = localStorage.getItem(STORE_KEY);
      if (!raw && LEGACY_STORE_KEY) {
        raw = localStorage.getItem(LEGACY_STORE_KEY);
        if (raw) {
          try { localStorage.setItem(STORE_KEY, raw); } catch (_) {}
        }
      }
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') return;
      ROWS.forEach(r => {
        const v = parsed[r.id];
        if (v === 'A' || v === 'B' || v === 'igual') picks[r.id] = v;
      });
    } catch (_) {}
  }

  function saveLocal(){
    try { localStorage.setItem(STORE_KEY, JSON.stringify(picks)); } catch (_) {}
  }

  function votedCount(){
    let n = 0;
    ROWS.forEach(r => { if (picks[r.id]) n += 1; });
    return n;
  }

  function firstMissingIndex(){
    for (let i = 0; i < ROWS.length; i += 1) {
      if (!picks[ROWS[i].id]) return i;
    }
    return -1;
  }

  function setStatus(text, kind){
    document.querySelectorAll('[data-status]').forEach(el => {
      el.textContent = text || '';
      el.className = 'status-pill' + (kind ? ' ' + kind : '');
    });
  }

  function setLocked(flag){
    locked = !!flag;
    document.querySelectorAll('[data-vote], [data-lb-vote], [data-submit], [data-fs-submit]').forEach(btn => {
      btn.disabled = locked;
    });
  }

  function showCopyFallback(flag){
    document.querySelectorAll('[data-copy-fallback]').forEach(btn => {
      btn.classList.toggle('hidden', !flag);
    });
  }

  function applyOstlerState(stateObj){
    if (!stateObj || stateObj.estado == null) {
      setLocked(false);
      showCopyFallback(false);
      setStatus('', '');
      return;
    }
    const st = stateObj.estado;
    if (st === 'recebida') {
      setLocked(true);
      showCopyFallback(false);
      setStatus('Enviado ao chat', 'ok');
    } else if (st === 'na_fila') {
      setLocked(true);
      showCopyFallback(false);
      setStatus('Na fila', 'ok');
    } else if (st === 'incerta') {
      setLocked(false);
      showCopyFallback(true);
      setStatus('Envio incerto', 'warn');
    } else if (st === 'recusada') {
      setLocked(false);
      showCopyFallback(true);
      setStatus('Recusado (' + (stateObj.motivo || 'erro') + ')', 'err');
    } else {
      setLocked(false);
      showCopyFallback(true);
      setStatus('Estado: ' + String(st), 'warn');
    }
  }

  function rowImgSrc(index, side){
    const rowEl = rowEls[index];
    if (!rowEl) return '';
    const img = rowEl.querySelector("img[data-side='" + side + "']");
    if (!img) return '';
    return img.currentSrc || img.getAttribute('src') || '';
  }

  function syncUI(){
    const count = votedCount();
    const total = ROWS.length;
    document.querySelectorAll('[data-progress]').forEach(el => {
      el.textContent = count + '/' + total + ' escolhidas';
    });
    if (lbJumpBtn) lbJumpBtn.classList.toggle('hidden', count === total || locked);
    document.querySelectorAll('[data-fs-submit]').forEach(btn => {
      btn.classList.toggle('hidden', count !== total && !locked);
    });

    ROWS.forEach((r, idx) => {
      const el = rowEls[idx];
      if (!el) return;
      const val = picks[r.id] || '';
      el.classList.toggle('voted', !!val);
      if (val) el.classList.remove('missing');
      el.querySelectorAll('[data-vote]').forEach(btn => {
        const active = btn.getAttribute('data-vote') === val;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
    });

    if (lbOpen) {
      const cur = ROWS[lbIndex];
      const curVal = picks[cur.id] || '';
      lb.querySelectorAll('[data-lb-vote]').forEach(btn => {
        const active = btn.getAttribute('data-lb-vote') === curVal;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
    }
  }

  function setPick(rowId, val){
    if (locked) return;
    picks[rowId] = val;
    saveLocal();
    syncUI();
    if (votedCount() === ROWS.length) setStatus('', '');
  }

  function buildPayload(){
    const orderedChoices = {};
    const summary = { A: 0, B: 0, igual: 0 };
    ROWS.forEach(r => {
      const v = picks[r.id];
      orderedChoices[r.id] = v;
      summary[v] = (summary[v] || 0) + 1;
    });
    return JSON.stringify({
      vote_id: VOTE_ID,
      total: ROWS.length,
      choices: orderedChoices,
      summary: summary
    });
  }

  function jumpToRow(idx){
    if (idx < 0 || idx >= rowEls.length) return;
    const el = rowEls[idx];
    el.classList.add('missing');
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  function copyPayload(okMsg, usePromptOnFail){
    const missIdx = firstMissingIndex();
    if (missIdx >= 0) {
      const missing = ROWS.length - votedCount();
      setStatus(missing === 1 ? 'Falta 1 linha' : 'Faltam ' + missing + ' linhas', 'warn');
      return;
    }
    const payload = buildPayload();
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(payload).then(() => {
        setStatus(okMsg || 'Copiado', 'ok');
      }).catch(() => {
        if (usePromptOnFail) {
          try { window.prompt('Copie o JSON:', payload); } catch (_) {}
          setStatus('Copie o JSON', 'warn');
        } else {
          setStatus('Use Copiar JSON', 'warn');
        }
      });
      return;
    }
    if (usePromptOnFail) {
      try { window.prompt('Copie o JSON:', payload); } catch (_) {}
      setStatus('Copie o JSON', 'warn');
    } else {
      setStatus('Use Copiar JSON', 'warn');
    }
  }

  function submitVotes(){
    if (locked) {
      setStatus('Já enviado', 'ok');
      return;
    }
    const missIdx = firstMissingIndex();
    if (missIdx >= 0) {
      const missing = ROWS.length - votedCount();
      setStatus(missing === 1 ? 'Falta 1 linha' : 'Faltam ' + missing + ' linhas', 'warn');
      if (lbOpen) {
        lbIndex = missIdx;
        renderLightbox();
      } else {
        jumpToRow(missIdx);
      }
      return;
    }
    const payload = buildPayload();
    if (window.ostler && typeof window.ostler.responder === 'function') {
      setStatus('Enviando…', '');
      try {
        const res = window.ostler.responder(payload, { id: VOTE_ID });
        Promise.resolve(res).then(stateObj => {
          if (!stateObj || stateObj.estado == null) {
            showCopyFallback(true);
            setStatus('Sem confirmação', 'warn');
            return;
          }
          applyOstlerState(stateObj);
        }).catch(err => {
          const msg = err && err.message ? ' (' + String(err.message).slice(0, 40) + ')' : '';
          showCopyFallback(true);
          setStatus('Erro ao enviar' + msg, 'err');
        });
      } catch (err) {
        const msg = err && err.message ? ' (' + String(err.message).slice(0, 40) + ')' : '';
        showCopyFallback(true);
        setStatus('Erro ao enviar' + msg, 'err');
      }
      return;
    }
    showCopyFallback(true);
    copyPayload('Fora do visor · copiado', false);
  }

  function renderLightbox(){
    const r = ROWS[lbIndex];
    const isCrop = r.gate === 'line_detail_3x';
    lbTitle.textContent = 'Linha ' + r.id + ' (' + (lbIndex + 1) + '/' + ROWS.length + ') · ' + r.res;
    const srcA = rowImgSrc(lbIndex, 'A');
    const srcB = rowImgSrc(lbIndex, 'B');

    lb.querySelectorAll('[data-lb-mode]').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-lb-mode') === lbMode);
    });
    lb.querySelectorAll('[data-lb-side]').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-lb-side') === lbSide);
    });
    lbZoomBtn.classList.toggle('active', lbZoom);
    lbZoomBtn.textContent = lbZoom ? 'Ajustar' : '1:1';

    lbToggleWrap.classList.toggle('hidden', lbMode !== 'toggle');
    lbSideBadge.classList.toggle('hidden', lbMode !== 'toggle');
    lbSideGroup.classList.toggle('hidden', lbMode !== 'toggle');
    lbSbs.classList.toggle('hidden', lbMode !== 'side');

    lbToggleWrap.classList.toggle('zoom', lbZoom);
    lbSbs.classList.toggle('zoom', lbZoom);

    lbToggleImg.classList.toggle('pixelated', isCrop);
    lbSbsA.classList.toggle('pixelated', isCrop);
    lbSbsB.classList.toggle('pixelated', isCrop);

    if (lbMode === 'toggle') {
      lbToggleImg.src = lbSide === 'A' ? srcA : srcB;
      lbToggleImg.alt = r.id + ' ' + lbSide;
      lbSideBadge.textContent = lbSide;
    } else {
      lbSbsA.src = srcA;
      lbSbsA.alt = r.id + ' A';
      lbSbsB.src = srcB;
      lbSbsB.alt = r.id + ' B';
    }

    lbPrevBtn.disabled = lbIndex <= 0;
    lbNextBtn.disabled = lbIndex >= ROWS.length - 1;
    syncUI();
  }

  function openLightbox(index, mode, side){
    lbIndex = Math.max(0, Math.min(ROWS.length - 1, index));
    lbMode = mode || 'side';
    lbSide = side || 'A';
    lbOpen = true;
    lb.classList.add('open');
    document.body.style.overflow = 'hidden';
    renderLightbox();
  }

  function closeLightbox(){
    if (document.fullscreenElement === lb && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
    lbOpen = false;
    lb.classList.remove('open');
    document.body.style.overflow = '';
  }

  function toggleNativeFullscreen(){
    if (!lb.requestFullscreen) return;
    if (document.fullscreenElement === lb) {
      document.exitFullscreen && document.exitFullscreen().catch(() => {});
    } else {
      lb.requestFullscreen().catch(() => {});
    }
  }

  function flipSide(){
    if (lbMode !== 'toggle') {
      lbMode = 'toggle';
    } else {
      lbSide = lbSide === 'A' ? 'B' : 'A';
    }
    renderLightbox();
  }

  ROWS.forEach((r, idx) => {
    const el = rowEls[idx];
    if (!el) return;
    el.querySelectorAll('[data-vote]').forEach(btn => {
      btn.addEventListener('click', () => setPick(r.id, btn.getAttribute('data-vote')));
    });
    const fsBtn = el.querySelector('[data-open-fs]');
    if (fsBtn) {
      fsBtn.addEventListener('click', () => openLightbox(idx, 'side', 'A'));
    }
    el.querySelectorAll('img[data-side]').forEach(img => {
      img.addEventListener('click', () => openLightbox(idx, 'toggle', img.getAttribute('data-side')));
    });
  });

  document.querySelectorAll('[data-submit], [data-fs-submit]').forEach(btn => {
    btn.addEventListener('click', submitVotes);
  });
  document.querySelectorAll('[data-copy-fallback]').forEach(btn => {
    btn.addEventListener('click', () => copyPayload('Copiado', true));
  });
  if (lbJumpBtn) {
    lbJumpBtn.addEventListener('click', () => {
      const missIdx = firstMissingIndex();
      if (missIdx >= 0) jumpToRow(missIdx);
    });
  }

  lb.querySelector('[data-lb-close]').addEventListener('click', closeLightbox);
  lb.querySelectorAll('[data-lb-mode]').forEach(btn => {
    btn.addEventListener('click', () => {
      lbMode = btn.getAttribute('data-lb-mode');
      renderLightbox();
    });
  });
  lb.querySelectorAll('[data-lb-side]').forEach(btn => {
    btn.addEventListener('click', () => {
      lbMode = 'toggle';
      lbSide = btn.getAttribute('data-lb-side');
      renderLightbox();
    });
  });
  lbToggleImg.addEventListener('click', flipSide);
  lbZoomBtn.addEventListener('click', () => { lbZoom = !lbZoom; renderLightbox(); });
  lbNativeBtn.addEventListener('click', toggleNativeFullscreen);
  lbPrevBtn.addEventListener('click', () => { if (lbIndex > 0) { lbIndex -= 1; renderLightbox(); } });
  lbNextBtn.addEventListener('click', () => { if (lbIndex < ROWS.length - 1) { lbIndex += 1; renderLightbox(); } });
  lb.querySelectorAll('[data-lb-vote]').forEach(btn => {
    btn.addEventListener('click', () => setPick(ROWS[lbIndex].id, btn.getAttribute('data-lb-vote')));
  });

  document.addEventListener('keydown', e => {
    if (!lbOpen) return;
    if (e.key === 'Escape') {
      if (document.fullscreenElement === lb && document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      } else {
        closeLightbox();
      }
      e.preventDefault();
    } else if (e.key === ' ' || e.key === 'Tab') {
      e.preventDefault();
      flipSide();
    } else if (e.key === '1') {
      lbMode = 'toggle'; lbSide = 'A'; renderLightbox();
    } else if (e.key === '2') {
      lbMode = 'toggle'; lbSide = 'B'; renderLightbox();
    } else if (e.key === 'm' || e.key === 'M') {
      lbMode = lbMode === 'toggle' ? 'side' : 'toggle'; renderLightbox();
    } else if (e.key === 'z' || e.key === 'Z') {
      lbZoom = !lbZoom; renderLightbox();
    } else if (e.key === 'f' || e.key === 'F') {
      toggleNativeFullscreen();
    } else if (e.key === 'ArrowLeft') {
      if (lbIndex > 0) { lbIndex -= 1; renderLightbox(); }
    } else if (e.key === 'ArrowRight') {
      if (lbIndex < ROWS.length - 1) { lbIndex += 1; renderLightbox(); }
    }
  });

  loadSaved();
  syncUI();
  if (window.ostler && typeof window.ostler.estado === 'function') {
    window.ostler.estado(VOTE_ID).then(applyOstlerState).catch(() => {});
  }
  window.addEventListener('ostler-resposta', e => {
    if (e && e.detail && (!e.detail.id || e.detail.id === VOTE_ID)) applyOstlerState(e.detail);
  });
})();
"""


def render_html(
    rows: list[dict],
    title: str = "Comparação cega 2-gates — Anime 2×",
    vote_id: str = "voto-anime-2x",
    legacy_vote_id: str | None = None,
) -> str:
    row_meta = [{"id": r["row_id"], "gate": r["gate"], "res": r["res_class"]} for r in rows]
    meta: dict = {"vote_id": vote_id, "rows": row_meta}
    if legacy_vote_id:
        meta["legacy_store_key"] = f"rpv-vote-{legacy_vote_id}"
    meta_json = json.dumps(meta, ensure_ascii=False).replace("</", "<\\/")
    total = len(rows)
    parts = [
        "<!doctype html>",
        "<html lang='pt-BR'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        f"<h1>{html.escape(title)}</h1>",
        "<p class='lead'>Escolha A, Igual ou B em cada linha e envie pelo visor.</p>",
    ]
    for gate, heading, cls in (
        ("line_detail_3x", "Portão 1 — Traço e detalhe (3×)", "crop"),
        ("whole_picture_1440p", "Portão 2 — Quadro inteiro (2560×1440)", "full"),
    ):
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        for row in rows:
            if row["gate"] != gate:
                continue
            rid = html.escape(row["row_id"])
            res_class = html.escape(row["res_class"])
            gate_esc = html.escape(gate)
            parts.append(f"<section class='row {cls}' data-row='{rid}' data-gate='{gate_esc}' data-res='{res_class}'>")
            parts.append("<div class='row-head'>")
            parts.append(f"<div class='row-title'>Linha {rid} · {res_class}</div>")
            parts.append("<div class='row-actions'>")
            parts.append("<div class='choices' role='radiogroup' aria-label='Escolha'>")
            parts.append("<button type='button' class='choice-btn' data-vote='A' aria-pressed='false'>A</button>")
            parts.append("<button type='button' class='choice-btn' data-vote='igual' aria-pressed='false'>Igual</button>")
            parts.append("<button type='button' class='choice-btn' data-vote='B' aria-pressed='false'>B</button>")
            parts.append("</div>")
            parts.append("<button type='button' class='fs-btn' data-open-fs='side'>Tela cheia</button>")
            parts.append("</div></div>")
            parts.append("<div class='pair'>")
            for side in ("A", "B"):
                rel = html.escape(row["images"][side])
                parts.append(
                    f"<figure><figcaption>{side}</figcaption>"
                    f"<img src='{rel}' data-row='{rid}' data-side='{side}' alt='{rid} {side}'></figure>"
                )
            parts.append("</div></section>")
    parts.extend([
        "<div class='vote-bar'>",
        "<div class='vote-bar-info'>",
        f"<span data-progress>0/{total} escolhidas</span>",
        "</div>",
        "<div class='vote-bar-actions'>",
        "<button type='button' data-jump-missing>Próxima sem voto</button>",
        "<span class='status-pill' data-status></span>",
        "<button type='button' class='submit-btn' data-submit>Enviar escolhas</button>",
        "<button type='button' class='hidden' data-copy-fallback>Copiar JSON</button>",
        "</div></div>",
        "<div class='lightbox' data-lightbox role='dialog' aria-modal='true' aria-label='Comparação em tela cheia'>",
        "<div class='lb-bar'>",
        "<div class='lb-group'>",
        "<span class='lb-title' data-lb-title></span>",
        "<div class='choices'>",
        "<button type='button' class='seg-btn' data-lb-mode='toggle'>Alternar</button>",
        "<button type='button' class='seg-btn' data-lb-mode='side'>Lado a lado</button>",
        "</div>",
        "<div class='choices' data-lb-side-group>",
        "<button type='button' class='seg-btn' data-lb-side='A'>A</button>",
        "<button type='button' class='seg-btn' data-lb-side='B'>B</button>",
        "</div></div>",
        "<div class='lb-group'>",
        "<button type='button' data-lb-zoom>1:1</button>",
        "<button type='button' data-lb-native>Monitor</button>",
        "<button type='button' data-lb-close>Fechar</button>",
        "</div></div>",
        "<div class='lb-stage'>",
        "<div class='lb-side-badge hidden' data-lb-side-badge>A</div>",
        "<div class='lb-toggle-wrap hidden' data-lb-toggle-wrap>",
        "<img class='lb-toggle-img' data-lb-toggle-img alt=''>",
        "</div>",
        "<div class='lb-sbs hidden' data-lb-sbs>",
        "<figure><figcaption>A</figcaption><img data-lb-sbs-a alt=''></figure>",
        "<figure><figcaption>B</figcaption><img data-lb-sbs-b alt=''></figure>",
        "</div></div>",
        "<div class='lb-bar bottom'>",
        "<div class='lb-group'>",
        "<button type='button' data-lb-prev>← Anterior</button>",
        "<button type='button' data-lb-next>Próxima →</button>",
        "</div>",
        "<div class='choices' role='radiogroup' aria-label='Escolha em tela cheia'>",
        "<button type='button' class='choice-btn' data-lb-vote='A' aria-pressed='false'>Escolher A</button>",
        "<button type='button' class='choice-btn' data-lb-vote='igual' aria-pressed='false'>Igual</button>",
        "<button type='button' class='choice-btn' data-lb-vote='B' aria-pressed='false'>Escolher B</button>",
        "</div>",
        "<div class='lb-group'>",
        "<span class='status-pill' data-status></span>",
        "<button type='button' class='submit-btn hidden' data-fs-submit>Enviar escolhas</button>",
        "<button type='button' class='hidden' data-copy-fallback>Copiar JSON</button>",
        "</div></div></div>",
        f"<script type='application/json' id='vote-meta'>{meta_json}</script>",
        f"<script>{_SCRIPT}</script>",
        "</body></html>\n",
    ])
    return "\n".join(parts)


def build_vote_pack_from_frames(
    scenes: list[dict],
    out_dir: Path,
    seed: int = 2026,
) -> dict:
    """Build blind 2-gate vote HTML + external key.json from pre-rendered 1440p RGB frames.

    Each item in `scenes` must contain: id, res_class ('480p' | '720p'), v2 (H,W,3 uint8), v3 (H,W,3 uint8).
    """
    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    html_rows: list[dict] = []
    answer_key: dict[str, dict] = {}
    row_num = 1

    def add_pair(gate: str, res_class: str, scene_id: str, path_v2: str, path_v3: str, is_repeat: bool = False, swap_from: str | None = None) -> tuple[str, str]:
        nonlocal row_num
        rid = f"r{row_num:02d}"
        row_num += 1
        if swap_from is not None:
            left_is_v3 = swap_from != "v3"
        else:
            left_is_v3 = bool(rng.randint(0, 1))
        mapping = {"A": "v3", "B": "v2"} if left_is_v3 else {"A": "v2", "B": "v3"}
        images = {"A": path_v3, "B": path_v2} if left_is_v3 else {"A": path_v2, "B": path_v3}
        html_rows.append({"row_id": rid, "gate": gate, "res_class": res_class, "images": images})
        answer_key[rid] = {
            "gate": gate,
            "scene_id": scene_id,
            "res_class": res_class,
            "A": mapping["A"],
            "B": mapping["B"],
            "repeat": is_repeat,
        }
        return rid, mapping["A"]

    gate2_refs: list[tuple[str, str, str, str, str]] = []
    for scene in scenes:
        sid = scene["id"]
        res_class = scene["res_class"]
        v2_rgb = np.asarray(scene["v2"], dtype=np.uint8)
        v3_rgb = np.asarray(scene["v3"], dtype=np.uint8)
        box = pick_detail_box(v2_rgb)
        c2_rel = f"images/{sid}_c2_3x.png"
        c3_rel = f"images/{sid}_c3_3x.png"
        save_crop_3x(v2_rgb, box, out / c2_rel)
        save_crop_3x(v3_rgb, box, out / c3_rel)
        add_pair("line_detail_3x", res_class, sid, c2_rel, c3_rel)

        f2_rel = f"images/{sid}_f2_1440p.png"
        f3_rel = f"images/{sid}_f3_1440p.png"
        Image.fromarray(v2_rgb).save(out / f2_rel)
        Image.fromarray(v3_rgb).save(out / f3_rel)
        _, first_a = add_pair("whole_picture_1440p", res_class, sid, f2_rel, f3_rel)
        gate2_refs.append((res_class, sid, f2_rel, f3_rel, first_a))

    # Add up to 2 deterministic swapped repeat rows on Gate 2.
    repeat_picks = gate2_refs[:2]
    for res_class, sid, f2_rel, f3_rel, first_a in repeat_picks:
        add_pair("whole_picture_1440p", res_class, sid, f2_rel, f3_rel, is_repeat=True, swap_from=first_a)

    (out / "index.html").write_text(render_html(html_rows, title="Comparação cega 2-gates — Anime 2×", vote_id="voto-anime-2x"))
    key_doc = {"schema": "rpv-blind-vote-v3/v1", "seed": seed, "rows": answer_key}
    (out / "key.json").write_text(json.dumps(key_doc, indent=2) + "\n")
    return {"out_dir": str(out), "rows": len(html_rows), "repeats": len(repeat_picks)}


def _render_model_1440p(apply_fn, ycc: np.ndarray, size: tuple[int, int], sar: str, seed: int) -> np.ndarray:
    up = apply_fn(np.ascontiguousarray(ycc))
    rgb = lab_eval.ycc_to_rgb(up)
    return medida480.canvas(rgb, size, sar, seed)


def build_from_models(v3_path: Path, v2_path: Path, out_dir: Path, seed: int = 2026) -> dict:
    m2, m3 = rpvnn.read(v2_path), rpvnn.read(v3_path)
    run2 = lab_eval.net_method(m2, "cpu", m2.header["int8"])
    run3 = lab_eval.net_method(m3, "cpu", m3.header["int8"])
    rendered: list[dict] = []
    for res_class, entries in (("480p", medida480.SCENES), ("720p", SCENES_720)):
        for idx, (sid, src, ts, size, sar) in enumerate(entries):
            if not Path(src).is_file():
                continue
            ycc = medida480.decode(src, ts, size)
            s = seed + idx + (100 if res_class == "720p" else 0)
            rendered.append({
                "id": sid,
                "res_class": res_class,
                "v2": _render_model_1440p(run2, ycc, size, sar, s),
                "v3": _render_model_1440p(run3, ycc, size, sar, s),
            })
    if not rendered:
        raise SystemExit("no real vote scenes available on disk")
    return build_vote_pack_from_frames(rendered, out_dir, seed=seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--v3", type=Path, required=True)
    b.add_argument("--v2", type=Path, default=DEFAULT_V2)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    info = build_from_models(args.v3, args.v2, args.out, seed=args.seed)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
