"""Zero-dependency JS autofit constant shared between Stage 3 Realizer and PaddleOCR Chromium runner."""

from __future__ import annotations

# Per-line horizontal fit guard: expands rightward into free whitespace BEFORE scaling font-size;
# wraps long single-line target atoms cleanly in-column instead of overflowing off the page.
CLERK_FREE_AUTOFIT_JS: str = """(() => {
  const MIN_PT = 4.6;
  const PT_TO_PX = 96.0 / 72.0;
  let expanded = 0, scaled = 0, evicted = 0;
  for (const pg of Array.from(document.querySelectorAll('.cf-page'))) {
    const pgR = pg.getBoundingClientRect();
    const lines = Array.from(pg.querySelectorAll('.cf-line[data-clk-fit="1"]'));
    const rects = lines.map(el => el.getBoundingClientRect());
    const walls = Array.from(pg.querySelectorAll('.cf-wall')).map(w => w.getBoundingClientRect());
    const frameRight = walls.length ? Math.max(...walls.map(w => w.right)) - 2.0 : pgR.left + pgR.width * 0.955;

    // Pass 1: Fit GROUNDED_TARGET_ATOM lines first (targets have right-of-way over decorative filler)
    for (let i = 0; i < lines.length; i++) {
      const el = lines[i];
      if (el.dataset.rotated === '1') continue;
      const isTgt = el.dataset.layer === 'GROUNDED_TARGET_ATOM';
      if (el.scrollWidth <= el.clientWidth + 2.0) continue;
      const r = rects[i];
      const needW = el.scrollWidth + 3.0;
      let maxRight = Math.min(pgR.left + pgR.width * 0.960, frameRight);
      for (let j = 0; j < lines.length; j++) {
        if (i === j) continue;
        // TARGET may expand through non-target filler (Pass 2 cleanly evicts collided filler); filler respects ALL lines
        if (isTgt && lines[j].dataset.layer !== 'GROUNDED_TARGET_ATOM') continue;
        const o = rects[j];
        const vOv = Math.min(r.bottom, o.bottom) - Math.max(r.top, o.top);
        if (vOv > 1.0 && o.left > r.left + 4.0 && o.left - 4.0 < maxRight) {
          maxRight = o.left - 4.0;
        }
      }
      const availW = Math.max(el.clientWidth, maxRight - r.left);
      if (availW >= needW) {
        el.style.width = ((needW / pgR.width) * 100.0).toFixed(4) + '%';
        rects[i] = el.getBoundingClientRect();
        expanded += 1;
        continue;
      }
      if (availW > el.clientWidth + 2.0) {
        el.style.width = ((availW / pgR.width) * 100.0).toFixed(4) + '%';
        rects[i] = el.getBoundingClientRect();
        expanded += 1;
      }
      const cs = window.getComputedStyle(el);
      let curPt = parseFloat(cs.fontSize) / PT_TO_PX;
      const minScalePt = isTgt ? 4.8 : MIN_PT;
      while (el.scrollWidth > el.clientWidth + 1.5 && curPt > minScalePt + 0.05) {
        curPt = Math.max(minScalePt, curPt - 0.30);
        el.style.fontSize = curPt.toFixed(2) + 'pt';
        scaled += 1;
      }
      // Only wrap an overflowing TARGET line into multiple lines if vertical space below is CLEAR of other TARGET lines!
      if (isTgt && el.scrollWidth > el.clientWidth + 2.0) {
        const lineH = Math.max(9.0, curPt * PT_TO_PX * 1.15);
        const estExtraLines = Math.min(3, Math.ceil(el.scrollWidth / Math.max(20.0, el.clientWidth)) - 1);
        const needBot = r.bottom + estExtraLines * lineH + 2.0;
        let clearBelow = needBot <= pgR.bottom - 6.0;
        if (clearBelow) {
          for (let j = 0; j < lines.length; j++) {
            if (i === j || lines[j].dataset.layer !== 'GROUNDED_TARGET_ATOM') continue;
            const o = rects[j];
            const hOv = Math.min(r.right, o.right) - Math.max(r.left, o.left);
            if (hOv > 2.0 && o.top >= r.bottom - 2.0 && o.top < needBot) {
              clearBelow = false;
              break;
            }
          }
        }
        if (clearBelow) {
          el.style.fontSize = Math.max(6.0, curPt).toFixed(2) + 'pt';
          el.style.whiteSpace = 'normal';
          el.style.overflowWrap = 'break-word';
          el.style.lineHeight = '1.08';
          el.style.height = 'auto';
          scaled += 1;
        } else {
          // Squeeze gently down to 4.2pt so zero characters clip off the page and zero text hits the line below!
          while (el.scrollWidth > el.clientWidth + 1.5 && curPt > 4.25) {
            curPt = Math.max(4.2, curPt - 0.25);
            el.style.fontSize = curPt.toFixed(2) + 'pt';
            scaled += 1;
          }
        }
      }
      rects[i] = el.getBoundingClientRect();
    }

    // Pass 2: Evict any decorative STATIC/AUX filler whose final rendered glyph rect overlaps
    // a TARGET rect, a Blank Form cell caption, OR an already-kept non-target line!
    const tgtRects = [];
    const capRects = [];
    const keptNonTgtRects = [];
    for (let i = 0; i < lines.length; i++) {
      const el = lines[i];
      if (el.dataset.layer === 'GROUNDED_TARGET_ATOM') {
        const r = el.getBoundingClientRect();
        const actualW = Math.max(r.width, el.scrollWidth);
        tgtRects.push({ left: r.left - 1, top: r.top - 1, right: r.left + actualW + 2, bottom: r.bottom + 1 });
      } else if (el.dataset.caption === '1') {
        const r = el.getBoundingClientRect();
        capRects.push({ left: r.left, top: r.top, right: Math.min(r.right, r.left + el.clientWidth), bottom: r.bottom });
      }
    }
    for (let i = 0; i < lines.length; i++) {
      const el = lines[i];
      if (el.dataset.layer === 'GROUNDED_TARGET_ATOM' || el.dataset.rotated === '1') continue;
      const r = el.getBoundingClientRect();
      const visR = Math.min(r.right, r.left + el.clientWidth);
      let hit = false;
      for (const tr of tgtRects) {
        const ix = Math.min(visR, tr.right) - Math.max(r.left, tr.left);
        const iy = Math.min(r.bottom, tr.bottom) - Math.max(r.top, tr.top);
        if (ix > 1.5 && iy > 1.5) {
          hit = true;
          break;
        }
      }
      if (!hit && el.dataset.caption !== '1') {
        for (const cr of capRects) {
          const ix = Math.min(visR, cr.right) - Math.max(r.left, cr.left);
          const iy = Math.min(r.bottom, cr.bottom) - Math.max(r.top, cr.top);
          if (ix > 2.0 && iy > 1.5) {
            hit = true;
            break;
          }
        }
      }
      const cs2 = window.getComputedStyle(el);
      const isLegal = el.dataset.legal === '1';
      // Dense 5pt legal witness paragraphs have tight leading (~1px); only evict genuine overlaps (>1.6px)
      const effBot = isLegal ? r.bottom : Math.max(r.bottom, r.top + parseFloat(cs2.fontSize) * 1.05);
      const yMinOv = isLegal ? 1.6 : 0.8;
      if (!hit && el.dataset.caption !== '1') {
        for (const kr of keptNonTgtRects) {
          const ix = Math.min(visR, kr.right) - Math.max(r.left, kr.left);
          const iy = Math.min(effBot, kr.bottom) - Math.max(r.top, kr.top);
          if (ix > 1.5 && iy > yMinOv) {
            hit = true;
            break;
          }
        }
      }
      if (hit) {
        el.style.display = 'none';
        evicted += 1;
      } else if (el.dataset.caption !== '1') {
        keptNonTgtRects.push({ left: r.left, top: r.top, right: visR, bottom: effBot });
      }
    }
  }
  return { expanded, scaled, evicted };
})()"""
