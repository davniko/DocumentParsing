"""Dependency-free Chromium DOM physical fit & autofit contract for Flow v6 Stage 6C."""

from __future__ import annotations

FLOW_V6_FIT_MARKER = 'data-v6-fit="1"'

# Strictly obeys learned Flow v6 box coordinates and >= 5.2 pt typography floor.
# Gently scales font down to 5.2 pt (and tightens line-height to 1.06) ONLY when a box
# overflows its exact live Chromium glyph metrics; if still overflowing vertically at 5.2 pt
# and free vertical space exists below (zero collision with siblings), expands height ONLY
# into empty space. Any remaining overflow is caught loudly by `FLOW_V6_FIT_JS`.
FLOW_V6_AUTOFIT_JS = """(() => {
  const MIN_PT = 5.2;
  const PT_TO_PX = 96.0 / 72.0;
  const nodes = Array.from(document.querySelectorAll('[data-v6-fit="1"]'));
  let scaled = 0, expanded = 0;

  function measureLeafContentHeight(lf) {
    const lr = lf.getBoundingClientRect();
    let maxBottom = lr.top + 8.0;
    for (const ch of Array.from(lf.children)) {
      const cr = ch.getBoundingClientRect();
      if (cr.height > 0 && cr.bottom > maxBottom) maxBottom = cr.bottom;
    }
    return Math.max(12.0, maxBottom - lr.top + 3.0);
  }

  function borrowVerticalSlack(el) {
    let slot = el.parentElement;
    for (let hop = 0; hop < 4; hop++) {
      while (slot && slot.parentElement && !slot.parentElement.classList.contains('g-vstack')) {
        slot = slot.parentElement.closest('.g-slot');
      }
      if (!slot || !slot.classList.contains('g-slot')) return false;
      const vstack = slot.parentElement;
      if (!vstack || !vstack.classList.contains('g-vstack')) return false;
      const parentH = vstack.clientHeight;
      if (parentH <= 10) return false;
      const needPx = (el.scrollHeight - el.clientHeight) + 4.0;
      if (needPx <= 1.0) return true;

      const sibSlots = Array.from(vstack.children).filter(c => c.classList.contains('g-slot'));
      if (sibSlots.length >= 2) {
        const donors = [];
        let totalSlack = 0.0;
        for (const s of sibSlots) {
          if (s === slot) continue;
          const leaves = Array.from(s.querySelectorAll('.g-leaf'));
          if (leaves.length === 0) continue;
          let minSlack = Infinity;
          for (const lf of leaves) {
            if (lf.scrollHeight > lf.clientHeight + 1.0) {
              minSlack = 0.0;
              break;
            }
            const usedH = measureLeafContentHeight(lf);
            const sl = Math.max(0.0, lf.clientHeight - usedH - 4.0);
            if (sl < minSlack) minSlack = sl;
          }
          if (Number.isFinite(minSlack) && minSlack > 2.0) {
            donors.push({ slot: s, curH: s.getBoundingClientRect().height, slack: minSlack });
            totalSlack += minSlack;
          }
        }
        if (totalSlack > 2.0) {
          const takeTotal = Math.min(needPx, totalSlack * 0.92);
          const myCurH = slot.getBoundingClientRect().height;
          let taken = 0.0;
          for (const d of donors) {
            const share = takeTotal * (d.slack / totalSlack);
            const newDH = Math.max(14.0, d.curH - share);
            const actual = d.curH - newDH;
            d.slot.style.height = ((newDH / parentH) * 100.0).toFixed(4) + '%';
            taken += actual;
          }
          if (taken > 0.5) {
            slot.style.height = (((myCurH + taken) / parentH) * 100.0).toFixed(4) + '%';
            expanded += 1;
            if (el.scrollHeight <= el.clientHeight + 1.5) return true;
          }
        }
      }
      // Walk one enclosing `.g-vstack` higher (e.g. from `upper_left` to `root` to borrow cargo whitespace!)
      slot = vstack.parentElement ? vstack.parentElement.closest('.g-slot') : null;
    }
    return el.scrollHeight <= el.clientHeight + 1.5;
  }

  for (const el of nodes) {
    if (el.clientHeight <= 0 || el.clientWidth <= 0) continue;
    let sh = el.scrollHeight, ch = el.clientHeight;
    let sw = el.scrollWidth, cw = el.clientWidth;
    if (sh <= ch + 1.5 && sw <= cw + 1.5) continue;

    // 1. Scale typography gently down toward 5.2 pt floor while keeping box geometry untouched
    const cs = window.getComputedStyle(el);
    let curPt = parseFloat(cs.fontSize) / PT_TO_PX;
    let curLh = parseFloat(cs.lineHeight) / Math.max(parseFloat(cs.fontSize), 1.0);
    if (!Number.isFinite(curLh) || curLh < 1.05) curLh = 1.15;
    let didScale = false;
    while ((el.scrollHeight > el.clientHeight + 1.5 || el.scrollWidth > el.clientWidth + 1.5) && curPt > MIN_PT + 0.05) {
      curPt = Math.max(MIN_PT, curPt - 0.35);
      curLh = Math.max(1.05, curLh - 0.03);
      el.style.fontSize = curPt.toFixed(2) + 'pt';
      el.style.lineHeight = curLh.toFixed(2);
      if (!el.getAttribute('data-node')?.startsWith('cargo_col_')) {
        el.style.padding = '1px 2px';
      }
      didScale = true;
    }
    if (didScale) scaled += 1;

    // 2. If still overflowing horizontally at 5.2 pt (e.g. a very long single token), allow break-word
    if (el.classList.contains('g-leaf') && el.scrollWidth > el.clientWidth + 1.5) {
      el.style.overflowWrap = 'break-word';
    }

    // 3. For Guillotine `.g-leaf`: if still overflowing vertically at 5.2 pt, borrow ONLY
    //    provably unused vertical whitespace from sibling slots inside enclosing `.g-vstack`s!
    if (el.classList.contains('g-leaf') && el.scrollHeight > el.clientHeight + 1.5) {
      borrowVerticalSlack(el);
    }

    // 4. Legacy Flow v6 v1 top-level box expansion into collision-free whitespace
    if (!el.classList.contains('v6-child') && !el.classList.contains('g-leaf') && el.scrollHeight > el.clientHeight + 1.5) {
      const parent = el.parentElement;
      if (parent) {
        const pRect = parent.getBoundingClientRect();
        const eRect = el.getBoundingClientRect();
        let maxBottom = pRect.bottom - 2.0;
        for (const sib of Array.from(parent.children)) {
          if (sib === el) continue;
          const sRect = sib.getBoundingClientRect();
          const xOverlap = Math.min(eRect.right, sRect.right) - Math.max(eRect.left, sRect.left);
          if (xOverlap > 2.0 && sRect.top >= eRect.bottom - 2.0) {
            maxBottom = Math.min(maxBottom, sRect.top - 2.0);
          }
        }
        const availH = maxBottom - eRect.top;
        const neededH = el.scrollHeight + 2.0;
        if (availH > el.clientHeight + 1.0) {
          const newH = Math.min(neededH, availH);
          const newHPct = (newH / Math.max(pRect.height, 1.0)) * 100.0;
          el.style.height = newHPct.toFixed(3) + '%';
          expanded += 1;
        }
      }
    }
  }
  return { checked: nodes.length, scaled, expanded };
})()"""

FLOW_V6_FIT_JS = """(() => {
  const nodes = Array.from(document.querySelectorAll('[data-v6-fit="1"]'));
  const failures = [];
  for (const el of nodes) {
    const sh = el.scrollHeight, ch = el.clientHeight;
    const sw = el.scrollWidth, cw = el.clientWidth;
    if ((ch > 0 && sh > ch + 2.5) || (cw > 0 && sw > cw + 2.5)) {
      const pg = el.closest('.v6-page, .g-page');
      failures.push({
        page: pg ? Number(pg.getAttribute('data-page') || 0) : 0,
        node: el.getAttribute('data-node') || '',
        col: el.getAttribute('data-col') || '',
        scrollHeight: sh,
        clientHeight: ch,
        scrollWidth: sw,
        clientWidth: cw,
      });
    }
  }
  return { checked: nodes.length, failed: failures.length, failures: failures.slice(0, 20) };
})()"""
