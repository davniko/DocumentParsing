"""Measure and constrain explicitly marked fixed-box covers in the print DOM.

The printed PDF and the read-only DOM observer use the same CDP document.
Do not apply this pass to archived HTML without the version marker.
"""

BOXED_MARKER = 'data-boxed-fit="v1"'


BOXED_FIT_JS = r"""
(async () => {
    await document.fonts.ready;
    const page = document.querySelector('.page');
    const markers = document.querySelectorAll('[__MARKER__]');
    const band = markers[0], cargo = page?.querySelector(':scope > .cargo-body-box');
    if (!page || markers.length !== 1 || band.parentElement !== page ||
        !band.matches('.totals-band') || !cargo)
        throw Error('Expected one boxed cover with a cargo body and totals band');

    // Keep the half-pixel tolerance of the independent DOM receipts. A border
    // consumes space: the actual overflow clip is at the padding box.
    const eps = 0.5, box = el => el.getBoundingClientRect(), frame = box(page);
    const original = page.textContent, range = document.createRange();
    const blocks = [...page.children].filter(el =>
        el.matches('.zone,.cargo-hdr-bar,.cargo-body-box,.totals-band,.logo-box'));
    const obstacles = [...page.children].filter(el =>
        !el.matches('.page-frame,.wm-diag,.wm-tiled,.rot-margin'));
    function measure(root) {
        const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        const ancestors = new Map([[page, {...frame.toJSON(), hidden:false}]]);
        function clip(el) {
            if (ancestors.has(el)) return ancestors.get(el);
            const c = {...clip(el.parentElement)}, s = getComputedStyle(el);
            c.hidden ||= s.visibility !== 'visible' || s.opacity === '0';
            if (s.overflow !== 'visible' && s.display !== 'inline') {
                const b = box(el);
                if (s.overflowX !== 'visible') {
                    c.left = Math.max(c.left, b.left + parseFloat(s.borderLeftWidth));
                    c.right = Math.min(c.right, b.right - parseFloat(s.borderRightWidth));
                }
                if (s.overflowY !== 'visible') {
                    c.top = Math.max(c.top, b.top + parseFloat(s.borderTopWidth));
                    c.bottom = Math.min(c.bottom, b.bottom - parseFloat(s.borderBottomWidth));
                }
            }
            ancestors.set(el,c);
            return c;
        }
        let count = 0, up = 0, down = 0, bottom = box(root).top, hidden = 0, rects = 0;
        for (let node; node = walk.nextNode();) {
            if (!node.nodeValue.trim()) continue;
            const c = clip(node.parentElement);
            range.selectNodeContents(node);
            let visible = false;
            for (const r of range.getClientRects()) {
                if (!r.width || !r.height) continue;
                visible = true;
                rects++;
                bottom = Math.max(bottom, r.bottom);
                up = Math.max(up, c.top-r.top);
                down = Math.max(down, r.bottom-c.bottom);
                if (r.left < c.left-eps || r.right > c.right+eps ||
                    r.top < c.top-eps || r.bottom > c.bottom+eps) count++;
            }
            if (!visible || c.hidden) hidden++;
        }
        return {count, up, down, bottom, hidden, rects};
    }

    // Only spend padding needed to fit the table. Preserve every charge,
    // type size, and explicit line break.
    function compactTable(table, over) {
        const trim = Math.ceil(over / (2 * table.rows.length));
        for (const cell of table.querySelectorAll('th,td')) {
            const padding = parseFloat(getComputedStyle(cell).paddingTop);
            cell.style.paddingBlock = Math.max(0, padding-trim)+'px';
        }
    }

    function fitBand() {
        const c = box(cargo), b = box(band);
        // Keep the cargo-to-band gap. Reserve room for stamps and bottom
        // allocation rows too: shortening a flex column can move those rows.
        let occupied = measure(cargo).bottom;
        for (const other of obstacles) {
            if (other === cargo || other === band) continue;
            const r = box(other);
            if (r.top < b.top && r.right > b.left && r.left < b.right)
                occupied = Math.max(occupied, r.bottom);
        }
        const free = c.bottom - occupied - parseFloat(getComputedStyle(cargo).borderBottomWidth);
        const need = () => Math.ceil(box(band.lastElementChild).bottom-b.bottom);
        const table = band.querySelector('table');
        if (need() > free && table) compactTable(table, need()-Math.max(0,free));
        const shift = need();
        if (shift > 0 && shift <= free) {
            cargo.style.height = (c.height-shift)+'px';
            band.style.top = (b.top-frame.top-shift)+'px';
            band.style.height = (b.height+shift)+'px';
        }
    }

    // Projection can shrink a previously readable slot below its minimum.
    // Keep the new rectangle in the original row and touching the old
    // horizontal span. Candidate edges come from actual neighbors.
    function resizeZone(el) {
        const previous = el.style.cssText;
        const old = box(el), mid = (old.top+old.bottom)/2;
        const others = obstacles.filter(e => e !== el).map(box);
        const left = Math.min(...blocks.map(e => box(e).left));
        const right = Math.max(...blocks.map(e => box(e).right));
        const options = [];
        for (const x of new Set([left, old.left, ...others.map(r => r.right+eps)])) {
            if (x >= old.right || x < left) continue;
            for (const end of new Set([right, old.right, ...others.map(r => r.left-eps)])) {
                if (end <= x || end <= old.left || end > right) continue;
                let top = frame.top, bottom = frame.bottom;
                for (const r of others) {
                    if (r.left >= end || r.right <= x) continue;
                    if (r.bottom <= mid) top = Math.max(top, r.bottom+eps);
                    else if (r.top >= mid) bottom = Math.min(bottom, r.top-eps);
                    else { bottom = top; break; }
                }
                if (bottom-top <= old.height) continue;
                const cost = Math.abs(old.left-x) + Math.abs(old.right-end);
                options.push({x, end, top, bottom, cost});
            }
        }
        options.sort((a,b) => a.cost-b.cost);
        for (const o of options) {
            el.style.width = (o.end-o.x)+'px';
            el.style.height = 'auto';
            const height = Math.max(old.height, box(el).height);
            if (height > o.bottom-o.top) continue;
            const y = Math.max(o.top, Math.min(old.top, o.bottom-height));
            el.style.height = height+'px';
            el.style.left = (o.x-frame.left)+'px';
            el.style.top = (y-frame.top)+'px';
            const b = box(el);
            if (others.some(r => r.left < b.right && r.right > b.left &&
                                 r.top < b.bottom && r.bottom > b.top)) continue;
            if (!measure(el).count) return;
        }
        // Leave the clip visible to the final check. An infeasible layout
        // must never be accepted merely because its last trial covered ink.
        el.style.cssText = previous;
    }

    function fitZone(el, initial) {
        const val = el.querySelector(':scope > .val');
        if (val) {
            // The global .val rule overrides the line height of the fitted box.
            const parent = parseFloat(getComputedStyle(el).lineHeight);
            if (parent < parseFloat(getComputedStyle(val).lineHeight))
                val.style.lineHeight = 'inherit';
            if (!measure(el).count) return;
            val.style.marginTop = '0';
            const cap = el.querySelector(':scope > .cap');
            if (cap) cap.style.marginBottom = '0';
        }
        const table = el.querySelector('table');
        if (table) compactTable(table, initial.down);
        const result = measure(el);
        if (!result.count) return;
        const pad = parseFloat(getComputedStyle(el).paddingTop);
        if (result.down > 0 && !result.up && pad > 0) {
            el.style.paddingTop = Math.max(0,pad-Math.ceil(result.down))+'px';
            if (!measure(el).count) return;
        }
        resizeZone(el);
    }

    function summarize(stats) {
        const total = field => stats.reduce((sum,s) => sum+s[field],0);
        return {text_rects:total('rects'), clipped:total('count'), hidden_nodes:total('hidden')};
    }
    const initial = blocks.map(measure), requested = summarize(initial);
    if (requested.clipped) {
        for (const [i,el] of blocks.entries()) {
            if (!initial[i].count) continue;
            if (el === band) fitBand();
            else if (el.matches('.zone')) fitZone(el,initial[i]);
        }
    }
    if (page.textContent !== original) throw Error('Boxed fitting changed printable content');
    const realized = requested.clipped ? summarize(blocks.map(measure)) : requested;
    const violations = [];
    if (!realized.text_rects) violations.push('empty_boxed_cover');
    if (realized.clipped) violations.push('clipped_text');
    if (realized.hidden_nodes) violations.push('hidden_text');
    return {schema_version:1, index:0, width_px:frame.width, height_px:frame.height,
            requested, realized, violations};
})()
""".replace("__MARKER__", BOXED_MARKER)
