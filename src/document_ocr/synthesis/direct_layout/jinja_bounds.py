"""Print-time Jinja fit in the production Chromium document.

The generator and the lightweight Paddle interpreter import these constants.
No JavaScript is embedded into the generated HTML. Measurements use CSS pixel
coordinates [left, top, right, bottom] relative to the physical page. Section
boxes exclude scanner tilt. Final text checks include it. Line rectangles are
browser layout boxes, so downstream PDF and OCR checks remain independent.
"""

JINJA_MARKER = 'data-jt-fit="v1"'
MIN_BASE_PT = 6.0  # Dense Jinja body type in build_jinja_page0_context.

JINJA_FIT_JS = r"""
(async () => {
    await document.fonts.ready;
    const sheets = document.querySelectorAll('.jt-sheet[__MARKER__]');
    const sheet = sheets[0], page = document.querySelector('.page');
    if (sheets.length !== 1 || sheet.parentElement !== page || sheet.childElementCount !== 1)
        throw new Error('Expected one Jinja root on the first print page');
    const root = sheet.firstElementChild;
    const stamps = root.querySelectorAll('.cargo-corner-stamp');
    if (stamps.length > 1) throw new Error('Duplicate cargo stamp');
    const stamp = stamps[0];
    const pageBox = page.getBoundingClientRect();
    const box = e => e.getBoundingClientRect();
    const bounds = e => {
        const r = box(e);
        return [r.left-pageBox.left, r.top-pageBox.top, r.right-pageBox.left, r.bottom-pageBox.top];
    };
    // Match the half CSS pixel tolerance in the historical Range replay.
    const eps = 0.5;
    const outsideX = (r,b) => r.left < b.left-eps || r.right > b.right+eps;
    const outsideY = (r,b) => r.top < b.top-eps || r.bottom > b.bottom+eps;
    const violations = [];
    // Compare each line with its clipping ancestors in sheet coordinates.
    // Axis-aligned bounds of tilted boxes would miss clipping near the corners.
    const tilted = getComputedStyle(sheet).transform !== 'none';
    const tilt = sheet.style.transform;
    if (tilted) sheet.style.transform = 'none';
    const original = sheet.textContent;
    const range = document.createRange();
    function measure() {
        const walk = document.createTreeWalker(sheet, NodeFilter.SHOW_TEXT);
        const clips = new Map([[page, {boxes: [], transparent: false}]]);
        function chain(el) {
            if (!clips.has(el)) {
                const s = getComputedStyle(el), outer = chain(el.parentElement);
                const boxes = s.overflow === 'visible' ? outer.boxes : [box(el), ...outer.boxes];
                const transparent = outer.transparent || s.opacity === '0';
                const hidden = transparent || s.visibility !== 'visible';
                clips.set(el, {boxes, transparent, hidden});
            }
            return clips.get(el);
        }
        const ink = [], wide = new Set();
        const stats = {root_px: bounds(root), text_rects: 0, hidden_nodes: 0,
                       clipped_x: 0, clipped_y: 0, clipped_clauses: 0, clipped_stamp: 0};
        for (let node; node = walk.nextNode();) {
            if (!node.nodeValue.trim()) continue;
            const el = node.parentElement;
            const cs = chain(el), onStamp = stamp?.contains(node);
            if (cs.hidden) {stats.hidden_nodes++; continue;}
            range.selectNodeContents(node);
            let visible = false;
            for (const r of range.getClientRects()) {
                if (!r.width || !r.height) continue;
                visible = true;
                stats.text_rects++;
                if (!onStamp) ink.push(r);
                const x = cs.boxes.some(b => outsideX(r,b));
                const y = cs.boxes.some(b => outsideY(r,b));
                if (x) {stats.clipped_x++; if (!onStamp) wide.add(el);}
                if (y) stats.clipped_y++;
                if ((x || y) && onStamp) stats.clipped_stamp++;
                if ((x || y) && el.closest('.jt-lc,.jt-corp')) stats.clipped_clauses++;
            }
            if (!visible) stats.hidden_nodes++;
        }
        return {stats, ink, wide};
    }

    const sections = [...root.children];
    const proposed = sections.map(bounds);
    const initial = measure();
    const flex = new Set(), cells = new Set();
    for (const el of initial.wide) {
        const cell = el.closest('th,td');
        if (cell) cells.add(cell);
        for (let p = el; p !== root && p !== sheet; p = p.parentElement) {
            const parent = getComputedStyle(p.parentElement);
            if (parent.display.includes('flex') && parent.flexDirection.startsWith('row'))
                flex.add(p);
        }
    }
    // Limit reflow to the columns that actually lost ink. Keep identifiers atomic.
    for (const p of flex) {
        p.style.flexShrink = '1';
        p.style.minWidth = '0';
        p.style.overflowWrap = 'anywhere';
    }
    for (const cell of cells) cell.style.overflowWrap = 'anywhere';
    const basePt = parseFloat(getComputedStyle(sheet).fontSize)*72/96;
    const gap = getComputedStyle(root).rowGap;
    function fitHeight() {
        const over = root.scrollHeight - root.clientHeight;
        if (over <= 0) return;
        const space = parseFloat(getComputedStyle(root).rowGap);
        if (space > 0) {
            const rows = [...root.children].filter(e => getComputedStyle(e).position !== 'absolute'
                                                         && e.getClientRects().length);
            if (rows.length > 1)
                root.style.rowGap = Math.max(0, space - over/(rows.length-1)) + 'px';
        }
        // CSS zoom performs actual line reflow. Respect the dense style's base-type
        // floor. Anything still clipped is infeasible and recorded below.
        if (root.scrollHeight > root.clientHeight) {
            const zoom = Number(getComputedStyle(root).zoom);
            const required = zoom*root.clientHeight/root.scrollHeight;
            root.style.zoom = Math.max(__BASE_PT__/basePt, required);
        }
    }
    if (initial.stats.clipped_y || flex.size || cells.size) fitHeight();

    // An absolute stamp in a zero-width template anchor resolves percentage
    // widths to zero. Place its rotated border inside its own section, keeping
    // at least half a pixel clear of unrelated text. Search rectangle edges,
    // where the closest free placement must lie, without altering text order.
    function nearestSpace(area, mark, ink) {
        const minX = area.left+eps, maxX = area.right-mark.width-eps;
        const minY = area.top+eps, maxY = area.bottom-mark.height-eps;
        const occupied = ink.filter(r => r.left < area.right && r.right > area.left
                                        && r.top < area.bottom && r.bottom > area.top);
        const xs = new Set([minX, maxX, mark.left]), ys = new Set([minY, maxY, mark.top]);
        for (const r of occupied) {
            xs.add(r.left-mark.width-eps).add(r.right+eps);
            ys.add(r.top-mark.height-eps).add(r.bottom+eps);
        }
        let best = null, distance = Infinity;
        for (const y of ys) if (y >= minY && y <= maxY) {
            for (const x of xs) if (x >= minX && x <= maxX) {
                const dx = x-mark.left, dy = y-mark.top, d = dx*dx + dy*dy;
                if (d >= distance) continue;
                if (occupied.some(r => x+mark.width > r.left-eps && x < r.right+eps &&
                                       y+mark.height > r.top-eps && y < r.bottom+eps)) continue;
                best = [dx,dy];
                distance = d;
            }
        }
        return best;
    }
    let stampPlacement = null;
    if (stamp) {
        let section = stamp;
        while (section.parentElement !== root) section = section.parentElement;
        const frame = stamp.firstElementChild;
        const proposed = bounds(frame);
        stamp.style.minWidth = 'min-content';
        let reserved = 0;
        function find() {
            const a = box(section), b = box(root);
            const area = {left: Math.max(a.left,b.left), top: Math.max(a.top,b.top),
                          right: Math.min(a.right,b.right), bottom: Math.min(a.bottom,b.bottom)};
            return nearestSpace(area, box(frame), measure().ink);
        }
        let shift = find();
        if (!shift) {
            // Reserve a strip in the same section instead of covering cargo.
            reserved = Math.ceil((box(frame).height + 2*eps) / Number(getComputedStyle(root).zoom));
            const padding = parseFloat(getComputedStyle(section).paddingBottom);
            section.style.paddingBottom = (padding + reserved) + 'px';
            fitHeight();
            shift = find();
        }
        if (shift) {
            const zoom = Number(getComputedStyle(root).zoom);
            stamp.style.translate = shift.map(d => d/zoom + 'px').join(' ');
        } else violations.push('stamp_no_space');
        stampPlacement = {requested_px: proposed, realized_px: bounds(frame),
                          reserved_padding_px: reserved};
    }
    const final = stamp || flex.size || cells.size || initial.stats.clipped_y ?
        measure() : initial;
    const realized = final.stats;
    if (stamp) {
        const b = box(stamp.firstElementChild);
        if (final.ink.some(r => r.left < b.right && r.right > b.left &&
                                r.top < b.bottom && r.bottom > b.top))
            violations.push('stamp_overlaps_text');
    }
    if (!realized.text_rects) violations.push('empty_jinja_sheet');
    if (realized.clipped_x) violations.push('clipped_x');
    if (realized.clipped_y) violations.push('clipped_y');
    if (realized.hidden_nodes) violations.push('hidden_text');
    if (original !== sheet.textContent) throw new Error('Jinja reflow changed printable content');
    const writable = bounds(sheet);
    const positions = sections.map((e,i) => ({
        index: i, class_name: e.className, requested_px: proposed[i], realized_px: bounds(e)
    }));
    if (tilted) sheet.style.transform = tilt;
    // Recheck the page with physical scanner tilt restored. Separate design
    // elements (e.g. background tiled watermarks) may bleed into the edges.
    let outside = 0, decoration = 0;
    const frame = box(sheet);
    for (const child of page.children) {
        // A contained, unclipped sheet cannot lose ink at the page boundary.
        if (child === sheet && !realized.clipped_x && !realized.clipped_y &&
            !outsideX(frame,pageBox) && !outsideY(frame,pageBox)) continue;
        const walk = document.createTreeWalker(child, NodeFilter.SHOW_TEXT);
        for (let node; node = walk.nextNode();) {
            if (!node.nodeValue.trim()) continue;
            range.selectNodeContents(node);
            for (const r of range.getClientRects()) {
                if (r.width && r.height && (outsideX(r,pageBox) || outsideY(r,pageBox))) {
                    if (child === sheet) outside++;
                    else decoration++;
                }
            }
        }
    }
    if (outside) violations.push('outside_page');
    return {schema_version: 1, index: 0, width_px: pageBox.width, height_px: pageBox.height,
            requested: {...initial.stats, row_gap: gap, base_pt: basePt},
            constrained: {writable_px: writable, reflowed_flex_items: flex.size,
                          wrapped_table_cells: cells.size, row_gap: getComputedStyle(root).rowGap,
                          zoom: Number(getComputedStyle(root).zoom), stamp: stampPlacement},
            realized: {...realized, sections: positions, tilted_sheet_px: bounds(sheet),
                       outside_page: outside,
                       decorative_bleed: decoration}, violations};
})()
""".replace("__MARKER__", JINJA_MARKER).replace("__BASE_PT__", str(MIN_BASE_PT))
