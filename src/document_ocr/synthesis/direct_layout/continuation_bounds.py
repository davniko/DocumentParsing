"""Printable sheet limits and a read-only Chromium observation for continuations.

Keep this module dependency free. The compiler and Paddle worker use different
interpreters. All recorded rectangles are [left, top, right, bottom] fractions
of the physical CSS page. Text ranges measure line boxes, not glyph outlines.
"""

from __future__ import annotations

CONTINUATION_MARKER = 'data-cont-fit="v1"'

# Retain the established minimum clearance from the sheet edges. Both are
# fractions, applied to the relevant physical axis.
SIDE_AND_TOP_CLEARANCE = 0.014
BOTTOM_CLEARANCE = 0.018

CONTINUATION_FIT_JS = r"""
(async () => {
    await document.fonts.ready;
    const pages = Array.from(document.querySelectorAll(".page"));
    const frames = document.querySelectorAll('[data-cont-fit="v1"]');
    if (pages.length < 2 || frames.length !== pages.length - 1) {
        throw new Error("Missing or duplicate continuation frame");
    }
    return pages.slice(1).map((page, i) => {
        const index = i + 1;
        const frame = frames[i];
        if (frame.closest(".page") !== page) throw new Error("Continuation page order mismatch");
        const sheet = page.getBoundingClientRect();
        const bounds = frame.parentElement.getBoundingClientRect();
        const rect = frame.getBoundingClientRect();
        const bodies = frame.querySelectorAll(
            ":scope > :is(.cont-body,.legal-two-col,.cont-legal)"
        );
        const footers = frame.querySelectorAll(":scope > :is(.cont-signature,.cont-footer)");
        if (bodies.length !== 1 || footers.length > 1 || !sheet.width || !sheet.height) {
            throw new Error("Malformed continuation layout");
        }
        const body = bodies[0].getBoundingClientRect();
        const footer = footers[0]?.getBoundingClientRect();
        const edges = r => [
            (r.left - sheet.left) / sheet.width, (r.top - sheet.top) / sheet.height,
            (r.right - sheet.left) / sheet.width, (r.bottom - sheet.top) / sheet.height,
        ];
        const requested = frame.dataset.inkEdges.split(" ").map(Number);
        const constrained = frame.dataset.preferredEdges.split(" ").map(Number);
        if ([requested, constrained].some(a => a.length !== 4 || !a.every(Number.isFinite)
            || a[0] < 0 || a[1] < 0 || a[0] >= a[2] || a[1] >= a[3] || a[2] > 1 || a[3] > 1)) {
            throw new Error("Invalid continuation frame proposal");
        }
        // Blink rounds independently positioned edges to layout units. Allow a
        // half CSS pixel at each boundary, not a fractional page-height slack.
        const outside = (a, b) => a.left < b.left - 0.5 || a.right > b.right + 0.5
            || a.top < b.top - 0.5 || a.bottom > b.bottom + 0.5;
        const violations = [];
        if (outside(rect, bounds)) violations.push("frame_outside_printable_sheet");
        if (outside(body, rect)) violations.push("body_outside_frame");
        if (footer && outside(footer, rect)) violations.push("footer_outside_frame");
        if (footer && body.bottom > footer.top + 0.5) violations.push("body_footer_overlap");
        const walker = document.createTreeWalker(frame, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        // A line box can overhang the preferred top when a paragraph breaks
        // across columns. Record it separately from a hard printable violation.
        let text_nodes = 0, outside_nodes = 0, frame_overhang_nodes = 0;
        while (walker.nextNode()) {
            const node = walker.currentNode;
            if (!node.data.trim() || node.parentElement.tagName === "STYLE") continue;
            range.selectNodeContents(node);
            const box = range.getBoundingClientRect();
            if (outside(box, rect)) frame_overhang_nodes++;
            if (!box.width || !box.height || outside(box, bounds)) outside_nodes++;
            text_nodes++;
        }
        if (!text_nodes) violations.push("empty_continuation");
        if (outside_nodes) violations.push("text_outside_printable_sheet_or_hidden");
        const realized = edges(rect);
        return {
            schema_version: 1, index, width_px: sheet.width, height_px: sheet.height,
            requested, constrained, realized, body: edges(body),
            footer: footer ? edges(footer) : null,
            signature: footers[0]?.classList.contains("cont-signature") ?? false,
            displacement: realized.map((v, k) => v - requested[k]),
            text_nodes, outside_nodes, frame_overhang_nodes, violations,
        };
    });
})()
"""
