// What the curation pages share (curate.html, compare.html): building
// elements, keeping the initials' gradients apart, the status line, the
// paper, and the artifact's database, where the author's decisions are kept.
const Bench = (() => {
  function el(tag, attrs = {}, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
    }
    for (const k of kids) if (k) e.append(k);
    return e;
  }

  // a number no other use on the page has had
  let serial = 0;
  const next = () => serial++;
  // each SVG declares id="initial-ink"; on one page they must differ, as the site's filter makes them
  const unique = svg => { const n = next(); return svg.replaceAll('id="initial-ink"', `id="ink-${n}"`).replaceAll("url(#initial-ink)", `url(#ink-${n})`); };

  function status(text, warn = false) { const s = document.getElementById("status"); s.textContent = text; s.classList.toggle("warn", warn); }

  // The paper every root is shown on, chosen in `seg` and remembered; called once the page is built.
  function paper(seg, roots) {
    seg.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      for (const x of seg.children) x.setAttribute("aria-pressed", String(x === b));
      for (const root of roots) if (b.dataset.paper) root.dataset.paper = b.dataset.paper; else delete root.dataset.paper;
      try { localStorage.setItem("paper", b.dataset.paper); } catch {}
    });
    try { const p = localStorage.getItem("paper"); if (p) seg.querySelector(`[data-paper="${p}"]`)?.click(); } catch {}
  }

  // The artifact's database, and whether this reader may write to it. `say`
  // holds the status lines: none (no database in this view), late (not
  // reached after ten seconds), mine and theirs (reached, by the owner or by
  // another reader), unread (it refused). The caller listens with `done`,
  // called on the first answer that is not from the cache, and `failed`.
  async function connect(say) {
    const db = window.claude ? await claude.use("db") : null;
    const user = window.claude ? await claude.use("user") : null;
    const canWrite = !!db && (user ? await user.isOwner() : false);
    if (!db) { status(say.none); return { db, canWrite }; }
    let first = true;
    const timer = setTimeout(() => status(say.late, true), 10000);
    const done = () => { if (first) { first = false; clearTimeout(timer); status(canWrite ? say.mine : say.theirs); } };
    const failed = e => { clearTimeout(timer); status(`${say.unread} (${e.code}).`, true); };
    return { db, canWrite, done, failed };
  }

  return { el, next, unique, status, paper, connect };
})();
