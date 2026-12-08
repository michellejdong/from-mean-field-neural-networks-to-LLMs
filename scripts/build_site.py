"""Build the project website: one artifact, many pages, with a directory.

    python scripts/make_report.py      # refresh report/index.html first
    python scripts/build_site.py       # -> site/index.html + site/figures/*.png

Every page except the directory and the interactive report is rendered from a Markdown file in the repository,
so the site, the GitHub README/docs and the living doc share one source. Math ($$...$$ and $...$) is rendered to
MathML with KaTeX at build time (needs `npm install katex` somewhere on NODE_PATH; see KATEX below).
Routing is by URL hash (#theories, #faq, ...); headings get page-prefixed ids (#theories-11-dynamical-...).
"""
from __future__ import annotations

import html, json, os, re, shutil, subprocess
import markdown

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "site")
KATEX = os.environ.get("KATEX", "katex")

# (id, title in the directory, group, source file or None, one-line description)
PAGES = [
    ("home", "Directory", "Start here", None, "This page: what is where."),
    ("overview", "Project overview", "Start here", "README.md", "The question, the model, the headline results, how to reproduce everything."),
    ("outline", "Outline and next steps", "Start here", "docs/OUTLINE.md", "The whole project as a report outline with sections and subsections, status, and potential next steps."),
    ("report", "Interactive report", "Results", None, "All results as interactive charts: grokking curves, the α–γ slider map, Part A leakage."),
    ("experiments", "Experiments", "Results", "docs/EXPERIMENTS.md", "Every experiment: design, parameters, what was run."),
    ("transformers", "Transformer extension", "Results", "docs/TRANSFORMERS.md", "The same questions in transformers: heads as particles, a tiny standard transformer, in-context learning."),
    ("results-tf", "Transformer results", "Results", "docs/results_transformers.md", "Tables and figures for the three transformer models, regenerated as runs finish."),
    ("results-a", "Part A results", "Results", "docs/results_A.md", "Emergent-misalignment tables: leakage, restore conditions, width, readout-only."),
    ("results-b", "Part B results", "Results", "docs/results_B.md", "Grokking tables: timings, exponents, early warnings, kernel speed."),
    ("results-map", "Grokking map", "Results", "docs/results_map.md", "The boundary γ_min(α) for α = 0.3 to 0.95, and the α = 1 control."),
    ("setup", "Setup and parameters", "Learn the setup", "docs/SETUP.md", "Every parameter of both experiments, with pictures of the setup."),
    ("definitions", "Definitions", "Learn the setup", "docs/DEFINITIONS.md", "Every term in one table: symbol, meaning, range, what 0 and 1 mean."),
    ("faq", "FAQ", "Learn the setup", "docs/FAQ.md", "Answers to every question asked so far, plus the physical dictionary."),
    ("theory", "Theory tutorial", "Theory", "docs/THEORY.md", "The mean-field theory we use, built up step by step, with γ explicit."),
    ("theories", "Mean-field theories compared", "Theory", "docs/MF_THEORIES.md", "Curie–Weiss, signal propagation, Bayesian/NNGP, NTK, Wasserstein flow, μP, DMFT, Langevin: equations, figures, comparison."),
    ("derivations", "Derivations", "Theory", "docs/DERIVATIONS.md", "Step-by-step derivations: particle flow, function-space equation, γ² kernel speed, spillover formula, Fourier solution."),
    ("dictionary", "Mean-field dictionary", "Theory", "docs/MEAN_FIELD.md", "Our network in the language of statistical mechanics: Hamiltonian, dimension, fixed points, RG."),
    ("em-llm", "From the toy to LLMs", "Context", "docs/EM_AND_LLMS.md", "How Part A maps onto emergent misalignment in language models, and the experiment that would test it."),
    ("related", "Related work", "Context", "docs/RELATED_WORK.md", "The closest papers, emergent misalignment, grokking, the mean-field method, recent papers, and the history of the flow."),
    ("references", "References", "Context", "docs/REFERENCES.md", "Every work cited in the project, in one numbered list grouped by topic, with where it is used."),
    ("questions", "Question log", "Project notes", "docs/README.md", "Every question asked during the project and where it is answered."),
    ("plan", "Plan, status and next steps", "Project notes", "docs/PLAN.md", "Where the project stands now, the next steps, and the original one-week plan."),
    ("notebook", "Lab notebook", "Project notes", "CHANGELOG.md", "Every run block, result and correction, in order."),
]
FILE2PAGE = {os.path.normpath(src): pid for pid, _, _, src, _ in PAGES if src}


# ------------------------------------------------------------------ math
def render_math(items):
    """items: list of (tex, display). Returns list of HTML strings (MathML via KaTeX)."""
    js = ("const k=require(%s);const items=JSON.parse(require('fs').readFileSync(0,'utf8'));"
          "process.stdout.write(JSON.stringify(items.map(([t,d])=>{try{return k.renderToString(t,{displayMode:d,"
          "output:'mathml',throwOnError:false,strict:false})}catch(e){return '<code>'+t+'</code>'}})));") % json.dumps(KATEX)
    r = subprocess.run(["node", "-e", js], input=json.dumps(items), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def slugify_for(prefix):
    def slug(value, sep):
        v = re.sub(r"[^\w\s-]", "", value, flags=re.U).strip().lower()
        v = re.sub(r"[^a-z0-9]+", "-", v.encode("ascii", "ignore").decode()).strip("-")
        return f"{prefix}-{v or 'section'}"[:80].rstrip("-")
    return slug


def md_to_html(pid, src):
    path = os.path.join(ROOT, src)
    text = open(path, encoding="utf-8").read()
    math = []

    def keep(m, display):
        math.append((m.group(1).strip(), display)); return f"@@MATH{len(math) - 1}@@"
    # protect fenced code from math extraction
    fences = []
    text = re.sub(r"```.*?```|`[^`\n]+`", lambda m: (fences.append(m.group(0)), f"@@FENCE{len(fences) - 1}@@")[1], text, flags=re.S)
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(m, True), text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\$)([^$\n]+?)\$", lambda m: keep(m, False), text)
    text = re.sub(r"@@FENCE(\d+)@@", lambda m: fences[int(m.group(1))], text)
    lines, prev = [], ""
    for ln in text.split("\n"):
        if re.match(r"\s{0,3}([-*]|\d+\.)\s", ln) and prev.strip() and not re.match(r"\s*([-*]|\d+\.)\s", prev) \
                and not prev.lstrip().startswith("|"):
            lines.append("")
        lines.append(ln); prev = ln
    text = "\n".join(lines)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                           extension_configs={"toc": {"slugify": slugify_for(pid)}})
    body = md.convert(text)
    if math:
        rendered = render_math(math)
        body = re.sub(r"@@MATH(\d+)@@", lambda m: (f'<span class="eqcard">{rendered[int(m.group(1))]}</span>'
                                                  if math[int(m.group(1))][1] else rendered[int(m.group(1))]), body)
        body = re.sub(r"<p>\s*(<span class=\"eqcard\">.*?</span>)\s*</p>", r"\1", body, flags=re.S)
    base = os.path.dirname(src)
    figs = set()

    def fix_src(m):
        p = os.path.normpath(os.path.join(base, m.group(1)))
        if p.startswith("figures" + os.sep):
            figs.add(os.path.basename(p)); return f'src="figures/{os.path.basename(p)}" loading="lazy"'
        return m.group(0)
    body = re.sub(r'src="([^"#:]+\.(?:png|jpg|svg))"', fix_src, body)

    def fix_href(m):
        target = m.group(1)
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            return m.group(0)
        p, _, frag = target.partition("#")
        norm = os.path.normpath(os.path.join(base, p))
        if norm == os.path.normpath("docs/DEFINITIONS.md") and frag.startswith("def-"):
            return f'href="#{frag}" class="term" data-def="{frag}"'
        if norm.startswith("reproductions/"):
            return f'href="https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/main/{html.escape(norm)}"'
        if norm.startswith("results/B_map/"):
            kind = "tree" if p.endswith("/") else "blob"
            return f'href="https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/{kind}/main/{html.escape(norm)}"'
        if norm in FILE2PAGE:
            page = FILE2PAGE[norm]
            return f'href="#{slugify_for(page)(frag, "-") if frag else page}"'
        if norm.startswith("figures" + os.sep):
            figs.add(os.path.basename(norm)); return f'href="figures/{os.path.basename(norm)}"'
        return f'href="#{pid}" title="{html.escape(norm)} (in the repository)"'
    body = re.sub(r'href="([^"]+)"', fix_href, body)
    body = body.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
    heads = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body)
    return body, heads, figs


# ------------------------------------------------------------------ report
def report_parts():
    s = open(os.path.join(ROOT, "report", "index.html"), encoding="utf-8").read()
    css = re.search(r"<style>(.*?)</style>", s, re.S).group(1)
    main = re.search(r"<main>(.*?)</main>", s, re.S).group(1)
    script = re.search(r"<script>(.*?)</script>\s*</body>", s, re.S).group(1)
    css = css.replace("\nmain {", "\n.report-page {")
    script = re.sub(r"\ndrawAll\(\);\n", "\n", script, count=1)        # drawn when the page is shown
    script = script.replace('document.querySelector("main")', 'document.querySelector(".report-page")')
    script = script.replace("new MutationObserver(drawAll)", "new MutationObserver(() => { if (!document.querySelector('.report-page').hidden) drawAll(); })")
    script = script.replace("addEventListener(\"change\", drawAll)", "addEventListener(\"change\", () => { if (!document.querySelector('.report-page').hidden) drawAll(); })")
    # page-prefix the report's heading ids so they cannot collide with page names (e.g. #setup)
    main = re.sub(r'(<h2 id=")([^"]+)(")', r"\1report-\2\3", main)
    main = re.sub(r'aria-labelledby="([^"]+)"', r'aria-labelledby="report-\1"', main)
    heads = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', main)
    return css, main, script, heads


# ------------------------------------------------------------------ page shell
SITE_CSS = r"""
[hidden] { display: none !important; }
html, body { background: var(--bg); }
.layout { display: grid; grid-template-columns: 280px minmax(0, 1fr); min-height: 100vh; }
nav.side { position: sticky; top: 0; align-self: start; height: 100vh; overflow-y: auto; border-right: 1px solid var(--rule);
  background: var(--surface); padding: 18px 14px 40px; font-size: 0.9rem; }
nav.side .brand { font-family: var(--display); font-weight: 600; font-size: 1.05rem; line-height: 1.25; margin: 2px 6px 14px; }
nav.side .brand a { color: var(--ink); text-decoration: none; }
nav.side h4 { font-size: 0.72rem; letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); margin: 16px 6px 4px; font-weight: 600; }
nav.side a.pg { display: block; color: var(--ink); text-decoration: none; padding: 5px 8px; border-radius: 6px; }
nav.side a.pg:hover { background: var(--bg); }
nav.side a.pg[aria-current="page"] { background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent); font-weight: 600; }
nav.side ul.toc { list-style: none; margin: 2px 0 6px 10px; padding: 0 0 0 8px; border-left: 2px solid var(--rule); }
nav.side ul.toc a { display: block; color: var(--ink-2); text-decoration: none; padding: 3px 6px; font-size: 0.82rem; line-height: 1.3; }
nav.side ul.toc a:hover { color: var(--ink); }
.topbar { display: none; }
#content { min-width: 0; }
article.doc { max-width: 980px; margin: 0 auto; padding: 32px 28px 80px; }
article.doc h1 { font-family: var(--display); font-weight: 600; font-size: clamp(1.7rem, 3.4vw, 2.3rem); line-height: 1.18; margin: 0 0 16px; text-wrap: balance; }
article.doc h2 { margin: 34px 0 8px; padding-top: 10px; border-top: 1px solid var(--rule); }
article.doc h3 { margin: 22px 0 6px; font-size: 1.05rem; }
article.doc p, article.doc li { max-width: 78ch; }
article.doc ul, article.doc ol { padding-left: 1.4em; }
article.doc li { margin: 3px 0; }
article.doc img { max-width: 100%; height: auto; display: block; margin: 14px 0 6px; border: 1px solid var(--rule); border-radius: 8px; background: #fff; }
article.doc .tablewrap { margin: 12px 0 16px; background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; }
article.doc table td, article.doc table th { vertical-align: top; }
article.doc pre { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; overflow-x: auto; font-size: 0.85rem; }
article.doc a { color: var(--accent); }
.katex-display { display: block; overflow-x: auto; overflow-y: hidden; margin: 12px 0; padding: 4px 0; }
math { font-size: 1.08em; }
math[display="block"] { margin: 0; }
.report-page { padding-top: 32px; }
.dir-hero p { color: var(--ink-2); max-width: 72ch; }
img.hero-img { width: 100%; height: auto; border: 1px solid var(--rule); border-radius: 10px; background: #fff; margin: 6px 0 18px; }
.dir-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; margin: 10px 0 8px; }
.dir-card { display: block; background: var(--surface); border: 1px solid var(--rule); border-radius: 10px; padding: 14px 16px;
  text-decoration: none; color: var(--ink); }
.dir-card:hover { border-color: var(--accent); }
.dir-card b { display: block; margin-bottom: 4px; }
.dir-card span { color: var(--ink-2); font-size: 0.88rem; }
.keyfind { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin: 10px 0 18px; }
.keyfind div { border-left: 3px solid var(--accent); padding: 4px 0 4px 12px; font-size: 0.93rem; color: var(--ink-2); }
.keyfind b { color: var(--ink); display: block; }
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  nav.side { position: fixed; inset: 0 auto 0 0; width: 300px; z-index: 20; transform: translateX(-105%); transition: transform .2s; box-shadow: 0 0 30px rgba(0,0,0,.2); }
  body.nav-open nav.side { transform: none; }
  .topbar { display: flex; position: sticky; top: 0; z-index: 10; align-items: center; gap: 10px; padding: 10px 14px;
    background: var(--surface); border-bottom: 1px solid var(--rule); }
  .topbar button { font: inherit; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); border-radius: 8px; padding: 6px 12px; }
  article.doc { padding: 22px 16px 60px; }
}


/* ---------- reading comfort ---------- */
html, body { font-size: 17px; }
article.doc { max-width: 960px; padding: 44px 40px 110px; line-height: 1.75; }
article.doc p { margin: 0 0 1.15em; max-width: 72ch; }
article.doc li { margin: 7px 0; max-width: 72ch; }
article.doc ul, article.doc ol { margin: 0 0 1.2em; }
article.doc h1 { margin-bottom: 26px; }
article.doc h2 { margin: 64px 0 16px; padding-top: 22px; font-size: 1.55rem; }
article.doc h3 { margin: 38px 0 12px; font-size: 1.12rem; }
article.doc p > strong:first-child { color: var(--ink); }
article.doc .tablewrap { margin: 22px 0 28px; }
article.doc table { font-size: 0.9rem; line-height: 1.55; }
article.doc th, article.doc td { padding: 11px 14px; }
article.doc tbody tr:nth-child(even) td { background: color-mix(in srgb, var(--bg) 60%, transparent); }
article.doc img { margin: 28px 0 10px; }
article.doc pre { margin: 18px 0 24px; line-height: 1.6; }
.eqcard { display: block; margin: 20px 0 26px; padding: 16px 20px; background: var(--surface); border: 1px solid var(--rule);
  border-radius: 10px; overflow-x: auto; overflow-y: hidden; }
.eqcard math { font-size: 1.12em; }
.report-page { gap: 40px; }
.report-page section { padding: 30px 30px 24px; line-height: 1.7; }
.report-page .howto { margin: 12px 0 26px; line-height: 1.65; }
/* ---------- clickable definitions ---------- */
article.doc a.term, a.term, span.term { color: inherit; text-decoration: underline dotted color-mix(in srgb, var(--accent) 70%, transparent); text-decoration-thickness: 1.5px; text-underline-offset: 3px; cursor: help; }
article.doc a.term:hover, a.term:hover, span.term:hover { color: var(--accent); }
#defcard { position: absolute; z-index: 50; max-width: 380px; background: var(--surface); color: var(--ink); border: 1px solid var(--rule);
  border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,.16); padding: 16px 18px 14px; font-size: 0.92rem; line-height: 1.55; }
#defcard h5 { margin: 0 0 6px; font-size: 1rem; font-family: var(--display); }
#defcard .sym { font-family: var(--mono); font-size: 0.82rem; color: var(--ink-2); margin: 0 0 8px; }
#defcard .val { color: var(--ink-2); font-size: 0.85rem; margin-top: 8px; }
#defcard .more { display: inline-block; margin-top: 10px; font-size: 0.85rem; color: var(--accent); }
#defcard button.x { position: absolute; top: 8px; right: 10px; border: 0; background: none; font-size: 1.1rem; color: var(--ink-2); cursor: pointer; }
"""

ROUTER = r"""
(function () {
  const pages = Array.from(document.querySelectorAll("[data-page]"));
  const ids = new Set(pages.map(p => p.dataset.page));
  const links = Array.from(document.querySelectorAll("nav.side a.pg"));
  let reportDrawn = false;
  function show(hash, scrollToId) {
    let pid = hash || "home", anchor = null;
    if (!ids.has(pid)) {
      const el = document.getElementById(pid);
      const host = el && el.closest("[data-page]");
      if (host) { anchor = el; pid = host.dataset.page; } else { pid = "home"; }
    }
    pages.forEach(p => { p.hidden = p.dataset.page !== pid; });
    links.forEach(a => { const on = a.getAttribute("href") === "#" + pid; a.setAttribute("aria-current", on ? "page" : "false");
      const toc = a.nextElementSibling; if (toc && toc.classList.contains("toc")) toc.hidden = !on; });
    document.title = (pid === "home" ? "" : (document.querySelector('[data-page="' + pid + '"]').dataset.title + " · ")) + SITE_TITLE;
    if (pid === "report" && typeof drawAll === "function") { try { drawAll(); reportDrawn = true; } catch (e) { console.error(e); } }
    document.body.classList.remove("nav-open");
    if (anchor) anchor.scrollIntoView({block: "start"}); else window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  window.addEventListener("resize", () => { if (!document.querySelector('[data-page="report"]').hidden && typeof drawAll === "function") drawAll(); });
  const btn = document.getElementById("navbtn");
  if (btn) btn.addEventListener("click", () => document.body.classList.toggle("nav-open"));
  show(location.hash.slice(1));
})();

// ---------- clickable definitions ----------
(function () {
  const G = GLOSSARY, card = document.createElement("div"); card.id = "defcard"; card.hidden = true; card.setAttribute("role", "dialog");
  document.body.appendChild(card);
  const esc = t => String(t).replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
  const plain = t => esc(t).replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").replace(/`([^`]+)`/g, "<code>$1</code>").replace(/<a id=&quot;[^&]*&quot;><\/a>/g, "");
  function open(id, anchor) {
    const d = G[id]; if (!d) return;
    card.innerHTML = `<button class="x" aria-label="Close">×</button><h5>${esc(d.term)}</h5>` + (d.symbol ? `<div class="sym">${plain(d.symbol)}</div>` : "") +
      `<div>${plain(d.definition)}</div>` + (d.values ? `<div class="val">${plain(d.values)}</div>` : "") + `<a class="more" href="#${id}">Open in Definitions →</a>`;
    card.hidden = false;
    const r = anchor.getBoundingClientRect(), w = Math.min(380, window.innerWidth - 24);
    card.style.left = Math.max(12, Math.min(window.scrollX + r.left, window.scrollX + window.innerWidth - w - 12)) + "px";
    card.style.top = (window.scrollY + r.bottom + 8) + "px";
    card.querySelector("button.x").onclick = () => { card.hidden = true; };
    card.querySelector("a.more").onclick = () => { card.hidden = true; };
  }
  document.addEventListener("click", ev => {
    const t = ev.target.closest(".term");
    if (t) { ev.preventDefault(); open(t.dataset.def, t); return; }
    if (!card.contains(ev.target)) card.hidden = true;
  });
  document.addEventListener("keydown", ev => { if (ev.key === "Escape") card.hidden = true; });
  // HTML pages (report, directory): link the first mention of each term per section at run time
  const pairs = []; for (const id in G) for (const a of G[id].aliases) if (a) pairs.push([a, id]);
  pairs.sort((x, y) => y[0].length - x[0].length);
  const byA = new Map(pairs.map(([a, id]) => [a.toLowerCase(), id]));
  const rx = new RegExp("(?<![\\w-])(" + pairs.map(p => p[0].replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")(s|es)?(?![\\w-])", "gi");
  window.linkTerms = function (root) {
    root.querySelectorAll("section, .dir-hero, .keyfind").forEach(sec => {
      const seen = new Set();
      sec.querySelectorAll(".term").forEach(t => seen.add(t.dataset.def));
      const walker = document.createTreeWalker(sec, NodeFilter.SHOW_TEXT, {acceptNode: n =>
        n.parentElement.closest("a, button, code, svg, h1, h2, h3, h4, .term, .tip, .eq, .controls, .legend, .mapctl, figure, script, style, td.m") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT});
      const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
      for (const node of nodes) {
        const txt = node.nodeValue; rx.lastIndex = 0; let m, last = 0, frag = null;
        while ((m = rx.exec(txt))) {
          const id = byA.get(m[1].toLowerCase()); if (!id || seen.has(id)) continue;
          seen.add(id); frag = frag || document.createDocumentFragment();
          frag.appendChild(document.createTextNode(txt.slice(last, m.index)));
          const sp = document.createElement("span"); sp.className = "term"; sp.dataset.def = id; sp.tabIndex = 0; sp.textContent = m[0];
          frag.appendChild(sp); last = m.index + m[0].length;
        }
        if (frag) { frag.appendChild(document.createTextNode(txt.slice(last))); node.parentNode.replaceChild(frag, node); }
      }
    });
  };
  linkTerms(document.querySelector('[data-page="home"]'));
  const rp = document.querySelector('[data-page="report"]');
  const relink = () => { if (!rp.hidden) linkTerms(rp); };
  window.addEventListener("hashchange", () => setTimeout(relink, 50)); setTimeout(relink, 50);
})();
"""


def build():
    css, rmain, rscript, rheads = report_parts()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    bodies, tocs, figs = {}, {}, set()
    for pid, title, group, src, desc in PAGES:
        if src:
            b, h, f = md_to_html(pid, src)
            bodies[pid], tocs[pid] = b, h; figs |= f
    tocs["report"] = rheads
    groups = []
    for pid, title, group, src, desc in PAGES:
        if not groups or groups[-1][0] != group:
            groups.append((group, []))
        groups[-1][1].append((pid, title, desc))
    # sidebar
    nav = ['<div class="brand"><a href="#home">Mean-field theory of neural networks for AI safety</a></div>']
    for g, items in groups:
        nav.append(f"<h4>{html.escape(g)}</h4>")
        for pid, title, _ in items:
            nav.append(f'<a class="pg" href="#{pid}">{html.escape(title)}</a>')
            if tocs.get(pid):
                nav.append('<ul class="toc" hidden>' + "".join(
                    f'<li><a href="#{i}">{re.sub("<[^>]+>", "", t)}</a></li>' for i, t in tocs[pid]) + "</ul>")
    # directory page
    d = ['<article class="doc" data-page="home" data-title="Directory">',
         '<div class="dir-hero"><h1>Mean-field theory of neural networks for AI safety</h1>',
         "<p>A Fields final project (Perimeter Institute, Nov 25 – Dec 1, 2026). A wide two-layer network is treated as a gas "
         "of interacting particles (its neurons), with one dial γ that sets how much the neurons move. We use it to ask two "
         "safety questions: when does fine-tuning on one narrow task change behaviour everywhere (emergent misalignment, Part A), "
         "and can we see a sudden jump in generalization coming (grokking, Part B)?</p></div>",
         '<div class="keyfind">',
         "<div><b>Lazy theory is exact</b>In the lazy limit, the spread of a narrow fine-tune is kernel regression of its error: predicted to within 1%.</div>",
         "<div><b>Feature learning keeps it local</b>With γ ≥ 0.3, leakage is 0.2–0.7 of the kernel prediction and falls with domain distance.</div>",
         "<div><b>Readout-only spreads everywhere</b>Training only the last layer flips every domain while keeping skills, exactly as its kernel predicts.</div>",
         "<div><b>A grokking boundary</b>Grokking time ∝ γ^(−ν); below γ_min(α) it does not happen. The Fourier IPR warns early, with false alarms near the boundary.</div>",
         "</div>", '<img class="hero-img" src="figures/project_map.png" alt="The project on one page" loading="lazy">']
    figs.add("project_map.png")
    for g, items in groups:
        d.append(f"<h2>{html.escape(g)}</h2><div class='dir-grid'>")
        for pid, title, desc in items:
            if pid == "home":
                continue
            d.append(f'<a class="dir-card" href="#{pid}"><b>{html.escape(title)}</b><span>{html.escape(desc)}</span></a>')
        d.append("</div>")
    d.append("<h2>Elsewhere</h2><p>The same material lives in the project's living doc and in the GitHub-ready repository "
             "(<code>mf-safety</code>): code, every run's data, figures, the notebook <code>notebooks/analysis.ipynb</code>, "
             "and these pages as Markdown in <code>docs/</code>.</p></article>")
    arts = ["\n".join(d), f'<div class="report-page" data-page="report" data-title="Interactive report" hidden>{rmain}</div>']
    for pid, title, group, src, desc in PAGES:
        if src:
            arts.append(f'<article class="doc" data-page="{pid}" data-title="{html.escape(title)}" hidden>{bodies[pid]}</article>')
    site_title = "Mean-Field Theory for AI Safety"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{site_title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap" rel="stylesheet">
<style>{css}{SITE_CSS}</style>
</head>
<body>
<div class="topbar"><button id="navbtn" aria-label="Open the directory">☰ Contents</button><b>{site_title}</b></div>
<div class="layout">
<nav class="side" aria-label="Directory">{"".join(nav)}</nav>
<div id="content">
{"".join(arts)}
</div>
</div>
<script>
{rscript}
</script>
<script>const SITE_TITLE = {json.dumps(site_title)};
const GLOSSARY = {json.dumps(json.load(open(os.path.join(ROOT, "results", "glossary.json"), encoding="utf-8")), ensure_ascii=False)};
{ROUTER}</script>
</body>
</html>"""
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    for f in sorted(figs):
        shutil.copy(os.path.join(ROOT, "figures", f), os.path.join(OUT, "figures", f))
    for f in os.listdir(os.path.join(OUT, "figures")):
        if f not in figs:
            os.remove(os.path.join(OUT, "figures", f))
    print(f"wrote site/index.html ({os.path.getsize(os.path.join(OUT, 'index.html')) // 1024} KB), {len(figs)} figures:",
          ", ".join(sorted(figs)))


if __name__ == "__main__":
    build()
