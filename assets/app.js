/* HPC Mastery – front-end application.
 * Every feature is wrapped so that one failure never breaks the rest of the page. */
(function () {
  "use strict";
  const ROOT = document.body.dataset.root || "";
  const PAGE = document.body.dataset.page || "";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const safe = (name, fn) => { try { fn(); } catch (e) { console.error("[CM] " + name + " failed:", e); } };
  const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  window.CMEscape = escapeHtml;

  /* ------------------------------------------------------------ storage */
  const KEY = "hpc-progress-v1";
  let memStore = null;
  const Store = {
    load() { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return memStore || {}; } },
    save(d) { try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) { memStore = d; } },
    update(fn) { const d = data(); fn(d); this.save(d); return d; },
  };
  function data() {
    const d = Store.load();
    d.quiz = d.quiz || {}; d.done = d.done || {}; d.review = d.review || []; d.code = d.code || {}; d.ex = d.ex || {};
    return d;
  }

  let toastTimer;
  function toast(msg) {
    const t = $("#toast"); if (!t) return;
    t.textContent = msg; t.hidden = false; t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.classList.remove("show"); setTimeout(() => (t.hidden = true), 300); }, 2200);
  }
  window.CMToast = toast;

  /* ------------------------------------------------------------ chrome */
  safe("theme", () => {
    $("#theme-btn").addEventListener("click", () => {
      const cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = cur;
      try { localStorage.setItem("hpc-theme", cur); } catch (e) {}
      document.dispatchEvent(new Event("cu-theme"));
    });
  });
  safe("menu", () => {
    const sb = $("#sidebar");
    $("#menu-btn").addEventListener("click", () => sb.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (sb.classList.contains("open") && !sb.contains(e.target) && e.target.id !== "menu-btn") sb.classList.remove("open");
    });
  });
  safe("readbar", () => {
    const bar = $("#readbar");
    const upd = () => { const h = document.documentElement.scrollHeight - innerHeight; bar.style.width = (h > 0 ? (scrollY / h) * 100 : 0) + "%"; };
    addEventListener("scroll", upd, { passive: true }); upd();
  });

  /* ------------------------------------------------------------ compiler service
   * Programs are compiled with gcc (-fopenmp) and executed by Compiler Explorer (godbolt.org).
   * A program that includes <mpi.h> gets bmpi, the course's MPI implementation, inlined: it forks the program
   * into N processes (from a comment "// mpirun -np N") that exchange messages through shared memory. */
  const BASE_FLAGS = ["-O2", "-std=gnu17", "-fopenmp", "-pthread", "-Wall"];
  const GCC_IDS = ["cg141", "cg132", "cg122"];   // tried in order
  const lines = (arr) => (arr || []).map((x) => x.text).join("\n");
  const stripAnsi = (t) => (t || "").replace(/\x1b\[[0-9;]*m/g, "");
  let BMPI = null;
  async function bmpiHeader() {
    if (BMPI) return BMPI;
    const r = await fetch(ROOT + "assets/bmpi/mpi.h", { cache: "no-cache" });
    BMPI = await r.text();
    return BMPI;
  }
  const MPI_INC = /^[ \t]*#[ \t]*include[ \t]*[<"]mpi\.h[>"][^\n]*$/m;
  function nprocs(src) {
    const m = /^\s*\/\/\s*mpirun\s+-n(?:p)?\s+(\d+)/m.exec(src || "");
    return m ? Math.max(1, Math.min(16, +m[1])) : 4;
  }
  async function prepare(src) {
    if (!MPI_INC.test(src)) return { src, np: 0 };
    const h = await bmpiHeader(), np = nprocs(src);
    const body = src.replace(new RegExp(MPI_INC.source, "gm"), "");
    return { src: `#define BMPI_NP ${np}\n#line 1 "mpi.h"\n${h}\n#line 1 "program.c"\n${body}`, np };
  }

  async function fetchJSON(url, body, timeoutMs) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { method: "POST", signal: ctl.signal,
        headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error("HTTP " + r.status);
      return await r.json();
    } finally { clearTimeout(t); }
  }
  async function godbolt(id, src, flags, stdin, timeoutMs, wantAsm) {
    return fetchJSON(`https://godbolt.org/api/compiler/${id}/compile`, {
      source: src, lang: "c", allowStoreCodeDebug: false, bypassCache: wantAsm ? 0 : 2,   /* re-run, don't replay cached output */
      options: { userArguments: flags.join(" "), executeParameters: { args: [], stdin: stdin || "" },
        compilerOptions: { executorRequest: !wantAsm, skipAsm: !wantAsm, overrides: [] },
        filters: wantAsm ? { execute: false, binary: false, labels: true, directives: true, commentOnly: true, demangle: true, intel: true }
                         : { execute: true, binary: false }, tools: [], libraries: [] },
    }, timeoutMs);
  }
  // A program may ask for extra flags with a comment such as  // gcc-flags: -O3 -march=native
  const SAFE_FLAG = /^(-O[0-3s]|-Ofast|-march=native|-mavx2|-mavx512f|-mfma|-ffast-math|-fno-tree-vectorize|-fopt-info-vec(-missed|-all)?|-fsanitize=(thread|address|undefined)|-g|-D[A-Za-z_]\w*(=[\w.]+)?|-lm|-funroll-loops|-fno-openmp|-Wextra|-lmvec)$/;
  function srcFlags(src) {
    const m = /^\s*\/\/\s*gcc-flags:\s*(.+)$/m.exec(src || "");
    return m ? m[1].trim().split(/\s+/).filter((f) => SAFE_FLAG.test(f)) : [];
  }
  const CRun = {
    id: 0,
    async run(src0, { stdin = "", extra = [], timeoutMs = 90000 } = {}) {
      const { src, np } = await prepare(src0);
      const flags = BASE_FLAGS.concat(extra, srcFlags(src0), ["-lm"]);
      let lastErr;
      for (let k = 0; k < GCC_IDS.length; k++) {
        const id = GCC_IDS[(this.id + k) % GCC_IDS.length];
        try {
          const j = await godbolt(id, src, flags, stdin, timeoutMs, false);
          if (j.code === -1 && /Unknown compiler|not found/i.test(lines(j.stderr))) throw new Error("compiler unavailable");
          this.id = (this.id + k) % GCC_IDS.length;
          const b = j.buildResult || {};
          const diag = stripAnsi([lines(b.stdout), lines(b.stderr)].filter(Boolean).join("\n"));
          const backend = "gcc " + id.replace(/^cg(\d\d)(\d)$/, "$1.$2") + " -fopenmp on Compiler Explorer (shared runner: timings are noisy)" +
                          (np ? ` · MPI: ${np} process${np > 1 ? "es" : ""} (bmpi)` : "");
          if (!j.didExecute) {
            const why = stripAnsi(lines(j.stderr) || lines(j.stdout));
            if (b.code === 0 && !/error/.test(diag)) {
              return { compiled: true, diag, out: "", err: why || "The program was compiled but could not be executed (the runners may be busy; try again).", code: -1, backend };
            }
            return { compiled: false, diag: diag || why || "Compilation failed.", backend };
          }
          return { compiled: true, diag, out: stripAnsi(lines(j.stdout)), err: stripAnsi(lines(j.stderr)), code: j.code,
                   timedOut: !!j.timedOut, backend };
        } catch (e) { lastErr = e; }
      }
      throw lastErr || new Error("Compiler Explorer is not reachable");
    },
    async asm(src0) {
      const { src } = await prepare(src0);
      const id = GCC_IDS[this.id];
      const j = await godbolt(id, src, BASE_FLAGS.concat(srcFlags(src0)), "", 60000, true);
      const asm = lines(j.asm);
      if (!asm.trim()) return stripAnsi(lines((j.buildResult || j).stderr) || lines(j.stderr) || "(no assembly produced)");
      return asm;
    },
  };
  window.CMRun = CRun;

  /* ------------------------------------------------------------ output rendering */
  function renderResult(outEl, r, ms) {
    let h = "";
    const diag = (r.diag || "").trim();
    if (!r.compiled) {
      outEl.className = "output err";
      h += `<div class="o-sec o-cerr"><div class="o-title">✗ Compilation failed</div><pre>${escapeHtml(diag)}</pre></div>`;
    } else {
      const crashed = r.code !== 0 || /ERROR: AddressSanitizer|runtime error:|LeakSanitizer/.test(r.err || "");
      outEl.className = "output " + (crashed ? "warnout" : "ok");
      if (diag) h += `<div class="o-sec o-warn"><div class="o-title">⚠ Compiler warnings</div><pre>${escapeHtml(diag)}</pre></div>`;
      h += `<div class="o-sec"><pre class="o-out">${r.out ? escapeHtml(r.out) : '<span class="muted">(no output)</span>'}</pre></div>`;
      if ((r.err || "").trim()) h += `<div class="o-sec o-stderr"><div class="o-title">stderr</div><pre>${escapeHtml(r.err)}</pre></div>`;
      let code = r.code;
      let note = "";
      if (r.timedOut) note = " (time limit exceeded: infinite loop?)";
      else if (code === 139 || code === -11) note = " (segmentation fault)";
      else if (code === 134 || code === -6) note = " (aborted)";
      else if (code === 136 || code === -8) note = " (floating-point exception)";
      h += `<div class="o-foot"><span class="exit ${code === 0 ? "good" : "bad"}">exit code ${code}${note}</span>` +
           `<span class="timing">${escapeHtml(r.backend || "")} · ${ms} ms</span></div>`;
    }
    outEl.innerHTML = h;
  }

  /* ------------------------------------------------------------ code blocks */
  function setupCode(block, idx) {
    const raw = $("textarea.raw", block);
    if (!raw) return;
    const original = raw.value;
    const actions = $(".code-actions", block);
    const pre = $("pre", block);
    const mode = block.dataset.mode || "";
    const btn = (label, cls, title) => {
      const b = document.createElement("button");
      b.className = "cbtn " + (cls || ""); b.textContent = label; if (title) b.title = title;
      actions.appendChild(b); return b;
    };
    let editor = null;
    const copyBtn = btn("Copy", "", "Copy code");
    copyBtn.addEventListener("click", async () => {
      const text = editor ? editor.value : original;
      try { await navigator.clipboard.writeText(text); toast("Copied ✓"); }
      catch (e) { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); toast("Copied ✓"); }
    });
    if (!block.classList.contains("runnable")) return;

    const storeKey = PAGE === "playground" ? "playground" : location.pathname.split("/").pop() + "#" + idx;
    const editBtn = btn("✎ Edit", "", "Edit this code");
    const resetBtn = btn("↺ Reset", "", "Restore the original code"); resetBtn.hidden = true;
    const isMpi = () => MPI_INC.test(editor ? editor.value : original);
    const ptxBtn = btn("Assembly", "", "Show the x86-64 assembly gcc generates (useful to check vectorisation)");
    if (isMpi()) ptxBtn.hidden = true;
    const runBtn = btn("▶ Run", "run", "Compile with gcc and run (Ctrl+Enter)");

    const stdinDefault = $("textarea.stdin-default", block);
    const stdinWrap = document.createElement("details");
    stdinWrap.className = "stdin-wrap";
    stdinWrap.innerHTML = `<summary>Program input (stdin)</summary><textarea class="stdin" spellcheck="false" placeholder="Text typed here is sent to the program's standard input"></textarea>`;
    const stdinEl = $("textarea", stdinWrap);
    if (stdinDefault) { stdinEl.value = stdinDefault.value; stdinWrap.open = true; }
    block.appendChild(stdinWrap);
    const outEl = document.createElement("div"); outEl.className = "output"; outEl.hidden = true;
    block.appendChild(outEl);

    function openEditor(text) {
      if (editor) return;
      editor = document.createElement("textarea");
      editor.className = "editor"; editor.spellcheck = false; editor.value = text;
      editor.setAttribute("aria-label", "Code editor");
      const fit = () => { editor.style.height = "auto"; editor.style.height = Math.max(90, editor.scrollHeight + 4) + "px"; };
      editor.addEventListener("input", () => { fit(); Store.update((d) => { d.code[storeKey] = editor.value; }); });
      editor.addEventListener("keydown", (e) => {
        if (e.key === "Tab") {
          e.preventDefault();
          const s = editor.selectionStart, en = editor.selectionEnd;
          editor.value = editor.value.slice(0, s) + "    " + editor.value.slice(en);
          editor.selectionStart = editor.selectionEnd = s + 4; fit();
        } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); execute(); }
      });
      pre.hidden = true; block.insertBefore(editor, pre.nextSibling);
      fit(); editBtn.textContent = "✓ Editing"; editBtn.disabled = true; resetBtn.hidden = false;
    }
    const saved = data().code[storeKey];
    if (PAGE === "playground") openEditor(saved != null ? saved : original);
    else if (saved != null && saved !== original) openEditor(saved);
    editBtn.addEventListener("click", () => { openEditor(original); editor.focus(); });
    resetBtn.addEventListener("click", () => {
      if (editor) { editor.value = original; editor.dispatchEvent(new Event("input")); }
      Store.update((d) => { delete d.code[storeKey]; });
      toast("Code reset");
    });
    block.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); execute(); } });
    let busy = false;
    async function execute() {
      if (busy) return;
      busy = true; runBtn.disabled = true;
      outEl.hidden = false; outEl.className = "output running";
      outEl.textContent = isMpi() ? `Compiling with gcc and running as ${nprocs(editor ? editor.value : original)} MPI processes…`
                                  : "Compiling with gcc and running…";
      const t0 = performance.now();
      try {
        const r = await CRun.run(editor ? editor.value : original, { stdin: stdinEl.value });
        renderResult(outEl, r, Math.round(performance.now() - t0));
      } catch (e) {
        outEl.className = "output err";
        outEl.innerHTML = "Could not reach Compiler Explorer (" + escapeHtml(e.message || String(e)) +
          "). Check your connection, or copy the code and run it on your own machine: <code>gcc -O2 -fopenmp prog.c -o prog && ./prog</code> (OpenMP) or <code>mpicc -O2 prog.c -o prog && mpirun -np 4 ./prog</code> (MPI).";
      } finally { busy = false; runBtn.disabled = false; }
    }
    runBtn.addEventListener("click", execute);
    ptxBtn.addEventListener("click", async () => {
      if (busy) return;
      busy = true; ptxBtn.disabled = true;
      outEl.hidden = false; outEl.className = "output running"; outEl.textContent = "Generating assembly with gcc…";
      try {
        const asm = await CRun.asm(editor ? editor.value : original);
        outEl.className = "output ok";
        outEl.innerHTML = `<div class="o-sec"><div class="o-title">x86-64 assembly generated by gcc (Intel syntax): look for vector instructions such as vmulpd / vaddpd on ymm registers</div><pre class="o-out ptx">${escapeHtml(asm)}</pre></div>`;
      } catch (e) {
        outEl.className = "output err"; outEl.textContent = "Could not reach Compiler Explorer (" + (e.message || e) + ").";
      } finally { busy = false; ptxBtn.disabled = false; }
    });
  }
  safe("code", () => $$(".code").forEach((b, i) => safe("code#" + i, () => setupCode(b, i))));

  /* ------------------------------------------------------------ auto-graded exercises */
  let HARNESS = null;
  async function harness() {
    if (HARNESS) return HARNESS;
    const r = await fetch(ROOT + "assets/harness.h", { cache: "no-cache" });
    HARNESS = await r.text();
    return HARNESS;
  }
  function parseChecks(out) {
    const res = [];
    let end = null;
    const clean = [];
    out.split("\n").forEach((ln) => {
      let m;
      if ((m = ln.match(/^@@CM:PASS@@(.*)$/))) res.push({ ok: true, expr: m[1] });
      else if ((m = ln.match(/^@@CM:FAIL@@(.*?)@@(.*)$/))) res.push({ ok: false, expr: m[1], msg: m[2] });
      else if ((m = ln.match(/^@@CM:END@@(\d+)\/(\d+)$/))) end = end ? { pass: end.pass + +m[1], total: end.total + +m[2], n: end.n + 1 } : { pass: +m[1], total: +m[2], n: 1 };
      else clean.push(ln);
    });
    return { res, end, out: clean.join("\n").replace(/\n{3,}/g, "\n\n").trim() };
  }
  function setupExercise(el) {
    const eid = el.dataset.eid;
    const starter = $("textarea.ex-starter", el).value;
    const tests = $("textarea.ex-tests", el).value;
    const wrap = $(".ex-editor-wrap", el), status = $(".ex-status", el), results = $(".ex-results", el);
    const runBtn = $(".ex-run", el), resetBtn = $(".ex-reset", el);
    const key = "ex:" + eid;
    const ed = document.createElement("textarea");
    ed.className = "editor"; ed.spellcheck = false; ed.setAttribute("aria-label", "Exercise code editor");
    const saved = data().code[key];
    ed.value = saved != null ? saved : starter;
    const fit = () => { ed.style.height = "auto"; ed.style.height = Math.max(120, ed.scrollHeight + 4) + "px"; };
    ed.addEventListener("input", () => { fit(); Store.update((d) => { d.code[key] = ed.value; }); });
    ed.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const st = ed.selectionStart, en = ed.selectionEnd;
        ed.value = ed.value.slice(0, st) + "    " + ed.value.slice(en);
        ed.selectionStart = ed.selectionEnd = st + 4; fit();
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); grade(); }
    });
    wrap.appendChild(ed); setTimeout(fit, 0);
    const markSolved = () => { status.textContent = "✓ Solved"; status.className = "ex-status solved"; el.classList.add("solved"); };
    if (data().ex[eid]) markSolved();
    resetBtn.addEventListener("click", () => {
      if (ed.value !== starter && !confirm("Replace your code with the starter code?")) return;
      ed.value = starter; ed.dispatchEvent(new Event("input"));
    });
    let busy = false;
    async function grade() {
      if (busy) return;
      busy = true; runBtn.disabled = true;
      results.hidden = false; results.className = "ex-results running";
      results.textContent = MPI_INC.test(ed.value + tests) ? "Compiling your code with the tests and running them as MPI processes…" : "Compiling your code with the tests (gcc) and running them…";
      try {
        const h = await harness();
        const src = `${h}\n#line 1 "your_code.c"\n${ed.value}\n#line 1 "tests.c"\n${tests}\n`;
        const r = await CRun.run(src);
        let html = "";
        if (!r.compiled) {
          html = `<div class="ex-sum bad">Your code does not compile yet.</div><pre class="tb">${escapeHtml(r.diag)}</pre>`;
        } else {
          const p = parseChecks(r.out || "");
          const passed = p.res.filter((x) => x.ok).length;
          const sanit = /ThreadSanitizer|AddressSanitizer|runtime error:/.test(r.err || "");
          const all = p.end && p.end.pass === p.end.total && p.end.total > 0 && r.code === 0 && !sanit && !/DEADLOCK/.test(r.err || "");
          if (all) html += `<div class="ex-sum good">🎉 All ${p.end.total} checks passed!</div>`;
          else if (!p.end) html += `<div class="ex-sum bad">The program stopped before finishing the tests (${passed} passed so far) — exit code ${r.code}${r.timedOut ? ", time limit exceeded" : ""}.</div>`;
          else html += `<div class="ex-sum bad">${p.end.pass} / ${p.end.total} checks passed${p.end.n > 1 ? ` (over ${p.end.n} processes)` : ""}${sanit ? " — and a sanitizer reported a data race or memory error" : ""}${/DEADLOCK/.test(r.err || "") ? " — and the processes deadlocked" : ""}</div>`;
          html += '<ul class="ex-list">' + p.res.map((x) => `<li class="${x.ok ? "pass" : "fail"}"><span class="ex-mark">${x.ok ? "✓" : "✗"}</span><code>${escapeHtml(x.expr.slice(0, 160))}</code>${x.ok ? "" : `<div class="ex-msg">${escapeHtml(x.msg || "")}</div>`}</li>`).join("") + "</ul>";
          if ((r.diag || "").trim()) html += `<div class="ex-out"><div class="col-title">⚠ Compiler warnings (fix these too)</div><pre>${escapeHtml(r.diag)}</pre></div>`;
          if (p.out) html += `<div class="ex-out"><div class="col-title">Your program's own output</div><pre>${escapeHtml(p.out)}</pre></div>`;
          if ((r.err || "").trim()) html += `<div class="ex-out"><div class="col-title">stderr</div><pre class="tb">${escapeHtml(r.err)}</pre></div>`;
          if (all) { Store.update((d) => { d.ex[eid] = Date.now(); }); markSolved(); refreshScores(); toast("🎉 Exercise solved!"); }
        }
        results.className = "ex-results"; results.innerHTML = html;
      } catch (e) {
        results.className = "ex-results err";
        results.textContent = "Could not reach Compiler Explorer (" + (e.message || e) + "). Copy your code and the tests (shown below) and compile them on your own machine with gcc -fopenmp (or mpicc for MPI).";
      } finally { busy = false; runBtn.disabled = false; }
    }
    runBtn.addEventListener("click", grade);
  }
  safe("exercises", () => $$(".exercise").forEach((el) => safe("ex", () => setupExercise(el))));

  /* ------------------------------------------------------------ quizzes */
  function gradeQuiz(el) {
    const opts = $$(".opt", el);
    const chosen = opts.map((o) => $("input", o).checked);
    if (!chosen.some(Boolean)) { toast("Pick an answer first"); return null; }
    const ok = opts.every((o, i) => (o.dataset.correct === "1") === chosen[i]);
    opts.forEach((o, i) => {
      const c = o.dataset.correct === "1";
      o.classList.toggle("correct", c); o.classList.toggle("wrong", chosen[i] && !c);
      o.classList.toggle("missed", !chosen[i] && c && el.dataset.type === "multi");
      $("input", o).disabled = true;
    });
    return ok;
  }
  function showVerdict(el, ok) {
    const v = $(".verdict", el);
    v.textContent = ok ? "✓ Correct!" : el.dataset.type === "multi" ? "✗ Not quite: the correct set is highlighted." : "✗ Not quite.";
    v.className = "verdict " + (ok ? "good" : "bad");
    $(".explain", el).hidden = false; $(".check", el).hidden = true;
    const retry = $(".retry", el); if (retry) retry.hidden = false;
    el.classList.add("answered");
  }
  function resetQuiz(el) {
    $$(".opt", el).forEach((o) => { o.classList.remove("correct", "wrong", "missed"); const i = $("input", o); i.disabled = false; i.checked = false; });
    $(".verdict", el).textContent = ""; $(".explain", el).hidden = true; $(".check", el).hidden = false;
    const retry = $(".retry", el); if (retry) retry.hidden = true;
    el.classList.remove("answered");
  }
  window.CMQuiz = { gradeQuiz, showVerdict, resetQuiz };
  const recordQuiz = (qid, ok) => Store.update((d) => {
    const prev = d.quiz[qid] || { tries: 0 };
    d.quiz[qid] = { ok: prev.ok || ok, first: prev.tries === 0 ? ok : prev.first, tries: prev.tries + 1, t: Date.now() };
    if (!ok && !d.review.includes(qid)) d.review.push(qid);
    if (ok) d.review = d.review.filter((x) => x !== qid);
  });
  safe("quiz", () => {
    $$(".quiz").forEach((el) => {
      const qid = el.dataset.qid;
      $(".check", el).addEventListener("click", () => {
        const ok = gradeQuiz(el); if (ok === null) return;
        showVerdict(el, ok); recordQuiz(qid, ok); refreshScores();
      });
      $(".retry", el).addEventListener("click", () => resetQuiz(el));
      const st = data().quiz[qid]; if (st && st.ok) el.classList.add("was-correct");
    });
  });

  /* ------------------------------------------------------------ progress widgets */
  function modStats(m, d) {
    const exs = m.exercises || [];
    const qok = m.quizzes.filter((q) => d.quiz[q] && d.quiz[q].ok).length;
    const exok = exs.filter((e) => d.ex[e]).length;
    const total = m.quizzes.length + exs.length, ok = qok + exok;
    return { total, ok, qok, exok, qtotal: m.quizzes.length, extotal: exs.length,
             pct: total ? Math.round((ok / total) * 100) : 0, done: !!d.done[m.id] };
  }
  function ring(pct, done) {
    const r = 14, c = 2 * Math.PI * r;
    return `<svg viewBox="0 0 36 36" class="ringsvg${done ? " done" : ""}"><circle cx="18" cy="18" r="${r}" class="bg"/>` +
      `<circle cx="18" cy="18" r="${r}" class="fg" stroke-dasharray="${(c * pct) / 100} ${c}"/><text x="18" y="21.5">${done ? "✓" : pct}</text></svg>`;
  }
  function refreshScores() {
    const M = window.CM_MANIFEST || []; const d = data();
    M.forEach((m) => {
      const s = modStats(m, d);
      $$(`.mprog[data-mod="${m.id}"]`).forEach((e) => { e.textContent = s.done ? "✓" : s.ok ? s.pct + "%" : ""; e.classList.toggle("done", s.done); });
      $$(`.ring[data-mod="${m.id}"]`).forEach((e) => (e.innerHTML = ring(s.pct, s.done)));
      $$(`.mod-score[data-mod="${m.id}"]`).forEach((e) => {
        e.innerHTML = `<div class="meter"><div style="width:${s.pct}%"></div></div><span>${s.qok}/${s.qtotal} quizzes · ${s.exok}/${s.extotal} exercises${s.done ? " · module completed ✓" : ""}</span>`;
      });
    });
    safe("hero", () => {
      const hs = $("#hero-stats"); if (!hs) return;
      const all = M.reduce((a, m) => a + m.quizzes.length, 0);
      const allEx = M.reduce((a, m) => a + (m.exercises || []).length, 0);
      hs.innerHTML = `<div><b>${Object.values(d.quiz).filter((q) => q.ok).length}</b><span>/ ${all} quizzes solved</span></div>` +
        `<div><b>${Object.keys(d.ex).length}</b><span>/ ${allEx} exercises passed</span></div>` +
        `<div><b>${Object.keys(d.done).length}</b><span>/ ${M.length} modules done</span></div><div><b>${d.review.length}</b><span>in review deck</span></div>`;
      const cont = $("#continue-btn");
      if (d.last && cont) {
        const m = M.find((x) => x.id === d.last);
        if (m) { cont.href = "modules/" + m.id + ".html"; cont.textContent = `Continue: ${String(m.num).padStart(2, "0")}. ${m.title} →`; }
      }
    });
  }
  safe("scores", refreshScores);
  safe("lastvisit", () => { const art = $("article.module[data-module]"); if (art) Store.update((d) => (d.last = art.dataset.module)); });
  safe("markdone", () => {
    const b = $("#mark-done"); if (!b) return;
    const mod = b.dataset.mod;
    const upd = () => { const done = !!data().done[mod]; b.textContent = done ? "Completed ✓ (click to undo)" : "Mark module as completed ✓"; b.classList.toggle("ghost", done); };
    b.addEventListener("click", () => {
      Store.update((d) => { if (d.done[mod]) delete d.done[mod]; else d.done[mod] = Date.now(); });
      upd(); refreshScores(); if (data().done[mod]) toast("🎉 Module completed!");
    });
    upd();
  });

  /* ------------------------------------------------------------ search */
  safe("search", () => {
    const inp = $("#search"), box = $("#search-results");
    const docs = window.CM_SEARCH || [];
    let sel = -1;
    function run() {
      const q = inp.value.trim().toLowerCase();
      if (q.length < 2) { box.hidden = true; return; }
      const terms = q.split(/\s+/), res = [];
      for (const d of docs) {
        const t = d.t.toLowerCase(), x = d.x.toLowerCase();
        let score = 0, ok = true;
        for (const term of terms) {
          const inT = t.includes(term), cnt = x.split(term).length - 1;
          if (!inT && !cnt) { ok = false; break; }
          score += (inT ? 20 : 0) + Math.min(cnt, 10);
        }
        if (ok) res.push({ d, score });
      }
      res.sort((a, b) => b.score - a.score);
      sel = -1;
      if (!res.length) { box.innerHTML = '<div class="sr-empty">No results</div>'; box.hidden = false; return; }
      const rx = new RegExp("(" + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
      box.innerHTML = res.slice(0, 12).map(({ d }) => {
        const i = d.x.toLowerCase().indexOf(terms[0]);
        const snip = escapeHtml(d.x.slice(Math.max(0, i - 50), i + 110)).replace(rx, "<mark>$1</mark>");
        return `<a class="sr" href="${ROOT}modules/${d.m}.html${d.s ? "#" + d.s : ""}"><span class="sr-mod">${escapeHtml(d.mt)}</span><b>${escapeHtml(d.t)}</b><span class="sr-snip">…${snip}…</span></a>`;
      }).join("");
      box.hidden = false;
    }
    let deb; inp.addEventListener("input", () => { clearTimeout(deb); deb = setTimeout(run, 120); });
    inp.addEventListener("keydown", (e) => {
      const items = $$(".sr", box);
      if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); e.preventDefault(); }
      else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); e.preventDefault(); }
      else if (e.key === "Enter" && items[Math.max(sel, 0)]) { location.href = items[Math.max(sel, 0)].href; return; }
      else if (e.key === "Escape") { box.hidden = true; inp.blur(); return; }
      items.forEach((it, i) => it.classList.toggle("sel", i === sel));
    });
    document.addEventListener("click", (e) => { if (!box.contains(e.target) && e.target !== inp) box.hidden = true; });
    document.addEventListener("keydown", (e) => {
      const tag = (document.activeElement || {}).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "/") { e.preventDefault(); inp.focus(); }
      if (e.key === "n" || e.key === "p") { const a = $(e.key === "n" ? ".prevnext .next" : ".prevnext .prev"); if (a && a.href) location.href = a.href; }
    });
  });

  /* ------------------------------------------------------------ playground */
  safe("playground", () => {
    if (PAGE !== "playground") return;
    const ex = {
      "OpenMP: hello from every thread": "#include <stdio.h>\n#include <omp.h>\n\nint main(void) {\n    #pragma omp parallel                 /* a team of threads runs this block */\n    {\n        int id = omp_get_thread_num(), n = omp_get_num_threads();\n        printf(\"hello from thread %d of %d\\n\", id, n);\n    }\n    return 0;\n}",
      "OpenMP: parallel sum and speedup": "#include <stdio.h>\n#include <omp.h>\n\nint main(void) {\n    const long n = 200000000;\n    for (int t = 1; t <= omp_get_num_procs(); t++) {\n        double t0 = omp_get_wtime(), s = 0;\n        #pragma omp parallel for reduction(+:s) num_threads(t)\n        for (long i = 1; i <= n; i++) s += 1.0 / ((double)i * i);\n        double dt = omp_get_wtime() - t0;\n        printf(\"%d thread(s): %.3f s, sum = %.12f\\n\", t, dt, s);\n    }\n    return 0;\n}",
      "OpenMP: a data race (try it)": "#include <stdio.h>\n\nint main(void) {\n    long count = 0;\n    #pragma omp parallel for              /* every thread updates count: a race */\n    for (long i = 0; i < 10000000; i++) count++;\n    printf(\"count = %ld (expected 10000000)\\n\", count);\n    return 0;\n}",
      "MPI: hello world": "// mpirun -np 4\n#include <stdio.h>\n#include <mpi.h>\n\nint main(int argc, char **argv) {\n    MPI_Init(&argc, &argv);\n    int rank, size, len;\n    char name[MPI_MAX_PROCESSOR_NAME];\n    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n    MPI_Comm_size(MPI_COMM_WORLD, &size);\n    MPI_Get_processor_name(name, &len);\n    printf(\"hello from rank %d of %d on %s\\n\", rank, size, name);\n    MPI_Finalize();\n    return 0;\n}",
      "MPI: pass a token around a ring": "// mpirun -np 5\n#include <stdio.h>\n#include <mpi.h>\n\nint main(int argc, char **argv) {\n    MPI_Init(&argc, &argv);\n    int rank, size, token;\n    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n    MPI_Comm_size(MPI_COMM_WORLD, &size);\n    if (rank == 0) {\n        token = 1;\n        MPI_Send(&token, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);\n        MPI_Recv(&token, 1, MPI_INT, size - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);\n        printf(\"token is back at rank 0 with value %d\\n\", token);\n    } else {\n        MPI_Recv(&token, 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);\n        token *= 2;                                   /* each rank doubles it */\n        MPI_Send(&token, 1, MPI_INT, (rank + 1) % size, 0, MPI_COMM_WORLD);\n    }\n    MPI_Finalize();\n    return 0;\n}",
      "MPI: estimate pi with Allreduce": "// mpirun -np 4\n#include <stdio.h>\n#include <mpi.h>\n\nint main(int argc, char **argv) {\n    MPI_Init(&argc, &argv);\n    int rank, size;\n    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n    MPI_Comm_size(MPI_COMM_WORLD, &size);\n    const long n = 40000000;\n    double h = 1.0 / n, local = 0, pi;\n    for (long i = rank; i < n; i += size) {          /* cyclic distribution of the points */\n        double x = (i + 0.5) * h;\n        local += 4.0 / (1.0 + x * x);\n    }\n    local *= h;\n    MPI_Allreduce(&local, &pi, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);\n    if (rank == 0) printf(\"pi = %.15f (error %.2e)\\n\", pi, pi - 3.141592653589793);\n    MPI_Finalize();\n    return 0;\n}",
      "MPI: a deadlock (try it)": "// mpirun -np 2\n#include <stdio.h>\n#include <mpi.h>\n\nint main(int argc, char **argv) {\n    MPI_Init(&argc, &argv);\n    int rank;\n    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n    static double out[100000], in[100000];\n    int other = 1 - rank;\n    /* both processes send first: the messages are too large to be buffered, so neither send can finish */\n    MPI_Send(out, 100000, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);\n    MPI_Recv(in, 100000, MPI_DOUBLE, other, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);\n    printf(\"rank %d finished\\n\", rank);\n    MPI_Finalize();\n    return 0;\n}",
      "Hybrid MPI + OpenMP": "// mpirun -np 2\n#include <stdio.h>\n#include <omp.h>\n#include <mpi.h>\n\nint main(int argc, char **argv) {\n    int provided;\n    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);\n    int rank;\n    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n    #pragma omp parallel num_threads(2)\n    printf(\"rank %d, thread %d of %d\\n\", rank, omp_get_thread_num(), omp_get_num_threads());\n    MPI_Finalize();\n    return 0;\n}"
    };
    const box = $("#pg-examples");
    Object.entries(ex).forEach(([name, code]) => {
      const b = document.createElement("button"); b.className = "btn ghost small"; b.textContent = name;
      b.addEventListener("click", () => {
        const ed = $("#pg .editor"); if (!ed) return;
        ed.value = code; ed.dispatchEvent(new Event("input"));
        ed.focus(); window.scrollTo({ top: 0, behavior: "smooth" });
      });
      box.appendChild(b);
    });
  });

  /* ------------------------------------------------------------ progress page */
  safe("progresspage", () => {
    if (PAGE !== "progress") return;
    const M = window.CM_MANIFEST || [];
    const render = () => {
      const d = data();
      const rows = M.map((m) => {
        const s = modStats(m, d);
        return `<tr><td>${String(m.num).padStart(2, "0")}</td><td><a href="modules/${m.id}.html">${escapeHtml(m.title)}</a></td>` +
          `<td><div class="meter"><div style="width:${s.pct}%"></div></div></td><td>${s.qok}/${s.qtotal}</td><td>${s.exok}/${s.extotal}</td><td>${s.done ? "✓" : ""}</td></tr>`;
      }).join("");
      const all = M.reduce((a, m) => a + m.quizzes.length, 0);
      const ok = Object.values(d.quiz).filter((q) => q.ok).length;
      const first = Object.values(d.quiz).filter((q) => q.first).length, tried = Object.keys(d.quiz).length;
      $("#progress-dash").innerHTML =
        `<div class="stat-row"><div><b>${ok}/${all}</b><span>quizzes solved</span></div>` +
        `<div><b>${tried ? Math.round((first / tried) * 100) : 0}%</b><span>right on first try</span></div>` +
        `<div><b>${Object.keys(d.done).length}/${M.length}</b><span>modules completed</span></div>` +
        `<div><b>${Object.keys(d.ex).length}/${M.reduce((a, m) => a + (m.exercises || []).length, 0)}</b><span>exercises passed</span></div>` +
        `<div><b>${d.review.length}</b><span>questions to review <a href="arena.html#review">→ practise</a></span></div></div>` +
        `<table class="prog-table"><thead><tr><th>#</th><th>Module</th><th>Mastery</th><th>Quizzes</th><th>Exercises</th><th>Done</th></tr></thead><tbody>${rows}</tbody></table>`;
    };
    render();
    $("#export-prog").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(data(), null, 1)], { type: "application/json" });
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "c-mastery-progress.json"; a.click();
    });
    $("#import-prog").addEventListener("change", async (e) => {
      try { const d = JSON.parse(await e.target.files[0].text()); if (typeof d !== "object" || !d) throw 0; Store.save(d); render(); refreshScores(); toast("Progress imported ✓"); }
      catch (err) { toast("Could not import that file"); }
    });
    $("#reset-prog").addEventListener("click", () => {
      if (confirm("Erase all quiz results, exercises, completed modules and saved code in this browser?")) { Store.save({}); render(); refreshScores(); toast("Progress reset"); }
    });
  });

  /* ------------------------------------------------------------ practice arena */
  safe("arena", () => {
    if (PAGE !== "arena") return;
    const start = () => {
      const bank = window.CM_QUIZBANK, M = window.CM_MANIFEST || [];
      if (!bank) { setTimeout(start, 100); return; }
      const setup = $("#arena-setup"), arena = $("#arena");
      setup.innerHTML =
        `<div class="arena-mods">${M.map((m) => `<label><input type="checkbox" value="${m.id}" checked> ${String(m.num).padStart(2, "0")}. ${escapeHtml(m.title)}</label>`).join("")}</div>` +
        `<div class="arena-opts"><button class="btn ghost small" id="ar-all">All</button><button class="btn ghost small" id="ar-none">None</button>` +
        `<label>Questions <select id="ar-n"><option>10</option><option selected>20</option><option>40</option><option value="9999">All</option></select></label>` +
        `<label>Pool <select id="ar-pool"><option value="all">All questions</option><option value="review">My review deck (got wrong)</option><option value="new">Not answered yet</option><option value="multi">Multiple-answer only</option></select></label>` +
        `<button class="btn" id="ar-go">Start ▶</button></div>`;
      if (location.hash === "#review") $("#ar-pool").value = "review";
      $("#ar-all").onclick = () => $$(".arena-mods input").forEach((i) => (i.checked = true));
      $("#ar-none").onclick = () => $$(".arena-mods input").forEach((i) => (i.checked = false));
      $("#ar-go").onclick = () => {
        const mods = new Set($$(".arena-mods input:checked").map((i) => i.value));
        const d = data(), pool = $("#ar-pool").value;
        let qs = bank.filter((q) => mods.has(q.module));
        if (pool === "review") qs = qs.filter((q) => d.review.includes(q.id));
        if (pool === "new") qs = qs.filter((q) => !d.quiz[q.id]);
        if (pool === "multi") qs = qs.filter((q) => q.type === "multi");
        for (let i = qs.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [qs[i], qs[j]] = [qs[j], qs[i]]; }
        qs = qs.slice(0, +$("#ar-n").value);
        if (!qs.length) { toast("No questions match that selection"); return; }
        setup.hidden = true; play(qs, arena);
      };
    };
    function play(qs, arena) {
      let i = 0, score = 0; const results = [];
      const show = () => {
        if (i >= qs.length) return finish();
        const q = qs[i];
        const order = q.options.map((_, k) => k);
        for (let k = order.length - 1; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
        const inp = q.type === "single" ? "radio" : "checkbox";
        arena.innerHTML = `<div class="arena-top"><span>Question ${i + 1} / ${qs.length}</span><span>Score ${score}</span><div class="meter"><div style="width:${(i / qs.length) * 100}%"></div></div></div>` +
          `<div class="quiz" data-qid="${q.id}" data-type="${q.type}"><div class="quiz-head"><span class="quiz-tag">${escapeHtml(q.moduleTitle)}</span>` +
          `<span class="quiz-badge ${q.type}">${q.type === "single" ? "Single answer" : "Multiple answers — select all that apply"}</span></div>` +
          `<div class="quiz-q">${q.q}</div><div class="opts">${order.map((k) => `<label class="opt" data-correct="${q.correct.includes(k) ? 1 : 0}"><input type="${inp}" name="a"><span class="opt-text">${q.options[k]}</span></label>`).join("")}</div>` +
          `<div class="quiz-actions"><button class="btn check">Check answer</button><button class="btn next-q" hidden>Next →</button><span class="verdict"></span>` +
          `<a class="muted small" href="${ROOT}modules/${q.module}.html">open lesson ↗</a></div><div class="explain" hidden>${q.explain}</div></div>`;
        const el = $(".quiz", arena);
        $(".check", el).onclick = () => {
          const ok = gradeQuiz(el); if (ok === null) return;
          showVerdict(el, ok); $(".next-q", el).hidden = false;
          if (ok) score++;
          results.push({ q, ok }); recordQuiz(q.id, ok); $(".next-q", el).focus();
        };
        $(".next-q", el).onclick = () => { i++; show(); window.scrollTo({ top: 0 }); };
      };
      const finish = () => {
        const pct = Math.round((score / qs.length) * 100);
        const missed = results.filter((r) => !r.ok);
        arena.innerHTML = `<div class="arena-done"><h2>${pct >= 90 ? "🏆" : pct >= 70 ? "🎯" : "📚"} ${score} / ${qs.length} (${pct}%)</h2>` +
          `<p>${pct >= 90 ? "Excellent: you have mastered this material." : pct >= 70 ? "Solid. Review the misses below." : "Revisit the lessons linked below, then try again."}</p>` +
          (missed.length ? `<h3>Review these</h3><ul>${missed.map((r) => `<li><a href="${ROOT}modules/${r.q.module}.html">${escapeHtml(r.q.moduleTitle)}</a>: ${r.q.q.replace(/<[^>]+>/g, "").slice(0, 120)}…</li>`).join("")}</ul>` : "") +
          `<button class="btn" onclick="location.reload()">New round</button></div>`;
        refreshScores();
      };
      show();
    }
    start();
  });
})();
