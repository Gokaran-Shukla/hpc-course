/* HPC Mastery – interactive widgets: schedule, falseshare, collective, halo, alphabeta, scaling, roofline, plus threadmap, coalesce, banks, occupancy, reducetree, intbits, floatbits, endian, ptrarith, structpad, ascii, bitops, sortviz, bsearch, bigo, editdist, cachesim, amdahl. */
(function () {
  "use strict";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const args = (s) => { const o = {}; (s || "").split(/\s+/).filter(Boolean).forEach((kv) => { const [k, v] = kv.split("="); o[k] = v === undefined ? true : v; }); return o; };
  const W = {};

  /* -------------------------------------------- integer bits & two's complement */
  W.intbits = (el, a) => {
    let bits = +(a.bits || 8);
    let val = BigInt(a.value || 0);
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Integer bits & two's complement</b></div>
      <div class="w-row">Width <select class="w-width">${[8, 16, 32].map((b) => `<option ${b === bits ? "selected" : ""}>${b}</option>`).join("")}</select>
      Type a number <input class="w-in" type="text" value="${val}" size="14"> <button class="cbtn w-inc">+1</button><button class="cbtn w-dec">−1</button>
      <button class="cbtn w-neg">negate (−x)</button><button class="cbtn w-not">~x</button></div>
      <div class="w-bits"></div><div class="w-read"></div><p class="muted small">Click any bit to flip it. The leftmost bit has weight −2<sup>n−1</sup> for signed types, +2<sup>n−1</sup> for unsigned.</p>`;
    const bitsEl = el.querySelector(".w-bits"), read = el.querySelector(".w-read"), inp = el.querySelector(".w-in");
    const mask = () => (1n << BigInt(bits)) - 1n;
    const norm = () => { val = ((val % (1n << BigInt(bits))) + (1n << BigInt(bits))) & mask(); };
    function render() {
      norm();
      const u = val, s = u >= (1n << BigInt(bits - 1)) ? u - (1n << BigInt(bits)) : u;
      let h = "";
      for (let i = bits - 1; i >= 0; i--) {
        const b = (u >> BigInt(i)) & 1n;
        const w = i === bits - 1 ? "−2" : "2";
        h += `<button class="w-bit ${b ? "on" : ""}${i === bits - 1 ? " sign" : ""}${i % 8 === 7 && i !== bits - 1 ? " gap" : ""}" data-i="${i}" title="bit ${i}: weight ${i === bits - 1 ? "−" : ""}2^${i} (signed)"><span class="bv">${b}</span><span class="bw">${w}<sup>${i}</sup></span></button>`;
      }
      bitsEl.innerHTML = h;
      const hex = u.toString(16).toUpperCase().padStart(bits / 4, "0");
      read.innerHTML = `<div><b>unsigned</b> <code>uint${bits}_t</code> = <span class="big">${u}</span></div>
        <div><b>signed</b> <code>int${bits}_t</code> = <span class="big">${s}</span></div>
        <div><b>hex</b> = <code>0x${hex}</code> &nbsp; <b>range</b> signed [${-(1n << BigInt(bits - 1))}, ${(1n << BigInt(bits - 1)) - 1n}], unsigned [0, ${mask()}]</div>`;
      bitsEl.querySelectorAll(".w-bit").forEach((b) => (b.onclick = () => { val ^= 1n << BigInt(+b.dataset.i); inp.value = val; render(); }));
    }
    inp.oninput = () => { try { let t = inp.value.trim(); val = t.startsWith("-") ? -BigInt(t.slice(1).trim() || 0) : BigInt(t || 0); render(); } catch (e) {} };
    el.querySelector(".w-width").onchange = (e) => { bits = +e.target.value; render(); };
    el.querySelector(".w-inc").onclick = () => { val += 1n; render(); inp.value = val; };
    el.querySelector(".w-dec").onclick = () => { val -= 1n; render(); inp.value = val; };
    el.querySelector(".w-neg").onclick = () => { val = -val; render(); inp.value = val; };
    el.querySelector(".w-not").onclick = () => { val = ~val; render(); inp.value = val; };
    render();
  };

  /* -------------------------------------------- IEEE-754 float */
  W.floatbits = (el, a) => {
    const buf = new DataView(new ArrayBuffer(4));
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>IEEE-754 single precision (float)</b></div>
      <div class="w-row">Value <input class="w-in" type="text" value="${esc(a.value || "0.1")}" size="18">
      ${["0.1", "1", "-2.5", "3.14159", "16777217", "1e-45", "inf", "nan"].map((v) => `<button class="cbtn w-pre">${v}</button>`).join("")}</div>
      <div class="w-bits fbits"></div><div class="w-read"></div><p class="muted small">Click bits to flip them. Blue = sign, orange = 8 exponent bits (bias 127), green = 23 fraction bits.</p>`;
    const bitsEl = el.querySelector(".w-bits"), read = el.querySelector(".w-read"), inp = el.querySelector(".w-in");
    function fromNumber(x) { buf.setFloat32(0, x); render(); }
    function render() {
      const u = buf.getUint32(0), f = buf.getFloat32(0);
      let h = "";
      for (let i = 31; i >= 0; i--) {
        const b = (u >>> i) & 1, cls = i === 31 ? "sign" : i >= 23 ? "exp" : "frac";
        h += `<button class="w-bit f ${cls} ${b ? "on" : ""}${i === 30 || i === 22 ? " gap" : ""}" data-i="${i}"><span class="bv">${b}</span></button>`;
      }
      bitsEl.innerHTML = h;
      const s = u >>> 31, e = (u >>> 23) & 0xff, m = u & 0x7fffff;
      let kind, formula;
      if (e === 255) { kind = m ? "NaN" : (s ? "−infinity" : "+infinity"); formula = "exponent all ones"; }
      else if (e === 0) { kind = m ? "subnormal" : "zero"; formula = `(−1)<sup>${s}</sup> × 0.${m.toString(2).padStart(23, "0").replace(/0+$/, "") || "0"}<sub>2</sub> × 2<sup>−126</sup>`; }
      else { kind = "normal"; formula = `(−1)<sup>${s}</sup> × 1.${m.toString(2).padStart(23, "0").replace(/0+$/, "") || "0"}<sub>2</sub> × 2<sup>${e} − 127 = ${e - 127}</sup>`; }
      read.innerHTML = `<div><b>stored value</b> <span class="big">${Number.isNaN(f) ? "NaN" : f === Infinity ? "inf" : f === -Infinity ? "-inf" : f.toPrecision(9).replace(/\.?0+$/, "")}</span> <span class="muted">(exact: ${Number.isFinite(f) ? esc(f.toPrecision(20)) : "—"})</span></div>
        <div><b>hex</b> <code>0x${u.toString(16).toUpperCase().padStart(8, "0")}</code> · <b>${kind}</b> · sign ${s}, exponent ${e}, fraction 0x${m.toString(16)}</div><div class="formula">${formula}</div>`;
      bitsEl.querySelectorAll(".w-bit").forEach((b) => (b.onclick = () => { buf.setUint32(0, (u ^ (1 << +b.dataset.i)) >>> 0); inp.value = buf.getFloat32(0); render(); }));
    }
    const parse = (t) => { t = t.trim().toLowerCase(); return t === "inf" ? Infinity : t === "-inf" ? -Infinity : t === "nan" ? NaN : parseFloat(t); };
    inp.oninput = () => { const x = parse(inp.value); if (!Number.isNaN(x) || inp.value.trim().toLowerCase() === "nan") fromNumber(x); };
    el.querySelectorAll(".w-pre").forEach((b) => (b.onclick = () => { inp.value = b.textContent; fromNumber(parse(b.textContent)); }));
    fromNumber(parse(inp.value));
  };

  /* -------------------------------------------- endianness */
  W.endian = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Byte order (endianness)</b></div>
      <div class="w-row"><code>uint32_t x =</code> <input class="w-in" type="text" value="${esc(a.value || "0x12345678")}" size="14"> stored at address <code>0x1000</code></div>
      <div class="w-endian"></div><p class="muted small">x86-64 and most ARM systems are little-endian: the least significant byte comes first in memory. Network protocols use big-endian ("network byte order").</p>`;
    const out = el.querySelector(".w-endian"), inp = el.querySelector(".w-in");
    function render() {
      let v; try { v = Number(BigInt(inp.value.trim()) & 0xffffffffn); } catch (e) { return; }
      const bytes = [3, 2, 1, 0].map((i) => (v >>> (i * 8)) & 0xff);
      const row = (label, order) => `<div class="w-erow"><span class="w-elabel">${label}</span>` + order.map((b, k) => `<span class="w-byte c${bytes.indexOf(b) === -1 ? 0 : [3, 2, 1, 0][bytes.indexOf(b)]}"><span class="ba">0x${(0x1000 + k).toString(16)}</span>${b.toString(16).padStart(2, "0").toUpperCase()}</span>`).join("") + `</div>`;
      const le = [0, 1, 2, 3].map((i) => (v >>> (i * 8)) & 0xff);
      out.innerHTML = row("big-endian", bytes) + row("little-endian", le);
    }
    inp.oninput = render; render();
  };

  /* -------------------------------------------- pointer arithmetic */
  W.ptrarith = (el, a) => {
    const types = { char: 1, short: 2, int: 4, double: 8 };
    let t = a.type || "int", k = 0;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Pointer arithmetic</b></div>
      <div class="w-row"><code><select class="w-type">${Object.keys(types).map((x) => `<option ${x === t ? "selected" : ""}>${x}</option>`).join("")}</select> a[8];</code>
      <code>p = a + </code><input class="w-k" type="range" min="0" max="7" value="0"> <b class="w-kv">0</b></div>
      <div class="w-ptr"></div><div class="w-read"></div>`;
    const out = el.querySelector(".w-ptr"), read = el.querySelector(".w-read");
    function render() {
      const sz = types[t], base = 0x7ffc1000;
      let h = '<div class="w-mem">';
      for (let b = 0; b < 8 * sz && b < 64; b++) {
        const elem = Math.floor(b / sz);
        h += `<span class="w-mb e${elem % 2} ${elem === k ? "sel" : ""}" title="byte ${b}">${b % sz === 0 ? `<span class="w-ei">a[${elem}]</span>` : ""}</span>`;
      }
      h += "</div>";
      out.innerHTML = h;
      read.innerHTML = `<div><code>p = a + ${k}</code> → address <code>0x${base.toString(16)} + ${k} × sizeof(${t}) = 0x${base.toString(16)} + ${k * sz} = 0x${(base + k * sz).toString(16)}</code></div>
        <div><code>*p</code> is <code>a[${k}]</code>; <code>p + 1</code> skips <b>${sz}</b> byte${sz > 1 ? "s" : ""}; <code>(char *)p + 1</code> always skips 1 byte.</div>`;
    }
    el.querySelector(".w-type").onchange = (e) => { t = e.target.value; render(); };
    el.querySelector(".w-k").oninput = (e) => { k = +e.target.value; el.querySelector(".w-kv").textContent = k; render(); };
    render();
  };

  /* -------------------------------------------- struct padding */
  W.structpad = (el, a) => {
    const T = { char: [1, 1], short: [2, 2], int: [4, 4], float: [4, 4], long: [8, 8], double: [8, 8], "void *": [8, 8] };
    let fields = (a.fields || "char,int,char,double,short").split(",").map((t, i) => ({ t: t.replace("_", " "), n: String.fromCharCode(97 + i) }));
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Struct layout & padding (x86-64)</b></div>
      <div class="w-fields"></div><div class="w-row"><button class="cbtn w-add">+ field</button><button class="cbtn run w-sort">Reorder: largest alignment first</button></div>
      <div class="w-layout"></div><div class="w-read"></div>`;
    const fe = el.querySelector(".w-fields"), lay = el.querySelector(".w-layout"), read = el.querySelector(".w-read");
    const colors = ["#4c8bf5", "#f2a93b", "#3fb57a", "#d9534f", "#8e6bd8", "#21a6b8", "#e36fb0", "#8a9a5b"];
    function render() {
      fe.innerHTML = fields.map((f, i) => `<span class="w-field" style="border-color:${colors[i % 8]}"><select data-i="${i}">${Object.keys(T).map((x) => `<option ${x === f.t ? "selected" : ""}>${x}</option>`).join("")}</select> ${f.n}; <button class="w-x" data-i="${i}" title="remove">×</button></span>`).join("");
      let off = 0, al = 1, cells = [], pad = 0;
      fields.forEach((f, i) => {
        const [sz, a2] = T[f.t]; al = Math.max(al, a2);
        while (off % a2) { cells.push({ pad: true }); off++; pad++; }
        for (let b = 0; b < sz; b++) cells.push({ i, first: b === 0 }); off += sz;
      });
      while (off % al) { cells.push({ pad: true }); off++; pad++; }
      lay.innerHTML = '<div class="w-mem wide">' + cells.map((c, b) => `<span class="w-mb ${c.pad ? "pad" : ""}" style="${c.pad ? "" : "background:" + colors[c.i % 8]}" title="offset ${b}">${c.first ? fields[c.i].n : ""}<span class="w-off">${b}</span></span>`).join("") + "</div>";
      read.innerHTML = `<b>sizeof = ${off}</b> bytes · alignment ${al} · <span class="${pad ? "bad" : "good"}">${pad} padding byte${pad === 1 ? "" : "s"}</span> (${Math.round((pad / off) * 100) || 0}% wasted)`;
      fe.querySelectorAll("select").forEach((s) => (s.onchange = () => { fields[+s.dataset.i].t = s.value; render(); }));
      fe.querySelectorAll(".w-x").forEach((b) => (b.onclick = () => { fields.splice(+b.dataset.i, 1); render(); }));
    }
    el.querySelector(".w-add").onclick = () => { fields.push({ t: "char", n: String.fromCharCode(97 + fields.length) }); render(); };
    el.querySelector(".w-sort").onclick = () => { fields.sort((x, y) => T[y.t][1] - T[x.t][1]); render(); };
    render();
  };

  /* -------------------------------------------- ASCII table */
  W.ascii = (el) => {
    let h = `<div class="w-head"><span class="w-tag">Widget</span><b>ASCII table</b> <span class="muted small">hover or tap a character</span></div><div class="w-ascii">`;
    const names = { 0: "\\0", 7: "\\a", 8: "\\b", 9: "\\t", 10: "\\n", 13: "\\r", 27: "ESC", 32: "space", 127: "DEL" };
    for (let c = 0; c < 128; c++) {
      const label = names[c] || (c < 32 ? "^" + String.fromCharCode(64 + c) : String.fromCharCode(c));
      const cls = c < 32 || c === 127 ? "ctl" : c >= 48 && c <= 57 ? "dig" : (c >= 65 && c <= 90) || (c >= 97 && c <= 122) ? "let" : "pun";
      h += `<span class="w-ac ${cls}" data-c="${c}"><b>${esc(label)}</b><i>${c}</i></span>`;
    }
    h += `</div><div class="w-read">Point at a character.</div>`;
    el.innerHTML = h;
    const read = el.querySelector(".w-read");
    el.querySelectorAll(".w-ac").forEach((s) => {
      const f = () => { const c = +s.dataset.c; read.innerHTML = `<code>'${c >= 32 && c < 127 ? esc(String.fromCharCode(c)) : esc(s.querySelector("b").textContent)}'</code> = decimal <b>${c}</b> = hex <code>0x${c.toString(16).padStart(2, "0")}</code> = binary <code>${c.toString(2).padStart(8, "0")}</code>${c >= 65 && c <= 90 ? ` · lower case is ${c + 32} ('${String.fromCharCode(c + 32)}'): <code>c | 0x20</code>` : ""}${c >= 48 && c <= 57 ? ` · digit value <code>c - '0'</code> = ${c - 48}` : ""}`; };
      s.onmouseenter = f; s.onclick = f;
    });
  };

  /* -------------------------------------------- bitwise operators */
  W.bitops = (el, a) => {
    let x = +(a.a || 0b10110110), y = +(a.b || 0b01101100), op = a.op || "&", sh = 2;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Bitwise operators on 8-bit values</b></div>
      <div class="w-row"><code>uint8_t a =</code> <input class="w-a" size="6" value="${x}"> <code>b =</code> <input class="w-b" size="6" value="${y}">
      operator <select class="w-op">${["&", "|", "^", "~a", "a << n", "a >> n"].map((o) => `<option ${o === op ? "selected" : ""}>${o}</option>`).join("")}</select>
      <span class="w-shw">n = <input class="w-n" type="number" min="0" max="7" value="${sh}" style="width:3.5em"></span></div><div class="w-ops"></div>`;
    const out = el.querySelector(".w-ops");
    const row = (lab, v, cls = "") => `<div class="w-orow ${cls}"><span class="w-olab">${lab}</span>${[...v.toString(2).padStart(8, "0")].map((b) => `<span class="w-ob ${b === "1" ? "on" : ""}">${b}</span>`).join("")}<span class="w-oval">${v} = 0x${v.toString(16).padStart(2, "0")}</span></div>`;
    function render() {
      x = (+el.querySelector(".w-a").value) & 255; y = (+el.querySelector(".w-b").value) & 255; sh = (+el.querySelector(".w-n").value) & 7;
      op = el.querySelector(".w-op").value;
      el.querySelector(".w-shw").hidden = !op.includes("n");
      let r, rows = row("a", x);
      if (op === "&") r = x & y; else if (op === "|") r = x | y; else if (op === "^") r = x ^ y;
      else if (op === "~a") r = ~x & 255; else if (op === "a << n") r = (x << sh) & 255; else r = x >> sh;
      if (["&", "|", "^"].includes(op)) rows += row("b", y);
      rows += row(op === "~a" ? "~a" : op.replace("n", sh), r, "res");
      out.innerHTML = rows + (op === "a << n" ? `<p class="muted small">Shifting left by ${sh} multiplies by ${1 << sh} (mod 256 here, since bits fall off the top).</p>` :
        op === "a >> n" ? `<p class="muted small">Shifting an unsigned value right by ${sh} divides by ${1 << sh}, rounding down.</p>` :
        op === "&" ? '<p class="muted small">AND keeps a bit only where both have 1: use it to <b>test</b> or <b>clear</b> bits (masking).</p>' :
        op === "|" ? '<p class="muted small">OR sets a bit where either has 1: use it to <b>set</b> bits.</p>' :
        op === "^" ? '<p class="muted small">XOR sets a bit where they differ: use it to <b>toggle</b> bits. a ^ a == 0.</p>' : '<p class="muted small">NOT flips every bit.</p>');
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };


  /* -------------------------------------------- sorting visualiser */
  W.sortviz = (el, a) => {
    const ALGS = { insertion: "Insertion sort", selection: "Selection sort", merge: "Merge sort", quick: "Quicksort (Lomuto)", heap: "Heapsort" };
    let alg = ALGS[a.alg] ? a.alg : "insertion", n = +(a.n || 24), data = [], trace = [], pos = 0, timer = null, disp = [];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Sorting visualiser</b></div>
      <div class="w-row"><select class="sv-alg">${Object.entries(ALGS).map(([k, v]) => `<option value="${k}" ${k === alg ? "selected" : ""}>${v}</option>`).join("")}</select>
      n <select class="sv-n">${[8, 16, 24, 32, 48, 64].map((k) => `<option ${k === n ? "selected" : ""}>${k}</option>`).join("")}</select>
      input <select class="sv-kind"><option value="rand">random</option><option value="rev">reversed</option><option value="near">nearly sorted</option><option value="few">few distinct</option></select>
      <button class="cbtn sv-new">New input</button></div>
      <div class="w-row"><button class="cbtn sv-reset">⏮</button><button class="cbtn sv-step">Step ▶</button><button class="cbtn sv-play">▶ Play</button>
      speed <input class="sv-speed" type="range" min="1" max="60" value="20"> <span class="sv-stat muted small"></span></div>
      <div class="sv-bars"></div><div class="sv-msg small muted"></div>
      <p class="muted small">Yellow = being compared, red = being written or swapped, green = in final position. Count the comparisons: try 64 reversed elements with insertion sort, then with merge sort.</p>`;
    const bars = el.querySelector(".sv-bars"), stat = el.querySelector(".sv-stat"), msg = el.querySelector(".sv-msg");
    function makeData() {
      const kind = el.querySelector(".sv-kind").value;
      data = Array.from({ length: n }, (_, i) => i + 1);
      if (kind === "rev") data.reverse();
      else if (kind === "few") data = data.map(() => 1 + Math.floor(Math.random() * 5) * (n / 5));
      else for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [data[i], data[j]] = [data[j], data[i]]; }
      if (kind === "near") { data.sort((x, y) => x - y); for (let k = 0; k < Math.max(1, n / 12); k++) { const i = Math.floor(Math.random() * (n - 1)); [data[i], data[i + 1]] = [data[i + 1], data[i]]; } }
    }
    function record() {
      const A = data.slice(), T = [];
      const cmp = (i, j) => { T.push({ t: "cmp", i, j }); return A[i] - A[j]; };
      const swap = (i, j) => { T.push({ t: "swap", i, j }); [A[i], A[j]] = [A[j], A[i]]; };
      const set = (i, v) => { T.push({ t: "set", i, v }); A[i] = v; };
      const done = (i) => T.push({ t: "done", i });
      if (alg === "insertion") {
        for (let i = 1; i < n; i++) for (let j = i; j > 0 && cmp(j - 1, j) > 0; j--) swap(j - 1, j);
      } else if (alg === "selection") {
        for (let i = 0; i < n - 1; i++) { let m = i; for (let j = i + 1; j < n; j++) if (cmp(j, m) < 0) m = j; if (m !== i) swap(i, m); done(i); }
      } else if (alg === "merge") {
        const ms = (lo, hi) => { if (hi - lo < 2) return; const mid = (lo + hi) >> 1; ms(lo, mid); ms(mid, hi);
          const aux = A.slice(lo, hi); let i = 0, j = mid - lo, k = lo; const L = mid - lo, R = hi - lo;
          while (i < L && j < R) { T.push({ t: "cmp", i: lo + i, j: lo + j }); set(k++, aux[i] <= aux[j] ? aux[i++] : aux[j++]); }
          while (i < L) set(k++, aux[i++]); while (j < R) set(k++, aux[j++]); };
        ms(0, n);
      } else if (alg === "quick") {
        const qs = (lo, hi) => { if (lo > hi) return; if (lo === hi) { done(lo); return; } let i = lo;
          for (let j = lo; j < hi; j++) if (cmp(j, hi) < 0) { if (i !== j) swap(i, j); i++; }
          if (i !== hi) swap(i, hi); done(i); qs(lo, i - 1); qs(i + 1, hi); };
        qs(0, n - 1);
      } else {
        const sift = (i, end) => { for (;;) { let l = 2 * i + 1, m = i; if (l < end && cmp(l, m) > 0) m = l; if (l + 1 < end && cmp(l + 1, m) > 0) m = l + 1; if (m === i) return; swap(i, m); i = m; } };
        for (let i = (n >> 1) - 1; i >= 0; i--) sift(i, n);
        for (let end = n - 1; end > 0; end--) { swap(0, end); done(end); sift(0, end); }
      }
      for (let i = 0; i < n; i++) T.push({ t: "done", i });
      trace = T;
    }
    function reset() { stop(); makeData(); record(); pos = 0; disp = data.slice(); draw(null); }
    function counts(upto) { let c = 0, w = 0; for (let k = 0; k < upto; k++) { const e = trace[k]; if (e.t === "cmp") c++; else if (e.t === "swap") w += 2; else if (e.t === "set") w++; } return [c, w]; }
    const doneSet = new Set();
    function draw(ev) {
      const mx = Math.max(...disp);
      let h = "";
      for (let i = 0; i < n; i++) {
        let cls = doneSet.has(i) ? "done" : "";
        if (ev && (ev.t === "cmp") && (ev.i === i || ev.j === i)) cls = "cmp";
        if (ev && (ev.t === "swap") && (ev.i === i || ev.j === i)) cls = "wr";
        if (ev && ev.t === "set" && ev.i === i) cls = "wr";
        h += `<div class="sv-bar ${cls}" style="height:${(disp[i] / mx) * 100}%" title="${disp[i]}"></div>`;
      }
      bars.innerHTML = h;
      const [c, w] = counts(pos);
      stat.textContent = `step ${pos}/${trace.length} · comparisons ${c} · writes ${w}`;
      msg.textContent = !ev ? "Press Step or Play." : ev.t === "cmp" ? `compare a[${ev.i}]=${disp[ev.i]} with a[${ev.j}]=${disp[ev.j]}` :
        ev.t === "swap" ? `swap a[${ev.i}] and a[${ev.j}]` : ev.t === "set" ? `write ${ev.v} into a[${ev.i}]` : pos >= trace.length ? `sorted — ${c} comparisons for n = ${n} (n log₂ n ≈ ${Math.round(n * Math.log2(n))}, n²/2 = ${n * n / 2})` : `a[${ev.i}] is in its final position`;
    }
    function step() {
      if (pos >= trace.length) { stop(); return; }
      const ev = trace[pos++];
      if (ev.t === "swap") [disp[ev.i], disp[ev.j]] = [disp[ev.j], disp[ev.i]];
      else if (ev.t === "set") disp[ev.i] = ev.v;
      else if (ev.t === "done") doneSet.add(ev.i);
      draw(ev);
    }
    function stop() { if (timer) clearInterval(timer); timer = null; el.querySelector(".sv-play").textContent = "▶ Play"; }
    function play() { if (timer) { stop(); return; } if (pos >= trace.length) { pos = 0; disp = data.slice(); doneSet.clear(); }
      el.querySelector(".sv-play").textContent = "⏸ Pause";
      timer = setInterval(() => { const k = Math.max(1, Math.round(+el.querySelector(".sv-speed").value / 12)); for (let i = 0; i < k; i++) step(); }, Math.max(15, 600 / +el.querySelector(".sv-speed").value)); }
    el.querySelector(".sv-step").onclick = () => { stop(); step(); };
    el.querySelector(".sv-play").onclick = play;
    el.querySelector(".sv-reset").onclick = () => { stop(); pos = 0; disp = data.slice(); doneSet.clear(); draw(null); };
    el.querySelector(".sv-new").onclick = () => { doneSet.clear(); reset(); };
    el.querySelector(".sv-kind").onchange = () => { doneSet.clear(); reset(); };
    el.querySelector(".sv-alg").onchange = (e) => { alg = e.target.value; stop(); record(); pos = 0; disp = data.slice(); doneSet.clear(); draw(null); };
    el.querySelector(".sv-n").onchange = (e) => { n = +e.target.value; doneSet.clear(); reset(); };
    reset();
  };

  /* -------------------------------------------- binary search (lower bound) */
  W.bsearch = (el, a) => {
    let arr = [], target = 0, lo = 0, hi = 0, mid = -1, log = [], fin = false;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Binary search: lower_bound</b></div>
      <div class="w-row">find first index with a[i] ≥ <input class="bs-t" type="text" size="5"> <button class="cbtn bs-step">Step ▶</button><button class="cbtn bs-run">Run all</button><button class="cbtn bs-new">New array</button></div>
      <div class="bs-cells"></div><ol class="bs-log small"></ol>
      <p class="muted small">Invariant: every index &lt; lo holds a value &lt; target, every index ≥ hi holds a value ≥ target. The live range [lo, hi) halves each step, so 16 elements need at most 5 steps and a million need 20.</p>`;
    const cells = el.querySelector(".bs-cells"), logEl = el.querySelector(".bs-log"), tin = el.querySelector(".bs-t");
    function newArr() { let v = Math.floor(Math.random() * 5); arr = Array.from({ length: 16 }, () => (v += Math.floor(Math.random() * 7))); target = +(a.target || arr[Math.floor(Math.random() * 16)] + (Math.random() < 0.3 ? 1 : 0)); tin.value = target; restart(); }
    function restart() { lo = 0; hi = arr.length; mid = -1; log = []; fin = false; draw(); }
    function draw() {
      cells.innerHTML = arr.map((v, i) => { const out = i < lo || i >= hi; const tags = [i === lo && !fin ? "lo" : "", i === mid ? "mid" : "", i === hi && !fin ? "hi" : "", fin && i === lo ? "answer" : ""].filter(Boolean).join(" ");
        return `<div class="bs-c ${out ? "out" : ""} ${i === mid ? "mid" : ""} ${fin && i === lo ? "ans" : ""}"><span class="bs-i">${i}</span><b>${v}</b><span class="bs-tag">${tags}</span></div>`; }).join("") +
        `<div class="bs-c end ${fin && lo === arr.length ? "ans" : ""}"><span class="bs-i">${arr.length}</span><b>·</b><span class="bs-tag">${hi === arr.length && !fin ? "hi" : ""}${fin && lo === arr.length ? "answer" : ""}</span></div>`;
      logEl.innerHTML = log.map((l) => `<li>${l}</li>`).join("");
    }
    function step() {
      if (fin) return;
      if (lo >= hi) { fin = true; mid = -1; log.push(`lo == hi == ${lo}: answer index ${lo}${lo < arr.length ? ` (a[${lo}] = ${arr[lo]})` : " (past the end: every element is smaller)"}`); draw(); return; }
      mid = lo + ((hi - lo) >> 1);
      if (arr[mid] < target) { log.push(`mid = ${lo} + (${hi} − ${lo})/2 = ${mid}; a[${mid}] = ${arr[mid]} &lt; ${target} → lo = ${mid + 1}`); lo = mid + 1; }
      else { log.push(`mid = ${lo} + (${hi} − ${lo})/2 = ${mid}; a[${mid}] = ${arr[mid]} ≥ ${target} → hi = ${mid}`); hi = mid; }
      draw();
    }
    tin.oninput = () => { target = +tin.value || 0; restart(); };
    el.querySelector(".bs-step").onclick = step;
    el.querySelector(".bs-run").onclick = () => { let g = 0; while (!fin && g++ < 40) step(); };
    el.querySelector(".bs-new").onclick = newArr;
    newArr();
  };

  /* -------------------------------------------- growth of functions */
  W.bigo = (el) => {
    const F = [["log₂ n", (n) => Math.log2(n), "#3fb57a"], ["n", (n) => n, "#4c8bf5"], ["n log₂ n", (n) => n * Math.log2(n), "#f2a93b"], ["n²", (n) => n * n, "#d9534f"], ["2ⁿ", (n) => Math.pow(2, n), "#8e5bd6"]];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>How running time grows</b></div>
      <div class="w-row">plot n from 1 to <input class="bo-n" type="range" min="8" max="64" value="32"> <b class="bo-nv"></b>
      <label><input class="bo-log" type="checkbox" checked> logarithmic y-axis</label></div>
      <svg class="bo-svg" viewBox="0 0 640 260" width="640"></svg>
      <div class="w-row">table at n = <select class="bo-sel">${[10, 1000, 1e6, 1e9].map((v) => `<option value="${v}" ${v === 1e6 ? "selected" : ""}>${v.toLocaleString("en")}</option>`).join("")}</select> <span class="muted small">(time assumes 10⁹ simple operations per second)</span></div>
      <table class="bo-tab"></table>`;
    const svg = el.querySelector(".bo-svg");
    const fmtT = (ops) => { const s = ops / 1e9; if (!isFinite(s) || s > 3e17) return "longer than the age of the universe"; if (s < 1e-6) return (s * 1e9).toFixed(0) + " ns"; if (s < 1e-3) return (s * 1e6).toFixed(1) + " µs"; if (s < 1) return (s * 1e3).toFixed(1) + " ms"; if (s < 3600) return s.toFixed(1) + " s"; if (s < 86400 * 365) return (s / 3600).toFixed(1) + " hours"; return (s / 86400 / 365).toExponential(1) + " years"; };
    function render() {
      const N = +el.querySelector(".bo-n").value, lg = el.querySelector(".bo-log").checked; el.querySelector(".bo-nv").textContent = N;
      const top = lg ? Math.log10(Math.pow(2, N)) : N * N * 1.05;
      const X = (n) => 40 + (n - 1) / (N - 1) * 500, Y = (v) => { const t = lg ? Math.log10(Math.max(v, 1)) : Math.min(v, top); return 240 - t / top * 225; };
      let h = `<line x1="40" y1="240" x2="545" y2="240" stroke="currentColor" opacity=".3"/><line x1="40" y1="10" x2="40" y2="240" stroke="currentColor" opacity=".3"/>`;
      if (lg) for (let e = 0; e <= top; e += Math.max(1, Math.round(top / 6))) h += `<text x="36" y="${Y(Math.pow(10, e)) + 4}" text-anchor="end" font-size="10" fill="currentColor" opacity=".55">10${e ? "^" + e : "⁰"}</text><line x1="40" x2="545" y1="${Y(Math.pow(10, e))}" y2="${Y(Math.pow(10, e))}" stroke="currentColor" opacity=".08"/>`;
      const labels = [];
      F.forEach(([name, f, col]) => { let d = ""; for (let n = 1; n <= N; n += 0.25) d += (d ? "L" : "M") + X(n).toFixed(1) + "," + Y(f(n)).toFixed(1);
        h += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5"/>`; labels.push([Y(f(N)), name, col]); });
      labels.sort((p, q) => q[0] - p[0]);
      for (let i = 1; i < labels.length; i++) if (labels[i - 1][0] - labels[i][0] < 15) labels[i][0] = labels[i - 1][0] - 15;
      labels.forEach(([y, name, col]) => (h += `<text x="550" y="${Math.max(12, y + 4)}" font-size="13" font-weight="700" fill="${col}">${name}</text>`));
      h += `<text x="545" y="256" text-anchor="end" font-size="12" fill="currentColor" opacity=".6">n = ${N}</text>${lg ? "" : '<text x="44" y="22" font-size="12" fill="currentColor" opacity=".6">operations (y-axis clipped at n²)</text>'}`;
      svg.innerHTML = h;
      const n = +el.querySelector(".bo-sel").value;
      el.querySelector(".bo-tab").innerHTML = "<tr><th>complexity</th><th>operations</th><th>time</th></tr>" + F.map(([name, f, col]) => { const v = f(n);
        return `<tr><td style="color:${col};font-weight:700">O(${name})</td><td>${!isFinite(v) || v > 1e300 ? "≈ 10^" + Math.round(n * Math.log10(2)).toLocaleString("en") : v < 1e6 ? Math.round(v).toLocaleString("en") : v.toExponential(2)}</td><td>${fmtT(v)}</td></tr>`; }).join("");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- edit distance DP table */
  W.editdist = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Dynamic programming: edit distance</b></div>
      <div class="w-row">from <input class="ed-a" type="text" size="10" value="${esc(a.a || "kitten")}"> to <input class="ed-b" type="text" size="10" value="${esc(a.b || "sitting")}">
      <button class="cbtn ed-step">Fill next cell ▶</button><button class="cbtn ed-row">Fill row</button><button class="cbtn ed-all">Fill all</button><button class="cbtn ed-reset">⏮</button></div>
      <div class="ed-wrap"><table class="ed-tab"></table></div><div class="ed-msg small"></div>
      <p class="muted small">D[i][j] = edits to turn the first i letters of the top word into the first j letters of the other. Each cell needs only its three neighbours: ↖ (replace or match), ↑ (delete), ← (insert).</p>`;
    let A, B, D, k, cur;
    const tab = el.querySelector(".ed-tab"), msg = el.querySelector(".ed-msg");
  
  function init() {
      A = el.querySelector(".ed-a").value.slice(0, 12); B = el.querySelector(".ed-b").value.slice(0, 12);
      D = Array.from({ length: A.length + 1 }, (_, i) => Array.from({ length: B.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : null)));
      k = 0; cur = null; draw("Row 0 and column 0 are filled: turning a prefix into the empty string (or back) costs its length.");
    }
    const cells = () => A.length * B.length;
    function fillOne() {
      if (k >= cells()) return false;
      const i = Math.floor(k / B.length) + 1, j = (k % B.length) + 1; k++;
      const same = A[i - 1] === B[j - 1], d = D[i - 1][j - 1] + (same ? 0 : 1), up = D[i - 1][j] + 1, lf = D[i][j - 1] + 1;
      D[i][j] = Math.min(d, up, lf); cur = [i, j];
      msg.innerHTML = `D[${i}][${j}]: '${esc(A[i - 1])}' vs '${esc(B[j - 1])}' — ↖ ${D[i - 1][j - 1]}${same ? " + 0 (match)" : " + 1 (replace)"} = ${d}, ↑ ${D[i - 1][j]} + 1 = ${up}, ← ${D[i][j - 1]} + 1 = ${lf} → <b>${D[i][j]}</b>`;
      return true;
    }
    function path() { const P = new Set(); if (k < cells()) return P; let i = A.length, j = B.length; P.add(i + "," + j);
      while (i > 0 || j > 0) { if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (A[i - 1] === B[j - 1] ? 0 : 1)) { i--; j--; } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) i--; else j--; P.add(i + "," + j); } return P; }
    function draw(text) {
      const P = path();
      let h = `<tr><th></th><th>ε</th>${[...B].map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
      for (let i = 0; i <= A.length; i++) {
        h += `<tr><th>${i ? esc(A[i - 1]) : "ε"}</th>`;
        for (let j = 0; j <= B.length; j++) {
          let cls = D[i][j] === null ? "empty" : "";
          if (cur && cur[0] === i && cur[1] === j) cls += " cur";
          else if (cur && ((cur[0] - 1 === i && cur[1] - 1 === j) || (cur[0] - 1 === i && cur[1] === j) || (cur[0] === i && cur[1] - 1 === j))) cls += " dep";
          if (P.has(i + "," + j)) cls += " path";
          h += `<td class="${cls}">${D[i][j] === null ? "" : D[i][j]}</td>`;
        }
        h += "</tr>";
      }
      tab.innerHTML = h;
      if (text) msg.innerHTML = text;
      if (k >= cells() && A.length && B.length) msg.innerHTML += `<br><b>Edit distance = ${D[A.length][B.length]}</b>. The highlighted path from the bottom-right corner traces one optimal sequence of edits.`;
    }
    el.querySelector(".ed-step").onclick = () => { fillOne(); draw(); };
    el.querySelector(".ed-row").onclick = () => { const r = Math.floor(k / Math.max(1, B.length)); while (k < cells() && Math.floor(k / B.length) === r) fillOne(); draw(); };
    el.querySelector(".ed-all").onclick = () => { while (fillOne()); cur = null; draw(); };
    el.querySelector(".ed-reset").onclick = init;
    el.querySelectorAll("input").forEach((i) => (i.oninput = init));
    init();
  };


  /* -------------------------------------------- CUDA: grid / block / thread map */
  W.threadmap = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Grids, blocks, warps and threads</b></div>
      <div class="w-row">mode <select class="tm-mode"><option value="1">1-D</option><option value="2"${a.mode === "2" ? " selected" : ""}>2-D</option></select>
      <span class="tm-1d">n <input class="tm-n" type="number" value="${a.n || 40}" min="1" max="600" style="width:64px"> blockDim.x <select class="tm-bx">${[8, 16, 32, 64, 128].map((b) => `<option${b == (a.block || 16) ? " selected" : ""}>${b}</option>`).join("")}</select></span>
      <span class="tm-2d">width <input class="tm-w" type="number" value="20" min="1" max="64" style="width:52px"> height <input class="tm-h" type="number" value="10" min="1" max="40" style="width:52px">
      block <select class="tm-b2">${["8x4", "8x8", "16x4", "16x8", "32x2"].map((b) => `<option${b === "8x4" ? " selected" : ""}>${b}</option>`).join("")}</select></span></div>
      <div class="tm-grid"></div><div class="w-read tm-read"></div>
      <p class="muted small">Each square is one thread; colour = block, darker stripes = warps of 32 threads. Hover a thread to see its built-in variables. Hatched threads are launched but fail the bounds check, so they do nothing.</p>`;
    const g = el.querySelector(".tm-grid"), rd = el.querySelector(".tm-read");
    const pal = ["#4c8bf5", "#f2a93b", "#3fb57a", "#d9534f", "#8e6bd8", "#21a6b8", "#e36fb0", "#8a9a5b"];
    function render() {
      const mode = el.querySelector(".tm-mode").value;
      el.querySelector(".tm-1d").style.display = mode === "1" ? "" : "none";
      el.querySelector(".tm-2d").style.display = mode === "2" ? "" : "none";
      let h = "";
      if (mode === "1") {
        const n = Math.max(1, Math.min(600, +el.querySelector(".tm-n").value || 1)), bx = +el.querySelector(".tm-bx").value;
        const blocks = Math.ceil(n / bx);
        h += `<div class="tm-cap">gridDim.x = ⌈${n} / ${bx}⌉ = <b>${blocks}</b> blocks × ${bx} threads = ${blocks * bx} threads for ${n} elements</div><div class="tm-row1">`;
        for (let b = 0; b < blocks; b++) {
          h += `<div class="tm-block" style="border-color:${pal[b % 8]}"><div class="tm-bl">block ${b}</div><div class="tm-cells">`;
          for (let t = 0; t < bx; t++) {
            const i = b * bx + t, idle = i >= n, warp = Math.floor(t / 32);
            h += `<span class="tm-t${idle ? " idle" : ""}" style="background:${pal[b % 8]};opacity:${warp % 2 ? 0.7 : 1}" data-i="b=${b} t=${t} i=${i} w=${warp} n=${n}"></span>`;
          }
          h += "</div></div>";
        }
        h += "</div>";
      } else {
        const W2 = +el.querySelector(".tm-w").value || 1, H2 = +el.querySelector(".tm-h").value || 1;
        const [bx, by] = el.querySelector(".tm-b2").value.split("x").map(Number);
        const gx = Math.ceil(W2 / bx), gy = Math.ceil(H2 / by);
        h += `<div class="tm-cap">dim3 block(${bx}, ${by}); dim3 grid(⌈${W2}/${bx}⌉, ⌈${H2}/${by}⌉) = (<b>${gx}, ${gy}</b>)</div><table class="tm-2dt">`;
        for (let y = 0; y < gy * by; y++) {
          h += "<tr>";
          for (let x = 0; x < gx * bx; x++) {
            const bxi = Math.floor(x / bx), byi = Math.floor(y / by), tx = x % bx, ty = y % by, lin = ty * bx + tx, warp = Math.floor(lin / 32);
            const idle = x >= W2 || y >= H2, b = byi * gx + bxi;
            h += `<td class="tm-t${idle ? " idle" : ""}" style="background:${pal[b % 8]};opacity:${warp % 2 ? 0.7 : 1}" data-i="2d ${bxi} ${byi} ${tx} ${ty} ${x} ${y} ${warp} ${W2} ${H2}"></td>`;
          }
          h += "</tr>";
        }
        h += "</table>";
      }
      g.innerHTML = h;
      g.querySelectorAll(".tm-t").forEach((c) => (c.onmouseenter = () => {
        const d = c.dataset.i;
        if (d.startsWith("2d")) {
          const [, bx2, by2, tx, ty, x, y, w, W3, H3] = d.split(" ");
          rd.innerHTML = `<code>blockIdx = (${bx2}, ${by2})</code> · <code>threadIdx = (${tx}, ${ty})</code> · column <code>x = blockIdx.x*blockDim.x + threadIdx.x = ${x}</code>, row <code>y = ${y}</code> · warp ${w} of its block · ${+x < +W3 && +y < +H3 ? `element <code>[${y}][${x}]</code>, linear index <code>y*width + x = ${+y * +W3 + +x}</code>` : "<b>outside the image: idle</b>"}`;
        } else {
          const o = Object.fromEntries(d.split(" ").map((kv) => kv.split("=")));
          rd.innerHTML = `<code>blockIdx.x = ${o.b}</code> · <code>threadIdx.x = ${o.t}</code> · <code>i = blockIdx.x*blockDim.x + threadIdx.x = ${o.i}</code> · warp ${o.w} of its block · ${+o.i < +o.n ? "processes element " + o.i : "<b>i ≥ n: fails <code>if (i &lt; n)</code>, does nothing</b>"}`;
        }
      }));
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: global-memory coalescing */
  W.coalesce = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Coalescing: which 32-byte sectors does one warp touch?</b></div>
      <div class="w-row">access <select class="co-p">
        <option value="seq">a[i]  (consecutive)</option><option value="off">a[i + offset]</option><option value="str">a[i * stride]</option>
        <option value="aos">AoS: p[i].x (struct of 3 floats)</option><option value="soa">SoA: x[i]</option><option value="rnd">a[random]</option><option value="bc">a[0]  (broadcast)</option></select>
      element <select class="co-e"><option value="4">4 B (float)</option><option value="8">8 B (double)</option><option value="16">16 B (float4)</option></select>
      <span class="co-k">k <input class="co-kv" type="number" value="2" min="1" max="64" style="width:52px"></span></div>
      <svg class="co-svg" viewBox="0 0 680 190" width="100%"></svg><div class="w-read co-out"></div>
      <p class="muted small">The memory system moves data in 32-byte sectors (four per 128-byte cache line). A warp's request is served by every distinct sector its 32 addresses fall in; efficiency = bytes used ÷ bytes moved.</p>`;
    const svg = el.querySelector(".co-svg"), out = el.querySelector(".co-out");
    function render() {
      const p = el.querySelector(".co-p").value, es = +el.querySelector(".co-e").value, k = Math.max(1, +el.querySelector(".co-kv").value || 1);
      el.querySelector(".co-k").style.display = (p === "off" || p === "str") ? "" : "none";
      let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
      const addr = [];
      for (let t = 0; t < 32; t++) {
        let idx;
        if (p === "seq" || p === "soa") idx = t; else if (p === "off") idx = t + k; else if (p === "str") idx = t * k;
        else if (p === "aos") idx = t * 3; else if (p === "bc") idx = 0; else idx = Math.floor(rnd() * 512);
        addr.push(idx * es);
      }
      const sectors = new Set(addr.flatMap((b) => { const s = []; for (let x = Math.floor(b / 32); x <= Math.floor((b + es - 1) / 32); x++) s.push(x); return s; }));
      const lines = new Set([...sectors].map((s) => Math.floor(s / 4)));
      const used = new Set(addr.flatMap((b) => Array.from({ length: es }, (_, i) => b + i))).size;
      const moved = sectors.size * 32;
      const maxB = Math.max(...addr) + es, span = Math.max(256, Math.ceil(maxB / 128) * 128), shown = Math.min(span, 2048);
      const X = (b) => 20 + (b / shown) * 640;
      let h = "";
      for (let t = 0; t < 32; t++) h += `<rect x="${20 + t * 20}" y="8" width="17" height="17" rx="3" fill="#4c8bf5"/><text x="${28.5 + t * 20}" y="20" font-size="8" text-anchor="middle" fill="#fff">${t}</text>`;
      h += `<text x="20" y="40" font-size="10" fill="currentColor" opacity=".6">warp lanes 0–31 ↓ addresses</text>`;
      for (let s = 0; s * 32 < shown; s++) {
        const on = sectors.has(s);
        h += `<rect x="${X(s * 32)}" y="120" width="${640 * 32 / shown - 1}" height="34" fill="${on ? "#f2a93b" : "none"}" fill-opacity="${on ? 0.35 : 0}" stroke="currentColor" stroke-opacity="${s % 4 === 0 ? 0.6 : 0.2}"/>`;
      }
      for (let l = 0; l * 128 <= shown; l++) h += `<text x="${X(l * 128) + 2}" y="168" font-size="9" fill="currentColor" opacity=".55">${l * 128}</text>`;
      addr.forEach((b, t) => { if (b < shown) h += `<line x1="${28.5 + t * 20}" y1="26" x2="${X(b) + 640 * es / shown / 2}" y2="120" stroke="#4c8bf5" stroke-opacity=".45"/><rect x="${X(b)}" y="124" width="${Math.max(1.5, 640 * es / shown - 1)}" height="26" fill="#4c8bf5"/>`; });
      h += `<text x="20" y="184" font-size="10" fill="currentColor" opacity=".6">byte address (sector boundaries every 32 B, lines every 128 B)${maxB > shown ? " — showing the first " + shown + " B" : ""}</text>`;
      svg.innerHTML = h;
      const eff = Math.min(100, 100 * used / moved);
      out.innerHTML = `${sectors.size} sector${sectors.size > 1 ? "s" : ""} (${lines.size} cache line${lines.size > 1 ? "s" : ""}) → <b>${moved} bytes moved</b> for ${used} bytes used: efficiency <b style="color:${eff > 90 ? "var(--good)" : eff > 40 ? "var(--warn)" : "var(--bad)"}">${eff.toFixed(0)}%</b>.` +
        ({ seq: " Perfect: 32 consecutive elements map to the fewest possible sectors.", off: " A misaligned start costs at most one extra sector: still good.", str: k > 1 ? ` Stride ${k} wastes ${(100 - eff).toFixed(0)}% of the bandwidth.` : "", aos: " Reading one field of an array of structs drags the other fields along: use a structure of arrays.", soa: " Structure of arrays: each field is contiguous, so this is fully coalesced.", rnd: " Random gathers touch almost one sector per thread.", bc: " All lanes read the same word: one sector, broadcast to the warp." }[p] || "");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: shared-memory bank conflicts */
  W.banks = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Shared-memory banks and conflicts</b></div>
      <div class="w-row">access <select class="bk-p"><option value="row">tile[ty][tx]  (row)</option><option value="col" selected>tile[tx][ty]  (column)</option><option value="str">s[tx * stride]</option><option value="bc">s[0]  (broadcast)</option></select>
      tile width <select class="bk-w"><option>32</option><option>16</option><option>64</option></select>
      <label><input type="checkbox" class="bk-pad"> pad +1 column</label>
      <span class="bk-s">stride <input class="bk-sv" type="number" value="2" min="1" max="64" style="width:52px"></span>
      element <select class="bk-e"><option value="4">4 B</option><option value="8">8 B</option></select></div>
      <div class="bk-grid"></div><div class="w-read bk-out"></div>
      <p class="muted small">Shared memory has 32 banks, each 4 bytes wide; word <i>w</i> lives in bank <i>w</i> mod 32. Lanes of a warp hitting <i>different words in the same bank</i> are serialised; the same word is broadcast for free.</p>`;
    const grid = el.querySelector(".bk-grid"), out = el.querySelector(".bk-out");
    function render() {
      const p = el.querySelector(".bk-p").value, W2 = +el.querySelector(".bk-w").value, pad = el.querySelector(".bk-pad").checked;
      const st = Math.max(1, +el.querySelector(".bk-sv").value || 1), es = +el.querySelector(".bk-e").value;
      el.querySelector(".bk-s").style.display = p === "str" ? "" : "none";
      const pitch = W2 + (pad ? 1 : 0);
      const words = [];
      for (let t = 0; t < 32; t++) {
        let e;
        if (p === "row") e = 0 * pitch + t; else if (p === "col") e = t * pitch + 0; else if (p === "str") e = t * st; else e = 0;
        const w0 = e * es / 4; words.push(Array.from({ length: es / 4 }, (_, i) => w0 + i));
      }
      const perBank = Array.from({ length: 32 }, () => new Set());
      words.forEach((ws) => ws.forEach((w) => perBank[w % 32].add(w)));
      const degree = Math.max(...perBank.map((s) => s.size)) * (es === 8 ? 0.5 : 1);
      let h = '<div class="bk-banks">';
      for (let b = 0; b < 32; b++) {
        const lanes = words.map((ws, t) => ws.some((w) => w % 32 === b) ? t : -1).filter((t) => t >= 0);
        const n = perBank[b].size;
        h += `<div class="bk-bank${n > 1 ? " conf" : ""}" title="bank ${b}: lanes ${lanes.join(", ") || "none"}; distinct words ${[...perBank[b]].join(", ") || "-"}"><div class="bk-n">${b}</div><div class="bk-bar" style="height:${Math.min(64, n * 8)}px"></div><div class="bk-c">${n || ""}</div></div>`;
      }
      h += "</div>";
      grid.innerHTML = h;
      const d = Math.max(1, Math.round(Math.max(...perBank.map((s) => s.size)) / (es === 8 ? 2 : 1)));
      out.innerHTML = `Worst bank holds <b>${Math.max(...perBank.map((s) => s.size))}</b> distinct word(s) → <b>${d === 1 ? "no conflict" : d + "-way conflict"}</b>: the access takes about ${d} shared-memory cycle${d > 1 ? "s" : ""} instead of 1.` +
        (p === "col" && !pad && W2 % 32 === 0 ? " Every element of a column lies in the same bank. Tick <i>pad +1 column</i> to fix it." : "") +
        (p === "col" && pad ? " Padding shifts each row by one bank, so a column spreads over all 32 banks." : "");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: occupancy calculator */
  W.occupancy = (el, a) => {
    const GPUS = { "sm_75 (T4, RTX 20xx)": { thr: 1024, blk: 16, reg: 65536, smem: 64, warps: 32, regMax: 255 },
                   "sm_80 (A100)": { thr: 2048, blk: 32, reg: 65536, smem: 164, warps: 64, regMax: 255 },
                   "sm_86 (RTX 30xx, A10)": { thr: 1536, blk: 16, reg: 65536, smem: 100, warps: 48, regMax: 255 },
                   "sm_89 (RTX 40xx, L4)": { thr: 1536, blk: 24, reg: 65536, smem: 100, warps: 48, regMax: 255 },
                   "sm_90 (H100)": { thr: 2048, blk: 32, reg: 65536, smem: 228, warps: 64, regMax: 255 } };
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Occupancy calculator</b></div>
      <div class="w-row">GPU <select class="oc-g">${Object.keys(GPUS).map((k) => `<option${k.startsWith("sm_75") ? " selected" : ""}>${k}</option>`).join("")}</select></div>
      <div class="w-row">threads/block <input class="oc-t" type="range" min="32" max="1024" step="32" value="${a.threads || 256}"> <b class="oc-tv"></b>
      registers/thread <input class="oc-r" type="range" min="16" max="255" value="${a.regs || 32}"> <b class="oc-rv"></b>
      shared mem/block <input class="oc-s" type="range" min="0" max="160" value="${a.smem || 0}"> <b class="oc-sv"></b> KiB</div>
      <div class="oc-bars"></div><div class="w-read oc-out"></div>
      <p class="muted small">Occupancy = active warps per SM ÷ maximum warps per SM. Each resource caps how many blocks fit on one SM at once; the smallest cap wins. Registers are allocated per warp in units of 256 (so 32 regs × 32 threads = 1024 per warp).</p>`;
    function render() {
      const G = GPUS[el.querySelector(".oc-g").value];
      const T = +el.querySelector(".oc-t").value, R = +el.querySelector(".oc-r").value, S = +el.querySelector(".oc-s").value;
      el.querySelector(".oc-tv").textContent = T; el.querySelector(".oc-rv").textContent = R; el.querySelector(".oc-sv").textContent = S;
      const warpsPerBlock = Math.ceil(T / 32);
      const regsPerWarp = Math.ceil(R * 32 / 256) * 256;
      const lim = {
        "threads per SM": Math.floor(G.thr / T),
        "blocks per SM": G.blk,
        "registers": Math.floor(G.reg / (regsPerWarp * warpsPerBlock)),
        "shared memory": S > 0 ? Math.floor(G.smem / (S + 1)) : Infinity,
      };
      if (R > G.regMax) lim["registers"] = 0;
      const blocks = Math.max(0, Math.min(...Object.values(lim)));
      const occ = Math.min(1, blocks * warpsPerBlock / G.warps);
      const minK = Object.entries(lim).filter(([, v]) => v === blocks).map(([k]) => k);
      el.querySelector(".oc-bars").innerHTML = Object.entries(lim).map(([k, v]) => {
        const shownV = v === Infinity ? "∞" : v; const w = v === Infinity ? 100 : Math.min(100, 100 * v / G.blk);
        return `<div class="oc-bar"><span>${k}</span><div><i style="width:${w}%;background:${minK.includes(k) ? "var(--bad)" : "var(--accent)"}"></i></div><b>${shownV} blocks</b></div>`;
      }).join("");
      el.querySelector(".oc-out").innerHTML = blocks === 0 ? "<b style='color:var(--bad)'>This configuration cannot launch</b> (a single block needs more than one SM provides)." :
        `<b>${blocks}</b> blocks × ${warpsPerBlock} warps = <b>${blocks * warpsPerBlock}</b> of ${G.warps} warps per SM → occupancy <b>${(occ * 100).toFixed(0)}%</b>. Limited by: <b>${minK.join(", ")}</b>.`;
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: roofline model */
  W.roofline = (el, a) => {
    const GPUS = { "one CPU core (AVX2, FP64)": [0.064, 20], "laptop, 8 cores (FP64)": [0.5, 60], "AMD EPYC 9654, 96 cores (FP64)": [5.4, 460], "Intel Xeon 8480+, 56 cores (FP64)": [3.6, 307], "Fujitsu A64FX (FP64)": [3.4, 1024], "NVIDIA H100 SXM (FP64)": [34, 3350], "NVIDIA A100 (FP64)": [9.7, 1555] };
    const KERNELS = [["STREAM triad a=b+s*c (FP64)", 2 / 24], ["dot product (FP64)", 2 / 16], ["sparse matrix-vector (CSR)", 2 / 12], ["5-point stencil (FP64)", 6 / 16], ["7-point 3-D stencil (FP64)", 8 / 16], ["dense matmul, blocked (FP64)", 16], ["FFT (large)", 1.5], ["N-body (all pairs)", 20]];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>The roofline model</b></div>
      <div class="w-row">machine <select class="rf-g">${Object.keys(GPUS).map((k) => `<option>${k}</option>`).join("")}</select>
      kernel <select class="rf-k">${KERNELS.map(([n], i) => `<option value="${i}"${i === 0 ? " selected" : ""}>${n}</option>`).join("")}</select>
      or intensity <input class="rf-i" type="number" step="0.01" min="0.01" value="${KERNELS[0][1].toFixed(3)}" style="width:72px"> FLOP/byte</div>
      <svg class="rf-svg" viewBox="0 0 640 270" width="100%"></svg><div class="w-read rf-out"></div>
      <p class="muted small">Attainable performance = min(peak FLOP/s, bandwidth × arithmetic intensity). Left of the ridge point a kernel is <b>memory-bound</b>; right of it, <b>compute-bound</b>. Both axes are logarithmic.</p>`;
    const svg = el.querySelector(".rf-svg"), out = el.querySelector(".rf-out"), ki = el.querySelector(".rf-k"), ii = el.querySelector(".rf-i");
    function render() {
      const [peak, bw] = GPUS[el.querySelector(".rf-g").value];
      const I = Math.max(0.01, +ii.value || 0.01);
      const lx = (x) => 50 + (Math.log10(x) + 2) / 5 * 570, ly = (y) => 240 - (Math.log10(y) + 2) / 4 * 225;   // x: 0.01..1000, y: 0.01..100 TFLOP/s
      let h = "";
      for (let e = -2; e <= 3; e++) h += `<line x1="${lx(10 ** e)}" y1="15" x2="${lx(10 ** e)}" y2="240" stroke="currentColor" opacity=".1"/><text x="${lx(10 ** e)}" y="255" font-size="10" text-anchor="middle" fill="currentColor" opacity=".6">${10 ** e}</text>`;
      for (let e = -2; e <= 2; e++) h += `<line x1="50" y1="${ly(10 ** e)}" x2="620" y2="${ly(10 ** e)}" stroke="currentColor" opacity=".1"/><text x="45" y="${ly(10 ** e) + 3}" font-size="10" text-anchor="end" fill="currentColor" opacity=".6">${10 ** e}</text>`;
      const ridge = peak * 1000 / bw;
      const xs = [0.01, ridge, 1000];
      h += `<path d="M${lx(0.01)},${ly(Math.max(0.01, bw * 0.01 / 1000))} L${lx(ridge)},${ly(peak)} L${lx(1000)},${ly(peak)}" stroke="var(--accent)" stroke-width="3" fill="none"/>`;
      h += `<text x="${lx(ridge)}" y="${ly(peak) - 8}" font-size="10" text-anchor="middle" fill="currentColor">ridge ${ridge.toFixed(1)} FLOP/B</text>`;
      KERNELS.forEach(([n, ai], i) => { const p = Math.min(peak, bw * ai / 1000); h += `<circle cx="${lx(ai)}" cy="${ly(Math.max(0.01, p))}" r="${i == ki.value ? 7 : 4}" fill="${i == ki.value ? "#f2a93b" : "#999"}" opacity="${i == ki.value ? 1 : 0.6}"><title>${n}</title></circle>`; });
      const att = Math.min(peak, bw * I / 1000);
      h += `<circle cx="${lx(I)}" cy="${ly(Math.max(0.01, att))}" r="6" fill="none" stroke="#d9534f" stroke-width="2.5"/>`;
      h += `<text x="335" y="268" font-size="10" text-anchor="middle" fill="currentColor" opacity=".7">arithmetic intensity (FLOP / byte of DRAM traffic)</text><text x="12" y="130" font-size="10" fill="currentColor" opacity=".7" transform="rotate(-90 12 130)" text-anchor="middle">TFLOP/s</text>`;
      svg.innerHTML = h;
      out.innerHTML = `At ${I.toFixed(3)} FLOP/byte the ceiling is <b>${att >= 1 ? att.toFixed(2) + " TFLOP/s" : (att * 1000).toFixed(1) + " GFLOP/s"}</b> (${(100 * att / peak).toFixed(1)}% of peak). ` +
        (I < ridge ? `<b>Memory-bound</b>: only more reuse (higher intensity) or less traffic can make it faster; more FLOP/s won't help.` : `<b>Compute-bound</b>: now the arithmetic units (vectorised FMAs on every core) are the limit.`);
    }
    ki.oninput = () => { ii.value = KERNELS[+ki.value][1].toFixed(3); render(); };
    ii.oninput = render; el.querySelector(".rf-g").oninput = render;
    render();
  };

  /* -------------------------------------------- CUDA: parallel reduction tree */
  W.reducetree = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Tree reduction in shared memory</b></div>
      <div class="w-row">scheme <select class="rt-s"><option value="int">interleaved: if (t % (2·s) == 0) s[t] += s[t+s]</option><option value="seq">sequential: if (t &lt; s) s[t] += s[t+s]</option></select>
      <button class="cbtn rt-prev">◀</button><button class="cbtn run rt-next">Step ▶</button><button class="cbtn rt-reset">⏮</button></div>
      <svg class="rt-svg" viewBox="0 0 660 120" width="100%"></svg><div class="w-read rt-out"></div>
      <p class="muted small">16 elements, one per thread, with 8-thread "warps" (shown as two groups) to make divergence visible. Green = active thread this step, grey = idle. A warp is divergent if it has both.</p>`;
    let step = 0;
    const N = 16, WS = 8;
    function state(k, scheme) {
      let v = Array.from({ length: N }, (_, i) => ((i * 7) % 5) + 1);
      let actives = [];
      for (let st = 0, s = scheme === "int" ? 1 : N / 2; st < k; st++) {
        const act = [];
        const nv = v.slice();
        for (let t = 0; t < N; t++) {
          if (scheme === "int" ? (t % (2 * s) === 0) : (t < s)) { nv[t] = v[t] + v[t + s]; act.push(t); }
        }
        v = nv; actives = act;
        s = scheme === "int" ? s * 2 : s / 2;
      }
      return { v, actives };
    }
    function render() {
      const scheme = el.querySelector(".rt-s").value;
      step = Math.max(0, Math.min(4, step));
      const { v, actives } = state(step, scheme);
      let h = "";
      for (let t = 0; t < N; t++) {
        const x = 20 + t * 39 + (t >= WS ? 12 : 0);
        const on = actives.includes(t);
        h += `<rect x="${x}" y="40" width="34" height="34" rx="5" fill="${step === 0 ? "#4c8bf5" : on ? "#3fb57a" : "#bbb"}" opacity="${step === 0 || on ? 1 : 0.5}"/><text x="${x + 17}" y="62" text-anchor="middle" font-size="13" fill="#fff" font-weight="700">${v[t]}</text><text x="${x + 17}" y="90" text-anchor="middle" font-size="9" fill="currentColor" opacity=".6">t${t}</text>`;
      }
      h += `<text x="20" y="25" font-size="11" fill="currentColor" opacity=".7">warp 0</text><text x="${20 + 8 * 39 + 12}" y="25" font-size="11" fill="currentColor" opacity=".7">warp 1</text>`;
      svg.innerHTML = h;
      const div = [0, 1].filter((w) => { const a2 = actives.filter((t) => Math.floor(t / WS) === w).length; return a2 > 0 && a2 < WS; });
      const busy = [0, 1].filter((w) => actives.some((t) => Math.floor(t / WS) === w));
      out.innerHTML = step === 0 ? "Initial values: one per thread. Press Step." :
        `Step ${step}: ${actives.length} active threads in ${busy.length} warp(s); divergent warps: <b>${div.length ? div.join(", ") : "none"}</b>.` +
        (step === 4 ? ` Result s[0] = <b>${v[0]}</b>.` : "") +
        (scheme === "int" ? " Interleaved addressing keeps every warp busy but mostly idle (divergent), and its strided indices cause bank conflicts." : " Sequential addressing packs the active threads together: whole warps retire early instead of diverging.");
    }
    el.querySelector(".rt-next").onclick = () => { step++; render(); };
    el.querySelector(".rt-prev").onclick = () => { step--; render(); };
    el.querySelector(".rt-reset").onclick = () => { step = 0; render(); };
    el.querySelector(".rt-s").oninput = () => { step = 0; render(); };
    render();
  };

  /* -------------------------------------------- cache simulator for 2D traversal */
  W.cachesim = (el, a) => {
    const R = +(a.rows || 8), C = +(a.cols || 16);
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Cache simulator: traversal order vs. cache hits</b></div>
      <div class="w-row">order <select class="cs-ord"><option value="row">row by row: a[i][j], j inner</option><option value="col">column by column: a[i][j], i inner</option><option value="blk">blocked 4×4 tiles</option></select>
      cache line <select class="cs-line"><option value="4">16 B (4 ints)</option><option value="8">32 B (8 ints)</option><option value="16" selected>64 B (16 ints)</option></select>
      cache holds <select class="cs-cap"><option>2</option><option selected>4</option><option>8</option></select> lines (LRU)</div>
      <div class="w-row"><button class="cbtn cs-reset">⏮</button><button class="cbtn cs-step">Step ▶</button><button class="cbtn cs-play">▶ Play</button><button class="cbtn cs-all">Run all</button> <span class="cs-stat small"></span></div>
      <div class="cs-grid" style="grid-template-columns:repeat(${C},1fr)"></div>
      <div class="cs-cache small"></div>
      <p class="muted small">int a[${R}][${C}] in row-major order: each tint band is one cache line. A <b class="t-bad">miss</b> loads the whole line from memory (~100 ns); later accesses to the same line are <b class="t-good">hits</b> (~1 ns) — until the line is evicted.</p>`;
    let order = [], k = 0, cache = [], hits = 0, misses = 0, state = [], timer = null;
    const grid = el.querySelector(".cs-grid"), stat = el.querySelector(".cs-stat"), cv = el.querySelector(".cs-cache");
    const L = () => +el.querySelector(".cs-line").value, CAP = () => +el.querySelector(".cs-cap").value;
    function build() {
      const o = el.querySelector(".cs-ord").value; order = [];
      if (o === "row") { for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) order.push(i * C + j); }
      else if (o === "col") { for (let j = 0; j < C; j++) for (let i = 0; i < R; i++) order.push(i * C + j); }
      else { for (let bi = 0; bi < R; bi += 4) for (let bj = 0; bj < C; bj += 4) for (let i = bi; i < bi + 4; i++) for (let j = bj; j < bj + 4; j++) order.push(i * C + j); }
      k = 0; cache = []; hits = 0; misses = 0; state = new Array(R * C).fill(""); draw(-1);
    }
    function access() {
      if (k >= order.length) { stop(); return; }
      const idx = order[k++], line = Math.floor(idx / L()), pos = cache.indexOf(line);
      if (pos >= 0) { hits++; cache.splice(pos, 1); cache.push(line); state[idx] = "hit"; }
      else { misses++; cache.push(line); if (cache.length > CAP()) cache.shift(); state[idx] = "miss"; }
      draw(idx);
    }
    function draw(cur) {
      let h = "";
      for (let idx = 0; idx < R * C; idx++) {
        const line = Math.floor(idx / L()), cached = cache.includes(line);
        h += `<div class="cs-c b${line % 2} ${state[idx]} ${cached ? "in" : ""} ${idx === cur ? "cur" : ""}" title="a[${Math.floor(idx / C)}][${idx % C}] · line ${line}"></div>`;
      }
      grid.innerHTML = h;
      const tot = hits + misses;
      stat.innerHTML = `accesses ${tot}/${order.length} · <b class="t-good">hits ${hits}</b> · <b class="t-bad">misses ${misses}</b>${tot ? ` · hit rate ${(100 * hits / tot).toFixed(0)}%` : ""}`;
      cv.innerHTML = "cache (most recently used last): " + (cache.length ? cache.map((l) => `<span class="cs-line">line ${l}: a[${Math.floor(l * L() / C)}][${(l * L()) % C}…${(l * L()) % C + L() - 1}]</span>`).join(" ") : "<i>empty</i>");
    }
    function stop() { if (timer) clearInterval(timer); timer = null; el.querySelector(".cs-play").textContent = "▶ Play"; }
    el.querySelector(".cs-step").onclick = () => { stop(); access(); };
    el.querySelector(".cs-play").onclick = () => { if (timer) { stop(); return; } if (k >= order.length) build(); el.querySelector(".cs-play").textContent = "⏸ Pause"; timer = setInterval(access, 70); };
    el.querySelector(".cs-all").onclick = () => { stop(); while (k < order.length) access(); };
    el.querySelector(".cs-reset").onclick = () => { stop(); build(); };
    el.querySelectorAll("select").forEach((x) => (x.onchange = () => { stop(); build(); }));
    build();
  };


  /* -------------------------------------------- Amdahl's law */
  W.amdahl = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Amdahl's law: how much can threads help?</b></div>
      <div class="w-row">parallel fraction p <input class="am-p" type="range" min="0" max="100" value="${+(a.p || 90)}"> <b class="am-pv"></b>
      threads N <input class="am-n" type="range" min="1" max="64" value="${+(a.n || 8)}"> <b class="am-nv"></b></div>
      <svg class="am-svg" viewBox="0 0 640 250" width="640"></svg><div class="am-out small"></div>
      <p class="muted small">speedup(N) = 1 / ((1 − p) + p / N). The serial part (1 − p) never gets faster, so the speedup can never exceed 1 / (1 − p) — 10× for p = 90%, however many cores you add.</p>`;
    const svg = el.querySelector(".am-svg"), out = el.querySelector(".am-out");
    const sp = (p, n) => 1 / ((1 - p) + p / n);
    function render() {
      const p = +el.querySelector(".am-p").value / 100, N = +el.querySelector(".am-n").value;
      el.querySelector(".am-pv").textContent = Math.round(p * 100) + "%"; el.querySelector(".am-nv").textContent = N;
      const X = (n) => 40 + (n - 1) / 63 * 560, Y = (s) => 230 - (s - 1) / 39 * 210;
      let h = `<line x1="40" y1="230" x2="600" y2="230" stroke="currentColor" opacity=".3"/><line x1="40" y1="20" x2="40" y2="230" stroke="currentColor" opacity=".3"/>`;
      for (const t of [1, 10, 20, 30, 40]) h += `<text x="34" y="${Y(t) + 4}" text-anchor="end" font-size="10" fill="currentColor" opacity=".6">${t}×</text>`;
      for (const t of [1, 16, 32, 48, 64]) h += `<text x="${X(t)}" y="245" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">${t}</text>`;
      h += `<path d="M${X(1)},${Y(1)} L${X(40)},${Y(40)}" stroke="currentColor" opacity=".25" stroke-dasharray="4 4" fill="none"/><text x="${X(38)}" y="${Y(40) + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity=".5">ideal (linear)</text>`;
      const curve = (pp, col, w) => { let d = ""; for (let n = 1; n <= 64; n++) d += (d ? "L" : "M") + X(n).toFixed(1) + "," + Y(Math.min(40, sp(pp, n))).toFixed(1); return `<path d="${d}" fill="none" stroke="${col}" stroke-width="${w}"/>`; };
      [[0.5, "#999"], [0.75, "#aaa"], [0.95, "#bbb"], [0.99, "#ccc"]].forEach(([pp, c]) => { h += curve(pp, c, 1.2); h += `<text x="604" y="${Y(Math.min(40, sp(pp, 64))) + 4}" font-size="10" fill="currentColor" opacity=".55">${pp * 100}%</text>`; });
      h += curve(p, "#2856b6", 3);
      h += `<circle cx="${X(N)}" cy="${Y(Math.min(40, sp(p, N)))}" r="6" fill="#f2b632" stroke="#2856b6" stroke-width="2"/>`;
      svg.innerHTML = h;
      out.innerHTML = `With p = ${Math.round(p * 100)}% and N = ${N}: speedup <b>${sp(p, N).toFixed(2)}×</b>, efficiency ${(100 * sp(p, N) / N).toFixed(0)}% per thread. Upper limit with infinitely many threads: <b>${p < 1 ? (1 / (1 - p)).toFixed(1) + "×" : "∞"}</b>.`;
    }
    el.querySelectorAll("input").forEach((i) => (i.oninput = render));
    render();
  };


  /* ============================================ HPC widgets ============================================ */
  const COLORS = ["#4c8bf5", "#f2a93b", "#3fb57a", "#d9534f", "#9b6fd6", "#20a5b8", "#e07cb3", "#8a8f3a", "#5d6d7e", "#c0703a", "#2e8b57", "#b03060", "#4682b4", "#daa520", "#6a5acd", "#708090"];

  /* -------------------------------------------- OpenMP loop schedules */
  W.schedule = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>OpenMP loop schedules: which thread runs which iteration?</b></div>
      <div class="w-row">schedule <select class="sc-k"><option>static</option><option>static,chunk</option><option>dynamic,chunk</option><option>guided,chunk</option></select>
      iterations <input class="sc-n" type="number" min="4" max="200" value="${+(a.n || 48)}" style="width:64px">
      threads <input class="sc-t" type="number" min="1" max="8" value="${+(a.t || 4)}" style="width:48px">
      chunk <input class="sc-c" type="number" min="1" max="50" value="${+(a.c || 4)}" style="width:48px">
      cost <select class="sc-w"><option value="flat">equal work</option><option value="tri">grows with i (triangle)</option><option value="rand">irregular</option></select></div>
      <svg class="sc-svg" viewBox="0 0 680 210" width="100%"></svg><div class="w-read sc-out"></div>
      <p class="muted small">Top: the iterations, coloured by the thread that executes them. Bottom: each thread's timeline (dynamic and guided are simulated: a free thread grabs the next chunk). The run ends when the slowest thread finishes; the grey part is idle time.</p>`;
    const svg = el.querySelector(".sc-svg"), out = el.querySelector(".sc-out");
    function cost(i, n, kind) {
      if (kind === "tri") return 1 + 3 * i / n;
      if (kind === "rand") { const x = Math.sin(i * 12.9898) * 43758.5453; return 0.3 + 3 * (x - Math.floor(x)) ** 2; }
      return 1;
    }
    function render() {
      const kind = el.querySelector(".sc-k").value, n = Math.max(4, Math.min(200, +el.querySelector(".sc-n").value || 48));
      const T = Math.max(1, Math.min(8, +el.querySelector(".sc-t").value || 4)), c = Math.max(1, +el.querySelector(".sc-c").value || 1);
      const wk = el.querySelector(".sc-w").value;
      const owner = new Array(n), tl = Array.from({ length: T }, () => []), busy = new Array(T).fill(0);
      const give = (t, lo, hi) => { let s = busy[t]; for (let i = lo; i < hi; i++) { owner[i] = t; const d = cost(i, n, wk); tl[t].push([i, s, d]); s += d; } busy[t] = s; };
      if (kind === "static") {      /* contiguous blocks, sizes differ by at most 1 */
        const q = Math.floor(n / T), r = n % T; let lo = 0;
        for (let t = 0; t < T; t++) { const len = q + (t < r ? 1 : 0); give(t, lo, lo + len); lo += len; }
      } else if (kind === "static,chunk") {
        for (let k = 0, t = 0; k < n; k += c, t = (t + 1) % T) give(t, k, Math.min(n, k + c));
      } else {
        let next = 0;
        while (next < n) {
          let t = 0; for (let u = 1; u < T; u++) if (busy[u] < busy[t]) t = u;      /* the first thread to become free */
          let len = c;
          if (kind.startsWith("guided")) len = Math.max(c, Math.ceil((n - next) / T));
          give(t, next, Math.min(n, next + len)); next += len;
        }
      }
      const span = Math.max(...busy), total = busy.reduce((x, y) => x + y, 0);
      const cw = 640 / n;
      let h = "";
      for (let i = 0; i < n; i++) h += `<rect x="${20 + i * cw}" y="10" width="${Math.max(1, cw - 1)}" height="30" fill="${COLORS[owner[i]]}"><title>iteration ${i} → thread ${owner[i]}</title></rect>`;
      h += `<text x="20" y="54" font-size="10" fill="currentColor" opacity=".6">i = 0</text><text x="660" y="54" font-size="10" text-anchor="end" fill="currentColor" opacity=".6">i = ${n - 1}</text>`;
      const rowH = Math.min(18, 130 / T), sx = 600 / span;
      for (let t = 0; t < T; t++) {
        const y = 66 + t * (rowH + 3);
        h += `<text x="14" y="${y + rowH * 0.75}" font-size="10" text-anchor="end" fill="currentColor">T${t}</text>`;
        h += `<rect x="20" y="${y}" width="600" height="${rowH}" fill="currentColor" opacity=".08"/>`;
        tl[t].forEach(([i, s, d]) => { h += `<rect x="${20 + s * sx}" y="${y}" width="${Math.max(0.8, d * sx - 0.6)}" height="${rowH}" fill="${COLORS[t]}"><title>iteration ${i}</title></rect>`; });
      }
      svg.innerHTML = h;
      const eff = total / (T * span);
      out.innerHTML = `Finishes at <b>${span.toFixed(1)}</b> time units; perfect balance would be ${(total / T).toFixed(1)}. Load balance (efficiency) <b>${(100 * eff).toFixed(0)}%</b>. ` +
        (kind === "static" ? "Static: one contiguous block per thread, no scheduling overhead; great when every iteration costs the same." :
         kind === "static,chunk" ? "Static with a chunk size: chunks dealt round-robin, decided before the loop starts." :
         kind.startsWith("dynamic") ? "Dynamic: each thread takes the next chunk when it finishes one: balances irregular work, but every chunk costs a synchronised grab." :
         "Guided: chunks start large (remaining / threads) and shrink to the minimum chunk size: fewer grabs than dynamic, still adaptive.");
    }
    el.querySelectorAll("input,select").forEach((x) => (x.oninput = render));
    render();
  };

  /* -------------------------------------------- false sharing */
  W.falseshare = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>False sharing: per-thread counters and cache lines</b></div>
      <div class="w-row">threads <input class="fs-t" type="number" min="2" max="16" value="8" style="width:48px">
      element <select class="fs-e"><option value="8">8-byte (double / long)</option><option value="4">4-byte (int / float)</option></select>
      padding to <select class="fs-p"><option value="0">no padding</option><option value="64">64 bytes (one line)</option><option value="128">128 bytes</option></select></div>
      <div class="fs-mem"></div><div class="w-read fs-out"></div>
      <p class="muted small">Caches keep whole 64-byte lines. When two threads write different variables that live in the same line, the line has to move between their cores on every write (the coherence protocol invalidates the other copy), although no data is actually shared.</p>`;
    function render() {
      const T = +el.querySelector(".fs-t").value, e = +el.querySelector(".fs-e").value, p = +el.querySelector(".fs-p").value;
      const stride = Math.max(e, p), bytes = T * stride, lines = Math.ceil(bytes / 64);
      let h = "";
      for (let L = 0; L < lines; L++) {
        h += `<div class="fs-line"><span class="fs-lab">line ${L} (bytes ${L * 64}–${L * 64 + 63})</span><div class="fs-cells">`;
        for (let b = 0; b < 64; b += 4) {
          const addr = L * 64 + b, t = Math.floor(addr / stride), used = addr - t * stride < e && t < T;
          h += `<span class="fs-c" style="background:${used ? COLORS[t] : "transparent"}" title="byte ${addr}${used ? ": thread " + t : ": padding"}">${used && (addr - t * stride) === 0 ? t : ""}</span>`;
        }
        h += `</div></div>`;
      }
      el.querySelector(".fs-mem").innerHTML = h;
      let worst = 0;
      for (let L = 0; L < lines; L++) { const s = new Set(); for (let t = 0; t < T; t++) { const lo = t * stride, hi = lo + e - 1; if (Math.floor(lo / 64) <= L && Math.floor(hi / 64) >= L) s.add(t); } worst = Math.max(worst, s.size); }
      el.querySelector(".fs-out").innerHTML = worst > 1
        ? `<span class="bad">False sharing:</span> up to <b>${worst} threads</b> write into the same cache line. Each write invalidates the line in the other cores, so the updates are serialised through the coherence protocol and the loop can run several times slower than with one thread.`
        : `<span class="good">No false sharing:</span> every thread's counter has a cache line to itself (${bytes} bytes for ${T} counters). Alternatives that avoid wasting memory: accumulate in a local variable and write once at the end, or use <code>reduction</code>.`;
    }
    el.querySelectorAll("input,select").forEach((x) => (x.oninput = render));
    render();
  };

  /* -------------------------------------------- MPI collectives, step by step */
  W.collective = (el, a) => {
    const OPS = ["Bcast (binomial tree)", "Reduce (binomial tree)", "Scatter", "Gather", "Allgather (ring)", "Allreduce (recursive doubling)", "Alltoall", "Scan (inclusive)", "Barrier (dissemination)"];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>MPI collectives, step by step</b></div>
      <div class="w-row">operation <select class="co-o">${OPS.map((o, i) => `<option value="${i}"${i === +(a.op || 0) ? " selected" : ""}>${o}</option>`).join("")}</select>
      processes <select class="co-p">${[2, 3, 4, 5, 6, 7, 8].map((p) => `<option${p === +(a.p || 8) ? " selected" : ""}>${p}</option>`).join("")}</select>
      <button class="cbtn co-prev">◀ step</button><button class="cbtn co-next">step ▶</button><button class="cbtn co-play">▶ play</button></div>
      <svg class="co-svg" viewBox="0 0 680 260" width="100%"></svg><div class="w-read co-out"></div>`;
    const svg = el.querySelector(".co-svg"), out = el.querySelector(".co-out");
    let step = 0, timer = null;
    /* a plan is a list of steps; each step is a list of [from, to] messages; state[r] = set of data items r holds */
    function plan(op, P) {
      const steps = [], st = [], label = [];
      const init = Array.from({ length: P }, (_, r) => new Set(op === 0 ? (r === 0 ? ["A"] : []) : op === 2 ? (r === 0 ? Array.from({ length: P }, (_, k) => "x" + k) : []) : ["x" + r]));
      st.push(init.map((s) => new Set(s)));
      const cur = () => st[st.length - 1].map((s) => new Set(s));
      if (op === 0 || op === 1) {          /* binomial tree rooted at 0 */
        let mask = 1; const rounds = [];
        while (mask < P) { const m = []; for (let r = 0; r < mask; r++) if (r + mask < P) m.push([r, r + mask]); rounds.push(m); mask <<= 1; }
        const order = op === 0 ? rounds : rounds.slice().reverse().map((m) => m.map(([x, y]) => [y, x]));
        order.forEach((m) => { const s = cur(); m.forEach(([f, t]) => { if (op === 0) s[t].add("A"); else { s[f].forEach((v) => s[t].add(v)); s[f] = new Set(["·"]); } }); steps.push(m); st.push(s); });
      } else if (op === 2) { const m = []; for (let r = 1; r < P; r++) m.push([0, r]); const s = cur(); for (let r = 1; r < P; r++) { s[r].add("x" + r); s[0].delete("x" + r); } steps.push(m); st.push(s); }
      else if (op === 3) { const m = []; for (let r = 1; r < P; r++) m.push([r, 0]); const s = cur(); for (let r = 1; r < P; r++) s[0].add("x" + r); steps.push(m); st.push(s); }
      else if (op === 4) { for (let k = 0; k < P - 1; k++) { const m = [], s = cur(); for (let r = 0; r < P; r++) { m.push([r, (r + 1) % P]); s[(r + 1) % P].add("x" + ((r - k + P) % P)); } steps.push(m); st.push(s); } }
      else if (op === 5) {
        let d = 1;
        while (d < P) { const m = [], s = cur(); for (let r = 0; r < P; r++) { const q = r ^ d; if (q < P) { m.push([r, q]); st[st.length - 1][r].forEach((v) => s[q].add(v)); } } steps.push(m); st.push(s); d <<= 1; }
      } else if (op === 6) { const m = [], s = cur(); for (let r = 0; r < P; r++) for (let q = 0; q < P; q++) if (r !== q) m.push([r, q]); for (let r = 0; r < P; r++) s[r] = new Set(Array.from({ length: P }, (_, q) => q + "→" + r)); steps.push(m); st.push(s); }
      else if (op === 7) { for (let r = 0; r < P - 1; r++) { const s = cur(); st[st.length - 1][r].forEach((v) => s[r + 1].add(v)); steps.push([[r, r + 1]]); st.push(s); } }
      else if (op === 8) { let k = 1; while (k < P) { const m = []; for (let r = 0; r < P; r++) m.push([r, (r + k) % P]); steps.push(m); st.push(cur()); k <<= 1; } }
      return { steps, st };
    }
    function render() {
      const op = +el.querySelector(".co-o").value, P = +el.querySelector(".co-p").value;
      const { steps, st } = plan(op, P);
      step = Math.max(0, Math.min(step, steps.length));
      const cx = (r) => 340 + 200 * Math.cos(2 * Math.PI * r / P - Math.PI / 2), cy = (r) => 125 + 95 * Math.sin(2 * Math.PI * r / P - Math.PI / 2);
      let h = `<defs><marker id="coarr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#d9534f"/></marker></defs>`;
      if (step > 0) steps[step - 1].forEach(([f, t]) => {
        const x1 = cx(f), y1 = cy(f), x2 = cx(t), y2 = cy(t), dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1;
        h += `<line x1="${x1 + dx / L * 28}" y1="${y1 + dy / L * 28}" x2="${x2 - dx / L * 30}" y2="${y2 - dy / L * 30}" stroke="#d9534f" stroke-width="2" marker-end="url(#coarr)" opacity=".85"/>`;
      });
      const s = st[step];
      for (let r = 0; r < P; r++) {
        const items = [...s[r]];
        const txt = op === 1 || op === 5 || op === 7 ? (items.filter((v) => v !== "·").length ? "Σ" + items.filter((v) => v !== "·").map((v) => v.slice(1)).sort((x, y) => x - y).join(",") : "–") : items.length > 4 ? items.length + " items" : items.join(" ") || "–";
        h += `<circle cx="${cx(r)}" cy="${cy(r)}" r="26" fill="${COLORS[r]}" opacity=".9"/><text x="${cx(r)}" y="${cy(r) - 2}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">rank ${r}</text>`;
        h += `<text x="${cx(r)}" y="${cy(r) + 12}" text-anchor="middle" font-size="10" fill="#fff">${esc(txt.length > 14 ? txt.slice(0, 13) + "…" : txt)}</text>`;
      }
      svg.innerHTML = h;
      const msgs = steps.reduce((x, m) => x + m.length, 0);
      const notes = ["The root sends to rank 1; then both send; then four… the number of holders doubles each round: ⌈log₂ P⌉ rounds.",
        "The mirror image of a broadcast: partial sums flow towards the root, halving the number of active ranks each round: ⌈log₂ P⌉ rounds.",
        "The root sends a different piece to each rank (here naively, P − 1 messages from the root).",
        "Every rank sends its piece to the root, which ends up with all of them.",
        "Ring algorithm: in each of P − 1 steps every rank passes on the piece it received last; bandwidth-optimal for large messages.",
        "Recursive doubling: in round k each rank exchanges everything it has with the rank whose number differs in bit k; after log₂ P rounds everyone has the total (shown for P a power of two; other sizes need an extra step).",
        "Every rank sends a different piece to every other rank: P(P − 1) messages, the most communication-intensive collective.",
        "Inclusive scan: rank r ends with x0 + … + xr. Shown as a simple chain (P − 1 steps); real implementations use log₂ P rounds.",
        "Dissemination barrier: in round k rank r signals rank r + 2^k; after ⌈log₂ P⌉ rounds every rank has (indirectly) heard from all others."];
      out.innerHTML = `Step <b>${step}</b> of ${steps.length}${step ? ` · ${steps[step - 1].length} message(s) in this step` : " · initial state"} · ${msgs} messages in total. ${notes[op]}`;
    }
    el.querySelector(".co-next").onclick = () => { step++; render(); };
    el.querySelector(".co-prev").onclick = () => { step--; render(); };
    el.querySelector(".co-play").onclick = () => {
      clearInterval(timer); step = 0; render();
      timer = setInterval(() => { step++; render(); const op = +el.querySelector(".co-o").value, P = +el.querySelector(".co-p").value; if (step >= plan(op, P).steps.length) clearInterval(timer); }, 900);
    };
    el.querySelectorAll("select").forEach((x) => (x.oninput = () => { step = 0; clearInterval(timer); render(); }));
    render();
  };

  /* -------------------------------------------- domain decomposition and halos */
  W.halo = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Domain decomposition: computation vs communication</b></div>
      <div class="w-row">global grid N × N, N = <input class="ha-n" type="number" min="8" max="100000" value="${+(a.n || 4096)}" style="width:80px">
      processes P <input class="ha-p" type="number" min="1" max="65536" value="${+(a.p || 16)}" style="width:70px">
      halo width <input class="ha-w" type="number" min="1" max="4" value="1" style="width:44px">
      split <select class="ha-s"><option value="1d">1-D strips</option><option value="2d" selected>2-D blocks (MPI_Dims_create)</option></select></div>
      <svg class="ha-svg" viewBox="0 0 680 250" width="100%"></svg><div class="w-read ha-out"></div>
      <p class="muted small">Each process updates its own cells, but a stencil needs the neighbours' boundary values, so every step it receives a <b>halo</b> (ghost layer) from each neighbour. Computation grows with the area of a block, communication with its perimeter.</p>`;
    function dims(P) { let best = [1, P]; for (let a1 = 1; a1 * a1 <= P; a1++) if (P % a1 === 0) best = [a1, P / a1]; return best; }
    function render() {
      const N = +el.querySelector(".ha-n").value, P = Math.max(1, +el.querySelector(".ha-p").value), w = +el.querySelector(".ha-w").value;
      const twoD = el.querySelector(".ha-s").value === "2d";
      const [py, px] = twoD ? dims(P) : [P, 1];
      const bx = N / px, by = N / py;
      const comp = bx * by, nb = (px > 1 ? 2 : 0) + (py > 1 ? 2 : 0);
      const comm = w * ((px > 1 ? 2 * by : 0) + (py > 1 ? 2 * bx : 0));
      let h = "";
      const S = 220, ox = 20, oy = 15, gx = Math.min(px, 16), gy = Math.min(py, 16);
      for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
        const x = ox + i * S / gx, y = oy + j * S / gy, k = j * gx + i;
        h += `<rect x="${x}" y="${y}" width="${S / gx}" height="${S / gy}" fill="${COLORS[k % 16]}" opacity="${k === Math.floor(gy / 2) * gx + Math.floor(gx / 2) ? 0.95 : 0.35}" stroke="var(--card)"/>`;
      }
      if (px > 16 || py > 16) h += `<text x="${ox + S / 2}" y="${oy + S + 14}" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">(first 16 × 16 blocks shown)</text>`;
      /* zoom of one block with its halo */
      const zx = 300, zy = 25, Z = 180, hw = Math.min(30, Math.max(6, Z * w / Math.max(bx, by) * 4));
      h += `<rect x="${zx}" y="${zy}" width="${Z}" height="${Z}" fill="${COLORS[0]}" opacity=".85"/>`;
      if (px > 1) { h += `<rect x="${zx - hw}" y="${zy}" width="${hw}" height="${Z}" fill="#d9534f" opacity=".55"/><rect x="${zx + Z}" y="${zy}" width="${hw}" height="${Z}" fill="#d9534f" opacity=".55"/>`; }
      if (py > 1) { h += `<rect x="${zx}" y="${zy - hw}" width="${Z}" height="${hw}" fill="#d9534f" opacity=".55"/><rect x="${zx}" y="${zy + Z}" width="${Z}" height="${hw}" fill="#d9534f" opacity=".55"/>`; }
      h += `<text x="${zx + Z / 2}" y="${zy + Z / 2}" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">${Math.round(bx)} × ${Math.round(by)}</text>`;
      h += `<text x="${zx + Z / 2}" y="${zy + Z / 2 + 16}" text-anchor="middle" font-size="11" fill="#fff">owned cells</text>`;
      h += `<text x="${zx + Z + 40}" y="${zy + 40}" font-size="11" fill="currentColor">red: halo received</text><text x="${zx + Z + 40}" y="${zy + 56}" font-size="11" fill="currentColor">from ${nb} neighbour${nb === 1 ? "" : "s"}</text>`;
      el.querySelector(".ha-svg").innerHTML = h;
      el.querySelector(".ha-out").innerHTML = `Grid of processes: <b>${py} × ${px}</b>. Each process owns about <b>${Math.round(comp).toLocaleString()}</b> cells and receives about <b>${Math.round(comm).toLocaleString()}</b> halo values per step from ${nb} neighbours. ` +
        `Communication / computation = <b>${(comm / comp).toFixed(4)}</b>` + (comm / comp > 0.05 ? ` <span class="bad">(high: the blocks are too small, or too elongated)</span>` : ` <span class="good">(low: computation dominates)</span>`) +
        `. With 1-D strips the halo per process stays 2·N·w however many processes you use; with 2-D blocks it shrinks like N/√P.`;
    }
    el.querySelectorAll("input,select").forEach((x) => (x.oninput = render));
    render();
  };

  /* -------------------------------------------- latency-bandwidth (alpha-beta) model */
  W.alphabeta = (el, a) => {
    const NETS = { "shared memory (one node)": [0.3, 10], "InfiniBand HDR 200 Gb/s": [1.0, 24], "Slingshot 200 Gb/s": [1.5, 24], "10 Gb Ethernet (TCP)": [15, 1.1] };
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Message time: T(n) = α + n / β</b></div>
      <div class="w-row">network <select class="ab-n">${Object.keys(NETS).map((k) => `<option>${k}</option>`).join("")}</select>
      message size <input class="ab-s" type="range" min="0" max="27" value="${+(a.s || 13)}"> <b class="ab-sv"></b>
      messages <input class="ab-k" type="number" min="1" max="1000000" value="1" style="width:80px"></div>
      <svg class="ab-svg" viewBox="0 0 680 230" width="100%"></svg><div class="w-read ab-out"></div>
      <p class="muted small">α is the latency (start-up cost of any message), β the bandwidth. Below n½ = α·β bytes a message costs mostly latency, above it mostly bandwidth. Sending k small messages costs k·α: aggregate them into one.</p>`;
    const fmtB = (b) => b >= 1 << 20 ? (b / (1 << 20)).toFixed(b >= 10 << 20 ? 0 : 1) + " MiB" : b >= 1024 ? (b / 1024).toFixed(b >= 10240 ? 0 : 1) + " KiB" : b + " B";
    const fmtT = (us) => us >= 1e6 ? (us / 1e6).toFixed(2) + " s" : us >= 1000 ? (us / 1000).toFixed(2) + " ms" : us.toFixed(2) + " µs";
    function render() {
      const [al, beta] = NETS[el.querySelector(".ab-n").value];           /* µs, GB/s */
      const n = 2 ** +el.querySelector(".ab-s").value, k = Math.max(1, +el.querySelector(".ab-k").value || 1);
      el.querySelector(".ab-sv").textContent = fmtB(n);
      const T = (b) => al + b / (beta * 1e3);                              /* µs */
      const X = (lb) => 40 + lb / 27 * 600, Y = (lt) => 200 - (lt + 1) / 7 * 185;   /* log10 µs from -1..6 */
      let h = "";
      for (let e = 0; e <= 27; e += 3) h += `<text x="${X(e)}" y="218" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">${fmtB(2 ** e)}</text>`;
      for (let e = -1; e <= 6; e++) h += `<line x1="40" y1="${Y(e)}" x2="640" y2="${Y(e)}" stroke="currentColor" opacity=".08"/><text x="36" y="${Y(e) + 3}" text-anchor="end" font-size="10" fill="currentColor" opacity=".6">${fmtT(10 ** e)}</text>`;
      Object.entries(NETS).forEach(([nm, [a1, b1]], i) => {
        let d = ""; for (let e = 0; e <= 27; e += 0.25) d += (d ? "L" : "M") + X(e).toFixed(1) + "," + Y(Math.log10(a1 + 2 ** e / (b1 * 1e3))).toFixed(1);
        h += `<path d="${d}" fill="none" stroke="${COLORS[i]}" stroke-width="${nm === el.querySelector(".ab-n").value ? 3 : 1.2}" opacity="${nm === el.querySelector(".ab-n").value ? 1 : 0.5}"/>`;
      });
      h += `<circle cx="${X(Math.log2(n))}" cy="${Y(Math.log10(T(n)))}" r="6" fill="#f2b632" stroke="#333"/>`;
      el.querySelector(".ab-svg").innerHTML = h;
      const half = al * beta * 1e3, bw = n / T(n) / 1e3;
      el.querySelector(".ab-out").innerHTML = `One message of ${fmtB(n)}: <b>${fmtT(T(n))}</b> (latency ${fmtT(al)} + transfer ${fmtT(n / (beta * 1e3))}), effective bandwidth <b>${bw.toFixed(2)} GB/s</b> of ${beta} GB/s. ` +
        `n½ = ${fmtB(Math.round(half))}. ${k > 1 ? `${k.toLocaleString()} separate messages: <b>${fmtT(k * T(n))}</b>; one aggregated message of ${fmtB(k * n)}: <b>${fmtT(T(k * n))}</b> (${(k * T(n) / T(k * n)).toFixed(1)}× faster).` : ""}`;
    }
    el.querySelectorAll("input,select").forEach((x) => (x.oninput = render));
    render();
  };

  /* -------------------------------------------- strong vs weak scaling: Amdahl and Gustafson */
  W.scaling = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Strong scaling (Amdahl) vs weak scaling (Gustafson)</b></div>
      <div class="w-row">serial fraction s <input class="sl-s" type="range" min="0" max="30" step="0.5" value="${+(a.s || 5)}"> <b class="sl-sv"></b>
      communication overhead per process (% of a step) <input class="sl-c" type="range" min="0" max="5" step="0.1" value="0"> <b class="sl-cv"></b></div>
      <svg class="sl-svg" viewBox="0 0 680 250" width="100%"></svg><div class="w-read sl-out"></div>
      <p class="muted small"><b>Amdahl</b> (fixed problem, strong scaling): S(P) = 1 / (s + (1 − s)/P). <b>Gustafson</b> (problem grows with P, weak scaling): scaled speedup S(P) = s + (1 − s)·P. The optional overhead term adds c·log₂P to the time (a collective per step), which eventually makes strong scaling slow down.</p>`;
    function render() {
      const s = +el.querySelector(".sl-s").value / 100, c = +el.querySelector(".sl-c").value / 100;
      el.querySelector(".sl-sv").textContent = (s * 100).toFixed(1) + "%"; el.querySelector(".sl-cv").textContent = (c * 100).toFixed(1) + "%";
      const am = (P) => 1 / (s + (1 - s) / P + c * Math.log2(P)), gu = (P) => (s + (1 - s) * P) / (1 + c * Math.log2(P));
      const X = (P) => 40 + Math.log2(P) / 10 * 600, Y = (v) => 225 - Math.log2(Math.max(1, v)) / 10 * 210;
      let h = "";
      for (let e = 0; e <= 10; e++) h += `<text x="${X(2 ** e)}" y="242" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">${2 ** e}</text><line x1="${X(2 ** e)}" y1="15" x2="${X(2 ** e)}" y2="225" stroke="currentColor" opacity=".07"/>`;
      for (let e = 0; e <= 10; e += 2) h += `<text x="34" y="${Y(2 ** e) + 3}" text-anchor="end" font-size="10" fill="currentColor" opacity=".6">${2 ** e}×</text>`;
      h += `<path d="M${X(1)},${Y(1)} L${X(1024)},${Y(1024)}" stroke="currentColor" opacity=".3" stroke-dasharray="4 4"/>`;
      const curve = (f, col) => { let d = ""; for (let e = 0; e <= 10; e += 0.1) d += (d ? "L" : "M") + X(2 ** e).toFixed(1) + "," + Y(f(2 ** e)).toFixed(1); return `<path d="${d}" fill="none" stroke="${col}" stroke-width="3"/>`; };
      h += curve(am, "#2856b6") + curve(gu, "#3fb57a");
      h += `<text x="${X(1024) - 4}" y="${Y(gu(1024)) - 6}" text-anchor="end" font-size="11" fill="#3fb57a">Gustafson (weak)</text><text x="${X(1024) - 4}" y="${Y(am(1024)) - 6}" text-anchor="end" font-size="11" fill="#2856b6">Amdahl (strong)</text>`;
      el.querySelector(".sl-svg").innerHTML = h;
      let best = 1, bv = 1; for (let P = 1; P <= 1024; P *= 2) if (am(P) > bv) { bv = am(P); best = P; }
      el.querySelector(".sl-out").innerHTML = `At P = 1024: strong-scaling speedup <b>${am(1024).toFixed(1)}×</b> (efficiency ${(100 * am(1024) / 1024).toFixed(1)}%), weak-scaling speedup <b>${gu(1024).toFixed(0)}×</b> (efficiency ${(100 * gu(1024) / 1024).toFixed(0)}%). ` +
        (c > 0 ? `With the overhead term, strong scaling peaks at P = <b>${best}</b> (${bv.toFixed(1)}×); beyond that, more processes make it slower.` : "");
    }
    el.querySelectorAll("input").forEach((x) => (x.oninput = render));
    render();
  };

  function init() {
    document.querySelectorAll(".widget").forEach((el) => {
      const f = W[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="muted">Unknown widget: ' + esc(el.dataset.widget) + "</div>"; return; }
      try { f(el, args(el.dataset.args)); } catch (e) { console.error("[CM] widget", e); el.innerHTML = '<div class="muted">This widget failed to load.</div>'; }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
