#!/usr/bin/env python3
"""Verify every example and exercise in the HPC Mastery course.

Every runnable block is compiled with gcc -fopenmp (warnings are errors unless the block is `warn`) and run.
MPI programs (they include <mpi.h>) are run twice: with bmpi, the course's browser MPI (exactly what the
website runs), and with the real Open MPI (mpicc + mpirun), so every MPI example is also valid MPI.
When the output does not depend on timing, the two runs must print the same lines (in any order).

Code-fence modes:
  ```c           compiles warning-free; runs with exit status 0
  ```c error     must FAIL to compile
  ```c warn      must compile with a warning; runs with exit 0
  ```c exit      must exit with a non-zero status (an MPI error, an abort, a crash)
  ```c deadlock  an MPI program that deadlocks: bmpi must report DEADLOCK (not run with Open MPI)
  ```c perf      compiles warning-free; runs with exit 0; output is timing-dependent
  ```c norun     display only

Exercises: solution and starter must compile; the solution must pass every check (under bmpi and Open MPI
for MPI exercises) and the starter must fail at least one check in each of two runs.

usage: tools/check.py [glob] [--no-ompi]
"""
from __future__ import annotations
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = (ROOT / "assets" / "harness.h").read_text()
BMPI_DIR = ROOT / "assets" / "bmpi"
CFLAGS = ["-O2", "-std=gnu17", "-fopenmp", "-pthread", "-Wall"]
USE_OMPI = "--no-ompi" not in sys.argv
ENV = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"), OMPI_MCA_rmaps_base_oversubscribe="1")
SAFE = re.compile(r"^(-O[0-3s]|-Ofast|-march=native|-mavx2|-mavx512f|-mfma|-ffast-math|-fno-tree-vectorize|"
                  r"-fopt-info-vec(-missed|-all)?|-fsanitize=(thread|address|undefined)|-g|-D[A-Za-z_]\w*(=[\w.]+)?|-lm|"
                  r"-funroll-loops|-fno-openmp|-Wextra|-lmvec)$")


def is_mpi(src: str) -> bool:
    return bool(re.search(r'^\s*#\s*include\s*[<"]mpi\.h[>"]', src, re.M))


def nprocs(src: str) -> int:
    m = re.search(r"^\s*//\s*mpirun\s+-np?\s+(\d+)", src, re.M)
    return max(1, min(16, int(m.group(1)))) if m else 4


def extra_flags(src: str) -> list[str]:
    m = re.search(r"^\s*//\s*gcc-flags:\s*(.+)$", src, re.M)
    return [f for f in (m.group(1).split() if m else []) if SAFE.match(f)]


def compile_(src: str, d: str, name: str, ompi: bool = False) -> dict:
    c = Path(d) / f"{name}.c"
    c.write_text(src)
    exe = str(Path(d) / name)
    fl = CFLAGS + extra_flags(src)
    if ompi:
        cmd = ["mpicc"] + fl + [str(c), "-o", exe, "-lm"]
    else:
        inc = ["-I", str(BMPI_DIR), f"-DBMPI_NP={nprocs(src)}"] if is_mpi(src) else []
        cmd = ["gcc"] + fl + inc + [str(c), "-o", exe, "-lm"]
    cp = subprocess.run(cmd, capture_output=True, text=True, cwd=d)
    err = cp.stderr.replace(str(c), "program.c")
    if ompi:   # Open MPI's own headers sometimes warn; keep only warnings about the program
        err = "\n".join(l for l in err.splitlines() if "mpi.h" not in l)
    return {"ok": cp.returncode == 0, "err": err, "warn": bool(re.search(r"warning:", err)), "exe": exe}


def run(exe: str, src: str, stdin: str = "", ompi: bool = False, timeout: int = 60) -> dict:
    cmd = [exe]
    if ompi:
        cmd = ["mpirun", "--oversubscribe", "--allow-run-as-root", "-np", str(nprocs(src)), exe]
    try:
        cp = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, env=ENV)
        return {"code": cp.returncode, "out": cp.stdout, "err": cp.stderr}
    except subprocess.TimeoutExpired as e:
        return {"code": "timeout", "out": (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                "err": "timeout"}


def blocks(text: str):
    lines = text.splitlines()
    i = 0
    out, exercises = [], []
    while i < len(lines):
        l = lines[i]
        if l.startswith(":::exercise"):
            j = i + 1; parts = {}
            while lines[j].strip() != ":::":
                m = re.match(r"^```c\s+(starter|solution|tests)\s*$", lines[j])
                if m:
                    k = j + 1; body = []
                    while not lines[k].startswith("```"):
                        body.append(lines[k]); k += 1
                    parts[m.group(1)] = "\n".join(body); j = k + 1; continue
                j += 1
            exercises.append((l[11:].strip(), parts, i + 1))
            i = j + 1; continue
        m = re.match(r"^```(\w+)?\s*(\w+)?\s*$", l)
        if m:
            lang, mode = m.group(1) or "", m.group(2) or ""
            j = i + 1; body = []
            while not lines[j].startswith("```"):
                body.append(lines[j]); j += 1
            stdin = ""
            if j + 1 < len(lines) and lines[j + 1].strip() == "```stdin":
                k = j + 2; sb = []
                while not lines[k].startswith("```"):
                    sb.append(lines[k]); k += 1
                stdin = "\n".join(sb) + "\n"
            out.append((lang, mode, "\n".join(body), i + 1, stdin))
            i = j + 1; continue
        i += 1
    return out, exercises


def check_refs(fname: str, text: str) -> list[str]:
    warns = []
    for m in re.finditer(r"^:::(answer|exercise)[^\n]*\n(.*?)^:::\s*$", text, re.S | re.M):
        body = m.group(2)
        if m.group(1) == "exercise":
            cm = re.search(r"```c solution\n(.*?)\n```", body, re.S)
        else:
            cm = re.search(r"```c(?: \w+)?\n(.*?)\n```", body, re.S)
        if not cm:
            continue
        tail = body[cm.end():]
        code = cm.group(1).split("\n")
        for r in re.finditer(r"\*\*L(\d+)(?:[–-]L?(\d+))?\*\*", tail):
            a = int(r.group(1)); b = int(r.group(2) or a)
            for n in (a, b):
                if n < 1 or n > len(code):
                    warns.append(f"{fname}: L{n} out of range ({len(code)} lines) in block '{code[0][:40]}'")
                elif not code[n - 1].strip():
                    warns.append(f"{fname}: L{n} -> blank line in block '{code[0][:40]}'")
    return warns


def assemble(user: str, tests: str) -> str:
    return f"{HARNESS}\n#line 1 \"your_code.c\"\n{user}\n#line 1 \"tests.c\"\n{tests}\n"


TIMING = re.compile(r"Wtime|omp_get_wtime|clock_gettime|rand\(|time\(|getpid|omp_get_thread_num|MPI_Get_processor_name|"
                    r"MPI_ANY_SOURCE|Get_library_version|hostname", re.S)


def check_block(args):
    fname, mode, code, ln, stdin = args
    where = f"{fname}:{ln}"
    mpi = is_mpi(code)
    with tempfile.TemporaryDirectory() as d:
        c = compile_(code, d, "b")
        if mode == "error":
            return None if not c["ok"] else f"{where}: expected a compile error, but gcc compiled it"
        if not c["ok"]:
            return f"{where}: gcc error\n{c['err'][:3000]}"
        if mode == "warn" and not c["warn"]:
            return f"{where}: expected a gcc warning"
        if mode != "warn" and c["warn"]:
            return f"{where}: unexpected gcc warning\n{c['err'][:2000]}"
        r = run(c["exe"], code, stdin, timeout=40)
        if mode == "deadlock":
            return None if "DEADLOCK" in r["err"] else f"{where}: expected bmpi to report a deadlock\n{r['err'][-800:]}"
        if mode == "exit":
            return None if r["code"] not in (0, "timeout") else f"{where}: expected a non-zero exit, got {r['code']}"
        if r["code"] != 0:
            return f"{where}: run failed (exit {r['code']})\n{r['out'][-800:]}\n{r['err'][-1200:]}"
        if mpi and USE_OMPI:
            o = compile_(code, d, "o", ompi=True)
            if not o["ok"]:
                return f"{where}: compiles with bmpi but NOT with Open MPI's mpicc\n{o['err'][:2000]}"
            r2 = run(o["exe"], code, stdin, ompi=True, timeout=90)
            if r2["code"] != 0:
                return f"{where}: fails under Open MPI (exit {r2['code']})\n{r2['out'][-600:]}\n{r2['err'][-1000:]}"
            if mode == "" and not TIMING.search(code) and sorted(r["out"].splitlines()) != sorted(r2["out"].splitlines()):
                return (f"{where}: bmpi and Open MPI print different output\n--- bmpi\n{r['out'][-700:]}\n"
                        f"--- Open MPI\n{r2['out'][-700:]}")
    return None


def passes(r: dict) -> bool:
    return r["code"] == 0 and "@@CM:FAIL@@" not in r["out"] and "@@CM:END@@" in r["out"] and "DEADLOCK" not in r["err"]


def check_ex(args):
    fname, title, parts, ln = args
    where = f"{fname}:{ln} exercise '{title}'"
    if not all(k in parts for k in ("starter", "solution", "tests")):
        return f"{where}: missing parts"
    sol, sta = assemble(parts["solution"], parts["tests"]), assemble(parts["starter"], parts["tests"])
    mpi = is_mpi(sol)
    with tempfile.TemporaryDirectory() as d:
        c = compile_(sol, d, "sol")
        if not c["ok"]:
            return f"{where}: solution does not compile\n{c['err'][:3000]}"
        if c["warn"]:
            return f"{where}: solution compiles with warnings\n{c['err'][:2000]}"
        c2 = compile_(sta, d, "sta")
        if not c2["ok"]:
            return f"{where}: the STARTER must compile\n{c2['err'][:2000]}"
        r = run(c["exe"], sol, timeout=40)
        if not passes(r):
            return f"{where}: solution fails its tests (exit {r['code']})\n{r['out'][-1500:]}\n{r['err'][-800:]}"
        if mpi and USE_OMPI:
            o = compile_(sol, d, "osol", ompi=True)
            if not o["ok"]:
                return f"{where}: solution does not compile with Open MPI\n{o['err'][:2000]}"
            r3 = run(o["exe"], sol, ompi=True, timeout=90)
            if not passes(r3):
                return f"{where}: solution fails under Open MPI\n{r3['out'][-1200:]}\n{r3['err'][-600:]}"
        for _ in range(2):
            r2 = run(c2["exe"], sta, timeout=40)
            if passes(r2):
                return f"{where}: the STARTER passes all tests (it must fail at least one, every time)"
    return None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pat = args[0] if args else "*"
    files = sorted((ROOT / "content").glob(f"{pat}.md"))
    bjobs, ejobs, warns = [], [], []
    for f in files:
        if f.name.startswith("_"):
            continue
        text = f.read_text()
        bl, exs = blocks(text)
        for lang, mode, code, ln, stdin in bl:
            if lang == "c" and mode != "norun":
                bjobs.append((f.name, mode, code, ln, stdin))
        for title, parts, ln in exs:
            ejobs.append((f.name, title, parts, ln))
        warns += check_refs(f.name, text)
    with ThreadPoolExecutor(max_workers=2) as ex:
        bres = list(ex.map(check_block, bjobs))
        eres = list(ex.map(check_ex, ejobs))
    fails = [x for x in bres + eres if x]
    for x in fails:
        print("✗", x, "\n")
    for w in warns:
        print("⚠", w)
    print(f"{sum(1 for x in eres if not x)}/{len(ejobs)} exercises validated")
    print(f"{sum(1 for x in bres if not x)}/{len(bjobs)} code blocks OK, {len(warns)} line-ref warnings")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
