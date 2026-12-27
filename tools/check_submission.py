"""Pre-submission check of this repository against the problem statement (no GPU, no installs).

Checks the required files, the format of results/practice.json, the report's page count and that it
shows the results of this practice.json, leftover secrets, and that everything is committed and pushed.  Run from anywhere inside the repo:
    python tools/check_submission.py
"""
import json
import re
import statistics
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
failed = []


def check(ok, what, hint=""):
    print(("PASS  " if ok else "FAIL  ") + what + ("" if ok or not hint else "   -> " + hint))
    if not ok:
        failed.append(what)
    return ok


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def pdf_content(path):
    """the file plus its decompressed streams"""
    raw = path.read_bytes()
    parts = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
        try:
            parts.append(zlib.decompressobj().decompress(m.group(1)))
        except zlib.error:
            pass
    return b"\n".join(parts)


def speedups():
    """Burst and Pressure improvement over the baseline in results/practice.json, e.g. ["2.44", "2.74"]"""
    w = json.loads((ROOT / "results/practice.json").read_text())["workloads"]
    rows = json.loads((ROOT / "public-workloads.json").read_text())["pressure"]
    steady = [r["request_id"] for r in rows if r.get("steady")]
    p95 = lambda v: sorted(v)[-(-95 * len(v) // 100) - 1]                                  # noqa: E731
    ttft = lambda t: p95([c[0] - t["scheduled_arrival_ms"][r] for r, c in t["commit_ms"].items()])   # noqa: E731
    gap = lambda t: p95([max(b - a for a, b in zip(c, c[1:])) for c in (t["commit_ms"][s] for s in steady)])  # noqa: E731
    med = lambda fam, v, f: statistics.median(f(t) for t in w[fam][v]["trials"])           # noqa: E731
    return [f"{med(fam, 'baseline', f) / med(fam, 'optimized', f):.2f}" for fam, f in (("burst", ttft), ("pressure", gap))]


def practice_problems():
    run = json.loads((ROOT / "results/practice.json").read_text())
    spec_all = json.loads((ROOT / "public-workloads.json").read_text())
    bad, env = [], run.get("environment", {})
    if "T4" not in str(env.get("gpu")) or env.get("target_revision") != REVISION:
        bad.append("environment gpu/target_revision")
    if not str(env.get("torch", "")).startswith("2.12.0") or env.get("transformers") != "5.15.1":
        bad.append("environment torch/transformers")
    for fam in ("burst", "pressure"):
        spec = {r["request_id"]: r["output_tokens"] for r in spec_all[fam]}
        ref = None
        for variant in ("baseline", "optimized", "ablation"):
            trials = run["workloads"].get(fam, {}).get(variant, {}).get("trials", [])
            if len(trials) != 3:
                bad.append(f"{fam}/{variant}: {len(trials)} trials")
            for t in trials:
                ref = ref or t["token_ids"]
                if not t.get("peak_allocated_mib", 0) > 0:
                    bad.append(f"{fam}/{variant}: peak memory")
                for rid, n in spec.items():
                    if not (len(t["token_ids"][rid]) == len(t["commit_ms"][rid]) == n
                            and t["commit_ms"][rid][0] >= t["scheduled_arrival_ms"][rid]):
                        bad.append(f"{fam}/{variant}/{rid}: counts or times")
                if t["token_ids"] != ref:
                    bad.append(f"{fam}/{variant}: tokens differ from the baseline")
    return bad


for name in ("README.md", "submission.py", "requirements.txt", "report.pdf", "results/practice.json",
             "engine.py", "baseline.py", "run_practice.py", "public-workloads.json"):
    check((ROOT / name).is_file(), f"file {name}", "missing at this exact path")

if (ROOT / "report.pdf").is_file():
    pdf = pdf_content(ROOT / "report.pdf")
    n = len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf))
    check(3 <= n <= 5, f"report.pdf has {n} pages (must be 3-5)")
    missing = [x for x in speedups() if x.encode() not in pdf]
    check(not missing, "report.pdf shows the speedups of results/practice.json (" + ", ".join(speedups()) + ")",
          "is this an old report.pdf?  not found: " + ", ".join(missing))
check("run_practice.py" in (ROOT / "README.md").read_text(encoding="utf-8"), "README gives the practice command")
check("def make_engine(context, variant" in (ROOT / "submission.py").read_text(encoding="utf-8"),
      "submission.py exports make_engine(context, variant)")
try:
    problems = practice_problems()
except (OSError, KeyError, ValueError) as e:
    problems = [repr(e)]
check(not problems, "results/practice.json has the required format and exact tokens", "; ".join(problems[:5]))

files = (git("ls-files") or "").splitlines()
if check(bool(files), "this is a git repository"):
    secret = re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}")
    leaks = [f for f in files if (ROOT / f).is_file() and secret.search((ROOT / f).read_bytes())]
    leaks += ["the git remote URL"] if "@" in (git("remote", "get-url", "origin") or "").split("git@")[-1] else []
    check(not leaks, "no access tokens in the files", ", ".join(leaks))
    for name in ("report.pdf", "results/practice.json"):
        check(name in files, f"{name} is committed")
    check(git("status", "--porcelain") == "", "no uncommitted changes", "commit or remove them")
    git("fetch", "origin")
    sha, remote = git("rev-parse", "HEAD"), git("rev-parse", "@{u}")
    check(sha is not None and sha == remote, "latest commit is pushed to GitHub", "git push")
    m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", git("remote", "get-url", "origin") or "")
    if m and sha:
        url = f"https://raw.githubusercontent.com/{m.group(1)}/{sha}/results/practice.json"
        try:
            urllib.request.urlopen(url, timeout=20).close()
            print("INFO  the repository is PUBLIC")
        except (urllib.error.URLError, OSError):
            print("INFO  the repository looks PRIVATE (make it public when you submit, then run this again)")
        print(f"INFO  repo URL to submit:   https://github.com/{m.group(1)}\nINFO  commit SHA to submit: {sha}")

print("\nREADY" if not failed else f"\n{len(failed)} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
