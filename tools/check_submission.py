"""Pre-submission check of this repository against the problem statement (no GPU, no installs).

Checks the required files, the format of results/practice.json, the report's page count, leftover
secrets, and that everything is committed and pushed.  Run from anywhere inside the repo:
    python tools/check_submission.py
"""
import json
import re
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


def pdf_pages(path):
    raw = path.read_bytes()
    text = raw
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):     # page objects may be compressed
        try:
            text += zlib.decompressobj().decompress(m.group(1))
        except zlib.error:
            pass
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", text))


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
    n = pdf_pages(ROOT / "report.pdf")
    check(3 <= n <= 5, f"report.pdf has {n} pages (must be 3-5)")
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
