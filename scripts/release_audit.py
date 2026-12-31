"""Check the tracked source tree or all reachable commits before distribution."""

import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).relative_to(ROOT).as_posix()
REQUIRED = {
    "README.md",
    "SECURITY.md",
    "CITATION.cff",
    ".gitignore",
    ".github/workflows/check.yml",
    SELF,
    "docs/training.md",
    "docs/comparisons.md",
    "requirements.txt",
    "requirements-models.txt",
    "src/match.py",
    "src/geometry.py",
    "src/quotient.py",
    "src/queries.py",
    "src/train.py",
    "src/operations.py",
    "src/second.py",
    "src/statistics_cw.py",
    "tests/test_geometry.py",
    "tests/test_match.py",
}
ALLOW = re.compile(r"(?:src|tests|scripts)/[a-z][a-z0-9_]*\.py|docs/[a-z_]+\.md")
DENY = {
    "key": r"-----BEGIN [^-\r\n]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_|sk-)[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}",
    "credential": r"(?:authorization|password|client_secret|api[_-]?key|access[_-]?token|cookie|passwd|secret)\s*[=:]\s*\S+|https?://[^/\s]+@|[?&](?:token|signature|auth)=",
    "environment": r"(?:(?<![a-z])[a-z]:[\\/]|(?<![a-z0-9.-])/(?:home|data|root|mnt|dev/shm|Users|srv|scratch)/|\\\\[a-z0-9._-]+\\|~/[a-z])",
    "network": r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|\b(?:ssh|proxyjump|tailscale|localhost)\b|(?:[\w-]+\.)+(?:internal|corp|lan|local)\b|[a-z0-9_.+-]+@[a-z0-9-]+\.",
    "nonpublic": r"(?:drive|docs)\.google\.com|\.research-runs|research[ _-]os|codex|chatgpt|latest_handoff|next_action|project_state|current_decision|paper_writing|experiment_execution|RUN_READY_CERTIFICATE|handoff|CW\d{2}\b",
    "publishing": r"\b(?:TMI|TPAMI|TIFS|TDSC|TSC|TMM|TIP|reviewer|submission|rebuttal)\b|submitted to|under review|target(?:ing)? journal|transactions on medical imaging",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def scan(name, raw, check_name=True):
    if check_name and name not in REQUIRED | {".gitattributes"} and not ALLOW.fullmatch(name):
        raise ValueError(f"Unlisted type or file: {name}")
    if len(raw) > 512 * 1024 or b"\0" in raw:
        raise ValueError(f"Unexpected binary or oversized file: {name}")
    text = raw.decode("utf8")
    if name == SELF:
        text = text.split("DENY = {", 1)[0] + text.split("\ndef git(", 1)[-1]
    for kind, pattern in DENY.items():
        if re.search(pattern, name + "\n" + text, re.I):
            raise ValueError(f"{kind} in {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    names = set(git("ls-files", "-z").decode().strip("\0").split("\0"))
    if REQUIRED - names:
        raise ValueError(f"Missing files: {sorted(REQUIRED - names)}")
    for name in names:
        p = ROOT / name
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unsafe path: {name}")
        scan(name, p.read_bytes())
    doc = (ROOT / "README.md").read_text(encoding="utf8")
    for word in (
        "CITATION.cff",
        "SECURITY.md",
        "No software license",
        "docs/training.md",
        "src/match.py",
    ):
        if word not in doc:
            raise ValueError(f"Missing documentation: {word}")
    if 'repository-code: "https://github.com/niehewang/ContourWitness"' not in (
        ROOT / "CITATION.cff"
    ).read_text(encoding="utf8"):
        raise ValueError("Citation URL does not match")
    print(f"Checked {len(names)} tracked files")
    if args.history:
        seen = set()
        commits = git("rev-list", "--all").decode().splitlines()
        for rev in commits:
            scan("commit", git("show", "-s", "--format=%B", rev), False)
            for record in git("ls-tree", "-rz", rev).split(b"\0"):
                if not record:
                    continue
                meta, name = record.decode().split("\t", 1)
                mode, kind, obj = meta.split()
                if kind != "blob" or mode not in {"100644", "100755"}:
                    raise ValueError(f"Unexpected git entry: {name}")
                if (name, obj) not in seen:
                    scan(name, git("cat-file", "blob", obj))
                    seen.add((name, obj))
        print(f"Checked {len(commits)} commits and {len(seen)} distinct file versions")


if __name__ == "__main__":
    main()
