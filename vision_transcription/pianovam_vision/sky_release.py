"""SKY-Piano releases: compare a local copy with a release (file list and hashes only, no
data downloaded), and download the files KeyWise needs from a release into a NEW folder.

    export HF_HOME=/raid_storage/data_achatzigiannis/.hf_cache      # the folder with the token
    python -m pianovam_vision.sky_release compare --root /raid_storage/data_achatzigiannis/Sky_piano \
        --revision v0.3.16 --out results/sky_release
    python -m pianovam_vision.sky_release download --root /raid_storage/data_achatzigiannis/Sky_piano_v0316 \
        --revision v0.3.16 --out results/sky_release_v0316 [--dry_run]

``download`` takes only ``KEYWISE_FILES`` (card, metadata, top.mp4, MIDI, fingering; no
audio, side videos or motion capture), refuses a folder that holds another release, and
checks every file against the release's hashes afterwards (``compare --include``).

Our download (``hf download --local-dir``) left one ``.cache/huggingface/download/<file>.metadata``
per file: commit, etag (sha256 for large LFS files, git blob id for small ones), time.
Hugging Face lists the files of any release with the same hashes. Per kind of file and
session the command says how many files are unchanged / changed / new / gone, and how
many GB fetching the changed + new ones would be. ``<out>/release_diff.csv`` lists every
file that differs, ``<out>/changed_files.txt`` the changed + new paths (input of the later
download), ``<out>/card_<revision>/README.md`` is that release's dataset card (public).
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from .sky_audit import VIDEOS, _key, load_performances, session_key

REPO = "SKY-Piano/SKY-Piano"
META_DIR = Path(".cache") / "huggingface" / "download"
Remote = Dict[str, Tuple[str, int, bool]]          # path -> (hash, size, is_lfs)
# what KeyWise needs of a release (Hugging Face pattern rules: fnmatch, "*" spans folders)
KEYWISE_FILES = ["README.md", "LICENSE.txt", ".gitattributes", "metadata/*", "*/top.mp4",
                 "*/midi.mid", "*/fingering.csv.gz", "*/fingering_human.csv.gz",
                 "*/fingering_imputed.csv.gz"]


def matches(path: str, patterns: Optional[Iterable[str]]) -> bool:
    """``huggingface_hub``'s allow_patterns rule (a pattern ending in / means the folder)."""
    if patterns is None:
        return True
    return any(fnmatch.fnmatch(path, p + "*" if p.endswith("/") else p) for p in patterns)


def kind_of(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if path.startswith("metadata/"):
        return "metadata"
    if not path.startswith("data/"):
        return "top-level"
    if name == "top.mp4":
        return "top.mp4"
    if name in VIDEOS or name.endswith(".mp4"):
        return "side videos"
    if name.endswith(".mid"):
        return "midi"
    if name.startswith("fingering"):
        return name
    if name.endswith(".wav"):
        return "audio"
    if name.startswith(("hand", "body")):
        return "mocap"
    return "other"


def session_of(path: str, sessions: Mapping[str, str]) -> str:
    """Session of a data file: from performances.csv, else from a take folder's name."""
    if not path.startswith("data/"):
        return "-"
    folder = _key(path.rsplit("/", 1)[0])
    if folder in sessions:
        return sessions[folder]
    parts = folder.split("/")
    if "takes" in parts and parts.index("takes") + 1 < len(parts):
        return session_key(parts[parts.index("takes") + 1].split("_")[0])
    return "?"


def git_blob_id(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def local_etags(root: Path) -> Dict[str, str]:
    """{file path: etag} from the ``.metadata`` files of an ``hf download --local-dir``."""
    base = root / META_DIR
    out = {}
    for m in base.rglob("*.metadata") if base.is_dir() else []:
        lines = m.read_text(errors="replace").splitlines()
        if len(lines) >= 2:
            out[m.relative_to(base).as_posix()[: -len(".metadata")]] = lines[1].strip().strip('"')
    return out


def local_files(root: Path) -> List[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and not p.relative_to(root).as_posix().startswith(".cache/"))


def diff_files(root: Path, remote: Remote, etags: Mapping[str, str],
               on_disk: Iterable[str]) -> Dict[str, str]:
    """{path: same | changed | new | gone | unknown} for every file of either side."""
    disk = set(on_disk)
    status = {}
    for p in sorted(set(remote) | disk):
        if p not in remote:
            status[p] = "gone"
        elif p not in disk:
            status[p] = "new"
        else:
            h, _, lfs = remote[p]
            e = etags.get(p)
            if e == h:
                status[p] = "same"
            elif not lfs:                       # small git file: hash it ourselves
                status[p] = "same" if git_blob_id(root / p) == h else "changed"
            else:
                status[p] = "changed" if e else "unknown"
    return status


def fetch_remote(repo: str, revision: str) -> Tuple[Remote, str, List[str]]:
    from huggingface_hub import HfApi

    api = HfApi()
    tags = sorted((t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags),
                  key=lambda s: [int(x) for x in re.findall(r"\d+", s)] or [0])
    sha = api.dataset_info(repo, revision=revision).sha
    remote: Remote = {}
    for f in api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True):
        if hasattr(f, "blob_id"):                         # a file, not a folder
            lfs = getattr(f, "lfs", None)
            sha256 = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            remote[f.path] = (sha256 or f.blob_id, int(f.size or 0), bool(lfs))
    return remote, sha, tags


def _remote(repo: str, revision: str) -> Tuple[Remote, str, List[str]]:
    try:
        return fetch_remote(repo, revision)
    except ImportError:
        raise SystemExit("huggingface_hub is not installed in this Python "
                         "(pip install huggingface_hub, or use the Python of the `hf` command)")
    except Exception as e:                                # gated repo, no token, no network
        raise SystemExit(f"Hugging Face refused or failed: {e!r}\n"
                         "Is HF_HOME the folder with the token "
                         "(export HF_HOME=/raid_storage/data_achatzigiannis/.hf_cache)?")


def compare(root: Path, revision: str, out: Path, repo: str = REPO,
            remote: Optional[Remote] = None, include: Optional[List[str]] = None,
            card: bool = True, sha: str = "?") -> Dict[str, str]:
    """Status of every file of the release and of the local copy (only ``include``)."""
    out.mkdir(parents=True, exist_ok=True)
    tags: List[str] = []
    if remote is None:
        remote, sha, tags = _remote(repo, revision)
    remote = {p: v for p, v in remote.items() if matches(p, include)}
    etags = local_etags(root)
    status = diff_files(root, remote, etags, [p for p in local_files(root) if matches(p, include)])
    perf, cols = load_performances(root)
    scol = next((c for c in cols if c.lower() == "session"), None)
    sessions = {k: session_key(v[scol]) for k, v in perf.items()} if scol else {}
    print(f"release {revision} = commit {sha[:12]}; newest tags: {', '.join(tags[-6:]) or '-'}")
    print(f"local copy: {len(etags)} files with download hashes; commits "
          f"{dict(Counter(l.read_text(errors='replace').splitlines()[0][:12] for l in (root / META_DIR).rglob('*.metadata'))) if (root / META_DIR).is_dir() else '-'}")
    table = defaultdict(Counter)
    gb = defaultdict(float)
    rows = []
    for p, st in status.items():
        k = (kind_of(p), session_of(p, sessions))
        table[k][st] += 1
        if st in ("changed", "new"):
            gb[k] += remote[p][1] / 1e9
        if st != "same":
            rows.append({"path": p, "status": st, "kind": k[0], "session": k[1],
                         "remote_bytes": remote[p][1] if p in remote else ""})
    print(f"\n{'kind':18} {'session':8} {'same':>6} {'changed':>7} {'new':>5} {'gone':>5} "
          f"{'unknown':>7} {'GB to fetch':>11}")
    for k in sorted(table):
        c = table[k]
        print(f"{k[0]:18} {k[1]:8} {c['same']:6d} {c['changed']:7d} {c['new']:5d} {c['gone']:5d} "
              f"{c['unknown']:7d} {gb[k]:11.2f}")
    tot = sum(table.values(), Counter())
    print(f"{'total':27} {tot['same']:6d} {tot['changed']:7d} {tot['new']:5d} {tot['gone']:5d} "
          f"{tot['unknown']:7d} {sum(gb.values()):11.2f}")
    with open(out / "release_diff.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "status", "kind", "session", "remote_bytes"])
        w.writeheader()
        w.writerows(rows)
    (out / "changed_files.txt").write_text(
        "".join(r["path"] + "\n" for r in rows if r["status"] in ("changed", "new")), encoding="utf-8")
    print(f"\nevery differing file: {out / 'release_diff.csv'} ({len(rows)} rows); "
          f"changed + new: {out / 'changed_files.txt'}")
    if card and sha != "?":
        from huggingface_hub import hf_hub_download

        card = Path(hf_hub_download(repo, "README.md", repo_type="dataset", revision=revision,
                                    local_dir=str(out / f"card_{revision}")))
        lines = card.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [ln.strip() for ln in lines
                if re.search(r"(?i)\b0\.3\.\d+|quantiz|video_offset|videos\.csv|fingering_human", ln)]
        print(f"\ncard of {revision}: {card} ({len(lines)} lines); lines on versions / timing / new files:")
        for ln in hits[:40]:
            print("   ", ln[:200])
    return status


def download(root: Path, revision: str, out: Path, repo: str = REPO,
             include: Optional[List[str]] = None, dry_run: bool = False, workers: int = 8) -> int:
    """Fetch the ``include`` files of ``revision`` into ``root``, then check them all.

    Returns the number of files that are not identical to the release afterwards (0 = OK).
    """
    include = list(include or KEYWISE_FILES)
    remote, sha, _ = _remote(repo, revision)
    want = {p: v for p, v in remote.items() if matches(p, include)}
    by_kind = defaultdict(lambda: [0, 0.0])
    for p, (_, size, _) in want.items():
        by_kind[kind_of(p)][0] += 1
        by_kind[kind_of(p)][1] += size / 1e9
    print(f"release {revision} = commit {sha[:12]}: {len(want)} of {len(remote)} files, "
          f"{sum(v[1] for v in by_kind.values()):.2f} GB -> {root}")
    for k in sorted(by_kind):
        print(f"  {k:26} {by_kind[k][0]:6d} files {by_kind[k][1]:8.2f} GB")
    held = Counter(ln.read_text(errors="replace").splitlines()[0][:40]
                   for ln in (root / META_DIR).rglob("*.metadata")) if (root / META_DIR).is_dir() else Counter()
    other = [c for c in held if not sha.startswith(c) and not c.startswith(sha[:12])]
    if other:
        raise SystemExit(f"{root} already holds files of another release (commits {other}); "
                         "download into a new, empty folder")
    if dry_run:
        print("dry run: nothing downloaded")
        return 0
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=str(root),
                      allow_patterns=include, max_workers=workers)
    status = compare(root, revision, out, repo, remote=remote, include=include, card=False, sha=sha)
    bad = [p for p, st in status.items() if st != "same"]
    print(f"\nVERDICT: {len(status) - len(bad)} files identical to {revision}, {len(bad)} not"
          + (f", e.g. {bad[:3]}" if bad else " -> download complete"))
    return len(bad)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="which files of a release differ from the local copy")
    c.add_argument("--root", required=True)
    c.add_argument("--revision", default="v0.3.16")
    c.add_argument("--repo", default=REPO)
    c.add_argument("--out", required=True)
    c.add_argument("--include", nargs="*", default=None, help="only these files (patterns)")
    d = sub.add_parser("download", help="the files KeyWise needs, into a new folder, checked")
    d.add_argument("--root", required=True, help="a NEW folder (not the old copy)")
    d.add_argument("--revision", default="v0.3.16")
    d.add_argument("--repo", default=REPO)
    d.add_argument("--out", required=True, help="folder for the check's tables")
    d.add_argument("--include", nargs="*", default=None, help=f"default: {' '.join(KEYWISE_FILES)}")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--dry_run", action="store_true", help="only say what would be fetched")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        compare(Path(a.root).expanduser(), a.revision, Path(a.out), a.repo, include=a.include)
    else:
        raise SystemExit(1 if download(Path(a.root).expanduser(), a.revision, Path(a.out), a.repo,
                                       a.include, a.dry_run, a.workers) else 0)


if __name__ == "__main__":
    main()
