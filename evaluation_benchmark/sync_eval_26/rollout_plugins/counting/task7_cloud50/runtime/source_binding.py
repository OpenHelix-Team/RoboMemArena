"""Bind execution to a detached, read-only release, not a mutable dev checkout."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess


def verify_execution_source(root, expected_commit=None):
    root = Path(root).resolve(strict=True)

    def git(*args):
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(GIT_OPTIONAL_LOCKS="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT="0")
        return subprocess.check_output(["git", "-c", f"safe.directory={root}", "-c", "core.fsmonitor=false",
            "-c", "core.hooksPath=/dev/null", "-C", str(root), *args], env=env, timeout=30)

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    commit = git("rev-parse", "HEAD").decode().strip()
    require(expected_commit is None or commit == expected_commit, "Execution producer commit mismatch")
    require(git("rev-parse", "--abbrev-ref", "HEAD").strip() == b"HEAD", "Execute only a detached frozen release")
    require(not git("status", "--porcelain", "--untracked-files=normal").strip(), "Frozen release source is dirty")
    algorithm = git("rev-parse", "--show-object-format").decode().strip()
    require(algorithm in {"sha1", "sha256"}, "Unsupported Git object format")
    files, directories = {}, {root}
    for row in git("ls-tree", "-r", "-z", "--full-tree", "HEAD").split(b"\0"):
        if not row:
            continue
        header, name_raw = row.split(b"\t", 1)
        mode, kind, expected_blob = header.decode().split()
        name = name_raw.decode()
        path = root / name
        require(kind == "blob" and path.absolute().is_relative_to(root) and ".." not in Path(name).parts,
                "Invalid tracked execution path: " + name)
        if mode == "120000":
            require(path.is_symlink() and path.resolve(strict=True).is_relative_to(root),
                    "Tracked release link escapes frozen source: " + name)
            raw = os.readlink(path).encode()
        else:
            require(mode in {"100644", "100755"} and path.is_file() and not path.is_symlink(),
                    "Tracked release file type changed: " + name)
            require(not stat.S_IMODE(path.stat().st_mode) & 0o222, "Writable execution source: " + name)
            raw = path.read_bytes()
        blob = hashlib.new(algorithm, b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        require(blob == expected_blob, "Execution source differs from committed Git blob: " + name)
        files[name] = {"git_mode": mode, "git_blob": blob, "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
        directories.update(parent for parent in path.parents if parent.is_relative_to(root))
    require(files, "Empty frozen execution tree")
    for directory in directories:
        require(directory.is_dir() and not directory.is_symlink()
                and not stat.S_IMODE(directory.stat().st_mode) & 0o222,
                "Writable or aliased execution directory: " + str(directory))
    # Git ignores caches/output/assets. None may shadow an import from the
    # package paths or add a top-level executable module to this release.
    for directory in (root, root / "runtime", root / "tools", root / "configs"):
        if not directory.is_dir():
            continue
        entries = directory.iterdir() if directory == root else directory.rglob("*")
        for path in entries:
            if path.is_dir():
                continue
            relative = str(path.relative_to(root))
            executable = path.suffix in {".py", ".pyc", ".so", ".pth"} or directory != root
            require(not executable or relative in files, "Untracked executable input: " + relative)
    identity = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "frozen-execution-source-v1", "root": str(root), "producer_commit": commit,
            "tracked_files": files, "source_sha256": identity, "detached": True, "read_only": True}
