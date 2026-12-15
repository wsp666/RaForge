"""Publish an inference bundle owned by a resumable training run."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from ..io import inspect_bundle
from ..io.hub import CONFIG_NAME, WEIGHTS_NAME

if TYPE_CHECKING:
    from ..inference import RaForgePipeline

_MARKER = ".raforge-training.json"
_BUNDLE = {CONFIG_NAME, WEIGHTS_NAME}
_OWNED_FILES = _BUNDLE | {_MARKER}


# A forked DataLoader worker must not retain its parent's flock after the
# training process is killed. Windows workers start with fresh process handles.
_active_fds: set[int] = set()


def _close_inherited_locks() -> None:
    for fd in _active_fds:
        os.close(fd)
    _active_fds.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_inherited_locks)


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _lock(path: Path, purpose: str) -> Iterator[None]:
    """Take a nonblocking lock on a stable sibling file; the OS releases it on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lockfile = path.with_name(f".{path.name}.raforge-{purpose}.lock")
    fd = os.open(lockfile, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    owner_pid = os.getpid()
    _active_fds.add(fd)
    try:
        if _is_link(lockfile) or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular lock file: {lockfile}")
        try:
            if os.name == "nt":
                import msvcrt

                # Windows allows a byte range lock to extend past EOF.
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EAGAIN, errno.EACCES, errno.EDEADLK}:
                raise
            raise BlockingIOError(
                f"Another process holds the {purpose} lock for {path}"
            ) from exc
        yield
    finally:
        if os.getpid() == owner_pid:
            _active_fds.discard(fd)
            os.close(fd)


def lock_run(checkpoint_dir: str | Path) -> AbstractContextManager[None]:
    """Acquire the checkpoint-directory writer lock for the lifetime of a rank-zero run."""
    return _lock(Path(checkpoint_dir).expanduser().resolve(), "training")


def _check_files(path: Path, expected: set[str]) -> None:
    if _is_link(path) or not path.is_dir():
        raise FileExistsError(f"Expected a training-owned bundle directory at {path}")
    entries = list(path.iterdir())
    if {p.name for p in entries} != expected or any(
        _is_link(p) or not p.is_file() for p in entries
    ):
        raise FileExistsError(f"Refusing to replace unrecognized files in {path}")


def _config_digest(path: Path) -> str:
    return hashlib.sha256((path / CONFIG_NAME).read_bytes()).hexdigest()


def _check_owner(path: Path, run_id: UUID) -> None:
    _check_files(path, _OWNED_FILES)
    marker = json.loads((path / _MARKER).read_text(encoding="utf-8"))
    if not isinstance(marker, dict) or marker.get("run_id") != str(run_id):
        raise FileExistsError(f"Training run ID does not match the owner of {path}")
    if marker.get("config_sha256") != _config_digest(path):
        raise ValueError(f"Training-owned bundle configuration has changed: {path}")
    inspect_bundle(path, verify_weights=True)


def _backup_for(path: Path) -> Path:
    return path.with_name(f".{path.name}.raforge-backup")


def _exchange(staged: Path, destination: Path) -> bool:
    """Atomically swap two directories on Linux filesystems supporting RENAME_EXCHANGE."""
    if sys.platform != "linux":
        return False
    import ctypes

    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        return False
    at_fdcwd, rename_exchange = -100, 2
    if (
        renameat2(
            at_fdcwd,
            os.fsencode(staged),
            at_fdcwd,
            os.fsencode(destination),
            rename_exchange,
        )
        == 0
    ):
        return True
    error = ctypes.get_errno()
    if error in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL}:
        return False
    raise OSError(error, os.strerror(error), destination)


def _retire_backup(backup: Path) -> None:
    # Remove the backup from the recovery path in one rename. Termination during
    # cleanup can leave scratch files, but the published bundle is already complete.
    scratch = Path(tempfile.mkdtemp(prefix=".raforge-retired-", dir=backup.parent))
    retired = scratch / "previous"
    try:
        backup.rename(retired)
    except BaseException:
        scratch.rmdir()
        raise
    for name in _OWNED_FILES:
        (retired / name).unlink()
    retired.rmdir()
    scratch.rmdir()


def _recover(path: Path, run_id: UUID | None) -> None:
    """Reconcile an interrupted replacement and validate ownership before any rename."""
    backup = _backup_for(path)
    output_exists = os.path.lexists(path)
    backup_exists = os.path.lexists(backup)
    if not output_exists and not backup_exists:
        return
    if run_id is None:
        raise FileExistsError(
            f"A training output or its recovery backup already exists for {path}"
        )
    if output_exists:
        _check_owner(path, run_id)
    if backup_exists:
        _check_owner(backup, run_id)
        if output_exists:
            _retire_backup(backup)
        else:
            backup.rename(path)


def preflight_output(path: str | Path, run_id: str | None) -> None:
    """Require a fresh output for new training, or recover a bundle owned by the resumed run."""
    path = Path(path).expanduser()
    owner = UUID(run_id) if run_id is not None else None
    with _lock(path, "publish"):
        _recover(path, owner)


def publish_output(pipeline: RaForgePipeline, path: str | Path, run_id: str) -> None:
    """Publish verified weights. A matching run can replace its own complete bundle."""
    path = Path(path).expanduser()
    owner = UUID(run_id)
    with _lock(path, "publish"):
        _recover(path, owner)
        backup = _backup_for(path)
        with tempfile.TemporaryDirectory(
            prefix=".raforge-stage-", dir=path.parent
        ) as working:
            staged = Path(working) / "bundle"
            pipeline.save_pretrained(staged)
            _check_files(staged, _BUNDLE)
            inspect_bundle(staged, verify_weights=True)
            marker = {"run_id": str(owner), "config_sha256": _config_digest(staged)}
            (staged / _MARKER).write_text(
                json.dumps(marker, indent=2) + "\n", encoding="utf-8"
            )
            # Staging may take time. Re-check anything about to be replaced.
            replacing = os.path.lexists(path)
            if replacing:
                _check_owner(path, owner)
                if _exchange(staged, path):
                    staged.rename(backup)
                    _retire_backup(backup)
                    return
                path.rename(backup)
            try:
                staged.rename(path)
            except BaseException:
                if replacing and not os.path.lexists(path):
                    backup.rename(path)
                raise
            if replacing:
                _retire_backup(backup)
