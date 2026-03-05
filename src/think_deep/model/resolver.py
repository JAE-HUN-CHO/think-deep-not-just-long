"""HuggingFace model download, cache, and path resolution."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import scan_cache_dir, snapshot_download


def download_model(
    model_id: str,
    revision: str = "main",
    token: str | None = None,
) -> Path:
    """Download model from HuggingFace Hub and return cache path.

    Uses snapshot_download which handles caching automatically.
    """
    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        token=token or None,
    )
    return Path(path)


def resolve_model_path(model_id: str) -> Path | None:
    """Find cached model path without downloading.

    Returns None if the model is not cached locally.
    """
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        if repo.repo_id == model_id:
            # Get the most recent revision
            revisions = sorted(
                repo.revisions,
                key=lambda r: r.last_modified,
                reverse=True,
            )
            if revisions:
                return Path(revisions[0].snapshot_path)
    return None


def is_model_cached(model_id: str) -> bool:
    """Check if a model is already cached locally."""
    return resolve_model_path(model_id) is not None
