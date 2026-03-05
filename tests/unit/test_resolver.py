"""Tests for model/resolver.py - download_model, resolve_model_path, is_model_cached."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from think_deep.model.resolver import download_model, is_model_cached, resolve_model_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_revision(snapshot_path: str, last_modified: float) -> MagicMock:
    """Build a mock revision object."""
    rev = MagicMock()
    rev.snapshot_path = snapshot_path
    rev.last_modified = last_modified
    return rev


def make_repo(repo_id: str, revisions: list[MagicMock]) -> MagicMock:
    """Build a mock repo object."""
    repo = MagicMock()
    repo.repo_id = repo_id
    repo.revisions = revisions
    return repo


def make_cache_info(repos: list[MagicMock]) -> MagicMock:
    """Build a mock HFCacheInfo object."""
    cache_info = MagicMock()
    cache_info.repos = repos
    return cache_info


# ---------------------------------------------------------------------------
# download_model tests
# ---------------------------------------------------------------------------


class TestDownloadModel:
    """Tests for download_model()."""

    @patch("think_deep.model.resolver.snapshot_download")
    def test_returns_path_object(self, mock_snapshot: MagicMock) -> None:
        """download_model returns a Path instance."""
        mock_snapshot.return_value = "/tmp/hf_cache/models--test--model/snapshots/abc"
        result = download_model("test/model")
        assert isinstance(result, Path)

    @patch("think_deep.model.resolver.snapshot_download")
    def test_returns_correct_path(self, mock_snapshot: MagicMock) -> None:
        """download_model wraps the string returned by snapshot_download in a Path."""
        raw = "/home/user/.cache/huggingface/hub/models--test--model/snapshots/abc123"
        mock_snapshot.return_value = raw
        result = download_model("test/model")
        assert result == Path(raw)

    @patch("think_deep.model.resolver.snapshot_download")
    def test_calls_snapshot_download_with_model_id(
        self, mock_snapshot: MagicMock
    ) -> None:
        """snapshot_download is called with the correct repo_id."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/my-model")
        call_kwargs = mock_snapshot.call_args
        assert call_kwargs.kwargs["repo_id"] == "org/my-model"

    @patch("think_deep.model.resolver.snapshot_download")
    def test_default_revision_is_main(self, mock_snapshot: MagicMock) -> None:
        """Default revision passed to snapshot_download is 'main'."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model")
        call_kwargs = mock_snapshot.call_args
        assert call_kwargs.kwargs["revision"] == "main"

    @patch("think_deep.model.resolver.snapshot_download")
    def test_custom_revision_forwarded(self, mock_snapshot: MagicMock) -> None:
        """A custom revision string is forwarded to snapshot_download."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model", revision="v2.0")
        call_kwargs = mock_snapshot.call_args
        assert call_kwargs.kwargs["revision"] == "v2.0"

    @patch("think_deep.model.resolver.snapshot_download")
    def test_token_none_by_default(self, mock_snapshot: MagicMock) -> None:
        """Default token is None."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model")
        call_kwargs = mock_snapshot.call_args
        assert call_kwargs.kwargs["token"] is None

    @patch("think_deep.model.resolver.snapshot_download")
    def test_token_forwarded_when_provided(self, mock_snapshot: MagicMock) -> None:
        """A non-None token string is forwarded to snapshot_download."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model", token="hf_abc123")
        call_kwargs = mock_snapshot.call_args
        assert call_kwargs.kwargs["token"] == "hf_abc123"

    @patch("think_deep.model.resolver.snapshot_download")
    def test_empty_string_token_treated_as_none(self, mock_snapshot: MagicMock) -> None:
        """An empty string token is coerced to None (token or None)."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model", token="")
        call_kwargs = mock_snapshot.call_args
        # empty string is falsy, so `token or None` yields None
        assert call_kwargs.kwargs["token"] is None

    @patch("think_deep.model.resolver.snapshot_download")
    def test_snapshot_download_called_once(self, mock_snapshot: MagicMock) -> None:
        """snapshot_download is called exactly once per download_model call."""
        mock_snapshot.return_value = "/tmp/model"
        download_model("org/model")
        mock_snapshot.assert_called_once()

    @patch("think_deep.model.resolver.snapshot_download")
    def test_propagates_exceptions(self, mock_snapshot: MagicMock) -> None:
        """Exceptions raised by snapshot_download propagate to the caller."""
        mock_snapshot.side_effect = RuntimeError("network error")
        with pytest.raises(RuntimeError, match="network error"):
            download_model("org/model")


# ---------------------------------------------------------------------------
# resolve_model_path tests
# ---------------------------------------------------------------------------


class TestResolveModelPath:
    """Tests for resolve_model_path()."""

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_none_when_cache_empty(self, mock_scan: MagicMock) -> None:
        """Returns None when there are no repos in the cache."""
        mock_scan.return_value = make_cache_info(repos=[])
        result = resolve_model_path("org/model")
        assert result is None

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_none_when_model_not_in_cache(self, mock_scan: MagicMock) -> None:
        """Returns None when the target model is not among cached repos."""
        other_repo = make_repo("other/model", [make_revision("/tmp/other", 100.0)])
        mock_scan.return_value = make_cache_info(repos=[other_repo])
        result = resolve_model_path("org/my-model")
        assert result is None

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_path_when_model_cached(self, mock_scan: MagicMock) -> None:
        """Returns a Path when the model is found in the cache."""
        rev = make_revision("/tmp/hf/snapshots/abc", 1000.0)
        repo = make_repo("org/model", [rev])
        mock_scan.return_value = make_cache_info(repos=[repo])
        result = resolve_model_path("org/model")
        assert isinstance(result, Path)
        assert result == Path("/tmp/hf/snapshots/abc")

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_most_recent_revision(self, mock_scan: MagicMock) -> None:
        """When multiple revisions exist, the most recently modified is returned."""
        rev_old = make_revision("/tmp/old", 500.0)
        rev_new = make_revision("/tmp/new", 1500.0)
        rev_mid = make_revision("/tmp/mid", 1000.0)
        repo = make_repo("org/model", [rev_old, rev_mid, rev_new])
        mock_scan.return_value = make_cache_info(repos=[repo])
        result = resolve_model_path("org/model")
        assert result == Path("/tmp/new")

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_none_when_no_revisions(self, mock_scan: MagicMock) -> None:
        """Returns None when the repo exists in cache but has no revisions."""
        repo = make_repo("org/model", [])
        mock_scan.return_value = make_cache_info(repos=[repo])
        result = resolve_model_path("org/model")
        assert result is None

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_matches_exact_repo_id(self, mock_scan: MagicMock) -> None:
        """Only the repo with the exact matching repo_id is returned."""
        repos = [
            make_repo("org/model-large", [make_revision("/tmp/large", 100.0)]),
            make_repo("org/model", [make_revision("/tmp/correct", 200.0)]),
            make_repo("org/model-small", [make_revision("/tmp/small", 300.0)]),
        ]
        mock_scan.return_value = make_cache_info(repos=repos)
        result = resolve_model_path("org/model")
        assert result == Path("/tmp/correct")

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_single_revision_returned_directly(self, mock_scan: MagicMock) -> None:
        """A single revision is returned without sorting errors."""
        rev = make_revision("/tmp/only", 42.0)
        repo = make_repo("single/model", [rev])
        mock_scan.return_value = make_cache_info(repos=[repo])
        result = resolve_model_path("single/model")
        assert result == Path("/tmp/only")

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_scan_cache_dir_called_once(self, mock_scan: MagicMock) -> None:
        """scan_cache_dir is called exactly once."""
        mock_scan.return_value = make_cache_info(repos=[])
        resolve_model_path("any/model")
        mock_scan.assert_called_once()

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_multiple_repos_correct_one_selected(self, mock_scan: MagicMock) -> None:
        """With many repos, the function selects the right one by repo_id."""
        repos = [
            make_repo(f"org/model-{i}", [make_revision(f"/tmp/{i}", float(i))])
            for i in range(10)
        ]
        mock_scan.return_value = make_cache_info(repos=repos)
        result = resolve_model_path("org/model-7")
        assert result == Path("/tmp/7")


# ---------------------------------------------------------------------------
# is_model_cached tests
# ---------------------------------------------------------------------------


class TestIsModelCached:
    """Tests for is_model_cached()."""

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_false_when_not_cached(self, mock_scan: MagicMock) -> None:
        """Returns False when resolve_model_path returns None."""
        mock_scan.return_value = make_cache_info(repos=[])
        assert is_model_cached("org/model") is False

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_true_when_cached(self, mock_scan: MagicMock) -> None:
        """Returns True when resolve_model_path finds the model."""
        rev = make_revision("/tmp/model", 100.0)
        repo = make_repo("org/model", [rev])
        mock_scan.return_value = make_cache_info(repos=[repo])
        assert is_model_cached("org/model") is True

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_returns_bool_type(self, mock_scan: MagicMock) -> None:
        """is_model_cached always returns a plain bool."""
        mock_scan.return_value = make_cache_info(repos=[])
        result = is_model_cached("any/model")
        assert isinstance(result, bool)

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_false_when_repo_has_no_revisions(self, mock_scan: MagicMock) -> None:
        """Returns False when the repo exists but has no revisions."""
        repo = make_repo("org/model", [])
        mock_scan.return_value = make_cache_info(repos=[repo])
        assert is_model_cached("org/model") is False

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_true_for_correct_model_among_many(self, mock_scan: MagicMock) -> None:
        """Returns True only for the model that is actually cached."""
        repos = [
            make_repo("org/alpha", [make_revision("/tmp/alpha", 1.0)]),
            make_repo("org/beta", [make_revision("/tmp/beta", 2.0)]),
        ]
        mock_scan.return_value = make_cache_info(repos=repos)
        assert is_model_cached("org/alpha") is True
        assert is_model_cached("org/beta") is True

    @patch("think_deep.model.resolver.scan_cache_dir")
    def test_false_for_uncached_model_among_many(self, mock_scan: MagicMock) -> None:
        """Returns False when searching for a model not in cache with others present."""
        repos = [
            make_repo("org/alpha", [make_revision("/tmp/alpha", 1.0)]),
        ]
        mock_scan.return_value = make_cache_info(repos=repos)
        assert is_model_cached("org/gamma") is False
