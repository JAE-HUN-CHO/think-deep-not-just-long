"""Unit tests for think_deep.profiles module."""

from __future__ import annotations

import pytest

from think_deep.profiles import PROFILES, Profile, get_profile


# ---------------------------------------------------------------------------
# Profile dataclass
# ---------------------------------------------------------------------------


class TestProfileDataclass:
    """Tests for the Profile frozen dataclass."""

    def test_profile_is_frozen(self) -> None:
        p = Profile(
            name="test",
            model_id="some/model",
            n=4,
            max_new_tokens=128,
            eta_pct=50,
        )
        with pytest.raises((AttributeError, TypeError)):
            p.name = "modified"  # type: ignore[misc]

    def test_profile_required_fields(self) -> None:
        p = Profile(
            name="test",
            model_id="some/model",
            n=4,
            max_new_tokens=128,
            eta_pct=50,
        )
        assert p.name == "test"
        assert p.model_id == "some/model"
        assert p.n == 4
        assert p.max_new_tokens == 128
        assert p.eta_pct == 50

    def test_profile_default_temperature(self) -> None:
        p = Profile(
            name="test",
            model_id="some/model",
            n=4,
            max_new_tokens=128,
            eta_pct=50,
        )
        assert p.temperature == pytest.approx(0.6)

    def test_profile_default_top_p(self) -> None:
        p = Profile(
            name="test",
            model_id="some/model",
            n=4,
            max_new_tokens=128,
            eta_pct=50,
        )
        assert p.top_p == pytest.approx(0.95)

    def test_profile_default_description_empty(self) -> None:
        p = Profile(
            name="test",
            model_id="some/model",
            n=4,
            max_new_tokens=128,
            eta_pct=50,
        )
        assert p.description == ""

    def test_profile_custom_optional_fields(self) -> None:
        p = Profile(
            name="custom",
            model_id="some/model",
            n=8,
            max_new_tokens=512,
            eta_pct=75,
            temperature=0.8,
            top_p=0.9,
            description="Custom profile",
        )
        assert p.temperature == pytest.approx(0.8)
        assert p.top_p == pytest.approx(0.9)
        assert p.description == "Custom profile"

    def test_profile_equality_same_values(self) -> None:
        p1 = Profile(name="t", model_id="m", n=1, max_new_tokens=32, eta_pct=50)
        p2 = Profile(name="t", model_id="m", n=1, max_new_tokens=32, eta_pct=50)
        assert p1 == p2

    def test_profile_inequality_different_values(self) -> None:
        p1 = Profile(name="t1", model_id="m", n=1, max_new_tokens=32, eta_pct=50)
        p2 = Profile(name="t2", model_id="m", n=1, max_new_tokens=32, eta_pct=50)
        assert p1 != p2


# ---------------------------------------------------------------------------
# PROFILES registry: existence and keys
# ---------------------------------------------------------------------------


class TestProfilesRegistry:
    """Tests for the PROFILES dictionary."""

    def test_profiles_is_dict(self) -> None:
        assert isinstance(PROFILES, dict)

    def test_expected_profile_keys_present(self) -> None:
        expected_keys = {"smoke-cpu", "smoke-mlx", "portable-research", "paper-research"}
        assert expected_keys == set(PROFILES.keys())

    def test_all_values_are_profile_instances(self) -> None:
        for key, value in PROFILES.items():
            assert isinstance(value, Profile), f"PROFILES[{key!r}] is not a Profile"

    def test_profile_name_matches_key(self) -> None:
        for key, profile in PROFILES.items():
            assert profile.name == key, (
                f"Profile key {key!r} does not match profile.name {profile.name!r}"
            )


# ---------------------------------------------------------------------------
# PROFILES registry: individual profile correctness
# ---------------------------------------------------------------------------


class TestSmokeCpuProfile:
    """Tests for the 'smoke-cpu' profile."""

    def setup_method(self) -> None:
        self.profile = PROFILES["smoke-cpu"]

    def test_name(self) -> None:
        assert self.profile.name == "smoke-cpu"

    def test_model_id(self) -> None:
        assert self.profile.model_id == "sshleifer/tiny-gpt2"

    def test_n(self) -> None:
        assert self.profile.n == 2

    def test_max_new_tokens(self) -> None:
        assert self.profile.max_new_tokens == 32

    def test_eta_pct(self) -> None:
        assert self.profile.eta_pct == 50

    def test_description_nonempty(self) -> None:
        assert len(self.profile.description) > 0


class TestSmokeMlxProfile:
    """Tests for the 'smoke-mlx' profile."""

    def setup_method(self) -> None:
        self.profile = PROFILES["smoke-mlx"]

    def test_name(self) -> None:
        assert self.profile.name == "smoke-mlx"

    def test_model_id(self) -> None:
        assert self.profile.model_id == "sshleifer/tiny-gpt2"

    def test_n(self) -> None:
        assert self.profile.n == 2

    def test_max_new_tokens(self) -> None:
        assert self.profile.max_new_tokens == 32

    def test_eta_pct(self) -> None:
        assert self.profile.eta_pct == 50

    def test_description_nonempty(self) -> None:
        assert len(self.profile.description) > 0


class TestPortableResearchProfile:
    """Tests for the 'portable-research' profile."""

    def setup_method(self) -> None:
        self.profile = PROFILES["portable-research"]

    def test_name(self) -> None:
        assert self.profile.name == "portable-research"

    def test_model_id(self) -> None:
        assert self.profile.model_id == "Qwen/Qwen2.5-7B-Instruct"

    def test_n(self) -> None:
        assert self.profile.n == 8

    def test_max_new_tokens(self) -> None:
        assert self.profile.max_new_tokens == 512

    def test_eta_pct(self) -> None:
        assert self.profile.eta_pct == 50

    def test_description_nonempty(self) -> None:
        assert len(self.profile.description) > 0


class TestPaperResearchProfile:
    """Tests for the 'paper-research' profile."""

    def setup_method(self) -> None:
        self.profile = PROFILES["paper-research"]

    def test_name(self) -> None:
        assert self.profile.name == "paper-research"

    def test_n(self) -> None:
        assert self.profile.n == 48

    def test_max_new_tokens(self) -> None:
        assert self.profile.max_new_tokens == 8192

    def test_eta_pct(self) -> None:
        assert self.profile.eta_pct == 50

    def test_description_nonempty(self) -> None:
        assert len(self.profile.description) > 0


# ---------------------------------------------------------------------------
# PROFILES registry: field constraints across all profiles
# ---------------------------------------------------------------------------


class TestProfileFieldConstraints:
    """Parametrized tests checking field constraints across all profiles."""

    @pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES.keys()))
    def test_n_is_positive(self, profile: Profile) -> None:
        assert profile.n >= 1

    @pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES.keys()))
    def test_max_new_tokens_is_positive(self, profile: Profile) -> None:
        assert profile.max_new_tokens >= 1

    @pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES.keys()))
    def test_eta_pct_in_range(self, profile: Profile) -> None:
        assert 1 <= profile.eta_pct <= 100

    @pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES.keys()))
    def test_temperature_non_negative(self, profile: Profile) -> None:
        assert profile.temperature >= 0.0

    @pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES.keys()))
    def test_top_p_in_range(self, profile: Profile) -> None:
        assert 0.0 <= profile.top_p <= 1.0


# ---------------------------------------------------------------------------
# get_profile()
# ---------------------------------------------------------------------------


class TestGetProfile:
    """Tests for the get_profile() helper function."""

    def test_returns_correct_profile_smoke_cpu(self) -> None:
        p = get_profile("smoke-cpu")
        assert p is PROFILES["smoke-cpu"]

    def test_returns_correct_profile_smoke_mlx(self) -> None:
        p = get_profile("smoke-mlx")
        assert p is PROFILES["smoke-mlx"]

    def test_returns_correct_profile_portable_research(self) -> None:
        p = get_profile("portable-research")
        assert p is PROFILES["portable-research"]

    def test_returns_correct_profile_paper_research(self) -> None:
        p = get_profile("paper-research")
        assert p is PROFILES["paper-research"]

    def test_unknown_profile_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown profile"):
            get_profile("does-not-exist")

    def test_error_message_contains_profile_name(self) -> None:
        with pytest.raises(ValueError, match="does-not-exist"):
            get_profile("does-not-exist")

    def test_error_message_lists_available_profiles(self) -> None:
        with pytest.raises(ValueError, match="Available"):
            get_profile("missing")

    def test_error_message_contains_known_profile_names(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            get_profile("missing")
        message = str(exc_info.value)
        for key in PROFILES:
            assert key in message

    def test_empty_string_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            get_profile("")

    def test_case_sensitive_lookup(self) -> None:
        with pytest.raises(ValueError):
            get_profile("Smoke-Cpu")
