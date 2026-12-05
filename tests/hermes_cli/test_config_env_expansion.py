"""Tests for ${ENV_VAR} substitution in config.yaml values."""

import logging

import pytest

from hermes_cli.config import _expand_env_vars, load_config
from hermes_cli.config_effective import load_user_config_effective


class TestExpandEnvVars:


    def test_non_string_values_untouched(self):
        assert _expand_env_vars(42) == 42
        assert _expand_env_vars(3.14) == 3.14
        assert _expand_env_vars(True) is True
        assert _expand_env_vars(None) is None


class TestLoadConfigExpansion:
    def test_load_config_expands_env_vars(self, tmp_path, monkeypatch):
        config_yaml = (
            "model:\n"
            "  api_key: ${GOOGLE_API_KEY}\n"
            "platforms:\n"
            "  telegram:\n"
            "    token: ${TELEGRAM_BOT_TOKEN}\n"
            "plain: no-substitution\n"
        )
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.setenv("GOOGLE_API_KEY", "gsk-test-key")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567:ABC-token")
        # Patch the imported function's own globals. Other tests may reload
        # hermes_cli.config, making string-target monkeypatches hit a different
        # module object than this collection-time imported load_config().
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        config = load_config()

        assert config["model"]["api_key"] == "gsk-test-key"
        assert config["platforms"]["telegram"]["token"] == "1234567:ABC-token"
        assert config["plain"] == "no-substitution"


class TestLoadConfigCacheEnvStaleness:
    """The load_config() cache must not pin expansions made against a stale
    environment (#58514): a load before load_hermes_dotenv() runs, or an env
    var rotated in-process, must not keep serving the old expansion."""

    def test_env_var_appearing_after_first_load_invalidates_cache(self, tmp_path, monkeypatch):
        config_yaml = "auxiliary:\n  vision:\n    api_key: ${LATE_DOTENV_KEY_58514}\n"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.delenv("LATE_DOTENV_KEY_58514", raising=False)
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        # First load happens before the var exists (pre-dotenv): literal kept.
        assert load_config()["auxiliary"]["vision"]["api_key"] == "${LATE_DOTENV_KEY_58514}"

        # .env load brings the var in — same file mtime/size, env changed.
        monkeypatch.setenv("LATE_DOTENV_KEY_58514", "nvapi-real")
        assert load_config()["auxiliary"]["vision"]["api_key"] == "nvapi-real"


    def test_unchanged_env_still_serves_cache(self, tmp_path, monkeypatch):
        config_yaml = "providers:\n  mistral:\n    api_key: ${STABLE_KEY_58514}\n"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.setenv("STABLE_KEY_58514", "key-stable")
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        load_config()
        # load_config_readonly() returns the cached object itself, so object
        # identity across calls proves the cache-hit path was taken (a rebuild
        # would produce a fresh dict).
        readonly = load_config.__globals__["load_config_readonly"]
        first = readonly()
        second = readonly()

        assert first is second
        assert first["providers"]["mistral"]["api_key"] == "key-stable"


class TestLoadCliConfigExpansion:
    """Verify that load_cli_config() also expands ${VAR} references."""

    def test_cli_config_ignores_empty_terminal_section(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("terminal:\n")

        monkeypatch.setattr("cli._hermes_home", tmp_path)

        from cli import load_cli_config
        config = load_cli_config()

        assert isinstance(config["terminal"], dict)
        assert config["terminal"]["env_type"] == "local"


    def test_cli_config_unresolved_kept_verbatim(self, tmp_path, monkeypatch):
        config_yaml = (
            "auxiliary:\n"
            "  vision:\n"
            "    api_key: ${UNSET_CLI_VAR_ABC}\n"
        )
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.delenv("UNSET_CLI_VAR_ABC", raising=False)
        monkeypatch.setattr("cli._hermes_home", tmp_path)

        from cli import load_cli_config
        config = load_cli_config()

        assert config["auxiliary"]["vision"]["api_key"] == "${UNSET_CLI_VAR_ABC}"


class TestExpansionUnderProfileScope:
    """``${VAR}`` refs must resolve against the active profile's secret scope,
    not the shared process environment (#84079): under multiplex every
    secondary profile otherwise "had" the default profile's token and fanned
    out.  Outside multiplex the scope is an overlay and environ still applies."""

    def test_scoped_ref_never_reads_another_profiles_environ(self, monkeypatch):
        from agent import secret_scope as ss

        monkeypatch.setenv("MATRIX_ACCESS_TOKEN", "default-token")
        was_active = ss.is_multiplex_active()
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"OTHER_KEY": "x"})  # profile-b: no matrix token
        try:
            assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "${MATRIX_ACCESS_TOKEN}"
            assert _expand_env_vars("${env:MATRIX_ACCESS_TOKEN}") == "${env:MATRIX_ACCESS_TOKEN}"
        finally:
            ss.reset_secret_scope(token)
        token = ss.set_secret_scope({"MATRIX_ACCESS_TOKEN": "c-token"})
        try:
            assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "c-token"
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(was_active)
        # Unscoped (default profile / single-profile CLI): legacy environ read.
        assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "default-token"


class TestEnvRefsResolveAgainstTheReadHomesDotenv:
    """A config read resolves ``${env:VAR}`` against the ``.env`` of the home that owns the file it
    is reading (t_4023fd82).

    The measured defect: a multiplexed host reads every served profile's ``config.yaml`` on each
    reconcile tick with no secret scope bound. The profile's ``.env`` is deliberately kept OUT of
    ``os.environ`` (credentials resolve through the turn's scope), so the expansion fell back to
    ``os.environ``, missed, kept the literal placeholder — and re-warned on every read. Four keys,
    ~8 warnings/minute/profile, and a ``Bearer ${env:GITHUB_TOKEN}`` handed to consumers.
    """

    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch):
        # Another file in a shared session can leave HERMES_CONFIG_BACKEND=remote behind; these
        # tests are about a file-backed home, so pin the selection rather than inherit it.
        monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
        monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
        _reset_state()
        yield
        _reset_state()

    def _home(self, tmp_path, monkeypatch, *, dotenv: str | None = None):
        """A profile home with a config.yaml, and a DIFFERENT launch home as the process home."""
        launch = tmp_path / "launch-home"
        launch.mkdir(exist_ok=True)
        home = tmp_path / "profile-home"
        home.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(launch))
        if dotenv is not None:
            (home / ".env").write_text(dotenv, encoding="utf-8")
        _reset_state()
        return home

    @staticmethod
    def _config(home, ref: str, body: str = "Authorization: 'Bearer {}'"):
        config_path = home / "config.yaml"
        config_path.write_text(
            "mcp_servers:\n  github:\n    headers:\n      " + (body.format(ref)) + "\n",
            encoding="utf-8")
        _reset_state()
        return config_path

    def test_key_present_in_the_read_homes_env_resolves(self, tmp_path, monkeypatch, caplog):
        """Acceptance 1: present in the resolved .env -> a real value, and no "literal" warning."""
        from agent.secret_scope import current_secret_scope

        home = self._home(tmp_path, monkeypatch, dotenv="PROFILE_ONLY_TOKEN=from-profile-env\n")
        config_path = self._config(home, "${env:PROFILE_ONLY_TOKEN}")
        monkeypatch.delenv("PROFILE_ONLY_TOKEN", raising=False)

        assert current_secret_scope() is None  # the measured live shape: no scope bound
        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            effective = load_user_config_effective(config_path)

        assert effective["mcp_servers"]["github"]["headers"]["Authorization"] == "Bearer from-profile-env"
        assert "literal placeholder" not in caplog.text

    def test_warning_fires_once_per_key_per_process(self, tmp_path, monkeypatch, caplog):
        """Acceptance 2: 100 reads -> one warning record, not 100."""
        from hermes_cli import config as cfg
        from hermes_cli import config_effective

        home = self._home(tmp_path, monkeypatch, dotenv="")
        config_path = self._config(home, "${env:ABSENT_TOKEN_4023}")
        monkeypatch.delenv("ABSENT_TOKEN_4023", raising=False)

        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            for _ in range(100):
                cfg._expand_env_vars("Authorization: Bearer ${env:ABSENT_TOKEN_4023}")
            for _ in range(100):
                config_effective._EFFECTIVE_CACHE.clear()  # force a real re-parse + re-expansion each read
                load_user_config_effective(config_path)

        records = [r for r in caplog.records if "ABSENT_TOKEN_4023" in r.getMessage()]
        assert len(records) == 1, [r.getMessage() for r in records]
        assert "literal placeholder" in records[0].getMessage()

    def test_warning_names_the_env_file_the_loader_consults(self, tmp_path, monkeypatch, caplog):
        """Acceptance 3: the named file is the one read for this config, never ``~/.hermes/.env``."""
        home = self._home(tmp_path, monkeypatch, dotenv="")
        config_path = self._config(home, "${env:ABSENT_TOKEN_PATH}")

        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            load_user_config_effective(config_path)

        assert str(home / ".env") in caplog.text
        assert "~/.hermes/.env" not in caplog.text

    def test_default_hint_is_this_platforms_home(self, tmp_path, monkeypatch, caplog):
        """With no config read in flight the hint follows HERMES_HOME (``%LOCALAPPDATA%\\hermes`` on a
        Windows desktop install), not a hardcoded tilde path."""
        from hermes_cli import config as cfg

        launch = tmp_path / "launch-home"
        launch.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(launch))
        _reset_state()

        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            cfg._expand_env_vars("${env:ABSENT_TOKEN_HINT}")

        assert str(launch / ".env") in caplog.text
        assert "~/.hermes/.env" not in caplog.text

    def test_genuinely_absent_key_still_fails_closed(self, tmp_path, monkeypatch, caplog):
        """Acceptance 4: a real miss is unchanged — literal placeholder kept, one warning."""
        home = self._home(tmp_path, monkeypatch, dotenv="SOME_OTHER_KEY=set\n")
        config_path = self._config(home, "${env:REALLY_ABSENT_TOKEN}")
        monkeypatch.delenv("REALLY_ABSENT_TOKEN", raising=False)

        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            effective = load_user_config_effective(config_path)

        assert effective["mcp_servers"]["github"]["headers"]["Authorization"] == "Bearer ${env:REALLY_ABSENT_TOKEN}"
        records = [r for r in caplog.records if "REALLY_ABSENT_TOKEN" in r.getMessage()]
        assert len(records) == 1

    def test_bound_scope_stays_authoritative_and_fail_closed(self, tmp_path, monkeypatch):
        """#84079 guard: with a scope bound, the scope decides — the read home's .env is NOT a
        fallback, so a scoped miss cannot pick up a file the scope chose not to carry."""
        from agent.secret_scope import reset_secret_scope, set_secret_scope

        home = self._home(tmp_path, monkeypatch, dotenv="SCOPED_MISS_TOKEN=from-profile-env\n")
        config_path = self._config(home, "${env:SCOPED_MISS_TOKEN}")
        monkeypatch.delenv("SCOPED_MISS_TOKEN", raising=False)

        token = set_secret_scope({}, profile_home=str(home))
        try:
            effective = load_user_config_effective(config_path)
        finally:
            reset_secret_scope(token)

        assert effective["mcp_servers"]["github"]["headers"]["Authorization"] == "Bearer ${env:SCOPED_MISS_TOKEN}"

    def test_foreign_home_read_does_not_take_the_launch_profiles_value(self, tmp_path, monkeypatch):
        """A per-profile read resolves against that profile's ``.env`` even when the launch
        process's environment carries the same name (the value-leak half of #84079)."""
        home = self._home(tmp_path, monkeypatch, dotenv="SHARED_NAME_TOKEN=profile-value\n")
        config_path = self._config(home, "${env:SHARED_NAME_TOKEN}")
        monkeypatch.setenv("SHARED_NAME_TOKEN", "launch-value")

        effective = load_user_config_effective(config_path)

        assert effective["mcp_servers"]["github"]["headers"]["Authorization"] == "Bearer profile-value"

    def test_env_key_added_after_the_first_read_resolves_on_the_next(self, tmp_path, monkeypatch):
        """A literal pinned before the key existed must not stick: the dotenv layer is re-read."""
        home = self._home(tmp_path, monkeypatch, dotenv="")
        config_path = self._config(home, "${env:LATE_DOTENV_TOKEN_4023}")
        monkeypatch.delenv("LATE_DOTENV_TOKEN_4023", raising=False)

        assert load_user_config_effective(config_path)["mcp_servers"]["github"]["headers"]["Authorization"] \
            == "Bearer ${env:LATE_DOTENV_TOKEN_4023}"

        (home / ".env").write_text("LATE_DOTENV_TOKEN_4023=late-value\n", encoding="utf-8")

        assert load_user_config_effective(config_path)["mcp_servers"]["github"]["headers"]["Authorization"] \
            == "Bearer late-value"

    def test_managed_overlay_refs_never_read_a_profiles_env(self, tmp_path, monkeypatch):
        """docs/design/managed-scope.md §4.1: the managed layer expands against the process
        environment only, so a user-controlled ``.env`` cannot satisfy (or shadow) it."""
        from hermes_cli import managed_scope

        home = self._home(tmp_path, monkeypatch, dotenv="MANAGED_REF_TOKEN=profile-value\n")
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / ".env").write_text("MANAGED_REF_TOKEN=managed-value\n", encoding="utf-8")
        (managed / "config.yaml").write_text("display:\n  skin: ${env:MANAGED_REF_TOKEN}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        monkeypatch.delenv("MANAGED_REF_TOKEN", raising=False)
        config_path = self._config(home, "${env:PROFILE_ONLY_OTHER}")
        managed_scope.invalidate_managed_cache()
        _reset_state()

        effective = load_user_config_effective(config_path)

        assert effective["display"]["skin"] == "${env:MANAGED_REF_TOKEN}"

    def test_read_home_is_cleared_after_the_read(self, tmp_path, monkeypatch):
        """The read home is per-read: it must not leak into unrelated expansions (cron, doctor)."""
        from hermes_cli import config as cfg

        home = self._home(tmp_path, monkeypatch, dotenv="LEAK_TOKEN=profile-value\n")
        config_path = self._config(home, "${env:LEAK_TOKEN}")

        load_user_config_effective(config_path)

        assert cfg._CONFIG_READ_HOME.get() is None
        assert "profile-value" not in str(cfg._expand_env_vars("${env:LEAK_TOKEN}"))

    def test_gateway_yaml_bridge_resolves_against_its_home(self, tmp_path, monkeypatch):
        """``gateway.config_loader.read_yaml_layers(home)`` is a second foreign-home reader."""
        from gateway.config_loader import read_yaml_layers

        home = self._home(tmp_path, monkeypatch, dotenv="WEBHOOK_SECRET_TOKEN=hook-from-env\n")
        (home / "config.yaml").write_text(
            "platforms:\n  telegram:\n    webhook_secret: ${env:WEBHOOK_SECRET_TOKEN}\n", encoding="utf-8")
        monkeypatch.delenv("WEBHOOK_SECRET_TOKEN", raising=False)
        _reset_state()

        layers = read_yaml_layers(home)

        assert layers["platforms"]["telegram"]["webhook_secret"] == "hook-from-env"


def _reset_state() -> None:
    """Drop every cache that would hide a re-resolution between assertions."""
    from hermes_cli import config as cfg
    from hermes_cli import config_effective, managed_scope

    cfg._WARNED_MISSING_ENV_REFS.clear()
    cfg._HOME_DOTENV_CACHE.clear()
    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    config_effective._EFFECTIVE_CACHE.clear()
    config_effective._LAST_GOOD_USER_RAW.clear()
    managed_scope.invalidate_managed_cache()
