"""Unit tests for careagent.config."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest

from careagent.config import (
    ConfigError,
    DomainConfig,
    ToolConfig,
    ToolKind,
    allowed_values,
    load_config,
    load_domain_config,
    load_dotenv_into_environ,
    parse_dotenv,
    save_dotenv_values,
)

DOMAINS = ("airline", "retail", "telecom", "mock")


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _default_path(repo_root: Path) -> Path:
    return repo_root / "config" / "default.yaml"


def test_defaults_without_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-8: without a config file every setting takes its documented default."""
    monkeypatch.chdir(tmp_path)
    config = load_config(None, env={})
    assert config.llm.model is None
    assert config.llm.fallback_models == []
    assert config.llm.base_url is None
    assert config.llm.api_key is None
    assert config.llm.args == {}
    assert config.llm.tool_choice == "required"
    assert config.llm.timeout_seconds == 120
    assert config.llm.max_attempts == 4
    assert config.react.mode == "single_call"
    assert config.limits.internal_iterations == 6
    assert config.limits.llm_calls_per_session == 60
    assert config.limits.minutes_per_session == 15
    assert config.limits.usd_per_session == 1.0
    assert config.limits.usd_per_run == 25.0
    assert config.limits.env_errors_before_transfer == 8
    assert config.trace.dir == "runs"
    assert config.trace.redact_pii is True
    assert config.hitl.mode is None
    assert config.hitl.threshold_usd == 500
    assert config.hitl.timeout_seconds == 900
    assert config.guard.semantic_check == "off"


def test_shipped_default_yaml_matches_defaults(repo_root: Path) -> None:
    """NFR-8: the shipped default.yaml validates and equals built-in defaults."""
    shipped = load_config(_default_path(repo_root), env={})
    builtin = load_config(None, env={})
    assert shipped == builtin


def test_precedence_cli_over_env_over_yaml_over_defaults(tmp_path: Path) -> None:
    """NFR-8: precedence is CLI overrides > environment > YAML > defaults."""
    path = _write(
        tmp_path / "config.yaml",
        """
llm:
  model: yaml-model
  timeout_seconds: 30
limits:
  llm_calls_per_session: 10
  usd_per_session: 2.5
""",
    )
    env = {
        "CAREAGENT_LLM__MODEL": "env-model",
        "CAREAGENT_LLM__TOOL_CHOICE": "auto",
        "CAREAGENT_LIMITS__USD_PER_SESSION": "0.5",
        "CAREAGENT_LLM__ARGS": "{temperature: 0.2}",
    }
    cli = {"llm": {"model": "cli-model"}}
    config = load_config(path, env=env, cli_overrides=cli)
    # CLI beats env and YAML.
    assert config.llm.model == "cli-model"
    # Env beats YAML.
    assert config.llm.tool_choice == "auto"
    assert config.limits.usd_per_session == 0.5
    assert config.llm.args == {"temperature": 0.2}
    # YAML beats defaults.
    assert config.llm.timeout_seconds == 30
    assert config.limits.llm_calls_per_session == 10
    # Defaults fill the rest.
    assert config.llm.max_attempts == 4
    assert config.trace.dir == "runs"
    assert config.react.mode == "single_call"

    without_cli = load_config(path, env=env)
    assert without_cli.llm.model == "env-model"

    without_env = load_config(path, env={})
    assert without_env.llm.model == "yaml-model"
    assert without_env.llm.tool_choice == "required"


def test_env_vars_outside_config_sections_are_ignored(tmp_path: Path) -> None:
    """NFR-8: CAREAGENT_ variables outside configuration sections are ignored."""
    env = {
        "CAREAGENT_CONSOLE_TOKEN": "not-a-config-key",
        "CAREAGENT_LLM": "bare-value",
        "CAREAGENT_": "empty",
        "CAREAGENT_LLM____": "empty-part",
        "CAREAGENT_UNKNOWN__THING": "ignored-section",
    }
    config = load_config(None, env=env)
    assert config == load_config(None, env={})


def test_env_values_are_parsed_with_yaml_types(tmp_path: Path) -> None:
    """NFR-8: environment overrides parse booleans, numbers and mappings."""
    env = {
        "CAREAGENT_TRACE__REDACT_PII": "false",
        "CAREAGENT_LIMITS__INTERNAL_ITERATIONS": "3",
        "CAREAGENT_LLM__ARGS": "{reasoning_effort: low, max_tokens: 256}",
        "CAREAGENT_HITL__MODE": "queue",
    }
    config = load_config(None, env=env)
    assert config.trace.redact_pii is False
    assert config.limits.internal_iterations == 3
    assert config.llm.args == {"reasoning_effort": "low", "max_tokens": 256}
    assert config.hitl.mode == "queue"


def test_bad_env_yaml_value_reports_env_var_and_key() -> None:
    """NFR-8: an env value that is not valid YAML names the variable and key."""
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, env={"CAREAGENT_LLM__ARGS": "[unclosed"})
    error = excinfo.value
    assert error.file == "environment variable CAREAGENT_LLM__ARGS"
    assert error.key == "llm.args"
    assert str(error).startswith(
        "Config error in environment variable CAREAGENT_LLM__ARGS: key 'llm.args': invalid value"
    )


def test_unknown_yaml_key_is_reported_with_file_key_and_allowed(tmp_path: Path) -> None:
    """NFR-8: an unknown key names the file, the key and the allowed keys."""
    path = _write(tmp_path / "config.yaml", "llm:\n  modle: gpt\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    error = excinfo.value
    assert error.file == str(path)
    assert error.key == "llm.modle"
    assert error.allowed == (
        "api_key",
        "args",
        "base_url",
        "fallback_models",
        "max_attempts",
        "model",
        "timeout_seconds",
        "tool_choice",
    )
    assert str(error) == (
        f"Config error in {path}: key 'llm.modle': unknown key "
        "(allowed: api_key, args, base_url, fallback_models, max_attempts, model, "
        "timeout_seconds, tool_choice)"
    )


def test_unknown_top_level_yaml_key(tmp_path: Path) -> None:
    """NFR-8: an unknown top-level key lists every allowed section."""
    path = _write(tmp_path / "config.yaml", "bogus: 1\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    error = excinfo.value
    assert error.key == "bogus"
    assert error.allowed == ("guard", "hitl", "limits", "llm", "react", "trace")
    assert "unknown key" in str(error)
    assert "allowed: guard, hitl, limits, llm, react, trace" in str(error)


def test_unknown_cli_override_key(tmp_path: Path) -> None:
    """NFR-8: an unknown CLI override key is reported against the command line."""
    path = _default_path(Path.cwd())
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={}, cli_overrides={"limits": {"bogus": 1}})
    error = excinfo.value
    assert error.file == "command line"
    assert error.key == "limits.bogus"
    assert "allowed: env_errors_before_transfer" in str(error)


def test_cli_overrides_must_be_a_mapping() -> None:
    """NFR-8: non-mapping CLI overrides are a configuration error."""
    bad = cast("Any", ["llm"])
    with pytest.raises(ConfigError) as excinfo:
        load_config(_default_path(Path.cwd()), env={}, cli_overrides=bad)
    error = excinfo.value
    assert error.file == "command line"
    assert error.key == ""
    assert error.allowed == ("mapping",)
    assert "overrides must be a mapping" in str(error)


@pytest.mark.parametrize(
    ("text", "key", "allowed"),
    [
        ("react:\n  mode: triple_call\n", "react.mode", ("single_call", "two_call")),
        ("guard:\n  semantic_check: maybe\n", "guard.semantic_check", ("off", "on")),
        ("llm:\n  tool_choice: none\n", "llm.tool_choice", ("required", "auto")),
        ("hitl:\n  mode: telepathy\n", "hitl.mode", ("prompt", "queue", "shadow", "deny")),
    ],
)
def test_bad_enum_reports_key_and_allowed_values(
    tmp_path: Path,
    text: str,
    key: str,
    allowed: tuple[str, ...],
) -> None:
    """NFR-8: a bad enum value reports its key and every allowed value."""
    path = _write(tmp_path / "config.yaml", text)
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    error = excinfo.value
    assert error.file == str(path)
    assert error.key == key
    assert error.allowed == allowed
    message = str(error)
    assert message.startswith(f"Config error in {path}: key '{key}': ")
    for value in allowed:
        assert value in message


def test_bad_env_unknown_key_and_bad_enum(tmp_path: Path) -> None:
    """NFR-8: environment overrides are checked for unknown keys and enums."""
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, env={"CAREAGENT_LLM__MODELE": "x"})
    error = excinfo.value
    assert error.file == "environment (CAREAGENT_LLM__*)"
    assert error.key == "llm.modele"
    assert "model" in error.allowed
    assert "unknown key" in str(error)

    with pytest.raises(ConfigError) as excinfo:
        load_config(None, env={"CAREAGENT_REACT__MODE": "triple_call"})
    error = excinfo.value
    assert error.key == "react.mode"
    assert error.allowed == ("single_call", "two_call")
    assert "triple_call" in str(error)


def test_bad_integer_reports_key_and_detail(tmp_path: Path) -> None:
    """NFR-8: a wrong value type names the key and the expectation."""
    path = _write(tmp_path / "config.yaml", "limits:\n  internal_iterations: many\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    error = excinfo.value
    assert error.key == "limits.internal_iterations"
    assert error.allowed == ("integer",)
    assert "valid integer" in str(error)

    path = _write(tmp_path / "config.yaml", "limits:\n  internal_iterations: 0\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    error = excinfo.value
    assert error.key == "limits.internal_iterations"
    assert "greater than or equal to 1" in str(error)


def test_required_config_file_missing(tmp_path: Path) -> None:
    """NFR-8: an explicitly requested missing config file is an error."""
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigError) as excinfo:
        load_config(missing, env={})
    error = excinfo.value
    assert error.file == str(missing)
    assert error.key == ""
    assert str(error) == f"Config error in {missing}: key '<root>': file not found (allowed: n/a)"


def test_malformed_yaml_and_non_mapping_top_level(tmp_path: Path) -> None:
    """NFR-8: malformed YAML and non-mapping documents are reported clearly."""
    bad = _write(tmp_path / "bad.yaml", "llm: [unclosed\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(bad, env={})
    assert excinfo.value.file == str(bad)
    assert "cannot read YAML" in str(excinfo.value)

    listed = _write(tmp_path / "list.yaml", "- llm\n- trace\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(listed, env={})
    error = excinfo.value
    assert "top level must be a mapping" in str(error)
    assert error.allowed == ("mapping",)


def test_empty_yaml_file_is_defaults(tmp_path: Path) -> None:
    """NFR-8: an empty YAML document behaves like the empty mapping."""
    path = _write(tmp_path / "empty.yaml", "# nothing here\n")
    assert load_config(path, env={}) == load_config(None, env={})


def test_missing_section_value_reports_key(tmp_path: Path) -> None:
    """NFR-8: a section given a scalar instead of a mapping names the section."""
    path = _write(tmp_path / "config.yaml", "llm: gpt-4.1\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path, env={})
    assert excinfo.value.key == "llm"


@pytest.mark.parametrize("domain", DOMAINS)
def test_shipped_domain_configs_load(repo_root: Path, domain: str) -> None:
    """NFR-8: every shipped domain YAML validates and matches its file name."""
    path = repo_root / "config" / "domains" / f"{domain}.yaml"
    config = load_domain_config(domain, path)
    assert config.domain == domain
    assert config.tools
    assert config.tools["transfer_to_human_agents"].kind is ToolKind.TRANSFER
    assert config.tools["transfer_to_human_agents"].approval is None
    for tool in config.tools.values():
        if tool.kind is ToolKind.WRITE:
            assert tool.approval in ("never", "always", "over_threshold")
        else:
            assert tool.approval is None


def test_domain_config_default_path_resolves_from_repo_root(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFR-8: load_domain_config('mock') reads config/domains/mock.yaml."""
    monkeypatch.chdir(repo_root)
    config = load_domain_config("mock")
    assert config.domain == "mock"
    assert config.policy_time is None
    assert config.tools["create_task"].kind is ToolKind.WRITE
    assert config.tools["create_task"].approval == "never"
    assert config.tools["get_users"].kind is ToolKind.READ


def test_domain_config_specifics(repo_root: Path) -> None:
    """NFR-8: domain files carry their policy time, tool kinds and approvals."""
    airline = load_domain_config("airline", repo_root / "config/domains/airline.yaml")
    assert airline.policy_time == datetime(2024, 5, 15, 15, 0, 0)
    assert airline.tools["cancel_reservation"].kind is ToolKind.WRITE
    assert airline.tools["cancel_reservation"].approval == "always"
    assert airline.tools["book_reservation"].approval == "over_threshold"
    assert airline.tools["update_reservation_baggages"].approval == "never"
    assert airline.tools["calculate"].kind is ToolKind.GENERIC

    telecom = load_domain_config("telecom", repo_root / "config/domains/telecom.yaml")
    assert telecom.policy_time == datetime(2025, 2, 25, 12, 8, 0)
    assert telecom.tools["refuel_data"].kind is ToolKind.WRITE

    retail = load_domain_config("retail", repo_root / "config/domains/retail.yaml")
    assert retail.policy_time is None
    assert retail.tools["find_user_id_by_email"].kind is ToolKind.READ


def test_write_tool_without_approval_defaults_to_always(tmp_path: Path) -> None:
    """NFR-8: a write tool that omits approval defaults to 'always'."""
    path = _write(
        tmp_path / "mock.yaml",
        "domain: mock\ntools:\n  do_thing:\n    kind: write\n",
    )
    config = load_domain_config("mock", path)
    assert config.tools["do_thing"].approval == "always"


def test_approval_on_non_write_tool_is_an_error(tmp_path: Path) -> None:
    """NFR-8: approval on a read tool names the tool, field and allowed modes."""
    path = _write(
        tmp_path / "mock.yaml",
        "domain: mock\ntools:\n  get_thing:\n    kind: read\n    approval: always\n",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.key == "tools.get_thing.approval"
    assert error.allowed == ("never", "always", "over_threshold")
    assert "only allowed on write tools" in str(error)


def test_domain_unknown_keys_are_errors(tmp_path: Path) -> None:
    """NFR-8: unknown keys in a domain file name the allowed keys."""
    path = _write(tmp_path / "mock.yaml", "domain: mock\nextra: 1\n")
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.key == "extra"
    assert error.allowed == ("domain", "policy_time", "rules", "tools")

    path = _write(
        tmp_path / "mock.yaml",
        "domain: mock\ntools:\n  do_thing:\n    kind: write\n    ap roval: never\n",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.key == "tools.do_thing.ap roval"
    assert error.allowed == ("approval", "kind")


def test_domain_bad_tool_kind_lists_allowed_kinds(tmp_path: Path) -> None:
    """NFR-8: a bad tool kind lists read, write, generic and transfer."""
    path = _write(
        tmp_path / "mock.yaml",
        "domain: mock\ntools:\n  do_thing:\n    kind: mutate\n",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.key == "tools.do_thing.kind"
    assert error.allowed == ("read", "write", "generic", "transfer")
    assert "mutate" in str(error)


def test_domain_rule_overrides_and_bad_rule_mode(tmp_path: Path) -> None:
    """NFR-8: rule overrides accept enforce/monitor/off and reject others."""
    path = _write(
        tmp_path / "mock.yaml",
        "domain: mock\nrules:\n  AIR-ROUTE: monitor\n  GEN-CONFIRM: off\n",
    )
    config = load_domain_config("mock", path)
    assert config.rules == {"AIR-ROUTE": "monitor", "GEN-CONFIRM": "off"}

    bad = _write(tmp_path / "bad.yaml", "domain: mock\nrules:\n  AIR-ROUTE: warn\n")
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", bad)
    error = excinfo.value
    assert error.key == "rules.AIR-ROUTE"
    assert error.allowed == ("enforce", "monitor", "off")
    assert "warn" in str(error)


def test_domain_mismatch_between_file_and_name(tmp_path: Path) -> None:
    """NFR-8: a domain file whose name does not match the requested domain fails."""
    path = _write(tmp_path / "mock.yaml", "domain: retail\ntools: {}\n")
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.file == str(path)
    assert error.key == "domain"
    assert error.allowed == ("mock",)
    assert "retail" in str(error)
    assert "mock" in str(error)


def test_domain_missing_file_and_empty_domain(tmp_path: Path) -> None:
    """NFR-8: a missing domain file and an empty domain name are errors."""
    missing = tmp_path / "nope.yaml"
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("nope", missing)
    assert excinfo.value.key == ""
    assert "file not found" in str(excinfo.value)

    blank = _write(tmp_path / "blank.yaml", 'domain: "   "\n')
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("blank", blank)
    error = excinfo.value
    assert error.key == "domain"
    assert "must not be empty" in str(error)


def test_domain_bad_policy_time(tmp_path: Path) -> None:
    """NFR-8: an unparseable policy_time is reported under its key."""
    path = _write(tmp_path / "mock.yaml", 'domain: mock\npolicy_time: "yesterday"\n')
    with pytest.raises(ConfigError) as excinfo:
        load_domain_config("mock", path)
    error = excinfo.value
    assert error.key == "policy_time"
    assert "datetime" in str(error)


def test_tool_kind_looks_up_declared_kind_and_defaults_to_write() -> None:
    """NFR-8: tool_kind returns the declared kind and treats undeclared tools as WRITE."""
    config = DomainConfig(
        domain="mock",
        tools={
            "read_tool": ToolConfig(kind=ToolKind.READ),
            "write_tool": ToolConfig(kind=ToolKind.WRITE),
            "calc": ToolConfig(kind=ToolKind.GENERIC),
            "handoff": ToolConfig(kind=ToolKind.TRANSFER),
        },
    )
    assert config.tool_kind("read_tool") is ToolKind.READ
    assert config.tool_kind("write_tool") is ToolKind.WRITE
    assert config.tool_kind("calc") is ToolKind.GENERIC
    assert config.tool_kind("handoff") is ToolKind.TRANSFER
    assert config.tool_kind("never_declared") is ToolKind.WRITE


def test_provider_env_aliases_and_precedence() -> None:
    """LLM_MODEL/LLM_BASE_URL/LLM_API_KEY work; CAREAGENT_LLM__* and LLM_* win."""
    aliases = load_config(
        None,
        env={
            "LLM_MODEL": "acme-1",
            "LLM_BASE_URL": "https://acme.example/v1",
            "LLM_API_KEY": "sk-acme",
            "OPENAI_BASE_URL": "https://fallback.example/v1",
            "OPENAI_API_KEY": "sk-fallback",
        },
    )
    assert aliases.llm.model == "acme-1"
    assert aliases.llm.base_url == "https://acme.example/v1"
    assert aliases.llm.api_key == "sk-acme"

    fallback = load_config(
        None,
        env={
            "OPENAI_BASE_URL": "https://fallback.example/v1",
            "OPENAI_API_KEY": "sk-fallback",
        },
    )
    assert fallback.llm.base_url == "https://fallback.example/v1"
    assert fallback.llm.api_key == "sk-fallback"

    explicit = load_config(
        None,
        env={
            "CAREAGENT_LLM__MODEL": "explicit-model",
            "CAREAGENT_LLM__BASE_URL": "http://127.0.0.1:9999/v1",
            "CAREAGENT_LLM__API_KEY": "sk-explicit",
            "LLM_MODEL": "alias-model",
            "LLM_BASE_URL": "https://alias.example/v1",
            "LLM_API_KEY": "sk-alias",
        },
    )
    assert explicit.llm.model == "explicit-model"
    assert explicit.llm.base_url == "http://127.0.0.1:9999/v1"
    assert explicit.llm.api_key == "sk-explicit"


def test_provider_fallback_models_from_env_yaml_and_model_list(tmp_path: Path) -> None:
    """LLM_MODEL may list models; fallbacks parse from env and YAML in order."""
    comma_list = load_config(
        None,
        env={
            "LLM_MODEL": " acme-1, acme-2, , acme-1 ",
            "LLM_BASE_URL": "http://127.0.0.1:4000/v1",
            "LLM_API_KEY": "sk-local",
        },
    )
    assert comma_list.llm.model == "acme-1"
    assert comma_list.llm.fallback_models == ["acme-2"]
    assert comma_list.llm.model_candidates == ["acme-1", "acme-2"]

    alias = load_config(
        None,
        env={"LLM_MODEL": "acme-1", "LLM_FALLBACK_MODELS": "acme-2, acme-3, acme-1"},
    )
    assert alias.llm.model == "acme-1"
    assert alias.llm.fallback_models == ["acme-2", "acme-3"]

    explicit = load_config(
        None,
        env={
            "CAREAGENT_LLM__MODEL": "explicit-model",
            "CAREAGENT_LLM__FALLBACK_MODELS": "explicit-2, explicit-3",
            "LLM_FALLBACK_MODELS": "ignored-model",
        },
    )
    assert explicit.llm.model == "explicit-model"
    assert explicit.llm.fallback_models == ["explicit-2", "explicit-3"]

    path = _write(
        tmp_path / "config.yaml",
        """
llm:
  model: yaml-primary
  fallback_models: [yaml-2, yaml-3, yaml-2]
""",
    )
    yaml_config = load_config(path, env={})
    assert yaml_config.llm.model == "yaml-primary"
    assert yaml_config.llm.fallback_models == ["yaml-2", "yaml-3"]

    empty = load_config(None, env={"LLM_FALLBACK_MODELS": "   "})
    assert empty.llm.fallback_models == []


def test_provider_api_key_is_hidden_and_base_url_is_validated(tmp_path: Path) -> None:
    """The key is excluded from repr/dump, and base_url must be http(s)."""
    path = _write(
        tmp_path / "config.yaml",
        """
llm:
  model: acme-1
  base_url: https://acme.example/v1
  api_key: sk-secret-value
""",
    )
    config = load_config(path, env={})
    assert config.llm.api_key == "sk-secret-value"
    assert "sk-secret-value" not in config.model_dump_json()
    assert "sk-secret-value" not in repr(config)

    bad = _write(tmp_path / "bad.yaml", "llm:\n  base_url: ftp://nope\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(bad, env={})
    assert excinfo.value.key == "llm.base_url"
    assert "http:// or https://" in str(excinfo.value)


def test_dotenv_parser_and_loader(tmp_path: Path) -> None:
    """A .env file parses simple lines and never overrides real env vars."""
    text = (
        "# comment\n"
        "LLM_MODEL=acme-1\n"
        "export LLM_API_KEY='sk-quoted'\n"
        'LLM_BASE_URL="https://acme.example/v1"\n'
        "BROKEN LINE\n"
        "=ignored\n"
    )
    assert parse_dotenv(text) == {
        "LLM_MODEL": "acme-1",
        "LLM_API_KEY": "sk-quoted",
        "LLM_BASE_URL": "https://acme.example/v1",
    }
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    environ: dict[str, str] = {"LLM_MODEL": "from-real-env"}
    loaded = load_dotenv_into_environ(env_file, environ=environ)
    assert environ["LLM_MODEL"] == "from-real-env"
    assert environ["LLM_API_KEY"] == "sk-quoted"
    assert loaded == {
        "LLM_API_KEY": "sk-quoted",
        "LLM_BASE_URL": "https://acme.example/v1",
    }
    assert load_dotenv_into_environ(tmp_path / "missing.env", environ={}) == {}


def test_save_dotenv_values_updates_preserves_and_roundtrips(tmp_path: Path) -> None:
    """Provider settings saved from the console keep comments and other keys."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# my settings\nLLM_MODEL=old\nOTHER=keep\nexport LLM_BASE_URL=old-url\n",
        encoding="utf-8",
    )
    save_dotenv_values(
        env_file,
        {
            "LLM_MODEL": "acme-1",
            "LLM_BASE_URL": "https://acme.example/v1",
            "LLM_API_KEY": 'sk With # and "quotes"',
        },
    )
    parsed = parse_dotenv(env_file.read_text(encoding="utf-8"))
    assert parsed == {
        "OTHER": "keep",
        "LLM_MODEL": "acme-1",
        "LLM_BASE_URL": "https://acme.example/v1",
        "LLM_API_KEY": 'sk With # and "quotes"',
    }
    assert "# my settings" in env_file.read_text(encoding="utf-8")
    assert "export LLM_BASE_URL" not in env_file.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))

    empty = tmp_path / "new" / ".env"
    empty.parent.mkdir()
    save_dotenv_values(empty, {"LLM_MODEL": "acme-1", "LLM_API_KEY": ""})
    assert parse_dotenv(empty.read_text(encoding="utf-8")) == {
        "LLM_MODEL": "acme-1",
        "LLM_API_KEY": "",
    }


def test_allowed_values_helper_covers_annotation_shapes() -> None:
    """NFR-8: allowed_values renders literals, enums, mappings, lists and scalars."""
    from typing import Literal

    assert allowed_values(Literal["a", "b"]) == ("a", "b")
    assert allowed_values(ToolKind) == ("read", "write", "generic", "transfer")
    assert allowed_values(ToolKind | None) == ("read", "write", "generic", "transfer")
    assert allowed_values(dict[str, Any]) == ("mapping",)
    assert allowed_values(list[str]) == ("list",)
    assert allowed_values(bool) == ("true", "false")
    assert allowed_values(int) == ("integer",)
    assert allowed_values(float) == ("number",)
    assert allowed_values(str) == ("string",)
    assert allowed_values(object) == ()
