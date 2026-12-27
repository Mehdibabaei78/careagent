"""Application and domain configuration.

Precedence: CLI overrides > environment (`CAREAGENT_` prefix, `__` between
sections) > YAML > defaults. Unknown keys are errors. Every configuration
error is reported with the source file, the dotted key and the allowed values.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, MutableMapping
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import ErrorDetails

from careagent.core.models import ToolKind

ENV_PREFIX = "CAREAGENT_"
ENV_NESTED_DELIMITER = "__"
DEFAULT_CONFIG_PATH = Path("config") / "default.yaml"
DOMAINS_DIR = Path("config") / "domains"
DOTENV_PATH = Path(".env")

# Short provider settings; the CAREAGENT_LLM__* names and YAML still work and
# take precedence over these aliases.
_LLM_ENV_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("model", ("LLM_MODEL",)),
    ("fallback_models", ("LLM_FALLBACK_MODELS",)),
    ("base_url", ("LLM_BASE_URL", "OPENAI_BASE_URL")),
    ("api_key", ("LLM_API_KEY", "OPENAI_API_KEY")),
)


def split_model_list(value: str) -> list[str]:
    """Split a comma-separated model list, dropping blanks and duplicates."""
    models: list[str] = []
    for raw in value.split(","):
        name = raw.strip()
        if name and name not in models:
            models.append(name)
    return models


ApprovalMode = Literal["never", "always", "over_threshold"]
RuleMode = Literal["enforce", "monitor", "off"]


class ConfigError(Exception):
    """A configuration problem with enough context to fix it."""

    def __init__(self, message: str, *, file: str, key: str, allowed: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.file = file
        self.key = key
        self.allowed = allowed


def _format_error(source: str, key: str, detail: str, allowed: tuple[str, ...]) -> str:
    shown_key = key or "<root>"
    allowed_text = ", ".join(allowed) if allowed else "n/a"
    return f"Config error in {source}: key '{shown_key}': {detail} (allowed: {allowed_text})"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    fallback_models: list[str] = Field(default_factory=list)
    base_url: str | None = None
    # Never shown in repr, logs, traces or model_dump (config hashes).
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    args: dict[str, Any] = Field(default_factory=dict)
    tool_choice: Literal["required", "auto"] = "required"
    timeout_seconds: int = Field(default=120, ge=1)
    max_attempts: int = Field(default=4, ge=1, le=4)

    @field_validator("model", "base_url", "api_key", mode="before")
    @classmethod
    def _strip_llm_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("fallback_models", mode="before")
    @classmethod
    def _normalize_fallback_models(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return split_model_list(value)
        if isinstance(value, (list, tuple)):
            models: list[str] = []
            for item in value:
                if not isinstance(item, str):
                    return value
                name = item.strip()
                if name and name not in models:
                    models.append(name)
            return models
        return value

    @model_validator(mode="after")
    def _normalize_model_chain(self) -> LLMConfig:
        if self.model and "," in self.model:
            names = split_model_list(self.model)
            if names:
                self.model = names[0]
                extra = [name for name in names[1:] if name not in self.fallback_models]
                self.fallback_models = [*extra, *self.fallback_models]
        if self.model:
            self.fallback_models = [name for name in self.fallback_models if name != self.model]
        return self

    @property
    def model_candidates(self) -> list[str]:
        """Models in fallback order: the primary model first, then fallbacks."""
        return ([self.model] if self.model else []) + list(self.fallback_models)

    @field_validator("base_url")
    @classmethod
    def _valid_base_url(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value


class ReactConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["single_call", "two_call"] = "single_call"


class LimitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_iterations: int = Field(default=6, ge=1)
    llm_calls_per_session: int = Field(default=60, ge=1)
    minutes_per_session: int = Field(default=15, ge=1)
    usd_per_session: float = Field(default=1.0, ge=0)
    usd_per_run: float = Field(default=25.0, ge=0)
    env_errors_before_transfer: int = Field(default=8, ge=1)


class TraceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dir: str = "runs"
    redact_pii: bool = True


class HitlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["prompt", "queue", "shadow", "deny"] | None = None
    threshold_usd: float = Field(default=500, ge=0)
    timeout_seconds: int = Field(default=900, ge=1)


class GuardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic_check: Literal["off", "on"] = "off"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig = Field(default_factory=LLMConfig)
    react: ReactConfig = Field(default_factory=ReactConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    trace: TraceConfig = Field(default_factory=TraceConfig)
    hitl: HitlConfig = Field(default_factory=HitlConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)


class ToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ToolKind
    approval: ApprovalMode | None = None

    @field_validator("approval")
    @classmethod
    def _approval_only_on_write(cls, value: ApprovalMode | None, info: Any) -> ApprovalMode | None:
        kind = info.data.get("kind")
        if value is not None and kind is not ToolKind.WRITE:
            raise ValueError("'approval' is only allowed on write tools")
        return value

    def model_post_init(self, __context: Any) -> None:
        if self.kind is ToolKind.WRITE and self.approval is None:
            self.approval = "always"


class DomainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str
    policy_time: datetime | None = None
    tools: dict[str, ToolConfig] = Field(default_factory=dict)
    rules: dict[str, RuleMode] = Field(default_factory=dict)

    @field_validator("domain")
    @classmethod
    def _non_empty_domain(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("rules", mode="before")
    @classmethod
    def _normalize_rule_modes(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized: dict[Any, Any] = {}
        for key, mode in value.items():
            if mode is False:
                mode = "off"
            elif mode is True:
                mode = "enforce"
            normalized[key] = mode
        return normalized

    def tool_kind(self, name: str) -> ToolKind:
        """Declared kind of a tool; an undeclared tool is treated as WRITE."""
        tool = self.tools.get(name)
        return tool.kind if tool is not None else ToolKind.WRITE


_SECTION_MODELS: dict[str, type[BaseModel]] = {
    "llm": LLMConfig,
    "react": ReactConfig,
    "limits": LimitsConfig,
    "trace": TraceConfig,
    "hitl": HitlConfig,
    "guard": GuardConfig,
}


# ---------------------------------------------------------------------------
# Annotation helpers


def _nested_models(annotation: Any) -> list[type[BaseModel]]:
    """BaseModel types reachable through a dict value or an optional wrapper."""
    origin = get_origin(annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    if origin is dict:
        return _nested_models(get_args(annotation)[1])
    if origin in (Literal,):
        return []
    if origin is not None:
        found: list[type[BaseModel]] = []
        for arg in get_args(annotation):
            if arg is not type(None):
                found.extend(_nested_models(arg))
        return found
    return []


def _type_name(annotation: Any) -> tuple[str, ...]:
    if annotation is bool:
        return ("true", "false")
    if annotation is int:
        return ("integer",)
    if annotation is float:
        return ("number",)
    if annotation is str:
        return ("string",)
    origin = get_origin(annotation)
    if origin is dict:
        return ("mapping",)
    if origin in (list, tuple, set, frozenset):
        return ("list",)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return tuple(str(member.value) for member in annotation)
    return ()


def allowed_values(annotation: Any) -> tuple[str, ...]:
    """Human-readable list of allowed values for an annotated field type."""
    origin = get_origin(annotation)
    if origin is Literal:
        return tuple(str(value) for value in get_args(annotation))
    if origin is not None:
        if origin is dict:
            return ("mapping",)
        if origin in (list, tuple, set, frozenset):
            return ("list",)
        values: list[str] = []
        for arg in get_args(annotation):
            if arg is not type(None):
                for item in allowed_values(arg):
                    if item not in values:
                        values.append(item)
        return tuple(values)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return tuple(str(member.value) for member in annotation)
    return _type_name(annotation)


def annotation_at(model: type[BaseModel], loc: tuple[Any, ...]) -> Any:
    """Walk a pydantic error location to the annotation that produced it."""
    current: Any = model
    for part in loc:
        origin = get_origin(current)
        if isinstance(current, type) and issubclass(current, BaseModel):
            if not isinstance(part, str):
                return current
            if part in current.model_fields:
                current = current.model_fields[part].annotation
            # Otherwise `part` is a dictionary key (tool name, rule id) and the
            # model of the dictionary values stays current.
        elif origin is dict:
            current = get_args(current)[1]
        elif origin is Literal:
            return current
        else:
            candidates = _nested_models(current)
            matched = next(
                (
                    candidate
                    for candidate in candidates
                    if isinstance(part, str) and part in candidate.model_fields
                ),
                None,
            )
            if matched is not None and isinstance(part, str):
                current = matched.model_fields[part].annotation
            else:
                return current
    return current


# ---------------------------------------------------------------------------
# Unknown-key pre-walk


def _check_unknown_keys(
    data: Mapping[str, Any],
    model: type[BaseModel],
    *,
    source: str,
    prefix: str = "",
) -> None:
    fields = model.model_fields
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if not isinstance(key, str) or key not in fields:
            allowed = tuple(sorted(fields))
            raise ConfigError(
                _format_error(source, dotted, "unknown key", allowed),
                file=source,
                key=dotted,
                allowed=allowed,
            )
        field = fields[key]
        nested = _nested_models(field.annotation)
        if isinstance(value, Mapping) and nested:
            if get_origin(field.annotation) is dict:
                # Dictionary keys are user data (tool names, rule IDs), not fields.
                for item_key, item_value in value.items():
                    item_path = f"{dotted}.{item_key}"
                    if isinstance(item_value, Mapping):
                        _check_unknown_keys(
                            item_value, nested[0], source=source, prefix=f"{item_path}."
                        )
            else:
                _check_unknown_keys(value, nested[0], source=source, prefix=f"{dotted}.")


def _validation_error(exc: ValidationError, model: type[BaseModel], *, source: str) -> ConfigError:
    errors = exc.errors()
    first: ErrorDetails = errors[0]
    loc = tuple(first["loc"])
    key = ".".join(str(part) for part in loc)
    annotation = annotation_at(model, loc)
    allowed = allowed_values(annotation)
    if not allowed:
        expected = first.get("ctx", {}).get("expected")
        if isinstance(expected, str):
            allowed = tuple(part.strip(" '") for part in expected.split(" or "))
    detail = str(first["msg"])
    raw_input = first.get("input")
    secret_field = key.endswith("api_key")
    if (
        not secret_field
        and isinstance(raw_input, (str, int, float, bool))
        and str(raw_input) not in detail
    ):
        detail = f"{detail} (got {raw_input!r})"
    return ConfigError(
        _format_error(source, key, detail, allowed),
        file=source,
        key=key,
        allowed=allowed,
    )


# ---------------------------------------------------------------------------
# Loading


def _read_yaml(path: Path, *, required: bool) -> dict[str, Any]:
    source = str(path)
    if not path.exists():
        if required:
            raise ConfigError(
                _format_error(source, "", "file not found", ()),
                file=source,
                key="",
            )
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(
            _format_error(source, "", f"cannot read YAML: {exc}", ()),
            file=source,
            key="",
        ) from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(
            _format_error(source, "", "top level must be a mapping", ("mapping",)),
            file=source,
            key="",
            allowed=("mapping",),
        )
    return {str(key): value for key, value in raw.items()}


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for raw_name, raw_value in env.items():
        if not raw_name.startswith(ENV_PREFIX):
            continue
        rest = raw_name[len(ENV_PREFIX) :]
        parts = rest.split(ENV_NESTED_DELIMITER)
        if len(parts) < 2:
            continue
        section = parts[0].lower()
        if section not in _SECTION_MODELS:
            # Environment variables outside the configuration sections
            # (for example CAREAGENT_CONSOLE_TOKEN) are not config errors.
            continue
        path = [section, *[part.lower() for part in parts[1:]]]
        if any(not part for part in path):
            continue
        if path[0] == "llm" and path[-1] in (
            "model",
            "fallback_models",
            "base_url",
            "api_key",
        ):
            # Provider strings must stay text even when they look like numbers.
            value: Any = raw_value.strip() or None
        else:
            try:
                value = yaml.safe_load(raw_value)
            except yaml.YAMLError as exc:
                source = f"environment variable {raw_name}"
                raise ConfigError(
                    _format_error(source, ".".join(path), f"invalid value: {exc}", ()),
                    file=source,
                    key=".".join(path),
                ) from exc
        cursor = merged
        for part in path[:-1]:
            child = cursor.get(part)
            if not isinstance(child, dict):
                child = {}
                cursor[part] = child
            cursor = child
        cursor[path[-1]] = value
    current_llm = merged.get("llm")
    llm_section: dict[str, Any] | None = current_llm if isinstance(current_llm, dict) else None
    for field, names in _LLM_ENV_ALIASES:
        if llm_section is not None and llm_section.get(field) not in (None, ""):
            continue
        for name in names:
            alias = env.get(name, "").strip()
            if alias:
                if llm_section is None:
                    llm_section = {}
                    merged["llm"] = llm_section
                llm_section[field] = alias
                break
    return merged


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file without executing code."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if not name or not (name[0].isalpha() or name[0] == "_"):
            continue
        if not all(char.isalnum() or char == "_" for char in name):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            quote = value[0]
            value = value[1:-1]
            if quote == '"':
                value = (
                    value.replace("\\\\", "\\x00")
                    .replace('\\"', '"')
                    .replace("\\n", "\n")
                    .replace("\\r", "\r")
                    .replace("\\t", "\t")
                    .replace("\x00", "\\")
                )
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[name] = value
    return values


def load_dotenv_into_environ(
    path: Path = DOTENV_PATH, environ: MutableMapping[str, str] | None = None
) -> dict[str, str]:
    """Load a .env file into the process environment; real env vars win."""
    target = os.environ if environ is None else environ
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    try:
        parsed = parse_dotenv(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return loaded
    for name, value in parsed.items():
        if name not in target:
            target[name] = value
            loaded[name] = value
    return loaded


def save_dotenv_values(path: Path | str, updates: Mapping[str, str]) -> None:
    """Write KEY=VALUE updates to a .env file, keeping comments and other keys.

    Existing keys are replaced in place, duplicate lines for an updated key are
    dropped, and new keys are appended. Values are escaped when needed.
    """
    target = Path(path)
    lines = target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
    pending = {name: value for name, value in updates.items()}
    output: list[str] = []
    for line in lines:
        stripped = line.strip()
        candidate = (
            stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        )
        name = candidate.split("=", 1)[0].strip() if "=" in candidate else ""
        if name in pending:
            value = pending.pop(name)
            output.append(f"{name}={_dotenv_value(value)}")
            continue
        if name in updates:
            continue
        output.append(line)
    for name, value in pending.items():
        output.append(f"{name}={_dotenv_value(value)}")
    content = "\n".join(output)
    if content:
        content += "\n"
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


def _dotenv_value(value: str) -> str:
    if value and value == value.strip() and not any(char in value for char in " \t\"'#"):
        return value
    return json.dumps(value, ensure_ascii=False)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {key: value for key, value in base.items()}
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(value, Mapping) and isinstance(existing, Mapping):
            result[key] = _deep_merge(existing, value)
        else:
            result[key] = value
    return result


def _as_mapping(value: Any, *, source: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(
            _format_error(source, "", "overrides must be a mapping", ("mapping",)),
            file=source,
            key="",
            allowed=("mapping",),
        )
    return {str(key): item for key, item in value.items()}


def load_config(
    config_path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> AppConfig:
    """Load the application configuration with full precedence and strict keys."""
    if config_path is None:
        path = DEFAULT_CONFIG_PATH
        required = False
    else:
        path = Path(config_path)
        required = True
    source = str(path)
    yaml_data = _read_yaml(path, required=required)
    _check_unknown_keys(yaml_data, AppConfig, source=source)

    environment = os.environ if env is None else env
    env_data = _env_overrides(environment)
    for section, section_data in env_data.items():
        model = _SECTION_MODELS[section]
        if isinstance(section_data, Mapping):
            _check_unknown_keys(
                section_data,
                model,
                source=f"environment ({ENV_PREFIX}{section.upper()}__*)",
                prefix=f"{section}.",
            )

    cli_source = "command line"
    cli_data = _as_mapping(cli_overrides, source=cli_source)
    _check_unknown_keys(cli_data, AppConfig, source=cli_source)

    merged = _deep_merge(_deep_merge({}, yaml_data), env_data)
    merged = _deep_merge(merged, cli_data)
    try:
        return AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise _validation_error(exc, AppConfig, source=source) from exc


def load_domain_config(domain: str, path: Path | str | None = None) -> DomainConfig:
    """Load `config/domains/<domain>.yaml` strictly."""
    file_path = Path(path) if path is not None else DOMAINS_DIR / f"{domain}.yaml"
    source = str(file_path)
    data = _read_yaml(file_path, required=True)
    _check_unknown_keys(data, DomainConfig, source=source)
    try:
        config = DomainConfig.model_validate(data)
    except ValidationError as exc:
        raise _validation_error(exc, DomainConfig, source=source) from exc
    if config.domain != domain:
        detail = f"file declares domain '{config.domain}' but '{domain}' was requested"
        raise ConfigError(
            _format_error(source, "domain", detail, (domain,)),
            file=source,
            key="domain",
            allowed=(domain,),
        )
    return config
