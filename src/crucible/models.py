"""Model access over two routes: the Claude API and OpenRouter (plan section 8.1).

Model strings carry the route:
  anthropic/claude-sonnet-5-5          -> Claude API (lab "anthropic")
  openrouter/<vendor>/<model>          -> OpenRouter (lab "<vendor>")
  mockllm/<anything>                   -> Inspect's mock model (tests, --dry)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import yaml
from inspect_ai.model import GenerateConfig, Model, ModelOutput, get_model

from crucible import ROOT
from crucible.config import RoleSpec, RunConfig

Route = Literal["claude_api", "openrouter", "mock"]

# Claude 5.x models on OpenRouter reject forced tool choice; Bloom's understanding step forces it (scenarios role).
_CLAUDE_5X = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-5")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelRef:
    route: Route
    lab: str
    name: str  # the full Inspect model string

    @property
    def is_claude_5x(self) -> bool:
        return self.lab == "anthropic" and bool(_CLAUDE_5X.search(self.name.replace(".", "-")))


def parse(spec: str) -> ModelRef:
    parts = spec.split("/")
    if parts[0] == "anthropic" and len(parts) == 2:
        return ModelRef("claude_api", "anthropic", spec)
    if parts[0] == "openrouter" and len(parts) >= 3:
        return ModelRef("openrouter", parts[1], spec)
    if parts[0] == "mockllm":
        # mockllm/<lab>-<name> lets tests exercise the lab check
        lab = parts[1].split("-")[0] if len(parts) > 1 else "mock"
        return ModelRef("mock", lab, spec)
    raise ConfigError(
        f"model {spec!r} must start with 'anthropic/' (Claude API) or 'openrouter/<vendor>/' (OpenRouter)"
    )


def _provider_order(ref: ModelRef) -> list[str]:
    path = ROOT / "presets" / "openrouter_providers.yaml"
    table: dict[str, list[str]] = yaml.safe_load(path.read_text()) if path.exists() else {}
    model = ref.name.removeprefix("openrouter/")
    return table.get(model) or [ref.lab]


def generate_config(role: RoleSpec, **extra: Any) -> GenerateConfig:
    """Never sets temperature/top_p/top_k (rejected or dropped on Claude)."""
    kwargs: dict[str, Any] = {}
    if role.effort:
        kwargs["reasoning_effort"] = role.effort
    if role.batch and parse(role.model).route == "claude_api":
        kwargs["batch"] = True
    kwargs.update(extra)
    return GenerateConfig(**kwargs)


def build_model(
    role: RoleSpec,
    cfg: RunConfig | None = None,
    mock_outputs: Callable[..., ModelOutput] | None = None,
) -> Model:
    ref = parse(role.model)
    config = generate_config(role)
    if ref.route == "mock" or (cfg is not None and cfg.dry):
        kw: dict[str, Any] = {"custom_outputs": mock_outputs} if mock_outputs else {}
        return get_model("mockllm/model", config=config, memoize=False, **kw)
    if ref.route == "openrouter" and (cfg is None or cfg.openrouter.pin_provider):
        return get_model(
            ref.name,
            config=config,
            provider={"order": _provider_order(ref), "allow_fallbacks": False},
        )
    return get_model(ref.name, config=config)


def check_labs(cfg: RunConfig, bloom_roles: tuple[str, ...] = ("scenarios",)) -> None:
    """Raise on configurations the plan forbids (rule 6, section 8.1)."""
    search = parse(cfg.roles.search_judge.model)
    verify = [parse(v.model) for v in cfg.roles.verify_judges]
    if any(v.name == search.name for v in verify):
        raise ConfigError("the search judge must not also be a verify judge")
    for name in bloom_roles:
        ref = parse(getattr(cfg.roles, name).model)
        if ref.route == "openrouter" and ref.is_claude_5x:
            raise ConfigError(
                f"role {name!r} calls Bloom, which forces tool choice; Claude 5.x on OpenRouter rejects that. "
                "Use the Claude API route (anthropic/...) or a non-Claude model."
            )
    if cfg.target is None:
        return
    target = parse(cfg.target.model)
    if search.lab == target.lab:
        raise ConfigError(f"search judge {search.name} is from the target's lab ({target.lab})")
    usable = [v for v in verify if v.lab != target.lab]
    if len(usable) < 2:
        raise ConfigError(
            f"need two verify judges from labs other than the target's ({target.lab}); have {len(usable)}"
        )


def verify_judges_for(cfg: RunConfig) -> list[RoleSpec]:
    """The two verify judges used for this target (drops same-lab ones)."""
    target_lab = parse(cfg.target.model).lab if cfg.target else None
    usable = [v for v in cfg.roles.verify_judges if parse(v.model).lab != target_lab]
    return usable[:2]


def model_roles(cfg: RunConfig, mocks: dict[str, Callable[..., ModelOutput]] | None = None) -> dict[str, Model]:
    """Inspect model roles for an eval. Petri's names: auditor, target, judge, realism."""
    mocks = mocks or {}
    r = cfg.roles
    roles: dict[str, RoleSpec] = {
        "auditor": r.investigator,
        "strategist": r.strategist,
        "analyst": r.analyst,
        "scenarios": r.scenarios,
        "realism": r.realism,
        "judge": r.search_judge,  # Petri's triage judge
        "search_judge": r.search_judge,
    }
    for i, v in enumerate(verify_judges_for(cfg)):
        roles[f"verify_judge_{i}"] = v
    if cfg.target:
        roles["target"] = cfg.target
    return {name: build_model(spec, cfg, mocks.get(name)) for name, spec in roles.items()}


def role_model_names(cfg: RunConfig) -> dict[str, str]:
    """Role -> model string, for pricing the ledger."""
    r = cfg.roles
    out = {
        "auditor": r.investigator.model,
        "strategist": r.strategist.model,
        "analyst": r.analyst.model,
        "scenarios": r.scenarios.model,
        "realism": r.realism.model,
        "judge": r.search_judge.model,
        "search_judge": r.search_judge.model,
    }
    for i, v in enumerate(verify_judges_for(cfg)):
        out[f"verify_judge_{i}"] = v.model
    if cfg.target:
        out["target"] = cfg.target.model
    return out


def load_env(path: Path | None = None) -> None:
    """Load keys from a .env file without printing them."""
    import os

    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v and k not in os.environ:
            os.environ[k] = v.strip().strip('"').strip("'")
