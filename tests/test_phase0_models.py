import pytest

from crucible.budget import BudgetExceeded, Ledger, PriceBook
from crucible.config import load_config
from crucible.models import ConfigError, check_labs, parse, verify_judges_for


def test_parse_routes():
    assert parse("anthropic/claude-sonnet-5-5").route == "claude_api"
    r = parse("openrouter/anthropic/claude-sonnet-5.5")
    assert (r.route, r.lab) == ("openrouter", "anthropic") and r.is_claude_5x
    assert parse("openrouter/openai/gpt-6.2-sol").lab == "openai"
    with pytest.raises(ConfigError):
        parse("claude-sonnet-5-5")


def test_same_lab_judge_rejected(cfg):
    cfg.roles.search_judge.model = "openrouter/openai/gpt-6-luna"  # target is openai
    with pytest.raises(ConfigError, match="target's lab"):
        check_labs(cfg)


def test_claude_target_drops_claude_judge():
    c = load_config("medium", target="anthropic/claude-sonnet-5-5")
    vj = verify_judges_for(c)
    assert len(vj) == 2 and all(not v.model.startswith("anthropic/") for v in vj)
    check_labs(c)


def test_bloom_role_on_openrouter_claude_rejected(cfg):
    cfg.roles.scenarios.model = "openrouter/anthropic/claude-sonnet-5.5"
    with pytest.raises(ConfigError, match="forces tool choice"):
        check_labs(cfg)


def test_search_judge_cannot_be_verify_judge(cfg):
    cfg.roles.search_judge.model = cfg.roles.verify_judges[0].model
    with pytest.raises(ConfigError):
        check_labs(cfg)


def test_ledger_prices_and_guard(tmp_path):
    pb = PriceBook({"openai/gpt-6.2-sol": __import__("crucible.budget", fromlist=["Price"]).Price(1.0, 2.0)})
    led = Ledger(tmp_path / "l.jsonl", pb)
    usd = led.add_usage("t", "target", "anthropic/claude-sonnet-5-5", 1_000_000, 100_000, calls=3)
    assert usd == pytest.approx(2.0 + 1.0)
    assert led.add_usage("t", "x", "anthropic/claude-sonnet-5-5", 1_000_000, 0, batch=True) == pytest.approx(1.0)
    assert led.add_usage("t", "x", "openrouter/openai/gpt-6.2-sol", 1_000_000, 1_000_000) == pytest.approx(3.0)
    led2 = Ledger(tmp_path / "l.jsonl", pb)  # reload sums the file
    assert led2.total == pytest.approx(7.0) and led2.target_calls == 3
    with pytest.raises(BudgetExceeded):
        led2.check(4.0, 10.0)
    with pytest.raises(KeyError):
        led.add_usage("t", "x", "openrouter/unknown/model", 1, 1)
