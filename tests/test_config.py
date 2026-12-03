"""Env-bootstrap tests for T1.2 (D11).

Lock the acceptance criteria: env vars resolve from a dotenv file, and the EU
endpoint is the documented default when nothing else sets it — without
clobbering an endpoint the environment or file explicitly provides.
"""

import os

from chinook_agent.config import LANGSMITH_EU_ENDPOINT, load_env


def test_eu_endpoint_is_the_default_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    env = tmp_path / ".env"
    env.write_text("LANGSMITH_TRACING=true\nLANGSMITH_PROJECT=test\n")

    load_env(env)

    assert os.environ["LANGSMITH_ENDPOINT"] == LANGSMITH_EU_ENDPOINT


def test_values_resolve_from_the_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    env = tmp_path / ".env"
    env.write_text("LANGSMITH_PROJECT=chinook-test\n")

    load_env(env)

    assert os.environ["LANGSMITH_PROJECT"] == "chinook-test"


def test_explicit_endpoint_is_not_overridden_by_the_eu_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    env = tmp_path / ".env"
    env.write_text("LANGSMITH_ENDPOINT=https://api.smith.langchain.com\n")

    load_env(env)

    # setdefault must not clobber an endpoint the .env actually provides.
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"
