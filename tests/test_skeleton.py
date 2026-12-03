"""Skeleton smoke tests for the T1.1 scaffold.

These lock the two structural acceptance criteria of the walking skeleton: the package and
every D15 module import cleanly, and the deprecated ``langchain-community``
SQLDatabase wrapper is not imported by the production package. Behavioural tests
(privacy scoping, middleware, etc.) arrive with the tickets that add behaviour.
"""

import importlib

import chinook_agent

D15_MODULES = [
    "agent",
    "context",
    "tools",
    "middleware",
    "prompts",
    "recommend",
    "db",
]


def test_package_version() -> None:
    assert chinook_agent.__version__ == "0.1.0"


def test_all_d15_modules_import_cleanly() -> None:
    for name in D15_MODULES:
        importlib.import_module(f"chinook_agent.{name}")


def test_production_package_does_not_use_langchain_community() -> None:
    """D16: tools talk to sqlite directly; the community wrapper stays out.

    Walks every .py in the package (including subpackages like ``tools/``) so
    the check holds as the package grows.
    """
    from pathlib import Path

    pkg_dir = Path(chinook_agent.__file__).parent
    offenders = [
        str(path.relative_to(pkg_dir))
        for path in pkg_dir.rglob("*.py")
        if "langchain_community" in path.read_text()
    ]
    assert not offenders, f"langchain_community used in: {offenders}"
