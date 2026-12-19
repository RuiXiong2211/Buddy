from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).parent
SUITE_MARKERS = {"unit", "integration", "hardware"}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-hardware",
        action="store_true",
        default=False,
        help="run tests marked as hardware (loads real local models)",
    )


def _mark_by_folder(items: list[pytest.Item]) -> None:
    for item in items:
        suite = item.path.relative_to(TESTS_ROOT).parts[0]
        if suite in SUITE_MARKERS:
            item.add_marker(suite)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _mark_by_folder(items)
    if config.getoption("--run-hardware"):
        return
    skip = pytest.mark.skip(reason="pass --run-hardware to run hardware model tests")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip)
