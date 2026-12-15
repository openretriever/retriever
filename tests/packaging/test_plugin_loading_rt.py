"""Plugin loading is best-effort: a broken plugin environment never breaks registry lookups."""

import logging

import pytest

from retriever._internal import helpers
from retriever.registry import list_flows, list_pipelines, list_types


@pytest.fixture
def broken_entry_points(monkeypatch):
    def fail(group):
        raise RuntimeError("broken entry point metadata")

    monkeypatch.setattr(helpers, "_iter_entry_points", fail)
    monkeypatch.setattr(helpers, "_PLUGINS_LOADED", False)
    monkeypatch.setattr(helpers, "_DISCOVERY_FAILURE_WARNED", False)


def test_registry_lookups_survive_a_failed_plugin_listing_and_warn_once(broken_entry_points, caplog):
    with caplog.at_level(logging.WARNING, logger=helpers.__name__):
        for _ in range(2):
            assert isinstance(list_flows(), dict)
            assert isinstance(list_pipelines(), dict)
            assert isinstance(list_types(), dict)
    warnings = [r for r in caplog.records if "Failed to list retriever plugins" in r.getMessage()]
    assert len(warnings) == 1
    # Listing failed, so a later call retries instead of marking plugins as loaded.
    assert helpers._PLUGINS_LOADED is False


def test_load_plugins_returns_zero_when_listing_fails(broken_entry_points):
    assert helpers.load_plugins() == 0


class _EntryPoint:
    name = "demo"

    def __init__(self, plugin):
        self._plugin = plugin

    def load(self):
        return self._plugin


def test_a_failed_listing_is_retried_and_the_plugin_runs_once_listing_works(monkeypatch, caplog):
    calls = []
    listing = {"fail": True}

    def entry_points(group):
        if listing["fail"]:
            raise RuntimeError("broken entry point metadata")
        return [_EntryPoint(lambda: calls.append(group))]

    monkeypatch.setattr(helpers, "_iter_entry_points", entry_points)
    monkeypatch.setattr(helpers, "_PLUGINS_LOADED", False)
    monkeypatch.setattr(helpers, "_DISCOVERY_FAILURE_WARNED", False)

    with caplog.at_level(logging.WARNING, logger=helpers.__name__):
        assert helpers.load_plugins() == 0
        assert helpers.load_plugins(force=True) == 0          # force warns again
        listing["fail"] = False
        assert helpers.load_plugins() == 1
        assert helpers.load_plugins() == 0                    # loaded once
        listing["fail"] = True
        assert helpers.load_plugins(force=True) == 0          # a new failure after a success warns again
    assert calls == ["retriever.plugins"]
    warnings = [r for r in caplog.records if "Failed to list retriever plugins" in r.getMessage()]
    assert len(warnings) == 3


def test_a_failed_forced_refresh_after_a_success_is_retried_by_an_ordinary_lookup(monkeypatch):
    calls = []
    listing = {"fail": False}

    def entry_points(group):
        if listing["fail"]:
            raise RuntimeError("broken entry point metadata")
        return [_EntryPoint(lambda: calls.append(group))]

    monkeypatch.setattr(helpers, "_iter_entry_points", entry_points)
    monkeypatch.setattr(helpers, "_PLUGINS_LOADED", False)
    monkeypatch.setattr(helpers, "_DISCOVERY_FAILURE_WARNED", False)

    assert helpers.load_plugins() == 1                        # success
    listing["fail"] = True
    assert helpers.load_plugins(force=True) == 0              # forced refresh fails
    assert helpers._PLUGINS_LOADED is False
    listing["fail"] = False
    assert isinstance(list_flows(), dict)                     # ordinary lookup retries the listing
    assert calls == ["retriever.plugins", "retriever.plugins"]
    assert helpers._PLUGINS_LOADED is True
