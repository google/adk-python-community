"""Unit tests for the FilingDelta ADK toolset. No network calls."""

from unittest.mock import patch

import pytest

from google.adk_community.tools.filingdelta.filingdelta import (
    FREE_TOOLS,
    MCP_URL,
    PAID_TOOLS,
    filingdelta_toolset,
)

MODULE = "google.adk_community.tools.filingdelta.filingdelta"


@pytest.fixture
def mocked(monkeypatch):
    monkeypatch.delenv("FILINGDELTA_API_KEY", raising=False)
    monkeypatch.delenv("FILINGDELTA_KEY", raising=False)
    with (
        patch(f"{MODULE}.McpToolset") as mock_toolset,
        patch(f"{MODULE}.StreamableHTTPConnectionParams") as mock_params,
    ):
        yield mock_toolset, mock_params


def test_default_uses_free_tools_and_no_key(mocked):
    mock_toolset, mock_params = mocked
    filingdelta_toolset()
    params = mock_params.call_args.kwargs
    assert params["url"] == MCP_URL
    assert "X-API-Key" not in params["headers"]
    assert mock_toolset.call_args.kwargs["tool_filter"] == FREE_TOOLS


def test_api_key_argument_sets_header(mocked):
    mock_toolset, mock_params = mocked
    filingdelta_toolset(api_key="fdk_test")
    assert mock_params.call_args.kwargs["headers"]["X-API-Key"] == "fdk_test"


def test_api_key_from_environment(mocked, monkeypatch):
    mock_toolset, mock_params = mocked
    monkeypatch.setenv("FILINGDELTA_API_KEY", "fdk_env")
    filingdelta_toolset()
    assert mock_params.call_args.kwargs["headers"]["X-API-Key"] == "fdk_env"


def test_legacy_key_env_fallback(mocked, monkeypatch):
    mock_toolset, mock_params = mocked
    monkeypatch.setenv("FILINGDELTA_KEY", "fdk_legacy")
    filingdelta_toolset()
    assert mock_params.call_args.kwargs["headers"]["X-API-Key"] == "fdk_legacy"


def test_custom_tool_filter_passes_through(mocked):
    mock_toolset, mock_params = mocked
    filingdelta_toolset(tool_filter=["get_filing_delta"])
    assert mock_toolset.call_args.kwargs["tool_filter"] == ["get_filing_delta"]


def test_free_and_paid_lists_do_not_overlap():
    assert not set(FREE_TOOLS) & set(PAID_TOOLS)
    assert len(FREE_TOOLS) == 8
    assert len(PAID_TOOLS) == 9
