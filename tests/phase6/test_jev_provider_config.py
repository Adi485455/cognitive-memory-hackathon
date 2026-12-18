"""Tests for MEMORY_JEV_PROVIDER configuration and startup validation."""

import logging
import sys
import types

import pytest
from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import get_jev_provider
from memory_engine.decision import GeminiJEVAdapter, JEV


def test_jev_provider_defaults_to_deterministic(monkeypatch):
    monkeypatch.delenv("MEMORY_JEV_PROVIDER", raising=False)
    provider = get_jev_provider()
    assert type(provider) is JEV


def test_jev_provider_gemini_with_key(monkeypatch):
    monkeypatch.setenv("MEMORY_JEV_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")
    provider = get_jev_provider()
    assert isinstance(provider, GeminiJEVAdapter)


def test_jev_provider_gemini_missing_key_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("MEMORY_JEV_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        provider = get_jev_provider()
    assert type(provider) is JEV
    assert "GEMINI_API_KEY is missing" in caplog.text


def test_jev_provider_typesafe_with_key(monkeypatch):
    fake_sdk = types.ModuleType("typesafe_sdk")
    fake_sdk.Choice = object
    fake_sdk.Noul = object
    fake_sdk.Score = object
    fake_sdk.TypeSafeClient = object
    monkeypatch.setitem(sys.modules, "typesafe_sdk", fake_sdk)
    monkeypatch.setenv("MEMORY_JEV_PROVIDER", "typesafe")
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-fake-typesafe-key")
    provider = get_jev_provider()
    assert type(provider).__name__ == "TypeSafeJEVAdapter"


def test_jev_provider_typesafe_missing_key_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("MEMORY_JEV_PROVIDER", "typesafe")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        provider = get_jev_provider()
    assert type(provider) is JEV
    assert "TYPESAFE_API_KEY is missing" in caplog.text


def test_jev_provider_invalid_fails_fast(monkeypatch):
    monkeypatch.setenv("MEMORY_JEV_PROVIDER", "invalid-provider")
    with pytest.raises(ValueError, match="Unknown MEMORY_JEV_PROVIDER"):
        get_jev_provider()
    with pytest.raises(ValueError, match="Unknown MEMORY_JEV_PROVIDER"):
        with TestClient(app):
            pass
