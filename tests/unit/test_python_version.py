"""Unit tests for Python version guard."""

from __future__ import annotations

from check_python_version import python_version_ok, version_message


def test_python_version_ok_accepts_311() -> None:
    assert python_version_ok((3, 11, 9))


def test_python_version_ok_accepts_312() -> None:
    assert python_version_ok((3, 12, 0))


def test_python_version_ok_rejects_313() -> None:
    assert not python_version_ok((3, 13, 0))


def test_version_message_mentions_setup_script() -> None:
    msg = version_message((3, 13, 0))
    assert "3.13" in msg
    assert "setup.ps1" in msg
