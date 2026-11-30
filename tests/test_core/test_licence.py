"""Licence placeholder: reads licence.lic if present, never blocks or raises."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live_action_aov import licence
from live_action_aov.licence import FREE_USE_TEXT, licence_status


def _write(p: Path, data: object) -> Path:
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_no_file_is_free_use(tmp_path: Path) -> None:
    st = licence_status(tmp_path / "licence.lic")
    assert st.kind == "free"
    assert st.source is None
    assert st.message == FREE_USE_TEXT
    assert st.label == "Free use (BSL 1.1)"


def test_default_location_is_user_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(licence, "licence_dir", lambda: tmp_path)
    assert licence.licence_path() == tmp_path / "licence.lic"
    assert licence_status().kind == "free"
    _write(tmp_path / "licence.lic", {"kind": "commercial", "holder": "Studio"})
    assert licence_status().kind == "commercial"


def test_free_use_text_matches_licence_docs() -> None:
    root = Path(__file__).resolve().parents[2]
    commercial = (root / "COMMERCIAL.md").read_text(encoding="utf-8")
    assert "free for individuals, freelancers, companies" in commercial
    assert "under 10 people and non-commercial use" in commercial
    assert "Business Source License 1.1" in (root / "LICENSE").read_text(encoding="utf-8")
    for words in ("individuals", "freelancers", "under 10 people", "non-commercial", "BSL 1.1"):
        assert words in FREE_USE_TEXT


def test_valid_commercial_file(tmp_path: Path) -> None:
    p = _write(
        tmp_path / "licence.lic",
        {
            "kind": "commercial",
            "holder": "Example Studio Ltd",
            "seats": 25,
            "expires": "2030-01-01",
            "signature": "not-checked-yet",
            "extra": "ignored",
        },
    )
    st = licence_status(p)
    assert st.kind == "commercial"
    assert st.holder == "Example Studio Ltd"
    assert st.seats == 25
    assert st.expires == "2030-01-01"
    assert st.source == p
    assert "Example Studio Ltd" in st.label


def test_bom_and_null_optionals(tmp_path: Path) -> None:
    p = tmp_path / "licence.lic"
    p.write_text(
        json.dumps({"kind": "Commercial", "holder": "A", "seats": None, "expires": None}),
        encoding="utf-8-sig",
    )
    st = licence_status(p)
    assert (st.kind, st.seats, st.expires) == ("commercial", None, "")


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{not json",
        b"\xff\xfe\x00garbage",
        b"[1, 2, 3]",
        b'"just a string"',
        b"x" * (70 * 1024),
    ],
    ids=["empty", "bad-json", "binary", "list", "string", "too-large"],
)
def test_broken_file_falls_back_to_free(tmp_path: Path, content: bytes) -> None:
    p = tmp_path / "licence.lic"
    p.write_bytes(content)
    st = licence_status(p)
    assert st.kind == "free"
    assert st.source == p
    assert st.message.startswith(FREE_USE_TEXT)
    assert "licence.lic" in st.message


def test_directory_named_licence_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "licence.lic").mkdir()
    assert licence_status(tmp_path / "licence.lic").kind == "free"


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "commercial"},  # no holder
        {"kind": "enterprise", "holder": "X"},
        {"holder": "X"},
        {},
    ],
)
def test_unrecognised_file_is_unknown_not_blocking(tmp_path: Path, data: dict) -> None:
    st = licence_status(_write(tmp_path / "licence.lic", data))
    assert st.kind == "unknown"
    assert FREE_USE_TEXT in st.message


def test_bad_seats_are_dropped(tmp_path: Path) -> None:
    for bad in ("ten", -3, 0, True, 2.5):
        st = licence_status(
            _write(tmp_path / "licence.lic", {"kind": "commercial", "holder": "A", "seats": bad})
        )
        assert st.kind == "commercial"
        assert st.seats is None


def test_unexpected_error_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_p: Path) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(licence, "_read_status", boom)
    st = licence_status(tmp_path / "licence.lic")
    assert st.kind == "free"
    assert "RuntimeError" in st.message


def test_run_log_header_has_licence_kind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from live_action_aov.core import logging_setup

    monkeypatch.setattr(logging_setup, "get_log_dir", lambda: tmp_path / "central")
    (tmp_path / "central").mkdir()
    monkeypatch.setattr(licence, "licence_dir", lambda: tmp_path / "cfg")
    with logging_setup.RunLoggingSession("sh010", tmp_path / "out") as paths:
        logging.getLogger("live_action_aov").info("hello")
    text = paths.per_run.read_text(encoding="utf-8")
    assert "  licence    : free" in text


def test_expired_commercial_reads_as_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    monkeypatch.setattr(licence, "_today", lambda: date(2027, 6, 1))
    p = tmp_path / "licence.lic"
    _write(p, {"kind": "commercial", "holder": "A", "expires": "2027-05-31"})
    st = licence_status(p)
    assert st.kind == "free"
    assert st.holder == "A"
    assert st.message.startswith(FREE_USE_TEXT)
    assert "ended on 2027-05-31" in st.message
    for still_ok in ("2027-06-01", "2030-01-01", "", "someday"):
        _write(p, {"kind": "commercial", "holder": "A", "expires": still_ok})
        assert licence_status(p).kind == "commercial", still_ok
