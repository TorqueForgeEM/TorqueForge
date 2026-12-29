"""Build edition: the demo time backstop and the clock-rollback check."""

import datetime as dt
import types

import pytest

from torqueforge import edition


class FakeSettings(dict):
    def value(self, key, default=None):
        return self.get(key, default)

    def setValue(self, key, value):
        self[key] = value


@pytest.fixture
def demo(monkeypatch):
    cfg = types.SimpleNamespace(EDITION="demo", EXPIRES="2026-12-01", CLOCK_SECRET=bytes(range(16)).hex())
    monkeypatch.setattr(edition, "_cfg", cfg)
    return cfg


@pytest.fixture
def full(monkeypatch):
    cfg = types.SimpleNamespace(EDITION="full", CLOCK_SECRET=bytes(range(16, 32)).hex())
    monkeypatch.setattr(edition, "_cfg", cfg)
    return cfg


def test_source_checkout_is_full_and_needs_no_license(monkeypatch):
    monkeypatch.setattr(edition, "_cfg", None)
    assert edition.build_edition() == "full"
    assert not edition.is_demo()
    assert edition.backstop() is None
    assert not edition.past_backstop(dt.date(2100, 1, 1))
    assert edition.check_clock(FakeSettings())
    assert edition.title_suffix() == ""


def test_packaged_full_edition(full):
    assert edition.build_edition() == "full" and edition.title_suffix() == ""
    assert edition.backstop() is None
    assert not edition.past_backstop(dt.date(2100, 1, 1))


def test_demo_backstop_is_inclusive(demo):
    assert edition.is_demo()
    assert not edition.past_backstop(dt.date(2026, 12, 1))
    assert edition.past_backstop(dt.date(2026, 12, 2))
    assert "2026-12-01" in edition.title_suffix()  # no German date in the English interface
    assert "01.12.2026" not in edition.title_suffix()


def test_license_dates_are_unambiguous():
    from torqueforge.licensing import License

    lic = License(edition="full", name="ACME GmbH", expires=dt.date(2027, 12, 31))
    assert lic.expires_text() == "2027-12-31"


def test_full_edition_starts_without_a_license_key(full, monkeypatch):
    from torqueforge.gui import app

    monkeypatch.setattr(app, "_ask_license", lambda settings: pytest.fail("the full edition asked for a key"))
    monkeypatch.setattr(app.common, "_settings", lambda: pytest.fail("the full edition looked for a stored key"))
    assert app.license_gate()


def test_demo_needs_a_valid_demo_key(demo, monkeypatch):
    from torqueforge.gui import app

    settings = FakeSettings({"license/key": "not a key"})
    monkeypatch.setattr(edition, "past_backstop", lambda today=None: False)
    monkeypatch.setattr(app.common, "_settings", lambda: settings)
    monkeypatch.setattr(app, "_ask_license", lambda s: None)
    assert not app.license_gate()  # no key: the prompt, cancelled here
    keys = {"full": types.SimpleNamespace(edition="full", expires=None, is_expired=lambda: False),
            "demo": types.SimpleNamespace(edition="demo", expires=None, is_expired=lambda: False)}
    monkeypatch.setattr(app.licensing, "verify", keys.get)
    settings["license/key"] = "full"
    assert not app.license_gate()
    settings["license/key"] = "demo"
    assert app.license_gate()


def test_clock_rollback_is_refused(demo):
    s = FakeSettings()
    t = dt.datetime(2026, 11, 10, 12, tzinfo=dt.UTC)
    assert edition.check_clock(s, t)
    assert edition.check_clock(s, t + dt.timedelta(days=3))  # forward: fine, recorded
    assert edition.check_clock(s, t + dt.timedelta(days=2, hours=12))  # within the tolerance
    assert not edition.check_clock(s, t)  # turned back behind the latest start


def test_tampered_clock_record_is_refused(demo):
    s = FakeSettings()
    assert edition.check_clock(s, dt.datetime(2026, 11, 20, tzinfo=dt.UTC))
    s[edition.SEEN_KEY] = "2026-10-01T00:00:00+00:00|" + "0" * 64
    assert not edition.check_clock(s, dt.datetime(2026, 11, 1, tzinfo=dt.UTC))
