"""Security-relevant tests for research/ledger_sign.py (HMAC trial-ledger signing).

Previously an UNTESTED ORPHAN (zero test references). These tests land BEFORE any
wiring touches the module. They pin current behavior, including the documented
limitation that only the four canonical fields (seq, kind, prev_hash, body) are
signed; extra fields are NOT covered by the signature. No behavior is changed here.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat

import pytest

from quant_m1.research.ledger_sign import (
    _canonical,
    get_key,
    sign_entry,
    verify_entry,
)


def _entry(seq=1, kind="trial", prev_hash="0" * 64, body=None):
    return {
        "seq": seq,
        "kind": kind,
        "prev_hash": prev_hash,
        "body": body if body is not None else {"trial_id": "T1", "metric": 0.5},
    }


def test_canonical_is_sorted_and_compact():
    a = _canonical({"b": 1, "a": 2})
    b = _canonical({"a": 2, "b": 1})
    assert a == b == '{"a":2,"b":1}'


def test_sign_verify_roundtrip():
    key = os.urandom(32)
    e = _entry()
    sig = sign_entry(e, key)
    assert isinstance(sig, str) and len(sig) == 64  # sha256 hexdigest
    assert verify_entry(e, key, sig) is True


def test_signature_matches_independent_hmac():
    key = os.urandom(32)
    e = _entry()
    body = {k: e[k] for k in ("seq", "kind", "prev_hash", "body")}
    expected = hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                        hashlib.sha256).hexdigest()
    assert sign_entry(e, key) == expected


def test_key_order_does_not_change_signature():
    key = os.urandom(32)
    e1 = _entry(body={"x": 1, "y": 2})
    e2 = _entry(body={"y": 2, "x": 1})
    assert sign_entry(e1, key) == sign_entry(e2, key)


@pytest.mark.parametrize("field,value", [
    ("seq", 2),
    ("kind", "tampered"),
    ("prev_hash", "f" * 64),
    ("body", {"trial_id": "T1", "metric": 999.0}),
])
def test_tampering_any_signed_field_fails_verification(field, value):
    key = os.urandom(32)
    e = _entry()
    sig = sign_entry(e, key)
    e[field] = value
    assert verify_entry(e, key, sig) is False


def test_wrong_key_fails_verification():
    e = _entry()
    sig = sign_entry(e, os.urandom(32))
    assert verify_entry(e, os.urandom(32), sig) is False


def test_near_miss_signature_fails():
    key = os.urandom(32)
    e = _entry()
    sig = sign_entry(e, key)
    bad = ("0" if sig[0] != "0" else "1") + sig[1:]
    assert verify_entry(e, key, bad) is False


def test_missing_required_field_raises_keyerror():
    key = os.urandom(32)
    e = _entry()
    del e["prev_hash"]
    with pytest.raises(KeyError):
        sign_entry(e, key)


def test_extra_unsigned_fields_do_not_affect_signature_documented_limitation():
    # SECURITY LIMITATION (pinned, not fixed here): fields outside the canonical
    # four are NOT signed. An attacker can add/modify them without breaking the
    # signature. Any future change to signing scope is a behavior change requiring
    # owner approval; this test documents the current contract.
    key = os.urandom(32)
    e = _entry()
    sig = sign_entry(e, key)
    e["unsigned_extra"] = "attacker-controlled"
    assert verify_entry(e, key, sig) is True


def test_get_key_creates_owner_only_file_and_is_stable(tmp_path):
    p = tmp_path / ".ledger_key"
    k1 = get_key(str(p))
    assert len(k1) == 32
    assert p.exists()
    mode = stat.S_IMODE(p.stat().st_mode)
    assert mode == 0o600
    k2 = get_key(str(p))
    assert k1 == k2


def test_get_key_distinct_paths_distinct_keys(tmp_path):
    k1 = get_key(str(tmp_path / "a.key"))
    k2 = get_key(str(tmp_path / "b.key"))
    assert k1 != k2


def test_unicode_body_is_stable():
    key = os.urandom(32)
    e = _entry(body={"name": "café", "note": "日本語"})
    sig = sign_entry(e, key)
    assert verify_entry(e, key, sig) is True
