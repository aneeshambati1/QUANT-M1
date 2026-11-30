"""Durable, delayed paired-outcome lifecycle for paper research.

An outcome is recorded separately from signal generation and execution. It
becomes eligible only at fill_trade_date + horizon_days. Eligibility alone is
not sufficient: all required exit marks must also be present and valid.

Books use integer cents and integer shares. Unsettled proceeds are included
explicitly so T+1 sale receivables are not lost from paired valuation.

This module performs measurement only. It grants no authority and routes no
orders.

Batch 1 (D1.2): each pending outcome may carry a prediction_regime capturing
the market regime known when the prediction was generated. It is persisted and
returned on maturation so adaptive learning updates the correct regime stats.
Old records without the field default conservatively to "unknown".
"""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

SCHEMA_VERSION = 1
_PENDING = "pending"
_MATURED = "matured"
_INVALID = "invalid"

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

def _utc_timestamp(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc).isoformat()

def _validate_marks(marks: Mapping[str, int], *, required=()) -> dict[str, int]:
    if not isinstance(marks, Mapping):
        raise ValueError("marks must be a mapping")
    out: dict[str, int] = {}
    for symbol, price in marks.items():
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("mark symbols must be non-empty strings")
        if not _is_int(price) or price <= 0:
            raise ValueError(f"invalid mark for {symbol}")
        out[symbol] = price
    missing = sorted(set(required) - set(out))
    if missing:
        raise ValueError(f"missing marks: {missing}")
    return out

def _validate_book(book: Any) -> dict:
    if not isinstance(book, Mapping):
        raise ValueError("book must be a mapping")

    cash = book.get("cash_cents")
    positions = book.get("positions")
    receivables = book.get("receivables", [])

    if not _is_int(cash):
        raise ValueError("cash_cents must be an integer")
    if not isinstance(positions, Mapping):
        raise ValueError("positions must be a mapping")
    if not isinstance(receivables, (list, tuple)):
        raise ValueError("receivables must be a list or tuple")

    clean_positions: dict[str, int] = {}
    for symbol, quantity in positions.items():
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("position symbols must be non-empty strings")
        if not _is_int(quantity) or quantity < 0:
            raise ValueError("positions must contain nonnegative integer shares")
        clean_positions[symbol] = quantity

    clean_receivables: list[list[int]] = []
    for item in receivables:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each receivable must be [due_session, cents]")
        due, amount = item
        if not _is_int(due) or not _is_int(amount) or amount <= 0:
            raise ValueError("receivables require integer sessions and positive cents")
        clean_receivables.append([due, amount])

    return {
        "cash_cents": cash,
        "positions": clean_positions,
        "receivables": clean_receivables,
    }

def book_nav(book: Mapping, marks: Mapping[str, int]) -> int:
    """Value settled cash, unsettled receivables, and marked positions."""
    clean_book = _validate_book(book)
    held = [s for s, q in clean_book["positions"].items() if q]
    clean_marks = _validate_marks(marks, required=held)
    return (
        clean_book["cash_cents"]
        + sum(amount for _, amount in clean_book["receivables"])
        + sum(
            quantity * clean_marks[symbol]
            for symbol, quantity in clean_book["positions"].items()
            if quantity
        )
    )

def _valid_book(book: Any) -> bool:
    try:
        _validate_book(book)
        return True
    except (TypeError, ValueError):
        return False

def _validate_record(record: Any) -> dict:
    if not isinstance(record, Mapping):
        raise ValueError("maturity record must be a mapping")

    required = {
        "obs_id",
        "model_id",
        "decision_as_of",
        "fill_trade_date",
        "horizon_days",
        "maturity_trade_date",
        "with_book",
        "without_book",
        "starting_nav_cents",
        "entry_marks",
        "status",
        "value",
        "matured_trade_date",
        "limitation",
    }
    missing = required - set(record)
    if missing:
        raise ValueError(f"incomplete maturity record: {sorted(missing)}")

    obs_id = record["obs_id"]
    model_id = record["model_id"]
    if not isinstance(obs_id, str) or not obs_id:
        raise ValueError("obs_id must be a non-empty string")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("model_id must be a non-empty string")

    decision_as_of = _utc_timestamp(record["decision_as_of"])
    fill_date = record["fill_trade_date"]
    horizon = record["horizon_days"]
    maturity = record["maturity_trade_date"]
    starting_nav = record["starting_nav_cents"]

    if not _is_int(fill_date):
        raise ValueError("fill_trade_date must be an integer session id")
    if not _is_int(horizon) or horizon < 1:
        raise ValueError("horizon_days must be an integer >= 1")
    if not _is_int(maturity) or maturity != fill_date + horizon:
        raise ValueError("maturity_trade_date does not match fill plus horizon")
    if not _is_int(starting_nav) or starting_nav <= 0:
        raise ValueError("starting_nav_cents must be a positive integer")

    with_book = _validate_book(record["with_book"])
    without_book = _validate_book(record["without_book"])
    entry_marks = _validate_marks(record["entry_marks"])

    execution_as_of = record.get("execution_as_of")
    if execution_as_of is not None:
        execution_as_of = _utc_timestamp(execution_as_of)
        if execution_as_of <= decision_as_of:
            raise ValueError("execution timestamp must follow information cutoff")

    price_source = record.get("price_source", "session_close_proxy")
    if not isinstance(price_source, str) or not price_source:
        raise ValueError("price_source must be a non-empty string")

    prediction_regime = record.get("prediction_regime", "unknown")
    if not isinstance(prediction_regime, str) or not prediction_regime.strip():
        prediction_regime = "unknown"

    status = record["status"]
    value = record["value"]
    matured_date = record["matured_trade_date"]
    limitation = record["limitation"]

    if status not in {_PENDING, _MATURED, _INVALID}:
        raise ValueError("unknown maturity status")
    if not isinstance(limitation, str):
        raise ValueError("limitation must be a string")

    if status == _PENDING:
        if value is not None or matured_date is not None:
            raise ValueError("pending record cannot contain a matured value")
    elif status == _MATURED:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("matured record requires a finite value")
        if not _is_int(matured_date) or matured_date < maturity:
            raise ValueError("matured session precedes required maturity")
    else:
        if value is not None or matured_date is not None or not limitation:
            raise ValueError("invalid record requires a reason and no outcome")

    return {
        "obs_id": obs_id,
        "model_id": model_id,
        "decision_as_of": decision_as_of,
        "execution_as_of": execution_as_of,
        "fill_trade_date": fill_date,
        "horizon_days": horizon,
        "maturity_trade_date": maturity,
        "with_book": with_book,
        "without_book": without_book,
        "starting_nav_cents": starting_nav,
        "entry_marks": entry_marks,
        "price_source": price_source,
        "prediction_regime": prediction_regime,
        "status": status,
        "value": None if value is None else float(value),
        "matured_trade_date": matured_date,
        "limitation": limitation,
    }

@dataclass
class MaturityQueue:
    """One-shot pending/matured records with atomic JSON persistence."""

    _records: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        validated: dict[str, dict] = {}
        if not isinstance(self._records, dict):
            raise ValueError("maturity records must be a dictionary")
        for key, record in self._records.items():
            clean = _validate_record(record)
            if key != clean["obs_id"]:
                raise ValueError("record key does not match obs_id")
            validated[key] = clean
        self._records = validated

    def record_pending(
        self,
        *,
        obs_id: str,
        model_id: str,
        decision_as_of: str,
        fill_trade_date: int,
        horizon_days: int,
        with_book: Mapping,
        without_book: Mapping,
        starting_nav_cents: int,
        entry_marks: Mapping[str, int] | None = None,
        execution_as_of: str | None = None,
        price_source: str = "session_close_proxy",
        prediction_regime: str = "unknown",
    ) -> bool:
        candidate = _validate_record(
            {
                "obs_id": obs_id,
                "model_id": model_id,
                "decision_as_of": decision_as_of,
                "execution_as_of": execution_as_of,
                "fill_trade_date": fill_trade_date,
                "horizon_days": horizon_days,
                "maturity_trade_date": (
                    fill_trade_date + horizon_days
                    if _is_int(fill_trade_date) and _is_int(horizon_days)
                    else None
                ),
                "with_book": with_book,
                "without_book": without_book,
                "starting_nav_cents": starting_nav_cents,
                "entry_marks": dict(entry_marks or {}),
                "price_source": price_source,
                "prediction_regime": prediction_regime,
                "status": _PENDING,
                "value": None,
                "matured_trade_date": None,
                "limitation": "",
            }
        )
        if obs_id in self._records:
            return False
        self._records[obs_id] = candidate
        return True

    def mature(self, trade_date: int, marks: Mapping[str, int]) -> list[dict]:
        if not _is_int(trade_date):
            raise ValueError("trade_date must be an integer session id")
        if not isinstance(marks, Mapping):
            raise ValueError("marks must be a mapping")

        newly: list[dict] = []
        ordered = sorted(
            self._records,
            key=lambda key: (
                self._records[key]["maturity_trade_date"],
                key,
            ),
        )

        for obs_id in ordered:
            record = self._records[obs_id]
            if (
                record["status"] != _PENDING
                or trade_date < record["maturity_trade_date"]
            ):
                continue

            required = {
                symbol
                for symbol in (
                    set(record["with_book"]["positions"])
                    | set(record["without_book"]["positions"])
                )
                if record["with_book"]["positions"].get(symbol, 0)
                or record["without_book"]["positions"].get(symbol, 0)
            }

            try:
                exit_marks = _validate_marks(marks, required=required)
                with_exit = book_nav(record["with_book"], exit_marks)
                without_exit = book_nav(record["without_book"], exit_marks)
            except ValueError as exc:
                record["limitation"] = f"unavailable_or_invalid_marks:{exc}"
                continue

            value = (
                with_exit - without_exit
            ) / record["starting_nav_cents"]
            if not math.isfinite(value):
                record["limitation"] = "nonfinite_value"
                continue

            record["status"] = _MATURED
            record["value"] = float(value)
            record["matured_trade_date"] = trade_date
            record["limitation"] = ""
            newly.append(copy.deepcopy(record))

        return newly

    def invalidate(self, obs_id: str, reason: str) -> bool:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("invalidation reason is required")
        record = self._records.get(obs_id)
        if record is None or record["status"] != _PENDING:
            return False
        record["status"] = _INVALID
        record["value"] = None
        record["matured_trade_date"] = None
        record["limitation"] = reason
        return True

    def pending_count(self) -> int:
        return sum(r["status"] == _PENDING for r in self._records.values())

    def matured_count(self) -> int:
        return sum(r["status"] == _MATURED for r in self._records.values())

    def get(self, obs_id: str) -> dict | None:
        record = self._records.get(obs_id)
        return copy.deepcopy(record) if record is not None else None

    def records(self) -> dict:
        return copy.deepcopy(self._records)

    def save(self, path: str) -> None:
        destination = os.fspath(path)
        directory = os.path.dirname(destination) or "."
        os.makedirs(directory, exist_ok=True)
        payload = {
            "version": SCHEMA_VERSION,
            "records": self._records,
        }

        fd, temporary = tempfile.mkstemp(dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str) -> "MaturityQueue":
        source = os.fspath(path)
        if not os.path.exists(source):
            return cls()
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or data.get("version") != SCHEMA_VERSION:
            raise ValueError("unsupported maturity queue schema")
        records = data.get("records")
        if not isinstance(records, dict):
            raise ValueError("corrupt maturity queue records")
        return cls(_records=records)
