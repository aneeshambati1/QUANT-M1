"""Delayed, maturity-aware paired-outcome lifecycle (Mission 08 D5)."""
from __future__ import annotations
import json, math, os
from dataclasses import dataclass, field
from typing import Optional


def book_nav(book: dict, marks: dict) -> int:
    nav = int(book["cash_cents"])
    for sym, qty in book["positions"].items():
        if qty == 0:
            continue
        if sym not in marks:
            raise ValueError(f"missing outcome mark for held symbol {sym}")
        px = marks[sym]
        if isinstance(px, bool) or not isinstance(px, int) or px <= 0:
            raise ValueError(f"invalid outcome mark for {sym}")
        nav += int(qty) * int(px)
    return nav


def _valid_book(book: dict) -> bool:
    if not isinstance(book, dict):
        return False
    cash = book.get("cash_cents"); pos = book.get("positions")
    if isinstance(cash, bool) or not isinstance(cash, int) or not isinstance(pos, dict):
        return False
    for sym, qty in pos.items():
        if not isinstance(sym, str) or isinstance(qty, bool) or not isinstance(qty, int):
            return False
    return True


@dataclass
class MaturityQueue:
    _records: dict = field(default_factory=dict)

    def record_pending(self, *, obs_id, model_id, decision_as_of, fill_trade_date,
                       horizon_days, with_book, without_book, starting_nav_cents, entry_marks=None):
        if not isinstance(obs_id, str) or not obs_id:
            raise ValueError("obs_id must be a non-empty string")
        if obs_id in self._records:
            return False
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(decision_as_of, str) or not decision_as_of:
            raise ValueError("decision_as_of must be a non-empty ISO timestamp")
        if isinstance(fill_trade_date, bool) or not isinstance(fill_trade_date, int):
            raise ValueError("fill_trade_date must be an integer session id")
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
            raise ValueError("horizon_days must be an integer >= 1")
        if not _valid_book(with_book) or not _valid_book(without_book):
            raise ValueError("books must be integer-cent cash plus integer-share positions")
        if isinstance(starting_nav_cents, bool) or not isinstance(starting_nav_cents, int) or starting_nav_cents <= 0:
            raise ValueError("starting_nav_cents must be a positive integer")
        self._records[obs_id] = {
            "obs_id": obs_id, "model_id": model_id, "decision_as_of": decision_as_of,
            "fill_trade_date": fill_trade_date, "horizon_days": horizon_days,
            "maturity_trade_date": fill_trade_date + horizon_days,
            "with_book": with_book, "without_book": without_book,
            "starting_nav_cents": starting_nav_cents, "entry_marks": dict(entry_marks or {}),
            "status": "pending", "value": None, "matured_trade_date": None, "limitation": ""}
        return True

    def mature(self, trade_date, marks):
        if isinstance(trade_date, bool) or not isinstance(trade_date, int):
            raise ValueError("trade_date must be an integer session id")
        newly = []
        for obs_id in sorted(self._records, key=lambda k: (self._records[k]["maturity_trade_date"], k)):
            rec = self._records[obs_id]
            if rec["status"] != "pending" or trade_date < rec["maturity_trade_date"]:
                continue
            required = {s for s in (set(rec["with_book"]["positions"]) | set(rec["without_book"]["positions"]))
                        if rec["with_book"]["positions"].get(s, 0) or rec["without_book"]["positions"].get(s, 0)}
            if any(s not in marks for s in required):
                rec["limitation"] = "missing_outcome_marks"; continue
            try:
                with_exit = book_nav(rec["with_book"], marks)
                without_exit = book_nav(rec["without_book"], marks)
            except ValueError as exc:
                rec["limitation"] = f"invalid_outcome_marks:{exc}"; continue
            value = (with_exit - without_exit) / rec["starting_nav_cents"]
            if not math.isfinite(value):
                rec["limitation"] = "nonfinite_value"; continue
            rec["status"] = "matured"; rec["value"] = float(value)
            rec["matured_trade_date"] = trade_date; rec["limitation"] = ""
            newly.append(dict(rec))
        return newly

    def pending_count(self):
        return sum(1 for r in self._records.values() if r["status"] == "pending")

    def matured_count(self):
        return sum(1 for r in self._records.values() if r["status"] == "matured")

    def get(self, obs_id):
        rec = self._records.get(obs_id)
        return dict(rec) if rec is not None else None

    def save(self, path):
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "records": self._records}, f, sort_keys=True)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("unsupported maturity queue schema")
        records = data.get("records")
        if not isinstance(records, dict):
            raise ValueError("corrupt maturity queue records")
        return cls(_records=records)
