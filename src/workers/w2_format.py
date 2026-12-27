"""W2 ranks lossless parsers while keeping typed values in shadow fields."""

from datetime import datetime
from decimal import Decimal, InvalidOperation
import re

from src.profile import AMOUNTS, DATE_FIELDS, iso_value
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, shape

MONEY = re.compile(r"^(?:(?P<code>[A-Za-z]{3})\s+|(?P<symbol>[₹€£$])\s*)?(?P<number>[+-]?\d[\d.,]*)$")
SYMBOLS = {"₹": "INR", "€": "EUR", "£": "GBP"}
LOCAL_DATE = re.compile(
    r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?: (\d{2}:\d{2})(:\d{2})?([+-]\d{2}:?\d{2})?)?"
)


def typed_number(text: str) -> str:
    """Represent an exact decimal without rounding or trailing zeros."""
    value = format(Decimal(text), "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


class FormatWorker(Worker):
    """Choose among supported parsers and abstain on ambiguous formats."""

    id = "W2"
    parsers = ("decimal", "currency", "iso", "dmy", "mdy", "rating_scale")

    def case(self, row: Record, column: str, policy: SourcePolicy, **context: object) -> Case | None:
        text = row.values.get(column, "").strip()
        if not text:
            return None
        options: list[tuple[str, str, bool, float]] = []
        if column in DATE_FIELDS:
            localized = LOCAL_DATE.fullmatch(text)
            ambiguous = bool(localized and 1 <= int(localized[1]) <= 12 and 1 <= int(localized[3]) <= 12
                             and localized[1] != localized[3])
            if ambiguous and policy.date_order not in {"dmy", "mdy"}:
                return None
            if (explicit := iso_value(text)) is not None:
                options.append(("iso", explicit.isoformat(), True, 1.0))
            elif localized:
                separator = localized[2]
                formats = (f"%d{separator}%m{separator}%Y", f"%m{separator}%d{separator}%Y")
                for parser, pattern in zip(("dmy", "mdy"), formats, strict=True):
                    if localized[5]:
                        pattern += " %H:%M" + (":%S" if localized[6] else "") + ("%z" if localized[7] else "")
                    try:
                        parsed = datetime.strptime(text, pattern)
                    except ValueError:
                        continue
                    safe = not policy.date_order or policy.date_order == parser
                    value = parsed.isoformat(timespec="seconds" if localized[6] else "minutes") if localized[5] else parsed.date().isoformat()
                    options.append((parser, value, safe, 1.0 if safe else 0.0))
        elif column in AMOUNTS or column in {"quantity", "delivery_minutes", "rating"}:
            match = MONEY.fullmatch(text)
            if match:
                marker = (match["code"] or SYMBOLS.get(match["symbol"], "")).upper()
                declared = policy.currency or row.values.get("currency", "")
                prefix = bool(match["code"] or match["symbol"])
                raw = match["number"]
                safe = not declared or not marker or marker == declared
                if match["symbol"] == "$" and declared not in {"USD", "CAD", "AUD", "NZD", "SGD", "MXN"}:
                    safe = False
                if prefix and column not in AMOUNTS:
                    safe = False
                if "," in raw and not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
                    safe = False
                if safe:
                    try:
                        options.append(("currency" if prefix else "decimal", typed_number(raw.replace(",", "")),
                                        True, 1.0))
                    except InvalidOperation:
                        pass
            if column == "rating" and policy.rating_scales:
                match = re.fullmatch(r"(\d+(?:\.\d+)?)/(\d+)", text)
                scale, target = policy.rating_scales
                if match and scale > 0 and target > 0 and int(match[2]) == scale and Decimal(match[1]) <= scale:
                    options.append(("rating_scale", typed_number(str(Decimal(match[1]) * target / scale)), True, 1.0))
        seen = set()
        choices = []
        for parser, value, safe, score in options:
            if safe and value in seen:
                continue
            if safe:
                seen.add(value)
            features = (*shape(text), *(float(parser == choice) for choice in self.parsers),
                        float(column in DATE_FIELDS), float(bool(policy.currency)), float(bool(policy.date_order)),
                        float(policy.rating_scales is not None))
            actionable = safe and parser not in {"decimal", "iso"}
            choices.append(Choice(value, features, actionable, score if actionable else 0.0,
                                  (("parser", parser), ("source_field", column))))
        if not choices:
            return None
        return Case(row, f"{column}_typed", row.values.get(f"{column}_typed"), "typed_shadow", tuple(choices))
