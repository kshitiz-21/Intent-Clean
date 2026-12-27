"""Parse source evidence without using worker features or repair decisions."""

from datetime import date, datetime
from decimal import Decimal
import re

_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_GROUPED = r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
_CODE = re.compile(r"[A-Z]{3}")


def amount(text: str, currency: str = "") -> tuple[str, Decimal] | None:
    """Keep explicitly identified currencies apart from unspecified units."""

    text = text.strip()
    units = currency.strip().upper()
    match = re.fullmatch(r"([A-Z]{3})\s+(.+)|(.+?)\s+([A-Z]{3})", text, re.I)
    explicit = ""
    if match:
        explicit = (match[1] or match[4]).upper()
        text = match[2] or match[3]
    elif text and text[0] in "₹€£$":
        symbol = text[0]
        if symbol == "$" and units not in {"USD", "CAD", "AUD", "NZD", "SGD", "MXN"}:
            return None
        explicit, text = {"₹": "INR", "€": "EUR", "£": "GBP", "$": units}[symbol], text[1:].strip()
    if units and (not _CODE.fullmatch(units) or (explicit and explicit != units)):
        return None
    if not (re.fullmatch(_NUMBER, text) or (explicit or units) and re.fullmatch(_GROUPED, text)):
        return None
    return explicit or units or "unspecified", Decimal(text.replace(",", ""))


def temporal(text: str) -> str | None:
    """Read a valid ISO date or timestamp."""

    text = text.strip()
    if not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?:$|[T ])", text):
        return None
    try:
        return date.fromisoformat(text).isoformat() if len(text) == 10 else datetime.fromisoformat(text).isoformat()
    except ValueError:
        return None


def date_options(text: str) -> dict[str, str]:
    """Return only calendar-valid interpretations of the observed date."""

    if parsed := temporal(text):
        return {"ISO": parsed}
    match = re.fullmatch(
        r"([0-9]{1,2})([/.-])([0-9]{1,2})\2([0-9]{4})( [0-9]{2}:[0-9]{2}(?::[0-9]{2})?(?:[+-][0-9]{2}:?[0-9]{2})?)?",
        text.strip(),
    )
    if not match:
        return {}
    first, second, year = map(int, (match[1], match[3], match[4]))
    options = {}
    for order, month, day in (("DMY", second, first), ("MDY", first, second)):
        try:
            stamp = date(year, month, day).isoformat()
            if match[5]:
                stamp = datetime.fromisoformat(stamp + match[5]).isoformat()
            options[order] = stamp
        except ValueError:
            continue
    return options
