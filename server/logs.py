"""Keeps secrets out of the logs. Tokens and download tickets can be part of an address."""
from __future__ import annotations

import logging
import re


class HideSecrets(logging.Filter):
    _SECRET = re.compile(r"\b(token|ticket)=[^&\s\"']+")

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = self._SECRET.sub(r"\1=...", record.getMessage()), ()
        return True
