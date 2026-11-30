"""
The Anthropic API refusing a call because the account cannot pay, and a
record of the first such refusal in this process.

The bot maker's monthly API credit ran out on 2026-11-03 and came back on
the 21st. In between, the agentic forecaster never answered (the reserve
model took its seat) and the Claude-only tournament (Market Pulse) got no
forecast from 2026-11-04 to 11-19. main.py now hands those seats to Claude
Code, on the bot maker's Claude subscription, when the API refuses a call
this way (main._AgentChain, main._DirectFirst). Once one call of a process
was refused, the others go straight to Claude Code, and bot.py stops asking
the parser and research models that run on the Anthropic API: they could
only be refused again, after the library's retries.

refused(error) is the detector. It reads the phrase alerts.py reads, "credit
balance is too low", the API's message when the credit is gone (the
Anthropic SDK and litellm both carry it in the exception's text), and the
API's error type for a billing problem, "billing_error"
(anthropic.types.shared.BillingError). It is meant for errors of calls to
the Anthropic API: an OpenRouter error is never judged with it.
"""

from __future__ import annotations

import threading

# The API's message when the credit is exhausted, seen in production on
# 2026-11-03 and 11-14 ("Your credit balance is too low to access the
# Anthropic API. Please go to Plans & Billing to upgrade or purchase
# credits."). alerts.py opens an issue on a line that holds it.
CREDIT_PHRASE = "credit balance is too low"
# The API's error type for a billing problem.
BILLING_ERROR = "billing_error"

_FIRST: dict[str, str | None] = {"message": None}
_LOCK = threading.Lock()


def refused(error: BaseException | str) -> bool:
    """Whether an error of a call to the Anthropic API says the account has no credit or a billing problem."""
    text = error if isinstance(error, str) else str(error)
    return CREDIT_PHRASE in text or BILLING_ERROR in text


def _text(error: BaseException | str) -> str:
    return (error if isinstance(error, str) else f"{type(error).__name__}: {error}")[:600]


def latch(error: BaseException | str) -> bool:
    """Records the first refusal of this process; True for the call that recorded it, False once one is recorded."""
    with _LOCK:
        if _FIRST["message"] is not None:
            return False
        _FIRST["message"] = _text(error)
        return True


def latched() -> str | None:
    """The first refusal of this process (the error's type and text), or None while there has been none."""
    return _FIRST["message"]


def reset() -> None:
    """Forgets the refusal of this process (for the tests)."""
    with _LOCK:
        _FIRST["message"] = None


class CreditExhausted(RuntimeError):
    """
    A call to the Anthropic API that was not made, or whose refusal is
    passed on, because the account cannot pay. The message holds the API's
    own refusal, so refused() and alerts.py read it like the original.
    """
