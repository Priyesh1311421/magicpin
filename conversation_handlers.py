"""Optional multi-turn conversation handler (challenge-brief.md §7.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from composer import compose_reply


@dataclass
class ConversationState:
    conversation_id: str
    category: dict[str, Any] = field(default_factory=dict)
    merchant: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] | None = None
    customer: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    turn_number: int = 1
    merchant_auto_reply_count: int = 0


def respond(state: ConversationState, merchant_message: str) -> dict[str, Any]:
    """Given the conversation so far + the merchant's latest message, produce the reply."""
    from_role = "customer" if state.customer is not None else "merchant"
    state.history.append({"from": from_role, "msg": merchant_message})
    state.turn_number += 1

    result = compose_reply(
        history=state.history,
        inbound_message=merchant_message,
        from_role=from_role,
        category=state.category,
        merchant=state.merchant,
        trigger=state.trigger,
        customer=state.customer,
        turn_number=state.turn_number,
        merchant_auto_reply_count=state.merchant_auto_reply_count,
    )

    if state.history and state.history[-1].get("is_auto_reply"):
        state.merchant_auto_reply_count += 1

    if result.get("action") == "send" and result.get("body"):
        state.history.append({"from": "vera", "msg": result["body"]})

    return result
