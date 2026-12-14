"""Vera AI Merchant Assistant — FastAPI Server & Composition Module.

Exposes:
- compose(category, merchant, trigger, customer=None) -> dict  (challenge-brief.md §7.1)
- FastAPI app with /v1/context, /v1/tick, /v1/reply, /v1/healthz, /v1/metadata, /v1/teardown
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from composer import DEFAULT_MODEL, compose, compose_reply

app = FastAPI(title="Vera Merchant AI Assistant", version="1.0.0")
START_TIME = time.time()

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}

# In-memory state (per-process; wiped on /v1/teardown)
# (scope, context_id) -> {"version": int, "payload": dict}
contexts: dict[tuple[str, str], dict[str, Any]] = {}

# conversation_id -> {"merchant_id": str, "customer_id": str | None, "trigger_id": str | None, "history": list[dict]}
conversations: dict[str, dict[str, Any]] = {}

# Dedup sets for proactive sends
sent_suppression_keys: set[str] = set()
sent_trigger_ids: set[str] = set()
merchant_auto_replies: dict[str, int] = {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Health & Metadata
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": "Vera-Next",
        "team_members": ["Priyesh Chaudhari"],
        "model": DEFAULT_MODEL,
        "approach": (
            "4-context grounded composer with trigger-kind routing, category voice/taboo "
            "enforcement, post-LLM validation, and stateful multi-turn intent/auto-reply handling"
        ),
        "contact_email": "priyesh.chaudhari.ug23@nsut.ac.in",
        "version": "1.0.0",
        "submitted_at": "2026-04-26T08:00:00Z",
    }


# ---------------------------------------------------------------------------
# Context Ingestion
# ---------------------------------------------------------------------------

class ContextPushBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str | None = None


@app.post("/v1/context")
async def push_context(body: ContextPushBody):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(VALID_SCOPES)}, got '{body.scope}'",
            },
        )

    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    ack_id = f"ack_{body.context_id}_v{body.version}"

    if cur is not None:
        if cur["version"] > body.version:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                },
            )
        if cur["version"] == body.version:
            # Idempotent no-op
            return {
                "accepted": True,
                "ack_id": ack_id,
                "stored_at": _utc_now_iso(),
            }

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": ack_id,
        "stored_at": _utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Proactive Tick
# ---------------------------------------------------------------------------

class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


async def _compose_for_trigger(
    trg_id: str,
    trg: dict[str, Any],
    merchant: dict[str, Any],
    category: dict[str, Any],
    customer: dict[str, Any] | None,
    sem: asyncio.Semaphore,
) -> dict[str, Any] | None:
    async with sem:
        try:
            composed = await asyncio.wait_for(
                asyncio.to_thread(compose, category, merchant, trg, customer),
                timeout=22.0,
            )
        except Exception:
            return None

    merchant_id = trg.get("merchant_id") or merchant.get("merchant_id")
    customer_id = trg.get("customer_id")
    conv_id = f"conv_{merchant_id}_{trg_id}"
    if conv_id in conversations:
        conv_id = f"{conv_id}_{int(time.time() * 1000)}"

    conversations[conv_id] = {
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "category_slug": merchant.get("category_slug"),
        "trigger_id": trg_id,
        "history": [
            {
                "from": composed["send_as"],
                "msg": composed["body"],
            }
        ],
    }

    suppression_key = composed.get("suppression_key") or trg.get("suppression_key", "")
    sent_trigger_ids.add(trg_id)
    if suppression_key:
        sent_suppression_keys.add(suppression_key)

    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": composed["send_as"],
        "trigger_id": trg_id,
        "template_name": composed["template_name"],
        "template_params": composed["template_params"],
        "body": composed["body"],
        "cta": composed["cta"],
        "suppression_key": suppression_key,
        "rationale": composed["rationale"],
    }


@app.post("/v1/tick")
async def tick(body: TickBody) -> dict[str, Any]:
    now_dt = _parse_iso(body.now)
    candidates: list[tuple[int, str, dict, dict, dict, dict | None]] = []
    seen_merchants: set[str] = set()

    for trg_id in body.available_triggers:
        if trg_id in sent_trigger_ids:
            continue
        trg = contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg:
            continue

        sup_key = trg.get("suppression_key")
        if sup_key and sup_key in sent_suppression_keys:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            continue
        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        if not merchant:
            continue

        category_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
        category = contexts.get(("category", category_slug), {}).get("payload") if category_slug else None
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None

        urgency = int(trg.get("urgency", 1))
        candidates.append((urgency, trg_id, trg, merchant, category, customer))

    # Highest urgency first; at most 1 action per merchant per tick, max 20 total
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    for item in candidates:
        _, trg_id, trg, merchant, category, customer = item
        mid = trg.get("merchant_id")
        if mid in seen_merchants:
            continue
        seen_merchants.add(mid)
        selected.append((trg_id, trg, merchant, category, customer))
        if len(selected) >= 20:
            break

    if not selected:
        return {"actions": []}

    sem = asyncio.Semaphore(5)
    tasks = [
        _compose_for_trigger(trg_id, trg, merchant, category, customer, sem)
        for trg_id, trg, merchant, category, customer in selected
    ]
    results = await asyncio.gather(*tasks)
    actions = [r for r in results if r is not None]
    return {"actions": actions}


# ---------------------------------------------------------------------------
# Multi-turn Reply
# ---------------------------------------------------------------------------

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str | None = None
    turn_number: int = 1


@app.post("/v1/reply")
async def reply(body: ReplyBody) -> dict[str, Any]:
    conv = conversations.setdefault(
        body.conversation_id,
        {
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "category_slug": None,
            "trigger_id": None,
            "history": [],
        },
    )
    if body.merchant_id and not conv.get("merchant_id"):
        conv["merchant_id"] = body.merchant_id
    if body.customer_id and not conv.get("customer_id"):
        conv["customer_id"] = body.customer_id

    conv["history"].append({"from": body.from_role, "msg": body.message})

    mid = conv.get("merchant_id") or body.merchant_id
    cid = conv.get("customer_id") or body.customer_id
    trg_id = conv.get("trigger_id")

    merchant = contexts.get(("merchant", mid), {}).get("payload") if mid else None
    cat_slug = (merchant or {}).get("category_slug") or conv.get("category_slug")
    category = contexts.get(("category", cat_slug), {}).get("payload") if cat_slug else None
    customer = contexts.get(("customer", cid), {}).get("payload") if cid else None
    trigger = contexts.get(("trigger", trg_id), {}).get("payload") if trg_id else None

    prior_auto = merchant_auto_replies.get(mid or "", 0)
    result = await asyncio.wait_for(
        asyncio.to_thread(
            compose_reply,
            conv["history"],
            body.message,
            body.from_role,
            category,
            merchant,
            trigger,
            customer,
            body.turn_number,
            prior_auto,
        ),
        timeout=25.0,
    )
    if mid and conv["history"] and conv["history"][-1].get("is_auto_reply"):
        merchant_auto_replies[mid] = prior_auto + 1

    if result.get("action") == "send" and result.get("body"):
        conv["history"].append({"from": "vera", "msg": result["body"]})

    return result


# ---------------------------------------------------------------------------
# Teardown
# ---------------------------------------------------------------------------

@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    sent_trigger_ids.clear()
    merchant_auto_replies.clear()
    return {"status": "wiped", "at": _utc_now_iso()}
