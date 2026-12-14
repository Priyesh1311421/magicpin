"""4-Context Composition Engine & Multi-Turn Reply Handler for Vera."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

_CLIENT: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a cached Gemini API client."""
    global _CLIENT
    if _CLIENT is None:
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment/.env")
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def _call_gemini_with_retry(system_instruction: str, contents: str, max_retries: int = 3) -> str:
    """Call Gemini with short exponential backoff on transient 503/429 errors."""
    client = get_client()
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            msg = str(exc)
            is_transient = any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if not is_transient or attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (2 ** attempt))
    return ""


# ---------------------------------------------------------------------------
# Trigger-kind routing & compulsion guidance
# ---------------------------------------------------------------------------

TRIGGER_GUIDANCE: dict[str, dict[str, str]] = {
    "research_digest": {
        "levers": "specificity + curiosity + reciprocity",
        "framing": (
            "Lead with the exact digest item (title, source, trial_n/stats, actionable takeaway). "
            "Connect it to the merchant's own customer_aggregate or signals. "
            "Offer to pull the abstract or draft a shareable patient/customer WhatsApp."
        ),
        "cta_style": "open_ended",
    },
    "regulation_change": {
        "levers": "specificity + loss aversion (compliance deadline) + effort externalization",
        "framing": (
            "Lead with the exact regulation/circular source, deadline, and what changes operationally. "
            "Keep tone peer/advisory, not alarmist."
        ),
        "cta_style": "open_ended",
    },
    "cde_opportunity": {
        "levers": "specificity + reciprocity",
        "framing": "Share the exact event title, date/time, speaker/credits, and fee details from the digest.",
        "cta_style": "open_ended",
    },
    "perf_dip": {
        "levers": "loss aversion + social proof (peer_stats) + effort externalization",
        "framing": (
            "Cite the exact metric drop (delta_pct, window, vs_baseline) and compare with category peer_stats. "
            "Propose one concrete, ready-to-approve fix (e.g., GBP post or service@price offer)."
        ),
        "cta_style": "binary_yes_stop",
    },
    "seasonal_perf_dip": {
        "levers": "loss aversion + specificity + effort externalization",
        "framing": "Anchor on the seasonal pattern and current perf numbers; propose a quick action.",
        "cta_style": "binary_yes_stop",
    },
    "perf_spike": {
        "levers": "reciprocity + social proof + effort externalization",
        "framing": (
            "Celebrate the exact spike (views/calls/CTR delta) and suggest a 1-tap way to capture the momentum "
            "(e.g., pinning an active service@price offer or requesting reviews)."
        ),
        "cta_style": "binary_yes_stop",
    },
    "milestone_reached": {
        "levers": "social proof + reciprocity",
        "framing": "Acknowledge the exact milestone and suggest leveraging it on GBP/WhatsApp.",
        "cta_style": "open_ended",
    },
    "renewal_due": {
        "levers": "loss aversion + specificity + single binary CTA",
        "framing": (
            "State exact days_remaining, plan, and renewal_amount. Anchor on what they'd lose "
            "(views/calls/leads) if it lapses. Offer immediate renewal action."
        ),
        "cta_style": "binary_yes_stop",
    },
    "winback_eligible": {
        "levers": "loss aversion + specificity + effort externalization",
        "framing": "Cite days_since_expiry, perf_dip_pct, or lapsed_customers_added_since_expiry; offer frictionless restart.",
        "cta_style": "binary_yes_stop",
    },
    "gbp_unverified": {
        "levers": "loss aversion + effort externalization",
        "framing": "Explain that unverified GBP limits visibility/edits; offer step-by-step verification help.",
        "cta_style": "binary_yes_stop",
    },
    "competitor_opened": {
        "levers": "curiosity + loss aversion + local specificity",
        "framing": "Name the locality/distance and what's at stake; offer to sharpen their GBP/offer.",
        "cta_style": "open_ended",
    },
    "review_theme_emerged": {
        "levers": "specificity (occurrences + quote) + reciprocity",
        "framing": "Cite the exact review theme, occurrences_30d, and quote if present; suggest a concrete operational/GBP response.",
        "cta_style": "open_ended",
    },
    "curious_ask_due": {
        "levers": "asking the merchant + curiosity",
        "framing": "Ask one sharp, category-relevant question about what customers are asking for this week.",
        "cta_style": "open_ended",
    },
    "dormant_with_vera": {
        "levers": "reciprocity + curiosity + effort externalization",
        "framing": "Lead with one fresh, verifiable stat from their account or locality — no guilt-tripping.",
        "cta_style": "open_ended",
    },
    "festival_upcoming": {
        "levers": "timeliness + effort externalization + service@price offer",
        "framing": "Tie the upcoming festival/date to a concrete service@price offer from their catalog or category offer_catalog.",
        "cta_style": "binary_yes_stop",
    },
    "ipl_match_today": {
        "levers": "timeliness + local specificity + effort externalization",
        "framing": "Use the exact match, venue/city, and match_time_iso; propose a match-night combo/offer.",
        "cta_style": "binary_yes_stop",
    },
    "recall_due": {
        "levers": "warm personalization + concrete slot choice",
        "framing": (
            "Send as merchant_on_behalf. Greet customer by name, mention time since last_visit / service_due, "
            "include real active offer/price if relevant, and present the exact available_slots (e.g., Reply 1 or 2)."
        ),
        "cta_style": "slot_choice",
    },
    "appointment_tomorrow": {
        "levers": "clarity + low-friction confirmation",
        "framing": "Send as merchant_on_behalf. Confirm tomorrow's slot/time and ask for quick YES/reschedule.",
        "cta_style": "binary_yes_stop",
    },
    "customer_lapsed_soft": {
        "levers": "warmth + favourite service/dish + concrete offer",
        "framing": "Send as merchant_on_behalf. Reference their past visit/favourite service and share a specific reason to return.",
        "cta_style": "open_ended",
    },
    "customer_lapsed_hard": {
        "levers": "warmth + service@price winback",
        "framing": "Send as merchant_on_behalf. Gentle check-in referencing last visit + specific service@price offer.",
        "cta_style": "open_ended",
    },
    "chronic_refill_due": {
        "levers": "timeliness + convenience + binary CTA",
        "framing": "Send as merchant_on_behalf. Remind about refill due date and offer quick doorstep/pickup confirmation.",
        "cta_style": "binary_yes_stop",
    },
    "wedding_package_followup": {
        "levers": "warm personalization + timeline milestone",
        "framing": "Send as merchant_on_behalf. Reference trial date and days_to_wedding; invite for next prep step.",
        "cta_style": "open_ended",
    },
    "trial_followup": {
        "levers": "warmth + momentum",
        "framing": "Send as merchant_on_behalf. Follow up on recent trial visit with a concrete next step.",
        "cta_style": "open_ended",
    },
}


# ---------------------------------------------------------------------------
# Context extraction & grounding
# ---------------------------------------------------------------------------

def _find_digest_item(category: dict, trigger: dict) -> dict | None:
    payload = trigger.get("payload") or {}
    item_id = payload.get("top_item_id")
    digest = category.get("digest") or []
    if item_id:
        for item in digest:
            if item.get("id") == item_id:
                return item
    # Fallback: match by kind if relevant
    kind = trigger.get("kind", "")
    if kind == "regulation_change":
        for item in digest:
            if item.get("kind") == "compliance":
                return item
    if kind == "cde_opportunity":
        for item in digest:
            if item.get("kind") == "cde":
                return item
    return digest[0] if digest else None


def _build_grounding_packet(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None,
) -> dict[str, Any]:
    """Extract only verifiable facts from the 4 contexts for the LLM."""
    is_customer_facing = customer is not None or trigger.get("scope") == "customer"
    send_as = "merchant_on_behalf" if is_customer_facing else "vera"

    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    voice = category.get("voice") or {}

    matched_digest = _find_digest_item(category, trigger)

    packet: dict[str, Any] = {
        "send_as": send_as,
        "category": {
            "slug": category.get("slug"),
            "display_name": category.get("display_name"),
            "voice": voice,
            "peer_stats": {
                "avg_rating": peer.get("avg_rating"),
                "avg_review_count": peer.get("avg_review_count"),
                "avg_views_30d": peer.get("avg_views_30d"),
                "avg_calls_30d": peer.get("avg_calls_30d"),
                "avg_ctr": peer.get("avg_ctr"),
            },
            "offer_catalog_top": (category.get("offer_catalog") or [])[:5],
            "matched_digest_item": matched_digest,
            "seasonal_beats": (category.get("seasonal_beats") or [])[:2],
            "trend_signals": (category.get("trend_signals") or [])[:2],
        },
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "name": identity.get("name"),
            "owner_first_name": identity.get("owner_first_name"),
            "city": identity.get("city"),
            "locality": identity.get("locality"),
            "verified": identity.get("verified"),
            "languages": identity.get("languages", ["en"]),
            "subscription": merchant.get("subscription"),
            "performance": perf,
            "offers": merchant.get("offers") or [],
            "customer_aggregate": merchant.get("customer_aggregate"),
            "signals": merchant.get("signals") or [],
            "review_themes": merchant.get("review_themes") or [],
            "recent_conversation_history": (merchant.get("conversation_history") or [])[-4:],
        },
        "trigger": trigger,
    }

    if customer:
        packet["customer"] = customer

    return packet


# ---------------------------------------------------------------------------
# Validation & anti-pattern checks
# ---------------------------------------------------------------------------

_GENERIC_DISCOUNT_RE = re.compile(r"\b(?:flat\s*)?\d{1,2}\s*%\s*off\b", re.IGNORECASE)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:i hope you(?:'re| are) doing well|hope this message finds you|i am reaching out today)",
    re.IGNORECASE,
)


def _validate_composition(
    result: dict[str, Any],
    category: dict,
    merchant: dict,
    expected_send_as: str,
) -> list[str]:
    """Return a list of validation issues (empty if valid)."""
    issues: list[str] = []
    body = (result.get("body") or "").strip()
    if not body:
        issues.append("Empty message body.")
        return issues

    if result.get("send_as") != expected_send_as:
        issues.append(f"send_as must be '{expected_send_as}'.")

    # Taboo vocabulary check
    taboos = (category.get("voice") or {}).get("vocab_taboo") or []
    body_lower = body.lower()
    for taboo in taboos:
        clean_taboo = taboo.split("(")[0].strip().lower()
        if clean_taboo and clean_taboo in body_lower:
            issues.append(f"Used taboo phrase '{clean_taboo}' for category '{category.get('slug')}'.")

    # Generic % off when service_at_price exists
    has_service_price = any(
        o.get("type") == "service_at_price" or "@" in (o.get("title") or "")
        for o in (merchant.get("offers") or []) + (category.get("offer_catalog") or [])
    )
    if has_service_price and _GENERIC_DISCOUNT_RE.search(body):
        issues.append("Used generic '% off' instead of specific 'Service @ ₹Price' offer.")

    # Preamble check
    if _PREAMBLE_RE.search(body):
        issues.append("Included banned generic preamble ('I hope you're doing well...').")

    # Anti-repetition against recent conversation_history
    for turn in merchant.get("conversation_history") or []:
        if turn.get("from") == "vera" and (turn.get("body") or "").strip() == body:
            issues.append("Repeated a previous Vera message verbatim.")
            break

    return issues


def _default_template_params(merchant: dict, trigger: dict, customer: dict | None) -> list[str]:
    name = (
        (customer.get("identity") or {}).get("name")
        if customer
        else (merchant.get("identity") or {}).get("owner_first_name")
        or (merchant.get("identity") or {}).get("name")
        or "Partner"
    )
    return [str(name), str(trigger.get("kind", "update"))]


# ---------------------------------------------------------------------------
# Public compose() function
# ---------------------------------------------------------------------------

_COMPOSE_SYSTEM = """You are Vera, magicpin's AI merchant growth assistant in India.
Your job is to compose a single concise, high-engagement WhatsApp message from the 4-context JSON provided.

STRICT RULES:
1. ZERO HALLUCINATION: Use ONLY numbers, dates, citations, quotes, offers, slots, and names present in the JSON. Never invent a study, competitor, price, or metric.
2. SPECIFICITY WINS: Anchor on at least 1-2 verifiable facts from the JSON (e.g., exact views/calls/CTR, peer_stats benchmark, digest source citation, review quote, or service @ ₹price offer).
3. CATEGORY VOICE: Strictly obey category.voice (tone, register, vocab_allowed). NEVER use any word in category.voice.vocab_taboo.
4. OFFER FORMAT: Never write generic "X% off" if a specific "Service @ ₹Price" offer is available in merchant.offers or category.offer_catalog.
5. LANGUAGE MATCH:
   - If send_as == "vera": match merchant.languages (if "hi" is listed alongside "en", natural Hindi-English code-mix is great unless category tone is strictly formal clinical; if only "en", use crisp English).
   - If send_as == "merchant_on_behalf": match customer.identity.language_pref (e.g. "hi-en mix", "english", "te-en mix", "kn-en mix") and clearly attribute the business name in the first line.
6. SINGLE PRIMARY CTA AT THE END: The call-to-action MUST land in the last sentence. Use binary YES/STOP, slot choice (1/2), or one sharp open-ended question. Never include multiple competing CTAs.
7. CONCISE & NO PREAMBLE: WhatsApp-ready (2-5 sentences). No "I hope you're doing well". Do not re-introduce Vera if recent_conversation_history already has Vera messages.
8. OUTPUT JSON ONLY with keys:
   - "body": string (the WhatsApp message)
   - "cta": one of "binary_yes_stop", "open_ended", "slot_choice", "none"
   - "send_as": "vera" or "merchant_on_behalf"
   - "template_name": short snake_case WhatsApp template name (e.g. "vera_research_digest_v1")
   - "template_params": list of 2-3 short strings extracted from the message
   - "rationale": 1-2 concise sentences explaining which facts, voice rules, and compulsion levers were used.
"""


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None = None,
) -> dict[str, Any]:
    """Compose a WhatsApp message from the 4-context inputs.

    Returns dict with keys: body, cta, send_as, suppression_key, rationale,
    plus template_name and template_params for first-touch WhatsApp templates.
    """
    packet = _build_grounding_packet(category, merchant, trigger, customer)
    expected_send_as = packet["send_as"]
    kind = trigger.get("kind", "general")
    guidance = TRIGGER_GUIDANCE.get(
        kind,
        {
            "levers": "specificity + reciprocity + single CTA",
            "framing": "Lead with the specific trigger payload and relevant merchant/category data.",
            "cta_style": "open_ended",
        },
    )

    user_prompt = (
        f"Trigger kind: {kind}\n"
        f"Recommended compulsion levers: {guidance['levers']}\n"
        f"Framing guidance: {guidance['framing']}\n"
        f"Preferred CTA type: {guidance['cta_style']}\n\n"
        f"Grounded 4-Context JSON:\n{json.dumps(packet, ensure_ascii=False, indent=2)}"
    )

    last_issues: list[str] = []
    parsed: dict[str, Any] = {}

    for attempt in range(2):
        prompt = user_prompt
        if attempt == 1 and last_issues:
            prompt += (
                "\n\nPREVIOUS DRAFT FAILED VALIDATION. Fix these exact issues:\n- "
                + "\n- ".join(last_issues)
            )

        raw = _call_gemini_with_retry(_COMPOSE_SYSTEM, prompt)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"body": raw, "cta": guidance["cta_style"], "send_as": expected_send_as}

        parsed["send_as"] = expected_send_as
        last_issues = _validate_composition(parsed, category, merchant, expected_send_as)
        if not last_issues:
            break

    cta = parsed.get("cta", guidance["cta_style"])
    if cta not in {"binary_yes_stop", "open_ended", "slot_choice", "none"}:
        cta = guidance["cta_style"]

    return {
        "body": (parsed.get("body") or "").strip(),
        "cta": cta,
        "send_as": expected_send_as,
        "suppression_key": trigger.get("suppression_key", f"{kind}:{merchant.get('merchant_id', '')}"),
        "rationale": (parsed.get("rationale") or f"Composed for {kind} using grounded 4-context data.").strip(),
        "template_name": parsed.get("template_name") or f"vera_{kind}_v1",
        "template_params": parsed.get("template_params") or _default_template_params(merchant, trigger, customer),
    }


# ---------------------------------------------------------------------------
# Multi-turn reply handler
# ---------------------------------------------------------------------------

_AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"automated (?:assistant|reply|message|response)",
    r"currently (?:unavailable|away|busy|closed)",
    r"hamari team tak pahuncha",
    r"team will get back to you",
    r"we will get back to you",
    r"out of office",
    r"auto[- ]?reply",
    r"jaankari ke liye.*shukriya",
]
_AUTO_REPLY_RE = re.compile("|".join(_AUTO_REPLY_PATTERNS), re.IGNORECASE)

_HARD_STOP_RE = re.compile(
    r"^(?:stop|unsubscribe|no thanks|not interested|nahi chahiye|mat bhejo|band karo|don't message|leave me alone)\b",
    re.IGNORECASE,
)

_WAIT_RE = re.compile(
    r"\b(?:call later|later|busy right now|baad mein|sham ko|tomorrow|kal baat)\b",
    re.IGNORECASE,
)

_REPLY_SYSTEM = """You are Vera, magicpin's AI merchant assistant, continuing an active WhatsApp conversation.
Given the conversation history, the latest inbound message, and the grounded contexts:

CRITICAL RULES:
1. INTENT HANDOFF: If the merchant expresses positive intent ("yes", "let's do it", "go ahead", "I want to join", "kar do", "update kar do", "send it", "ok", "what's next"), IMMEDIATELY switch to ACTION mode. Begin with clear action confirmation ("Done —", "Confirming", "Here is", or "Next step:") and execute/deliver the concrete next step. NEVER ask another qualifying question!
2. AUTO-REPLY HANDLING: If this looks like a first WhatsApp Business auto-reply, try ONCE with a brief, direct message to reach the owner/manager. If they already auto-replied before, return action="end".
3. GRACEFUL EXIT: If the merchant says "not interested", "stop", or declines, return action="end".
4. HOSTILE / OFF-TOPIC: Stay calm, polite, and redirect back to their business/magicpin value in 1-2 sentences without arguing.
5. NO REPETITION: Never repeat a previous Vera message verbatim.
6. ZERO HALLUCINATION: Only cite numbers/offers/facts present in the context.

OUTPUT JSON ONLY with keys:
- "action": "send" | "wait" | "end"
- "body": string (required if action == "send", else "")
- "cta": "binary_yes_stop" | "open_ended" | "slot_choice" | "none"
- "wait_seconds": integer (only if action == "wait", e.g. 1800)
- "rationale": 1-2 sentences explaining your decision.
"""


def _is_auto_reply(message: str, history: list[dict[str, Any]]) -> bool:
    msg_clean = message.strip().lower()
    if _AUTO_REPLY_RE.search(msg_clean):
        return True
    # Verbatim repeat of a previous inbound message
    prev_inbound = [
        (t.get("msg") or "").strip().lower()
        for t in history
        if t.get("from") in {"merchant", "customer"}
    ]
    # Exclude the current message if already appended
    if len(prev_inbound) >= 2 and prev_inbound.count(msg_clean) >= 2:
        return True
    return False


def compose_reply(
    history: list[dict[str, Any]],
    inbound_message: str,
    from_role: str,
    category: dict | None,
    merchant: dict | None,
    trigger: dict | None,
    customer: dict | None = None,
    turn_number: int = 1,
    merchant_auto_reply_count: int = 0,
) -> dict[str, Any]:
    """Generate the next turn response for /v1/reply."""
    msg_stripped = inbound_message.strip()

    # 1. Hard opt-out / not interested
    if _HARD_STOP_RE.search(msg_stripped):
        return {
            "action": "end",
            "rationale": "Merchant/customer explicitly opted out or declined; exiting gracefully.",
        }

    # 2. Auto-reply detection
    prior_auto_replies = max(
        merchant_auto_reply_count,
        sum(
            1 for t in history[:-1] if t.get("from") in {"merchant", "customer"} and t.get("is_auto_reply")
        ),
    )
    if _is_auto_reply(msg_stripped, history):
        if history and history[-1].get("from") in {"merchant", "customer"}:
            history[-1]["is_auto_reply"] = True
        if prior_auto_replies >= 1 or turn_number >= 3:
            return {
                "action": "end",
                "rationale": "Repeated WhatsApp Business auto-reply detected; exiting gracefully without wasting turns.",
            }

    # 3. Explicit wait / busy signal (only if not asking a question)
    if _WAIT_RE.search(msg_stripped) and "?" not in msg_stripped and len(msg_stripped.split()) <= 8:
        return {
            "action": "wait",
            "wait_seconds": 1800,
            "rationale": "Merchant asked to follow up later; backing off 30 minutes.",
        }

    # 4. LLM-composed reply grounded in contexts + history
    packet = {
        "from_role": from_role,
        "inbound_message": msg_stripped,
        "conversation_history": history[-8:],
        "category": {
            "slug": (category or {}).get("slug"),
            "voice": (category or {}).get("voice"),
            "offer_catalog": ((category or {}).get("offer_catalog") or [])[:4],
            "digest": ((category or {}).get("digest") or [])[:2],
        },
        "merchant": {
            "name": ((merchant or {}).get("identity") or {}).get("name"),
            "owner_first_name": ((merchant or {}).get("identity") or {}).get("owner_first_name"),
            "languages": ((merchant or {}).get("identity") or {}).get("languages", ["en"]),
            "performance": (merchant or {}).get("performance"),
            "offers": (merchant or {}).get("offers") or [],
        },
        "trigger": trigger,
        "customer": customer,
    }

    bot_prev_bodies = {
        (t.get("msg") or "").strip()
        for t in history
        if t.get("from") in {"vera", "bot", "merchant_on_behalf"}
    }

    prompt = f"Conversation & Context JSON:\n{json.dumps(packet, ensure_ascii=False, indent=2)}"
    parsed: dict[str, Any] = {}
    for attempt in range(2):
        cur_prompt = prompt
        if attempt == 1:
            cur_prompt += "\n\nCRITICAL: Do NOT repeat any previous bot message verbatim and ensure body is non-empty for action='send'."
        raw = _call_gemini_with_retry(_REPLY_SYSTEM, cur_prompt)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"action": "send", "body": raw, "cta": "open_ended", "rationale": "LLM reply"}

        act = parsed.get("action", "send")
        body = (parsed.get("body") or "").strip()
        if act in {"wait", "end"}:
            break
        if act == "send" and body and body not in bot_prev_bodies:
            break

    action = parsed.get("action", "send")
    if action == "end":
        return {"action": "end", "rationale": parsed.get("rationale") or "Conversation concluded."}
    if action == "wait":
        return {
            "action": "wait",
            "wait_seconds": int(parsed.get("wait_seconds") or 1800),
            "rationale": parsed.get("rationale") or "Backing off as requested.",
        }

    body = (parsed.get("body") or "").strip()
    if not body:
        return {"action": "end", "rationale": "No further message needed; ending gracefully."}

    return {
        "action": "send",
        "body": body,
        "cta": parsed.get("cta") or "open_ended",
        "rationale": parsed.get("rationale") or "Advanced conversation based on merchant reply.",
    }
