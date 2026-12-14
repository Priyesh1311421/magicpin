# Vera Merchant AI Assistant (`Vera-Next`)

## Approach
We implemented the 4-context composition framework (`CategoryContext`, `MerchantContext`, `TriggerContext`, `CustomerContext`) across [composer.py], [bot.py], and [conversation_handlers.py], powered by Gemini (`gemini-3.5-flash-lite` at `temperature=0.0` for deterministic, low-latency composition).

- **Grounded Fact Extraction**: Before calling the LLM, `_build_grounding_packet()` extracts only verifiable facts from the 4 contexts—matching `trigger.payload.top_item_id` to `category.digest`, pairing merchant KPIs with `category.peer_stats`, surfacing `Service @ ₹Price` offers, and preserving customer relationship/slot preferences.
- **Trigger-Kind Routing & Compulsion Levers**: `TRIGGER_GUIDANCE` maps 23+ trigger kinds (e.g., `research_digest`, `regulation_change`, `perf_dip`, `recall_due`, `ipl_match_today`) to tailored framing, compulsion levers (specificity, loss aversion, social proof, effort externalization, curiosity, reciprocity), and CTA formats (`binary_yes_stop`, `open_ended`, `slot_choice`).
- **Post-LLM Validation**: `_validate_composition()` checks `send_as`, category `vocab_taboo` compliance, generic `% off` avoidance when `Service @ ₹Price` offers exist, banned preambles, and anti-repetition against `conversation_history`, retrying once with targeted feedback on failure.
- **Stateful 5-Endpoint Server & Multi-Turn Handling**: `bot.py` exposes `/v1/context` (idempotent by `(scope, context_id, version)` with `409` on stale versions), `/v1/tick` (priority-ordered by `urgency`, deduplicated by `trigger_id` and `suppression_key`, concurrent composition under the 30s budget), `/v1/reply`, `/v1/healthz`, `/v1/metadata`, and `/v1/teardown`. Multi-turn handling detects WhatsApp Business auto-replies across turns, switches immediately to action mode on explicit merchant commitment, and exits gracefully on opt-out/hostile replies.

## Tradeoffs
- **Latency vs. Model Size**: Chose `gemini-3.5-flash-lite` over larger reasoning models so concurrent `/v1/tick` batches and `/v1/reply` turns consistently finish well below the 30s judge timeout.
- **In-Memory State**: Contexts and conversation histories are stored in-memory for zero-latency reads and clean `/v1/teardown` resets; production deployment would back these with Redis/SQLite.
- **One Action per Merchant per Tick**: `/v1/tick` caps at 1 action per merchant per tick (prioritized by `urgency`) to prevent message fatigue.

## What Additional Context Would Help Most
1. **Live slot/inventory availability** for all verticals (not just `recall_due` triggers) so Vera can propose concrete booking times in any customer-facing or capacity-optimization flow.
2. **Per-merchant historical CTA conversion rates** (binary YES/STOP vs. open-ended vs. Hindi-English code-mix) to personalize compulsion levers per merchant.
3. **Structured WhatsApp template registry** mapping `trigger.kind` directly to pre-approved Kaleyra/Meta template IDs and parameter slots.
