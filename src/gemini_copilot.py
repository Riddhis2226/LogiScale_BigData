"""Grounded AI Operations Advisor & Structured Executive Brief Generator.

Uses read-only analytical tool functions bound to `AppwriteGoldStore`, automatic
retry (with jitter) on transient 429/5xx and network errors, optional fallback
model routing, and a deterministic telemetry fallback so Executive Briefs never
fail during demos. Keeps internal SDK details in logs rather than user-facing UI.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from src.appwrite_store import ROUTE_SORT_KEYS, AppwriteGoldStore

logger = logging.getLogger(__name__)

T = TypeVar("T")

TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
MAX_HISTORY_MESSAGES = 8
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SEC = 45.0
DEFAULT_THINKING_LEVEL = "low"


def _transport_error_types() -> tuple[type[BaseException], ...]:
    """Network/timeout error classes, discovered at import time."""
    found: list[type[BaseException]] = [ConnectionError, TimeoutError]
    for module_name, attrs in (
        ("httpx", ("TransportError",)),
        ("httpx2", ("TransportError",)),
        ("requests.exceptions", ("ConnectionError", "Timeout")),
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        found.extend(c for a in attrs if isinstance(c := getattr(module, a, None), type))
    return tuple(dict.fromkeys(found))


TRANSPORT_ERRORS = _transport_error_types()

SYSTEM_INSTRUCTION = (
    "You are the LogiScale Supply Chain Operations Advisor. "
    "You advise Supply Chain Directors using ONLY verified figures returned by your tools "
    "(live shipment KPIs, regional comparisons, route detention costs, carrier and weather risk, "
    "warehouse stockout alerts, and 14-day demand forecasts). "
    "Never invent numbers, warehouse IDs, or route IDs. If a tool returns an error or no rows, "
    "say so plainly instead of guessing. All currency is USD. Be concise, quantitative, and actionable."
)


class ExecutiveBriefContent(BaseModel):
    """Schema for the four sections of the daily disruption brief."""

    headline: str = Field(description="One-sentence executive status headline with key KPIs.")
    top_delay_risks: list[str] = Field(description="3 concise bullets on worst routes and delay drivers.")
    inventory_actions: list[str] = Field(description="3 concise bullets on warehouses at stockout risk.")
    cost_saving_playbooks: list[str] = Field(description="3 concrete actions to cut detention costs and lift OTIF.")


class ExecutiveBrief(ExecutiveBriefContent):
    """Structured daily brief plus provenance, so the UI can say how it was produced."""

    generated_by: Literal["ai", "telemetry"] = "ai"


def _is_transient(exc: Exception) -> bool:
    """True for errors worth retrying: rate limits, 5xx, timeouts, and network blips."""
    if isinstance(exc, APIError):
        return getattr(exc, "code", None) in TRANSIENT_CODES
    return isinstance(exc, TRANSPORT_ERRORS)


def _call_with_retry(fn: Callable[[], T], max_attempts: int = 3) -> T:
    """Retry transient API/network errors with short exponential backoff plus jitter."""
    delay_sec = 1.2
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except (APIError, *TRANSPORT_ERRORS) as exc:
            if _is_transient(exc) and attempt < max_attempts:
                time.sleep(delay_sec + random.uniform(0.0, 0.4))
                delay_sec *= 2.0
                continue
            raise
    msg = "Unreachable retry state."
    raise RuntimeError(msg)


def _describe_user_error(exc: Exception) -> str:
    """Return a clean, user-friendly error message without exposing internal vendor/env names."""
    code = getattr(exc, "code", None)
    hint = {
        400: "The request parameters could not be processed.",
        401: "The advisor credentials were not accepted.",
        403: "Access to the AI advisor service was denied.",
        404: "The configured AI model is unavailable.",
    }.get(code, "Please verify the AI advisor configuration and try again.")
    return f"The AI Operations Advisor could not complete the request right now (code {code}). {hint}"


def _to_contents(history: Sequence[Mapping[str, str]] | None) -> list[types.Content]:
    """Convert dashboard chat messages into SDK chat history (user-first, last N turns)."""
    turns = [
        (("model" if m.get("role") == "assistant" else "user"), str(m.get("content", "")).strip())
        for m in (history or [])
        if str(m.get("content", "")).strip()
    ][-MAX_HISTORY_MESSAGES:]
    while turns and turns[0][0] != "user":
        turns.pop(0)
    return [types.Content(role=role, parts=[types.Part(text=text)]) for role, text in turns]


class GeminiSupplyChainCopilot:
    """Tool-calling operations advisor + structured executive brief generator."""

    def __init__(self, store: AppwriteGoldStore) -> None:
        load_dotenv()
        self.store = store
        self.model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
        self._models: list[str] = [self.model]
        if fallback_model and fallback_model != self.model:
            self._models.append(fallback_model)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        try:
            timeout_sec = float(os.getenv("GEMINI_TIMEOUT_SEC", str(DEFAULT_TIMEOUT_SEC)))
        except ValueError:
            timeout_sec = DEFAULT_TIMEOUT_SEC
        self.client = (
            genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)))
            if api_key and not api_key.startswith("your_")
            else None
        )
        self._tools = self._build_tools()

    def _thinking_config(self, model_name: str) -> types.ThinkingConfig | None:
        """Thinking level for the tool-calling advisor (3.x models only)."""
        level = os.getenv("GEMINI_THINKING_LEVEL", DEFAULT_THINKING_LEVEL).strip().upper()
        if not level or not model_name.startswith("gemini-3"):
            return None
        if level not in {"MINIMAL", "LOW", "MEDIUM", "HIGH"}:
            logger.warning("Ignoring unknown GEMINI_THINKING_LEVEL=%r", level)
            return None
        return types.ThinkingConfig(thinking_level=level)

    @property
    def is_configured(self) -> bool:
        """Return True if an API key is available."""
        return self.client is not None

    def _build_tools(self) -> list[Callable[..., dict[str, Any]]]:
        """Read-only tool functions exposed to the advisor (built once at init)."""
        store = self.store
        sort_options = ", ".join(ROUTE_SORT_KEYS)

        def get_executive_snapshot(target_region: str = "ALL") -> dict[str, Any]:
            """Get OTIF %, avg/p90/p99 delay, detention cost, GPS anomalies, and stockout counts.

            Args:
                target_region: 'ALL' or one region name (North, South, East, West, Central).
            """
            try:
                return store.get_executive_snapshot(region=target_region)
            except ValueError as exc:
                return {"error": str(exc)}

        def get_regional_summary() -> dict[str, Any]:
            """Compare all operating regions side-by-side on shipments, OTIF %, delay, detention cost, and stockouts."""
            return {"regions": store.get_regional_summary()}

        def get_worst_routes(
            target_region: str = "ALL", top_n: int = 5, sort_by: str = "avg_delay_min"
        ) -> dict[str, Any]:
            """Get the worst routes with OTIF %, avg/p90 delay, and detention cost.

            Args:
                target_region: 'ALL' or one region name (North, South, East, West, Central).
                top_n: How many routes to return (1-10).
                sort_by: Ranking metric: avg_delay_min, p90_delay_min, detention_cost_usd, or otif_pct.
            """
            try:
                rows = store.get_worst_routes(
                    region=target_region, top_n=min(max(top_n, 1), 10), sort_by=sort_by
                )
            except ValueError as exc:
                return {"error": str(exc), "sort_options": sort_options}
            return {"sorted_by": sort_by, "routes": rows}

        def get_stockout_alerts(
            target_region: str = "ALL", top_n: int = 8, only_at_risk: bool = False
        ) -> dict[str, Any]:
            """Get warehouses at stockout risk first, then lowest days of cover, with reorder points.

            Args:
                target_region: 'ALL' or one region name (North, South, East, West, Central).
                top_n: How many warehouses to return (1-15).
                only_at_risk: If true, return only warehouses below their reorder point.
            """
            try:
                rows = store.get_stockout_alerts(
                    region=target_region, top_n=min(max(top_n, 1), 15), only_at_risk=only_at_risk
                )
            except ValueError as exc:
                return {"error": str(exc)}
            return {"warehouses": rows}

        def get_carrier_and_weather_risk(target_region: str = "ALL") -> dict[str, Any]:
            """Get flagged high-risk shipment counts, predicted delays, and detention costs by carrier and weather.

            Args:
                target_region: 'ALL' or one region name (North, South, East, West, Central).
            """
            try:
                return store.get_carrier_and_weather_risk(region=target_region)
            except ValueError as exc:
                return {"error": str(exc)}

        def get_warehouse_forecast(warehouse_id: str) -> dict[str, Any]:
            """Get the 14-day demand forecast, peak day, and current stock status for one warehouse.

            Args:
                warehouse_id: Warehouse identifier such as 'WH-001'.
            """
            try:
                return store.get_warehouse_forecast(warehouse_id=warehouse_id)
            except ValueError as exc:
                return {"error": str(exc)}

        def get_model_performance() -> dict[str, Any]:
            """Get distributed speedup, delay risk accuracy, and demand forecast accuracy."""
            return store.get_model_performance()

        return [
            get_executive_snapshot,
            get_regional_summary,
            get_worst_routes,
            get_stockout_alerts,
            get_carrier_and_weather_risk,
            get_warehouse_forecast,
            get_model_performance,
        ]

    def _fallback_brief(self, region: str) -> ExecutiveBrief:
        """Build a 100% data-grounded brief directly from live store metrics if AI is unavailable."""
        snap = self.store.get_executive_snapshot(region=region)
        worst = self.store.get_worst_routes(region=region, top_n=3, sort_by="detention_cost_usd")
        alerts = self.store.get_stockout_alerts(region=region, top_n=3)
        perf = self.store.get_model_performance()

        scope = "All Regions" if region == "ALL" else f"{region} Region"
        headline = (
            f"{scope} Network Status: {snap['total_shipments']:,} shipments monitored at "
            f"{snap['otif_pct']:.2f}% OTIF (P90 delay {snap['p90_delay_min']:.1f} min) with "
            f"${snap['total_detention_usd'] / 1e6:.2f}M detention exposure and "
            f"{snap['warehouses_at_stockout_risk']} of {snap['warehouses_total']} hubs below reorder point."
        )

        delay_bullets = [
            (
                f"Route {r['route_id']} ({r['region']}): {r['otif_pct']:.2f}% OTIF, "
                f"P90 delay {r['p90_delay_min']:.1f} min, and ${r['detention_cost_usd']:,.0f} detention cost."
            )
            for r in worst
        ]
        inv_bullets = [
            (
                f"Warehouse {w['warehouse_id']} ({w['region']}): {w['days_of_cover']:.1f} days cover "
                f"({w['on_hand_units']:,.0f} on-hand vs. {w['reorder_point']:,.0f} reorder point, "
                f"{'BELOW' if w['stockout_risk'] else 'above'} threshold)."
            )
            for w in alerts
        ]

        dl_models = perf.get("dl_demand_forecast", {}).get("models", {})
        lgbm_wmape = dl_models.get("LightGBM", {}).get("wmape_pct", "-")
        sma_wmape = dl_models.get("SMA_7D", {}).get("wmape_pct", "-")
        at_risk = snap["warehouses_at_stockout_risk"]
        replenish = (
            f"Trigger immediate replenishment for the {at_risk} hubs below reorder point, "
            f"starting with {alerts[0]['warehouse_id']} ({alerts[0]['days_of_cover']:.1f} days cover)."
            if at_risk > 0 and alerts
            else "Maintain current safety stock buffers across all active hubs."
        )
        playbooks = [
            (
                "Re-slot dock appointments and carrier capacity on the top "
                f"{len(worst)} highest-cost routes ({', '.join(r['route_id'] for r in worst)}) "
                "to cut detention exposure."
            ),
            replenish,
            (
                f"Use the ML Demand Model ({lgbm_wmape}% WMAPE vs. {sma_wmape}% 7-day baseline) "
                "for weekly replenishment orders and pre-position stock ahead of weather disruptions."
            ),
        ]
        return ExecutiveBrief(
            headline=headline,
            top_delay_risks=delay_bullets,
            inventory_actions=inv_bullets,
            cost_saving_playbooks=playbooks,
            generated_by="telemetry",
        )

    def ask(
        self,
        question: str,
        region: str = "ALL",
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> str:
        """Answer a natural-language supply chain question via live tool calling."""
        client = self.client
        if client is None:
            return "The AI Operations Advisor is currently offline. Configure advisor credentials and restart."

        prompt = f"[Active Dashboard Region Filter: {region}]\nDirector question: {question}"
        last_exc: Exception | None = None

        for model_name in self._models:

            def _run(target_model: str = model_name) -> str:
                chat = client.chats.create(
                    model=target_model,
                    history=_to_contents(history),
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        tools=self._tools,
                        thinking_config=self._thinking_config(target_model),
                    ),
                )
                response = chat.send_message(prompt)
                return (response.text or "").strip() or (
                    "The advisor returned an empty response. Try rephrasing the question."
                )

            try:
                return _call_with_retry(_run)
            except (APIError, *TRANSPORT_ERRORS) as exc:
                last_exc = exc
                if not _is_transient(exc):
                    logger.warning("Advisor request failed with non-transient error: %s", exc)
                    return _describe_user_error(exc)
                logger.warning("Model %s unavailable after retries (%s).", model_name, exc)

        logger.warning("All configured models unavailable (%s); serving telemetry summary.", last_exc)
        brief = self._fallback_brief(region=region)
        return (
            "**Live Telemetry Summary** *(AI engine experiencing temporary high demand)*\n\n"
            f"{brief.headline}\n\n"
            "**Highest-Cost Delayed Routes:**\n"
            + "\n".join(f"- {item}" for item in brief.top_delay_risks)
            + "\n\n**Urgent Inventory Watch:**\n"
            + "\n".join(f"- {item}" for item in brief.inventory_actions)
        )

    def generate_executive_brief(self, region: str = "ALL") -> ExecutiveBrief:
        """Generate a Pydantic-validated executive disruption brief with telemetry fallback."""
        client = self.client
        if client is None:
            return self._fallback_brief(region=region)

        context_payload: dict[str, Any] = {
            "snapshot": self.store.get_executive_snapshot(region=region),
            "worst_routes": self.store.get_worst_routes(region=region, top_n=5),
            "worst_routes_by_detention_cost": self.store.get_worst_routes(
                region=region, top_n=5, sort_by="detention_cost_usd"
            ),
            "stockout_alerts": self.store.get_stockout_alerts(region=region, top_n=6),
            "carrier_weather_risk": self.store.get_carrier_and_weather_risk(region=region),
            "model_performance": self.store.get_model_performance(),
        }
        if region == "ALL":
            context_payload["regional_summary"] = self.store.get_regional_summary()

        prompt = (
            "Generate a concise Supply Chain Directors disruption brief strictly from this "
            f"verified JSON telemetry:\n{json.dumps(context_payload, indent=2, default=str)}"
        )

        for model_name in self._models:

            def _run(target_model: str = model_name) -> ExecutiveBrief:
                response = client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=ExecutiveBriefContent,
                    ),
                )
                content = ExecutiveBriefContent.model_validate_json(response.text or "{}")
                if not (
                    content.top_delay_risks
                    and content.inventory_actions
                    and content.cost_saving_playbooks
                ):
                    msg = "Advisor returned an incomplete brief."
                    raise ValueError(msg)
                return ExecutiveBrief(**content.model_dump(), generated_by="ai")

            try:
                return _call_with_retry(_run)
            except (APIError, *TRANSPORT_ERRORS, ValueError) as exc:
                logger.warning("Brief generation failed on %s (%s).", model_name, exc)

        return self._fallback_brief(region=region)