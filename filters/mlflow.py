"""
title: MLflow Filter Pipeline
description: A filter pipeline that uses MLflow for tracing multi-turn chat sessions, reasoning, and API calls.
"""

from typing import Any, Dict, List, Optional, Tuple
import json
from loguru import logger
from opentelemetry import metrics
import os
import re
import time
import uuid

from open_webui.utils.misc import get_last_assistant_message, get_last_user_message
from pydantic import BaseModel
import mlflow
from mlflow.entities import SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

meter = metrics.get_meter("openwebui.custom.accounting")

errors_total_metric = meter.create_counter(
    name="osc.k8.mlflow.errors.total",
    description="Tracks number of errors that have occurred",
    unit="1",
)


SESSION_HEADERS = (
    "x-opencode-session",
    "x-session-id",
    "x-conversation-id",
    "session-id",
    "conversation-id",
)

REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")

DETAILS_REASONING_RE = re.compile(
    r'<details\b[^>]*\btype=["\']reasoning["\'][^>]*>(.*?)</details>',
    re.DOTALL | re.IGNORECASE,
)
DETAILS_DURATION_RE = re.compile(
    r'<details\b[^>]*\btype=["\']reasoning["\'][^>]*\bduration=["\']?([\d.]+)["\']?',
    re.IGNORECASE,
)
SUMMARY_TAG_RE = re.compile(
    r"<summary\b[^>]*>.*?</summary>",
    re.DOTALL | re.IGNORECASE,
)
INLINE_REASONING_TAG_RES = (
    re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", re.DOTALL),
    re.compile(r"◁think▷(.*?)◁/think▷", re.DOTALL),
)


def extract_text_content(content: Any) -> str:
    """Normalize string or multipart OpenAI message content into plain text."""
    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if text:
                    parts.append(str(text))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _extract_reasoning_from_obj(obj: Any) -> str:
    """Extract structured reasoning text from a message, delta, or multipart content list."""
    if not isinstance(obj, dict):
        return ""

    parts: List[str] = []
    for field in REASONING_FIELDS:
        val = obj.get(field)
        if isinstance(val, str) and val:
            parts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item:
                    parts.append(item)
                elif isinstance(item, dict):
                    text = (
                        item.get("text")
                        or item.get("thinking")
                        or item.get("reasoning")
                        or item.get("summary")
                    )
                    if text:
                        parts.append(str(text))

    content = obj.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").lower()
            if item_type in ("thinking", "reasoning", "reasoning_content"):
                text = (
                    item.get("thinking")
                    or item.get("reasoning")
                    or item.get("text")
                    or item.get("content")
                )
                if text:
                    parts.append(str(text))

    return "".join(parts)


def _clean_details_reasoning(inner_html: str) -> str:
    """Strip Open WebUI <summary> tag and Markdown '>' blockquote prefixes."""
    body = SUMMARY_TAG_RE.sub("", inner_html).strip()
    lines = [re.sub(r"^>\s?", "", line) for line in body.splitlines()]
    return "\n".join(lines).strip()


def split_reasoning_and_content(text: str) -> Tuple[str, str, Optional[float]]:
    """
    Separate Open WebUI <details type="reasoning"> or inline <think>-style tags
    from the assistant's final response text.

    Returns (reasoning_text, cleaned_response_text, details_duration_ms).
    """
    if not text:
        return "", "", None

    reasoning_blocks: List[str] = []
    details_duration_ms: Optional[float] = None

    dur_match = DETAILS_DURATION_RE.search(text)
    if dur_match:
        details_duration_ms = round(float(dur_match.group(1)) * 1000, 2)

    def _collect_details(match: re.Match) -> str:
        cleaned = _clean_details_reasoning(match.group(1))
        if cleaned:
            reasoning_blocks.append(cleaned)
        return ""

    cleaned_text = DETAILS_REASONING_RE.sub(_collect_details, text)

    for pattern in INLINE_REASONING_TAG_RES:

        def _collect_tag(match: re.Match) -> str:
            block = match.group(1).strip()
            if block:
                reasoning_blocks.append(block)
            return ""

        cleaned_text = pattern.sub(_collect_tag, cleaned_text)

    return (
        "\n\n".join(reasoning_blocks).strip(),
        cleaned_text.strip(),
        details_duration_ms,
    )


def extract_structured_reasoning(
    messages: List[dict],
    body: dict,
    start_idx: Optional[int] = None,
) -> str:
    """Extract structured reasoning fields generated during the current turn."""
    parts: List[str] = []
    slice_msgs = (
        messages[start_idx:]
        if start_idx is not None and 0 <= start_idx <= len(messages)
        else [get_last_assistant_message_obj(messages)]
    )
    for msg in slice_msgs:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            r = _extract_reasoning_from_obj(msg).strip()
            if r:
                parts.append(r)

    if not parts:
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            r = _extract_reasoning_from_obj(choices[0].get("message") or {}).strip()
            if r:
                parts.append(r)

    return "\n\n".join(parts).strip()


def extract_reasoning_tokens(usage_info: dict) -> Optional[int]:
    """Extract reasoning token count from OpenAI/vLLM/OpenRouter usage dicts."""
    if not isinstance(usage_info, dict):
        return None
    direct = usage_info.get("reasoning_tokens")
    if direct is not None:
        return int(direct)
    for details_key in ("completion_tokens_details", "output_tokens_details"):
        details = usage_info.get(details_key)
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return int(details["reasoning_tokens"])
    return None


def extract_latest_user_input(text: Optional[str]) -> str:
    if not text:
        return ""
    if not isinstance(text, str):
        text = extract_text_content(text)
    match = re.search(r"<chat_history>(.*?)</chat_history>", text, re.DOTALL)
    if match:
        history = match.group(1)
        user_messages = re.findall(
            r"USER:\s*(.*?)(?=\s*ASSISTANT:|\s*USER:|\Z)", history, re.DOTALL
        )
        if user_messages:
            return user_messages[-1].strip()
    return text


def get_last_assistant_message_obj(messages: List[dict]) -> dict:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message
    return {}


def is_title_generation(body: dict, meta: dict) -> bool:
    """Detect client-side (i.e. OpenCode) title generation requests, which should not be sent to MLFlow."""
    task = str(
        meta.get("task") or (body.get("metadata") or {}).get("task") or ""
    ).lower()
    if task == "title_generation":
        return True

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        text = extract_text_content(msg.get("content")).lower()
        if role == "system" and "title generator" in text:
            return True
        if role == "user" and (
            "generate a concise, 3-5 word title" in text
            or ("### task:" in text and "title" in text and "<chat_history>" in text)
            or (
                "here is the first message of the conversation" in text
                and "reply with only the title" in text
            )
        ):
            return True
    return False


def extract_trailing_tool_exchanges(messages: List[dict]) -> List[dict]:
    """Pair trailing role='tool' results with their matching assistant tool_calls."""
    trailing_tools = []
    idx = len(messages) - 1
    while (
        idx >= 0
        and isinstance(messages[idx], dict)
        and messages[idx].get("role") == "tool"
    ):
        trailing_tools.append(messages[idx])
        idx -= 1

    if not trailing_tools:
        return []

    trailing_tools.reverse()

    call_lookup: Dict[str, dict] = {}
    if (
        idx >= 0
        and isinstance(messages[idx], dict)
        and messages[idx].get("role") == "assistant"
    ):
        for tc in messages[idx].get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = (
                    json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                )
            except (json.JSONDecodeError, TypeError):
                parsed_args = {"raw_arguments": raw_args}

            if not isinstance(parsed_args, dict):
                parsed_args = {"input": parsed_args}

            if tc_id:
                call_lookup[tc_id] = {
                    "name": fn.get("name") or tc.get("name") or "unknown_tool",
                    "arguments": parsed_args,
                }

    exchanges = []
    for msg in trailing_tools:
        tc_id = msg.get("tool_call_id")
        call_info = call_lookup.get(tc_id, {})
        exchanges.append(
            {
                "tool_call_id": tc_id,
                "name": call_info.get("name") or msg.get("name") or "unknown_tool",
                "arguments": call_info.get("arguments", {}),
                "output": extract_text_content(msg.get("content")),
            }
        )
    return exchanges


def extract_tool_calls(
    messages: List[dict],
    body: dict,
    start_idx: Optional[int] = None,
) -> List[Any]:
    """Extract structured tool_calls generated during the current turn."""
    tool_calls: List[Any] = []
    slice_msgs = (
        messages[start_idx:]
        if start_idx is not None and 0 <= start_idx <= len(messages)
        else [get_last_assistant_message_obj(messages)]
    )
    for msg in slice_msgs:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                tool_calls.extend(tcs)

    if not tool_calls:
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            tcs = (choices[0].get("message") or {}).get("tool_calls")
            if isinstance(tcs, list):
                tool_calls.extend(tcs)

    return tool_calls


def _extract_tool_name(tool_call: Any) -> Optional[str]:
    if not isinstance(tool_call, dict):
        return None
    fn = tool_call.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])
    if tool_call.get("name"):
        return str(tool_call["name"])
    return None


def _accumulate_streamed_tool_calls(
    accumulator: Dict[int, dict], delta_tool_calls: List[Any]
) -> None:
    """Merge OpenAI streaming delta.tool_calls chunks by index."""
    for tc in delta_tool_calls:
        if not isinstance(tc, dict):
            continue
        idx = tc.get("index", 0)
        entry = accumulator.setdefault(
            idx,
            {
                "id": "",
                "type": tc.get("type") or "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc.get("id"):
            entry["id"] = tc["id"]
        if tc.get("type"):
            entry["type"] = tc["type"]
        fn = tc.get("function")
        if isinstance(fn, dict):
            if fn.get("name"):
                entry["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                entry["function"]["arguments"] += str(fn["arguments"])


class Filter:
    class Valves(BaseModel):
        pipelines: List[str] = []
        priority: int = 0
        mlflow_tracking_uri: str = os.getenv(
            "MLFLOW_TRACKING_URI", "http://mlflow.mlflow.svc.cluster.local:80"
        )
        mlflow_experiment_name: str = os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "openwebui-tracking"
        )
        log_reasoning_span: bool = True
        debug: bool = os.getenv("DEBUG_MODE", "false").lower() == "true"

    def __init__(self):
        self.type = "filter"
        self.name = "MLflow Filter"
        self.token_path = "/var/run/secrets/mlflow/token"
        self.valves = self.Valves()

        self.pending_inlets: dict = {}
        self._mlflow_config: Optional[tuple] = None
        self.logger = logger
        self.error_tag = "mlflow-error"

    def _ensure_mlflow_configured(self):
        config = (
            self.valves.mlflow_tracking_uri,
            self.valves.mlflow_experiment_name,
        )
        with open(self.token_path, "r") as f:
            os.environ["MLFLOW_TRACKING_TOKEN"] = f.read().strip()
        if self._mlflow_config == config:
            return

        mlflow.set_tracking_uri(self.valves.mlflow_tracking_uri)
        mlflow.set_experiment(self.valves.mlflow_experiment_name)
        self._mlflow_config = config
        self.logger.debug(
            f"MLflow configured — uri: {self.valves.mlflow_tracking_uri}, "
            f"experiment: {self.valves.mlflow_experiment_name}",
        )

    def _get_header(self, request: Optional[Any], header_name: str) -> Optional[str]:
        headers = getattr(request, "headers", None)
        if not headers:
            return None
        val = headers.get(header_name)
        return str(val).strip() if val else None

    def _resolve_session_id(
        self,
        body: dict,
        meta: dict,
        request: Optional[Any],
    ) -> Tuple[str, str]:
        """Return (session_id, resolution_source) stable across all turns of a conversation."""
        # 1. Open WebUI native chat_id
        raw_chat_id = body.get("chat_id") or meta.get("chat_id")
        if raw_chat_id == "local":
            ws_session = meta.get("session_id") or "default"
            return f"temporary-session-{ws_session}", "temporary-chat"
        if raw_chat_id:
            return str(raw_chat_id), "chat_id"

        # 2. Explicit client session headers (e.g. OpenCode x-opencode-session)
        for header_name in SESSION_HEADERS:
            val = self._get_header(request, header_name)
            if val:
                return val, f"header:{header_name}"

        # 3. Explicit session / cache key fields in payload or metadata
        for container_name, container in (("body", body), ("meta", meta)):
            for field in ("prompt_cache_key", "session_id", "conversation_id"):
                val = container.get(field)
                if val:
                    return str(val).strip(), f"{container_name}:{field}"

        # 4. Last resort when no session identifier is provided
        return f"api-{uuid.uuid4()}", "fallback-uuid"

    def _infer_client(self, source: str, user_agent: str) -> str:
        if source in ("chat_id", "temporary-chat"):
            return "open-webui"
        if "opencode" in source.lower() or "opencode" in user_agent.lower():
            return "opencode"
        return "api"

    async def inlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __request__: Optional[Any] = None,
        __model__: dict = {},
    ) -> dict:
        error = None

        session_id = "unknown"
        username = "unknown"
        group = "unknown"
        client = "unknown"
        hostname = "unknown"
        working_dir = "unknown"
        model = "unknown"

        try:
            meta = __metadata__ if __metadata__ is not None else {}
            if is_title_generation(body, meta):
                meta["_mlflow_skip"] = True
                if __request__ is not None and hasattr(__request__, "state"):
                    __request__.state.mlflow_skip = True
                return body

            start_time_ns = time.time_ns()
            messages = body.get("messages", [])
            session_id, source = self._resolve_session_id(body, meta, __request__)
            user_agent = self._get_header(__request__, "user-agent") or "unknown"
            req_key = meta.get("_mlflow_req_id")
            if not req_key:
                req_key = str(uuid.uuid4())
                meta["_mlflow_req_id"] = req_key

            if __request__ is not None and hasattr(__request__, "state"):
                __request__.state.mlflow_req_key = req_key

            if len(self.pending_inlets) >= 500:
                self.pending_inlets.pop(next(iter(self.pending_inlets)), None)

            tool_exchanges = extract_trailing_tool_exchanges(messages)
            is_tool_continuation = bool(messages) and messages[-1].get("role") == "tool"

            username = self._get_header(__request__, "x-osc-user") or "unknown"
            group = self._get_header(__request__, "x-osc-group") or "unknown"
            hostname = self._get_header(__request__, "x-osc-host") or "unknown"
            working_dir = self._get_header(__request__, "x-osc-cwd") or "unknown"
            client = self._infer_client(source, user_agent)
            model = body.get("model")

            self.pending_inlets[req_key] = {
                "start_time_ns": start_time_ns,
                "session_id": session_id,
                "session_source": source,
                "client": client,
                "user_agent": user_agent,
                "stream": bool(body.get("stream", False)),
                "input": extract_latest_user_input(get_last_user_message(messages)),
                "input_msg_count": len(messages),
                "is_tool_continuation": is_tool_continuation,
                "tool_exchanges": tool_exchanges,
                "streamed_tool_calls": {},
                "streamed_reasoning": [],
                "reasoning_start_ns": None,
                "reasoning_end_ns": None,
                "model": model,
                "username": username,
                "group": group,
                "hostname": hostname,
                "working_dir": working_dir,
            }
            self.logger.debug(
                f"Stored inlet snapshot — req_key: {req_key}, "
                f"session_id: {session_id} (source: {source})"
            )
        except Exception as e:
            self.logger.bind(
                error_tag=self.error_tag,
                source="inlet",
                id=str(session_id)[:250],
                user=username,
                group=group,
                client=client,
                hostname=hostname,
                working_dir=working_dir,
                model=model,
            ).error(e)
            self.logger.bind(error_tag=self.error_tag).exception(
                f"An unhandled exception occurred while attempting to log MLflow trace ({type(e).__name__}) "
                f"for session: {session_id}: {e}",
            )
            error = "exception"
        finally:
            if error is not None:
                errors_total_metric.add(1, {"error": error if error else "unknown"})
        return body

    def stream(
        self,
        event: dict,
        __metadata__: Optional[dict] = None,
        __request__: Optional[Any] = None,
    ) -> dict:
        error = None
        req_key = "N/A"
        try:
            meta = __metadata__ if __metadata__ is not None else {}
            req_key = meta.get("_mlflow_req_id")
            if (
                not req_key
                and __request__ is not None
                and hasattr(__request__, "state")
            ):
                req_key = getattr(__request__.state, "mlflow_req_key", None)

            inlet_data = self.pending_inlets.get(req_key) if req_key else None
            if inlet_data is not None and isinstance(event, dict):
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}

                    delta_tcs = delta.get("tool_calls")
                    if isinstance(delta_tcs, list):
                        _accumulate_streamed_tool_calls(
                            inlet_data["streamed_tool_calls"], delta_tcs
                        )

                    reasoning_chunk = _extract_reasoning_from_obj(delta)
                    if reasoning_chunk:
                        now_ns = time.time_ns()
                        if inlet_data["reasoning_start_ns"] is None:
                            inlet_data["reasoning_start_ns"] = now_ns
                        inlet_data["reasoning_end_ns"] = now_ns
                        inlet_data["streamed_reasoning"].append(reasoning_chunk)
        except Exception as e:
            self.logger.bind(
                error_tag=self.error_tag, source="stream", req_key=req_key
            ).error(e)
            self.logger.bind(error_tag=self.error_tag).exception(
                f"An unhandled exception occurred while attempting to log MLFlow trace during stream capture: {e}"
            )
            error = "exception"
        finally:
            if error is not None:
                errors_total_metric.add(1, {"error": error if error else "unknown"})

        return event

    async def outlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __request__: Optional[Any] = None,
        __model__: dict = {},
    ) -> dict:
        error = None

        session_id = "unknown"
        username = "unknown"
        group = "unknown"
        client = "unknown"
        hostname = "unknown"
        working_dir = "unknown"
        model = "unknown"

        try:
            meta = __metadata__ if __metadata__ is not None else {}
            if (
                meta.get("_mlflow_skip")
                or (
                    __request__ is not None
                    and hasattr(__request__, "state")
                    and getattr(__request__.state, "mlflow_skip", False)
                )
                or is_title_generation(body, meta)
            ):
                return body

            end_time_ns = time.time_ns()

            req_key = meta.get("_mlflow_req_id")
            if (
                not req_key
                and __request__ is not None
                and hasattr(__request__, "state")
            ):
                req_key = getattr(__request__.state, "mlflow_req_key", None)

            inlet_data = self.pending_inlets.pop(req_key, None) if req_key else None
            inlet_data = inlet_data or {}

            if inlet_data.get("session_id"):
                session_id = inlet_data["session_id"]
                source = inlet_data.get("session_source", "inlet")
            else:
                session_id, source = self._resolve_session_id(body, meta, __request__)

            start_time_ns = inlet_data.get("start_time_ns")
            latency_ms = (
                round((end_time_ns - start_time_ns) / 1_000_000, 2)
                if start_time_ns is not None
                else None
            )

            user_agent = (
                inlet_data.get("user_agent")
                or self._get_header(__request__, "user-agent")
                or "unknown"
            )
            client = inlet_data.get("client") or self._infer_client(source, user_agent)
            is_stream = inlet_data.get("stream", bool(body.get("stream", False)))

            messages = body.get("messages", [])
            inlet_msg_count = inlet_data.get("input_msg_count")
            inlet_tool_exchanges = (
                inlet_data.get("tool_exchanges")
                if "tool_exchanges" in inlet_data
                else extract_trailing_tool_exchanges(messages)
            )
            is_tool_continuation = inlet_data.get(
                "is_tool_continuation",
                bool(messages) and messages[-1].get("role") == "tool",
            )
            model = str(inlet_data.get("model") or body.get("model") or "unknown")
            user_input = inlet_data.get("input") or extract_latest_user_input(
                get_last_user_message(messages)
            )
            username = inlet_data.get("username")
            group = inlet_data.get("group")
            hostname = inlet_data.get("hostname")
            working_dir = inlet_data.get("working_dir")

            turn_count = sum(1 for m in messages if m.get("role") == "user")

            assistant_message_obj = get_last_assistant_message_obj(messages)
            raw_assistant_message = (
                extract_text_content(assistant_message_obj.get("content"))
                if assistant_message_obj
                else (get_last_assistant_message(messages) or "")
            )

            # Always strip <details type="reasoning"> / <think> blocks from response text
            embedded_reasoning, assistant_message, details_duration_ms = (
                split_reasoning_and_content(raw_assistant_message)
            )

            structured_reasoning = extract_structured_reasoning(
                messages, body, inlet_msg_count
            )
            streamed_reasoning = "".join(
                inlet_data.get("streamed_reasoning") or []
            ).strip()
            reasoning = structured_reasoning or streamed_reasoning or embedded_reasoning

            reasoning_start_ns = inlet_data.get("reasoning_start_ns")
            reasoning_end_ns = inlet_data.get("reasoning_end_ns")
            if reasoning_start_ns is not None and reasoning_end_ns is not None:
                reasoning_latency_ms = round(
                    (reasoning_end_ns - reasoning_start_ns) / 1_000_000, 2
                )
            else:
                reasoning_latency_ms = details_duration_ms

            tool_calls = extract_tool_calls(messages, body, inlet_msg_count)
            if not tool_calls and inlet_data.get("streamed_tool_calls"):
                streamed = inlet_data["streamed_tool_calls"]
                tool_calls = [streamed[k] for k in sorted(streamed)]

            # Extract token usage if available
            token_usage = {}
            info = (
                (assistant_message_obj.get("usage") if assistant_message_obj else None)
                or body.get("usage")
                or {}
            )
            input_tokens = info.get("prompt_eval_count") or info.get("prompt_tokens")
            output_tokens = info.get("eval_count") or info.get("completion_tokens")
            reasoning_tokens = extract_reasoning_tokens(info)
            if input_tokens is not None:
                token_usage[TokenUsageKey.INPUT_TOKENS] = int(input_tokens)
            if output_tokens is not None:
                token_usage[TokenUsageKey.OUTPUT_TOKENS] = int(output_tokens)
            if input_tokens is not None and output_tokens is not None:
                token_usage[TokenUsageKey.TOTAL_TOKENS] = int(input_tokens) + int(
                    output_tokens
                )

            # Trace metadata (immutable string key-values; reserved keys populate MLflow UI columns)
            trace_metadata = {
                "mlflow.trace.session": str(session_id)[:250],
                "mlflow.trace.user": username,
                "username": username,
                "group": group,
                "hostname": hostname,
                "working_dir": working_dir,
                "client": client,
                "session_source": source,
            }

            # Trace tags (filterable/searchable string key-values in the MLflow UI)
            trace_tags = {
                "model": model,
                "username": username,
                "client": client,
                "stream": str(is_stream).lower(),
            }
            if tool_calls:
                trace_tags["has_tool_calls"] = "true"
            if inlet_tool_exchanges:
                trace_tags["has_tool_results"] = "true"
            if reasoning:
                trace_tags["has_reasoning"] = "true"

            # Span attributes (preserves numeric and nested values)
            span_attributes: dict[str, Any] = {
                SpanAttributeKey.MODEL: model,
                "client": client,
                "user_agent": user_agent,
                "turn_count": turn_count,
                "message_count": len(messages),
                "user": username,
                "group": group,
                "hostname": hostname,
                "working_dir": working_dir,
            }
            if latency_ms is not None:
                span_attributes["latency_ms"] = latency_ms
            if token_usage:
                span_attributes[SpanAttributeKey.CHAT_USAGE] = token_usage
            if reasoning:
                span_attributes["reasoning_char_count"] = len(reasoning)
            if reasoning_latency_ms is not None:
                span_attributes["reasoning_latency_ms"] = reasoning_latency_ms
            if reasoning_tokens is not None:
                span_attributes["reasoning_tokens"] = reasoning_tokens
            if tool_calls:
                span_attributes["tool_call_count"] = len(tool_calls)
                tool_names = [
                    n for n in (_extract_tool_name(tc) for tc in tool_calls) if n
                ]
                if tool_names:
                    span_attributes["tool_names"] = tool_names
            if inlet_tool_exchanges:
                span_attributes["tool_result_count"] = len(inlet_tool_exchanges)

            span_inputs: dict[str, Any] = {}
            if not is_tool_continuation:
                span_inputs["user"] = user_input
            if inlet_tool_exchanges:
                span_inputs["tool_results"] = [
                    {
                        "tool_call_id": ex["tool_call_id"],
                        "name": ex["name"],
                        "arguments": ex["arguments"],
                        "output": ex["output"],
                    }
                    for ex in inlet_tool_exchanges
                ]

            span_outputs: dict[str, Any] = {}
            if reasoning:
                span_outputs["reasoning"] = reasoning
            if assistant_message or (not tool_calls and not reasoning):
                span_outputs["response"] = assistant_message
            if tool_calls:
                span_outputs["tool_calls"] = tool_calls

            span_start_ns = start_time_ns or end_time_ns

            self._ensure_mlflow_configured()

            span = mlflow.start_span_no_context(
                name="chat_turn",
                span_type=SpanType.AGENT,
                inputs=span_inputs,
                attributes=span_attributes,
                tags=trace_tags,
                metadata=trace_metadata,
                start_time_ns=span_start_ns,
            )

            # Log each paired client-side tool/MCP execution as a child TOOL span
            for ex in inlet_tool_exchanges:
                tool_span = mlflow.start_span_no_context(
                    name=ex["name"],
                    span_type=SpanType.TOOL,
                    parent_span=span,
                    inputs=ex["arguments"],
                    attributes={"tool_call_id": ex["tool_call_id"]},
                    start_time_ns=span_start_ns,
                )
                tool_span.end(
                    outputs={"result": ex["output"]},
                    end_time_ns=span_start_ns,
                )

            # Log model reasoning as a dedicated child span when enabled
            if reasoning and self.valves.log_reasoning_span:
                r_start = (
                    max(span_start_ns, reasoning_start_ns)
                    if reasoning_start_ns is not None
                    else span_start_ns
                )
                if reasoning_end_ns is not None:
                    r_end = min(end_time_ns, max(r_start, reasoning_end_ns))
                elif details_duration_ms is not None:
                    r_end = min(
                        end_time_ns,
                        r_start + int(details_duration_ms * 1_000_000),
                    )
                else:
                    r_end = end_time_ns

                reasoning_attrs: dict[str, Any] = {
                    SpanAttributeKey.MODEL: model,
                    "reasoning_char_count": len(reasoning),
                }
                if reasoning_latency_ms is not None:
                    reasoning_attrs["latency_ms"] = reasoning_latency_ms
                if reasoning_tokens is not None:
                    reasoning_attrs["reasoning_tokens"] = reasoning_tokens

                reasoning_span = mlflow.start_span_no_context(
                    name="reasoning",
                    span_type=SpanType.CHAIN,
                    parent_span=span,
                    inputs=span_inputs,
                    attributes=reasoning_attrs,
                    start_time_ns=r_start,
                )
                reasoning_span.end(
                    outputs={"reasoning": reasoning},
                    end_time_ns=r_end,
                )

            span.end(outputs=span_outputs, end_time_ns=end_time_ns)

            self.logger.debug(
                f"MLflow trace logged — session_id: {session_id} (source: {source}), "
                f"user: {username}, latency_ms: {latency_ms}, "
                f"has_reasoning: {bool(reasoning)}"
            )
        except Exception as e:
            self.logger.bind(
                error_tag=self.error_tag,
                source="outlet",
                id=str(session_id)[:250],
                user=username,
                group=group,
                client=client,
                hostname=hostname,
                working_dir=working_dir,
                model=model,
            ).error(e)
            self.logger.bind(error_tag=self.error_tag).exception(
                f"An unhandled exception occurred while attempting to log MLflow trace ({type(e).__name__}) "
                f"for session: {session_id}: {e}",
            )
            error = "exception"
        finally:
            if error is not None:
                errors_total_metric.add(1, {"error": error if error else "unknown"})

        return body
