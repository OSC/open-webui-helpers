import logging
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi import Request
from filters import mlflow

import os
os.environ['MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT'] = '1'


# ==================== Helper Function Tests ====================


def test_extract_text_content_none():
    """Test extract_text_content with None input"""
    assert mlflow.extract_text_content(None) == ""


def test_extract_text_content_empty_string():
    """Test extract_text_content with empty string"""
    assert mlflow.extract_text_content("") == ""


def test_extract_text_content_string():
    """Test extract_text_content with plain string"""
    assert mlflow.extract_text_content("Hello, world!") == "Hello, world!"


def test_extract_text_content_list_of_strings():
    """Test extract_text_content with list of strings"""
    content = ["Hello", "World"]
    assert mlflow.extract_text_content(content) == "Hello\nWorld"


def test_extract_text_content_list_of_dicts_text_type():
    """Test extract_text_content with list of dicts with text type"""
    content = [
        {"type": "text", "text": "Hello"},
        {"type": "text", "text": "World"},
    ]
    assert mlflow.extract_text_content(content) == "Hello\nWorld"


def test_extract_text_content_list_mixed():
    """Test extract_text_content with mixed list of strings and dicts"""
    content = ["Hello", {"type": "text", "text": "World"}, "Foo"]
    assert mlflow.extract_text_content(content) == "Hello\nWorld\nFoo"


def test_extract_text_content_list_no_text():
    """Test extract_text_content with list of dicts without text"""
    content = [{"type": "image", "image": "data:..."}]
    assert mlflow.extract_text_content(content) == ""


def test_extract_text_content_other_type():
    """Test extract_text_content with other type converts to string"""
    assert mlflow.extract_text_content(123) == "123"


def test_extract_latest_user_input_none():
    """Test extract_latest_user_input with None"""
    assert mlflow.extract_latest_user_input(None) == ""


def test_extract_latest_user_input_empty():
    """Test extract_latest_user_input with empty string"""
    assert mlflow.extract_latest_user_input("") == ""


def test_extract_latest_user_input_plain_text():
    """Test extract_latest_user_input with plain text"""
    assert mlflow.extract_latest_user_input("Hello, how are you?") == "Hello, how are you?"


def test_extract_latest_user_input_with_chat_history():
    """Test extract_latest_user_input extracts last user message from chat_history"""
    text = """
    <chat_history>
    USER: First question
    ASSISTANT: First answer
    USER: Second question
    ASSISTANT: Second answer
    USER: Latest question
    </chat_history>
    """
    assert mlflow.extract_latest_user_input(text) == "Latest question"


def test_extract_latest_user_input_with_chat_history_multiple():
    """Test extract_latest_user_input with multiple user messages"""
    text = """
    <chat_history>
    USER: Message 1
    ASSISTANT: Response 1
    USER: Message 2
    ASSISTANT: Response 2
    </chat_history>
    """
    assert mlflow.extract_latest_user_input(text) == "Message 2"


def test_extract_latest_user_input_with_chat_history_no_assistant():
    """Test extract_latest_user_input when last user message has no assistant response"""
    text = """
    <chat_history>
    USER: First question
    ASSISTANT: First answer
    USER: Latest question
    </chat_history>
    """
    assert mlflow.extract_latest_user_input(text) == "Latest question"


def test_extract_latest_user_input_non_string():
    """Test extract_latest_user_input with non-string input"""
    content = [{"type": "text", "text": "Hello from list"}]
    assert mlflow.extract_latest_user_input(content) == "Hello from list"


def test_get_last_assistant_message_obj_with_assistant():
    """Test get_last_assistant_message_obj finds assistant message"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": "I'm good"},
    ]
    result = mlflow.get_last_assistant_message_obj(messages)
    assert result == {"role": "assistant", "content": "I'm good"}


def test_get_last_assistant_message_obj_no_assistant():
    """Test get_last_assistant_message_obj returns empty dict when no assistant"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    result = mlflow.get_last_assistant_message_obj(messages)
    assert result == {}


def test_get_last_assistant_message_obj_empty():
    """Test get_last_assistant_message_obj with empty list"""
    result = mlflow.get_last_assistant_message_obj([])
    assert result == {}


# ==================== is_title_generation Tests ====================


def test_is_title_generation_task_metadata():
    """Test is_title_generation detects task in metadata"""
    body = {}
    meta = {"task": "title_generation"}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_task_metadata_lowercase():
    """Test is_title_generation is case-insensitive"""
    body = {}
    meta = {"task": "TITLE_GENERATION"}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_task_from_body_metadata():
    """Test is_title_generation detects task in body metadata"""
    body = {"metadata": {"task": "title_generation"}}
    meta = {}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_system_prompt_title_generator():
    """Test is_title_generation detects title generator in system prompt"""
    body = {
        "messages": [
            {"role": "system", "content": "You are a title generator for chat"},
            {"role": "user", "content": "Hello"},
        ]
    }
    meta = {}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_user_task_title():
    """Test is_title_generation detects task title in user message"""
    body = {
        "messages": [
            {
                "role": "user",
                "content": "### task: Please generate a title\n<chat_history>...</chat_history>",
            }
        ]
    }
    meta = {}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_generate_concise_title():
    """Test is_title_generation detects 'generate a concise, 3-5 word title'"""
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Please generate a concise, 3-5 word title for this conversation",
            }
        ]
    }
    meta = {}
    assert mlflow.is_title_generation(body, meta) is True


def test_is_title_generation_not_title_generation():
    """Test is_title_generation returns False for normal requests"""
    body = {
        "messages": [
            {"role": "user", "content": "Hello, how are you?"},
        ]
    }
    meta = {}
    assert mlflow.is_title_generation(body, meta) is False


def test_is_title_generation_empty_messages():
    """Test is_title_generation with empty messages"""
    body = {"messages": []}
    meta = {}
    assert mlflow.is_title_generation(body, meta) is False


def test_is_title_generation_non_dict_message():
    """Test is_title_generation handles non-dict messages"""
    body = {"messages": ["not a dict"]}
    meta = {}
    assert mlflow.is_title_generation(body, meta) is False


# ==================== extract_trailing_tool_exchanges Tests ====================


def test_extract_trailing_tool_exchanges_no_tool_messages():
    """Test extract_trailing_tool_exchanges returns empty when no tool messages"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert result == []


def test_extract_trailing_tool_exchanges_single_tool():
    """Test extract_trailing_tool_exchanges with single tool result"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {"name": "search", "arguments": '{"query": "test"}'},
                }
            ],
        },
        {
            "role": "tool",
            "content": "Search results: ...",
            "tool_call_id": "call_123",
        },
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["tool_call_id"] == "call_123"
    assert result[0]["name"] == "search"
    assert result[0]["arguments"] == {"query": "test"}
    assert result[0]["output"] == "Search results: ..."


def test_extract_trailing_tool_exchanges_multiple_tools():
    """Test extract_trailing_tool_exchanges with multiple tool results"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "tool1", "arguments": '{"input": "a"}'},
                },
                {
                    "id": "call_2",
                    "function": {"name": "tool2", "arguments": '{"input": "b"}'},
                }
            ],
        },
        {
            "role": "tool",
            "content": "Result 1",
            "tool_call_id": "call_1",
        },
        {
            "role": "tool",
            "content": "Result 2",
            "tool_call_id": "call_2",
        },
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 2
    assert result[0]["name"] == "tool1"
    assert result[1]["name"] == "tool2"


def test_extract_trailing_tool_exchanges_no_matching_tool_call():
    """Test extract_trailing_tool_exchanges with tool result but no matching call"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {
            "role": "tool",
            "content": "Result",
            "tool_call_id": "call_nonexistent",
        },
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "unknown_tool"
    assert result[0]["arguments"] == {}


def test_extract_trailing_tool_exchanges_invalid_arguments():
    """Test extract_trailing_tool_exchanges handles invalid JSON arguments"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {"name": "search", "arguments": "invalid json"},
                }
            ],
        },
        {
            "role": "tool",
            "content": "Result",
            "tool_call_id": "call_123",
        },
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["arguments"] == {"raw_arguments": "invalid json"}


def test_extract_trailing_tool_exchanges_tool_calls_not_list():
    """Test extract_trailing_tool_exchanges handles non-list tool_calls"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": "not a list",
        },
        {
            "role": "tool",
            "content": "Result",
            "tool_call_id": "call_123",
        },
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "unknown_tool"


# ==================== extract_tool_calls Tests ====================


def test_extract_tool_calls_from_messages():
    """Test extract_tool_calls extracts from assistant message"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "function": {"name": "search"}}],
        },
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body)
    assert len(result) == 1
    assert result[0]["id"] == "call_1"


def test_extract_tool_calls_from_body():
    """Test extract_tool_calls extracts from body choices"""
    messages = []
    body = {
        "choices": [
            {
                "message": {
                    "tool_calls": [{"id": "call_1", "function": {"name": "search"}}]
                }
            }
        ]
    }
    result = mlflow.extract_tool_calls(messages, body)
    assert len(result) == 1


def test_extract_tool_calls_with_start_idx():
    """Test extract_tool_calls with start_idx parameter"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "function": {"name": "tool1"}}],
        },
        {"role": "user", "content": "Follow up"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_2", "function": {"name": "tool2"}}],
        },
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body, start_idx=2)
    assert len(result) == 1
    assert result[0]["id"] == "call_2"


def test_extract_tool_calls_no_tool_calls():
    """Test extract_tool_calls returns empty when no tool calls"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


# ==================== Filter Class Tests ====================


def test_filter_init_default_values():
    """Test Filter initialization with default values"""
    with patch.dict(
        "os.environ",
        {
            "MLFLOW_TRACKING_URI": "http://test:5000",
            "MLFLOW_EXPERIMENT_NAME": "test-experiment",
            "MLFLOW_TRACKING_USERNAME": "testuser",
            "MLFLOW_TRACKING_PASSWORD": "testpass",
            "DEBUG_MODE": "true",
        },
    ):
        filter_instance = mlflow.Filter()
        assert filter_instance.valves.mlflow_tracking_uri == "http://test:5000"
        assert filter_instance.valves.mlflow_experiment_name == "test-experiment"
        assert filter_instance.valves.mlflow_serviceaccount == "testuser"
        assert filter_instance.valves.mlflow_password == "testpass"
        assert filter_instance.valves.debug is True
        assert filter_instance.pending_inlets == {}
        assert filter_instance._mlflow_config is None


def test_filter_init_env_defaults():
    """Test Filter initialization uses environment variable defaults"""
    with patch.dict("os.environ", {}, clear=True):
        filter_instance = mlflow.Filter()
        assert filter_instance.valves.mlflow_tracking_uri == "http://localhost:5000"
        assert filter_instance.valves.mlflow_experiment_name == "open-webui"
        assert filter_instance.valves.debug is False


def test_filter_log_debug_true(caplog):
    """Test Filter.log when debug is True"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = True
    with caplog.at_level(logging.WARNING):
        filter_instance.log("Test message")
    assert "Test message" in caplog.text


def test_filter_log_debug_false(caplog):
    """Test Filter.log when debug is False"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = False
    with caplog.at_level(logging.WARNING):
        filter_instance.log("Test message")
    assert caplog.text == ""


def test_filter_resolve_session_id_from_chat_id():
    """Test _resolve_session_id extracts from chat_id"""
    filter_instance = mlflow.Filter()
    body = {"chat_id": "chat_123"}
    meta = {}
    request = None
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id == "chat_123"
    assert source == "chat_id"


def test_filter_resolve_session_id_local_chat():
    """Test _resolve_session_id handles local chat_id"""
    filter_instance = mlflow.Filter()
    body = {"chat_id": "local"}
    meta = {"session_id": "ws_session_123"}
    request = None
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id.startswith("temporary-session-")
    assert source == "temporary-chat"


def test_filter_resolve_session_id_from_header():
    """Test _resolve_session_id extracts from session header"""
    filter_instance = mlflow.Filter()
    body = {}
    meta = {}

    class MockRequest:
        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "header-session-123"
                return None

    request = MockRequest()
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id == "header-session-123"
    assert source == "header:x-session-id"


def test_filter_resolve_session_id_from_body_prompt_cache_key():
    """Test _resolve_session_id extracts prompt_cache_key from body"""
    filter_instance = mlflow.Filter()
    body = {"prompt_cache_key": "cache_key_123"}
    meta = {}
    request = None
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id == "cache_key_123"
    assert source == "body:prompt_cache_key"


def test_filter_resolve_session_id_from_meta_session_id():
    """Test _resolve_session_id extracts session_id from meta"""
    filter_instance = mlflow.Filter()
    body = {}
    meta = {"session_id": "meta-session-123"}
    request = None
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id == "meta-session-123"
    assert source == "meta:session_id"


def test_filter_resolve_session_id_fallback_uuid():
    """Test _resolve_session_id generates UUID when no identifier found"""
    filter_instance = mlflow.Filter()
    body = {}
    meta = {}
    request = None
    session_id, source = filter_instance._resolve_session_id(body, meta, request)
    assert session_id.startswith("api-")
    assert source == "fallback-uuid"


def test_filter_infer_client_open_webui():
    """Test _infer_client returns open-webui for chat_id source"""
    filter_instance = mlflow.Filter()
    assert filter_instance._infer_client("chat_id", "Mozilla/5.0") == "open-webui"
    assert filter_instance._infer_client("temporary-chat", "Mozilla/5.0") == "open-webui"


def test_filter_infer_client_opencode():
    """Test _infer_client returns opencode for opencode source"""
    filter_instance = mlflow.Filter()
    assert filter_instance._infer_client("header:x-opencode-session", "OpenCode/1.0") == "opencode"
    assert filter_instance._infer_client("api", "OpenCode/1.0") == "opencode"


def test_filter_infer_client_api():
    """Test _infer_client returns api for unknown sources"""
    filter_instance = mlflow.Filter()
    assert filter_instance._infer_client("unknown", "Mozilla/5.0") == "api"


# ==================== inlet Tests ====================


@pytest.mark.asyncio
async def test_inlet_title_generation_skipped(mocker):
    """Test inlet skips MLflow for title generation"""
    filter_instance = mlflow.Filter()

    body = {"messages": [{"role": "user", "content": "Generate a title"}]}
    meta = {"task": "title_generation"}
    request = None
    user = None

    result = await filter_instance.inlet(body, user, meta, request)

    assert result == body
    assert meta.get("_mlflow_skip") is True


@pytest.mark.asyncio
async def test_inlet_stores_session_info(mocker):
    """Test inlet stores session information in pending_inlets"""
    filter_instance = mlflow.Filter()

    class MockRequest:
        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session-123"
                if header_name == "x-osc-user":
                    return "testuser"
                if header_name == "x-osc-group":
                    return "PZS0708"
                if header_name == "x-osc-host":
                    return "osc.example.com"
                if header_name == "x-osc-cwd":
                    return "/home/testuser/project"
                if header_name == "user-agent":
                    return "OpenCode/1.0"
                return None

    body = {
        "chat_id": "chat_123",
        "model": "gpt-4",
        "stream": False,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}
    request = MockRequest()
    user = {"name": "testuser"}

    result = await filter_instance.inlet(body, user, meta, request)

    assert result == body
    assert "_mlflow_req_id" in meta
    req_key = meta["_mlflow_req_id"]
    assert req_key in filter_instance.pending_inlets

    inlet_data = filter_instance.pending_inlets[req_key]
    assert inlet_data["session_id"] == "chat_123"
    assert inlet_data["session_source"] == "chat_id"
    assert inlet_data["client"] == "open-webui"
    assert inlet_data["input"] == "Hello"
    assert inlet_data["model"] == "gpt-4"
    assert inlet_data["username"] == "testuser"
    assert inlet_data["group"] == "PZS0708"


@pytest.mark.asyncio
async def test_inlet_tool_continuation_detected(mocker):
    """Test inlet detects tool continuation"""
    filter_instance = mlflow.Filter()

    body = {
        "messages": [
            {"role": "tool", "content": "Tool result", "tool_call_id": "call_123"}
        ]
    }
    meta = {}
    request = None
    user = None

    await filter_instance.inlet(body, user, meta, request)

    req_key = meta.get("_mlflow_req_id")
    inlet_data = filter_instance.pending_inlets.get(req_key)
    assert inlet_data["is_tool_continuation"] is True


@pytest.mark.asyncio
async def test_inlet_limit_pending_inlets(mocker):
    """Test inlet limits pending_inlets to 500 entries"""
    filter_instance = mlflow.Filter()

    # Fill up to 500 entries
    for i in range(500):
        body = {"messages": [{"role": "user", "content": f"Message {i}"}]}
        meta = {}
        await filter_instance.inlet(body, None, meta, None)

    # Add one more - should trigger eviction
    body = {"messages": [{"role": "user", "content": "Message 501"}]}
    meta = {}
    await filter_instance.inlet(body, None, meta, None)

    # Should still be at 500
    assert len(filter_instance.pending_inlets) == 500


# ==================== stream Tests ====================


def test_stream_accumulates_tool_calls(mocker):
    """Test stream accumulates streamed tool calls"""
    filter_instance = mlflow.Filter()

    # First, create an inlet to have pending data
    body = {
        "chat_id": "chat_123",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    req_key = meta["_mlflow_req_id"]

    # Stream event with tool call delta
    event = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_123",
                            "function": {"name": "search", "arguments": '{"query": "test"}'},
                        }
                    ]
                }
            }
        ]
    }

    result = filter_instance.stream(event, meta, None)

    assert result == event
    inlet_data = filter_instance.pending_inlets.get(req_key)
    assert 0 in inlet_data["streamed_tool_calls"]
    assert inlet_data["streamed_tool_calls"][0]["id"] == "call_123"
    assert inlet_data["streamed_tool_calls"][0]["function"]["name"] == "search"


def test_stream_handles_missing_req_key(mocker):
    """Test stream handles missing req_key gracefully"""
    filter_instance = mlflow.Filter()

    event = {"choices": [{"delta": {"tool_calls": []}}]}
    meta = {}

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_handles_non_dict_event(mocker):
    """Test stream handles non-dict event"""
    filter_instance = mlflow.Filter()

    event = "not a dict"
    meta = {}

    result = filter_instance.stream(event, meta, None)

    assert result == event


# ==================== outlet Tests ====================


@pytest.mark.asyncio
async def test_outlet_title_generation_skipped(mocker):
    """Test outlet skips MLflow for title generation"""
    filter_instance = mlflow.Filter()

    # First create inlet
    body = {"messages": [{"role": "user", "content": "Hello"}]}
    meta = {"task": "title_generation"}

    await filter_instance.inlet(body, None, meta, None)
    meta["task"] = "title_generation"

    # Mock mlflow to verify it's not called
    with patch("mlflow.start_span_no_context") as mock_start_span:
        result = await filter_instance.outlet(body, None, meta, None)

        assert result == body
        mock_start_span.assert_not_called()


@pytest.mark.asyncio
async def test_outlet_logs_trace_success(mocker):
    """Test outlet successfully logs MLflow trace"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {
        "chat_id": "chat_123",
        "model": "gpt-4",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Hi there!",
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        ],
    }
    meta = {}
    request = None

    await filter_instance.inlet(body, None, meta, request)

    # Mock MLflow
    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span) as mock_start_span:
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                result = await filter_instance.outlet(body, None, meta, request)

                assert result == body
                mock_start_span.assert_called_once()
                mock_span.end.assert_called_once()


@pytest.mark.asyncio
async def test_outlet_handles_missing_inlet(mocker):
    """Test outlet handles missing inlet data gracefully"""
    filter_instance = mlflow.Filter()

    body = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
    }
    meta = {}  # No _mlflow_req_id

    with patch("mlflow.set_tracking_uri"):
        with patch("mlflow.set_experiment"):
            # Should not raise exception
            result = await filter_instance.outlet(body, None, meta, None)

            assert result == body


@pytest.mark.asyncio
async def test_outlet_calculates_latency(mocker):
    """Test outlet calculates latency correctly"""
    filter_instance = mlflow.Filter()

    body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
    }
    meta = {}

    await filter_instance.inlet(body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span) as mock_start_span:
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                await filter_instance.outlet(body, None, meta, None)

                # Verify span was called with latency_ms attribute
                call_args = mock_start_span.call_args
                assert "attributes" in call_args.kwargs
                assert "latency_ms" in call_args.kwargs["attributes"]


@pytest.mark.asyncio
async def test_outlet_handles_mlflow_exception(mocker, caplog):
    """Test outlet handles MLflow exceptions gracefully"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = True

    body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
    }
    meta = {}

    await filter_instance.inlet(body, None, meta, None)

    with patch("mlflow.start_span_no_context", side_effect=Exception("MLflow error")):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                # Should not raise exception
                with caplog.at_level("WARNING"):
                    result = await filter_instance.outlet(body, None, meta, None)

                    assert result == body
                    assert "Failed to log MLflow trace" in caplog.text


@pytest.mark.asyncio
async def test_outlet_extract_tool_calls_from_stream(mocker):
    """Test outlet extracts tool calls from streamed data"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {
        "chat_id": "chat_123",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}

    await filter_instance.inlet(body, None, meta, None)
    req_key = meta["_mlflow_req_id"]

    # Simulate streamed tool calls
    filter_instance.pending_inlets[req_key]["streamed_tool_calls"] = {
        0: {
            "id": "call_123",
            "type": "function",
            "function": {"name": "search", "arguments": '{"query": "test"}'},
        }
    }

    # Outlet with assistant message
    body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": ""},
        ],
    }

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span) as mock_start_span:
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                await filter_instance.outlet(body, None, meta, None)

                # Verify tool calls were extracted and passed to span.end
                assert mock_span.end.called
                end_call_args = mock_span.end.call_args
                assert "outputs" in end_call_args.kwargs
                assert "tool_calls" in end_call_args.kwargs["outputs"]


@pytest.mark.asyncio
async def test_outlet_handles_tool_exchanges(mocker):
    """Test outlet handles tool exchanges from inlet"""
    filter_instance = mlflow.Filter()

    # Create inlet with tool messages
    body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {"name": "search", "arguments": '{"query": "test"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Search results",
                "tool_call_id": "call_123",
            },
        ],
    }
    meta = {}

    await filter_instance.inlet(body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                await filter_instance.outlet(body, None, meta, None)

                # Verify tool result span was created
                assert mock_span.end.call_count >= 1  # Parent span + tool child spans


# ==================== _ensure_mlflow_configured Tests ====================


def test_ensure_mlflow_configured_sets_env_and_tracking(mocker):
    """Test _ensure_mlflow_configured sets environment and tracking"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"
    filter_instance.valves.mlflow_serviceaccount = "testuser"
    filter_instance.valves.mlflow_password = "testpass"

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            with patch.dict("os.environ", {}, clear=False):
                filter_instance._ensure_mlflow_configured()

                mock_set_uri.assert_called_once_with("http://test:5000")
                mock_set_exp.assert_called_once_with("test-exp")
                assert (
                    filter_instance._mlflow_config
                    == ("http://test:5000", "test-exp", "testuser", "testpass")
                )


def test_ensure_mlflow_configured_skips_if_already_configured(mocker):
    """Test _ensure_mlflow_configured skips if already configured"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"
    filter_instance.valves.mlflow_serviceaccount = "testuser"
    filter_instance.valves.mlflow_password = "testpass"

    # Pre-set config
    filter_instance._mlflow_config = (
        "http://test:5000",
        "test-exp",
        "testuser",
        "testpass",
    )

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            filter_instance._ensure_mlflow_configured()

            mock_set_uri.assert_not_called()
            mock_set_exp.assert_not_called()


def test_ensure_mlflow_configured_reconfigures_on_change(mocker):
    """Test _ensure_mlflow_configured reconfigures when settings change"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"
    filter_instance.valves.mlflow_serviceaccount = "testuser"
    filter_instance.valves.mlflow_password = "testpass"

    # Pre-set different config
    filter_instance._mlflow_config = (
        "http://old:5000",
        "old-exp",
        "olduser",
        "oldpass",
    )

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            filter_instance._ensure_mlflow_configured()

            mock_set_uri.assert_called_once()
            mock_set_exp.assert_called_once()
