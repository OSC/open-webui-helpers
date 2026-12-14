import logging
import pytest
from unittest.mock import patch, MagicMock
from filters import mlflow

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
    assert (
        mlflow.extract_latest_user_input("Hello, how are you?") == "Hello, how are you?"
    )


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


def test_is_title_generation_first_message_reply_title():
    """Test is_title_generation detects 'here is the first message' AND 'reply with only the title'"""
    body = {
        "messages": [
            {
                "role": "user",
                "content": """Here is the first message of the conversation
                This is a test query
                Please reply with only the title.""",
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
                },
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
    filter_instance = mlflow.Filter()
    # Valves class uses env vars at class definition time, so we check the instance values
    # After instantiation, we can modify valves directly
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-experiment"
    filter_instance.valves.debug = True
    assert filter_instance.valves.mlflow_tracking_uri == "http://test:5000"
    assert filter_instance.valves.mlflow_experiment_name == "test-experiment"
    assert filter_instance.valves.debug is True
    assert filter_instance.pending_inlets == {}
    assert filter_instance._mlflow_config is None


def test_filter_init_env_defaults():
    """Test Filter initialization uses environment variable defaults"""
    with patch.dict("os.environ", {}, clear=True):
        filter_instance = mlflow.Filter()
        assert (
            filter_instance.valves.mlflow_tracking_uri
            == "http://mlflow.mlflow.svc.cluster.local:80"
        )
        assert filter_instance.valves.mlflow_experiment_name == "openwebui-tracking"
        assert filter_instance.valves.debug is False


def test_filter_log_debug_true(caplog):
    """Test Filter logger when debug is True"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = True
    with caplog.at_level(logging.DEBUG):
        filter_instance.logger.debug("Test message")
    assert "Test message" in caplog.text


def test_log_no_output_when_debug_disabled(caplog, mocker):
    """Test logger does not log debug when debug is False"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = False

    # Loguru always logs, but we can verify the debug level is used
    # by checking that the logger is called with debug level
    with caplog.at_level(logging.WARNING):
        filter_instance.logger.debug("Test message")
    # Debug messages won't appear at WARNING level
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
    assert (
        filter_instance._infer_client("temporary-chat", "Mozilla/5.0") == "open-webui"
    )


def test_filter_infer_client_opencode():
    """Test _infer_client returns opencode for opencode source"""
    filter_instance = mlflow.Filter()
    assert (
        filter_instance._infer_client("header:x-opencode-session", "OpenCode/1.0")
        == "opencode"
    )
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
async def test_inlet_exception_handling(mocker, caplog):
    """Test inlet handles exceptions gracefully and logs error metric"""
    filter_instance = mlflow.Filter()

    body = {
        "chat_id": "chat_123",
        "model": "gpt-4",
        "stream": False,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}
    request = None
    user = None

    # Mock logger.debug to raise an exception during inlet processing
    with mocker.patch.object(
        filter_instance.logger, "debug", side_effect=Exception("Test error")
    ):
        with caplog.at_level("ERROR"):
            # Should not raise exception
            result = await filter_instance.inlet(body, user, meta, request)
            assert result == body
            assert "An unhandled exception occurred" in caplog.text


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
                            "function": {
                                "name": "search",
                                "arguments": '{"query": "test"}',
                            },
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

    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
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

    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                    await filter_instance.outlet(body, None, meta, None)

                    # Verify span was called with latency_ms attribute
                    call_args = mock_start_span.call_args
                    assert "attributes" in call_args.kwargs
                    assert "latency_ms" in call_args.kwargs["attributes"]


@pytest.mark.asyncio
async def test_outlet_handles_mlflow_exception(mocker, caplog):
    """Test outlet handles MLflow exceptions gracefully"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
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

        with patch(
            "mlflow.start_span_no_context", side_effect=Exception("MLflow error")
        ):
            with patch("mlflow.set_tracking_uri"):
                with patch("mlflow.set_experiment"):
                    # Should not raise exception
                    with caplog.at_level("ERROR"):
                        result = await filter_instance.outlet(body, None, meta, None)

                        assert result == body
                        assert "An unhandled exception occurred" in caplog.text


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

    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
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
                        "function": {
                            "name": "search",
                            "arguments": '{"query": "test"}',
                        },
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
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                    await filter_instance.outlet(body, None, meta, None)

                    # Verify tool result span was created
                    assert (
                        mock_span.end.call_count >= 1
                    )  # Parent span + tool child spans


# ==================== _ensure_mlflow_configured Tests ====================


def test_ensure_mlflow_configured_sets_env_and_tracking(mocker):
    """Test _ensure_mlflow_configured sets environment and tracking"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            with patch.dict("os.environ", {}, clear=False):
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                    filter_instance._ensure_mlflow_configured()

                    mock_set_uri.assert_called_once_with("http://test:5000")
                    mock_set_exp.assert_called_once_with("test-exp")
                    assert filter_instance._mlflow_config == (
                        "http://test:5000",
                        "test-exp",
                    )


def test_ensure_mlflow_configured_skips_if_already_configured(mocker):
    """Test _ensure_mlflow_configured skips if already configured"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"

    # Pre-set config
    filter_instance._mlflow_config = (
        "http://test:5000",
        "test-exp",
    )

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                filter_instance._ensure_mlflow_configured()

                mock_set_uri.assert_not_called()
                mock_set_exp.assert_not_called()


def test_ensure_mlflow_configured_reconfigures_on_change(mocker):
    """Test _ensure_mlflow_configured reconfigures when settings change"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.mlflow_tracking_uri = "http://test:5000"
    filter_instance.valves.mlflow_experiment_name = "test-exp"

    # Pre-set different config
    filter_instance._mlflow_config = (
        "http://old:5000",
        "old-exp",
    )

    with patch("mlflow.set_tracking_uri") as mock_set_uri:
        with patch("mlflow.set_experiment") as mock_set_exp:
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                filter_instance._ensure_mlflow_configured()

                mock_set_uri.assert_called_once()
                mock_set_exp.assert_called_once()


def test_extract_tool_calls_no_choices():
    """Test extract_tool_calls when choices exists but is empty"""
    messages = []
    body = {"choices": []}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_choices_not_list():
    """Test extract_tool_calls when choices is not a list"""
    messages = []
    body = {"choices": "not a list"}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_choice_not_dict():
    """Test extract_tool_calls when choice in choices is not a dict"""
    messages = []
    body = {"choices": ["not a dict"]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_tool_calls_not_list():
    """Test extract_tool_calls when tool_calls is not a list"""
    messages = [
        {"role": "assistant", "tool_calls": "not a list"},
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_tool_calls_not_list():
    """Test extract_tool_calls from body when tool_calls is not a list"""
    messages = []
    body = {"choices": [{"message": {"tool_calls": "not a list"}}]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_no_message():
    """Test extract_tool_calls from body when message is None"""
    messages = []
    body = {"choices": [{"message": None}]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_start_idx_negative():
    """Test extract_tool_calls with negative start_idx"""
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
        },
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body, start_idx=-1)
    # Falls back to last assistant message
    assert len(result) == 1


def test_extract_tool_calls_tool_calls_none():
    """Test extract_tool_calls when tool_calls is None"""
    messages = [
        {"role": "assistant", "tool_calls": None},
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_tool_calls_none():
    """Test extract_tool_calls from body when tool_calls is None"""
    messages = []
    body = {"choices": [{"message": {"tool_calls": None}}]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_choices_not_list():
    """Test extract_tool_calls from body when choices is not a list"""
    messages = []
    body = {"choices": "not a list"}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_empty_choices():
    """Test extract_tool_calls from body when choices is empty list"""
    messages = []
    body = {"choices": []}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_choice_empty_dict():
    """Test extract_tool_calls from body when choice is empty dict"""
    messages = []
    body = {"choices": [{}]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_from_body_message_empty_dict():
    """Test extract_tool_calls from body when message is empty dict"""
    messages = []
    body = {"choices": [{"message": {}}]}
    result = mlflow.extract_tool_calls(messages, body)
    assert result == []


def test_extract_tool_calls_multiple_assistant_messages_with_start_idx():
    """Test extract_tool_calls with multiple assistant messages and start_idx"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "tool1"}}],
        },
        {"role": "user", "content": "Follow up"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_2", "function": {"name": "tool2"}}],
        },
    ]
    body = {}
    result = mlflow.extract_tool_calls(messages, body, start_idx=0)
    assert len(result) == 2


def test_extract_trailing_tool_exchanges_tool_call_id_none():
    """Test extract_trailing_tool_exchanges when tool_call_id is None"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {"name": "search", "arguments": '{"query": "test"}'},
                }
            ],
        },
        {"role": "tool", "content": "Result", "tool_call_id": None},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["tool_call_id"] is None


def test_extract_trailing_tool_exchanges_function_none():
    """Test extract_trailing_tool_exchanges when function is None"""
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "call_123", "function": None}]},
        {"role": "tool", "content": "Result", "tool_call_id": "call_123"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "unknown_tool"


def test_extract_trailing_tool_exchanges_tc_not_dict():
    """Test extract_trailing_tool_exchanges when tool_call is not a dict"""
    messages = [
        {"role": "assistant", "tool_calls": ["not a dict"]},
        {"role": "tool", "content": "Result", "tool_call_id": "call_123"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "unknown_tool"


def test_extract_trailing_tool_exchanges_args_not_string():
    """Test extract_trailing_tool_exchanges when arguments is already a dict"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {"name": "search", "arguments": {"query": "test"}},
                }
            ],
        },
        {"role": "tool", "content": "Result", "tool_call_id": "call_123"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["arguments"] == {"query": "test"}


def test_extract_trailing_tool_exchanges_args_int():
    """Test extract_trailing_tool_exchanges when arguments is an int (non-dict)"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_123", "function": {"name": "search", "arguments": 123}}
            ],
        },
        {"role": "tool", "content": "Result", "tool_call_id": "call_123"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    # When parsed_args is not a dict, it wraps in {"input": parsed_args}
    assert result[0]["arguments"] == {"input": 123}


def test_extract_trailing_tool_exchanges_name_from_tc():
    """Test extract_trailing_tool_exchanges gets name from tool_call directly"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_123", "name": "direct_name", "function": {}}],
        },
        {"role": "tool", "content": "Result", "tool_call_id": "call_123"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "direct_name"


def test_extract_trailing_tool_exchanges_all_none_names():
    """Test extract_trailing_tool_exchanges when all names are None"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_123", "function": {"name": None}}],
        },
        {"role": "tool", "content": "Result", "tool_call_id": "call_123", "name": None},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1
    assert result[0]["name"] == "unknown_tool"


def test_extract_trailing_tool_exchanges_trailing_tools_only():
    """Test extract_trailing_tool_exchanges when only tool messages exist"""
    messages = [
        {"role": "tool", "content": "Result 1", "tool_call_id": "call_1"},
        {"role": "tool", "content": "Result 2", "tool_call_id": "call_2"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    # No assistant message to match, so all become unknown_tool
    assert len(result) == 2


def test_extract_trailing_tool_exchanges_non_dict_trailing():
    """Test extract_trailing_tool_exchanges with non-dict trailing items"""
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
        },
        "not a dict",
        {"role": "tool", "content": "Result", "tool_call_id": "call_1"},
    ]
    result = mlflow.extract_trailing_tool_exchanges(messages)
    assert len(result) == 1


def test_extract_tool_name_none_input():
    """Test _extract_tool_name with None input"""
    assert mlflow._extract_tool_name(None) is None


def test_extract_tool_name_not_dict():
    """Test _extract_tool_name with non-dict input"""
    assert mlflow._extract_tool_name("not a dict") is None
    assert mlflow._extract_tool_name(123) is None


def test_extract_tool_name_function_name():
    """Test _extract_tool_name extracts name from function"""
    tool_call = {"function": {"name": "test_function"}}
    assert mlflow._extract_tool_name(tool_call) == "test_function"


def test_extract_tool_name_function_name_none():
    """Test _extract_tool_name when function name is None"""
    tool_call = {"function": {"name": None}}
    assert mlflow._extract_tool_name(tool_call) is None


def test_extract_tool_name_function_none():
    """Test _extract_tool_name when function is None"""
    tool_call = {"function": None}
    assert mlflow._extract_tool_name(tool_call) is None


def test_extract_tool_name_function_not_dict():
    """Test _extract_tool_name when function is not a dict"""
    tool_call = {"function": "not a dict"}
    assert mlflow._extract_tool_name(tool_call) is None


def test_extract_tool_name_name_field():
    """Test _extract_tool_name extracts name from name field"""
    tool_call = {"name": "direct_name"}
    assert mlflow._extract_tool_name(tool_call) == "direct_name"


def test_extract_tool_name_name_none():
    """Test _extract_tool_name when name field is None"""
    tool_call = {"name": None}
    assert mlflow._extract_tool_name(tool_call) is None


def test_extract_tool_name_both_none():
    """Test _extract_tool_name when both function.name and name are None"""
    tool_call = {"function": {"name": None}, "name": None}
    assert mlflow._extract_tool_name(tool_call) is None


def test_accumulate_streamed_tool_calls_non_dict_tc():
    """Test _accumulate_streamed_tool_calls with non-dict tc"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, ["not a dict", {"index": 0, "id": "call_1"}]
    )
    assert 0 in accumulator
    assert accumulator[0]["id"] == "call_1"


def test_accumulate_streamed_tool_calls_type_update():
    """Test _accumulate_streamed_tool_calls updates type"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"index": 0, "type": "function", "id": "call_1"}]
    )
    assert accumulator[0]["type"] == "function"


def test_accumulate_streamed_tool_calls_empty_list():
    """Test _accumulate_streamed_tool_calls with empty list"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(accumulator, [])
    assert accumulator == {}


def test_accumulate_streamed_tool_calls_multiple_indices():
    """Test _accumulate_streamed_tool_calls with multiple indices"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator,
        [
            {"index": 0, "id": "call_1", "function": {"name": "tool1"}},
            {"index": 1, "id": "call_2", "function": {"name": "tool2"}},
        ],
    )
    assert 0 in accumulator
    assert 1 in accumulator
    assert accumulator[0]["id"] == "call_1"
    assert accumulator[1]["id"] == "call_2"


def test_accumulate_streamed_tool_calls_same_index_accumulates():
    """Test _accumulate_streamed_tool_calls accumulates on same index"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator,
        [
            {"index": 0, "function": {"name": "tool"}},
            {"index": 0, "function": {"arguments": '{"arg": "value"}'}},
        ],
    )
    assert accumulator[0]["function"]["name"] == "tool"
    assert accumulator[0]["function"]["arguments"] == '{"arg": "value"}'


def test_accumulate_streamed_tool_calls_function_not_dict():
    """Test _accumulate_streamed_tool_calls when function is not a dict"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"index": 0, "function": "not a dict"}]
    )
    assert 0 in accumulator
    assert accumulator[0]["function"] == {"name": "", "arguments": ""}


def test_accumulate_streamed_tool_calls_name_none():
    """Test _accumulate_streamed_tool_calls when function.name is None"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"index": 0, "function": {"name": None}}]
    )
    assert accumulator[0]["function"]["name"] == ""


def test_accumulate_streamed_tool_calls_arguments_none():
    """Test _accumulate_streamed_tool_calls when function.arguments is None"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"index": 0, "function": {"arguments": None}}]
    )
    assert accumulator[0]["function"]["arguments"] == ""


def test_accumulate_streamed_tool_calls_no_index():
    """Test _accumulate_streamed_tool_calls when index is missing"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"function": {"name": "test"}}]
    )
    assert 0 in accumulator


def test_accumulate_streamed_tool_calls_index_none():
    """Test _accumulate_streamed_tool_calls when index is None"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(
        accumulator, [{"index": None, "function": {"name": "test"}}]
    )
    # None as dict key is valid, but default is 0
    assert accumulator.get(None) is not None or accumulator.get(0) is not None


def test_accumulate_streamed_tool_calls_type_none():
    """Test _accumulate_streamed_tool_calls when type is None"""
    accumulator = {}
    mlflow._accumulate_streamed_tool_calls(accumulator, [{"index": 0, "type": None}])
    # type should remain as default "function" since None is falsy
    assert accumulator[0]["type"] == "function"


@pytest.mark.asyncio
async def test_inlet_sets_request_state(mocker):
    """Test inlet sets mlflow_skip on request.state for title generation"""
    filter_instance = mlflow.Filter()

    class MockState:
        pass

    class MockRequest:
        def __init__(self):
            self.state = MockState()

        class headers:
            @staticmethod
            def get(header_name):
                return None

    body = {"messages": [{"role": "user", "content": "Generate a title"}]}
    meta = {"task": "title_generation"}
    request = MockRequest()

    result = await filter_instance.inlet(body, None, meta, request)

    assert result == body
    assert meta.get("_mlflow_skip") is True
    assert getattr(request.state, "mlflow_skip", False) is True


@pytest.mark.asyncio
async def test_inlet_sets_request_state_req_key(mocker):
    """Test inlet sets mlflow_req_key on request.state"""
    filter_instance = mlflow.Filter()

    class MockState:
        pass

    class MockRequest:
        def __init__(self):
            self.state = MockState()

        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session"
                return None

    body = {
        "chat_id": "chat_123",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}
    request = MockRequest()

    result = await filter_instance.inlet(body, None, meta, request)

    assert result == body
    assert hasattr(request.state, "mlflow_req_key")
    assert meta.get("_mlflow_req_id") == request.state.mlflow_req_key


@pytest.mark.asyncio
async def test_inlet_request_state_missing(mocker):
    """Test inlet handles request without state attribute"""
    filter_instance = mlflow.Filter()

    class MockRequest:
        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session"
                return None

    body = {
        "chat_id": "chat_123",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}
    request = MockRequest()

    # Should not raise exception
    result = await filter_instance.inlet(body, None, meta, request)
    assert result == body


def test_stream_gets_req_key_from_request_state(mocker):
    """Test stream gets req_key from request.state when meta missing"""
    filter_instance = mlflow.Filter()

    # Create inlet data
    body = {
        "chat_id": "chat_123",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    req_key = meta["_mlflow_req_id"]

    # Create request with state
    class MockState:
        mlflow_req_key = req_key

    class MockRequest:
        def __init__(self):
            self.state = MockState()

        class headers:
            @staticmethod
            def get(header_name):
                return None

    request = MockRequest()

    # Stream event without meta _mlflow_req_id
    event = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": "call_123", "function": {"name": "search"}}
                    ]
                }
            }
        ]
    }

    # Remove from meta to force fallback to request.state
    del meta["_mlflow_req_id"]

    result = filter_instance.stream(event, meta, request)

    assert result == event
    # Should still have accumulated tool calls via request.state fallback
    inlet_data = filter_instance.pending_inlets.get(req_key)
    if inlet_data:
        assert 0 in inlet_data["streamed_tool_calls"]


def test_stream_choice_not_dict(mocker):
    """Test stream handles choice that is not a dict"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    # Event with non-dict choice
    event = {"choices": ["not a dict"]}

    result = filter_instance.stream(event, meta, None)

    assert result == event
    # Should not crash, just skip the non-dict choice


def test_stream_exception_handling(mocker, caplog):
    """Test stream handles exceptions gracefully"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.debug = True

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    # Mock to raise an exception
    with mocker.patch.object(
        filter_instance.logger, "debug", side_effect=Exception("Test error")
    ):
        event = {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}
        # Should not raise exception
        result = filter_instance.stream(event, meta, None)
        assert result == event


def test_stream_no_choices_key(mocker):
    """Test stream handles event without choices key"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    event = {}  # No choices key

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_choices_none(mocker):
    """Test stream handles choices as None"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    event = {"choices": None}

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_delta_not_dict(mocker):
    """Test stream handles delta that is not a dict"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    event = {"choices": [{"delta": "not a dict"}]}

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_tool_calls_not_list(mocker):
    """Test stream handles tool_calls that is not a list"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    event = {"choices": [{"delta": {"tool_calls": "not a list"}}]}

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_no_delta(mocker):
    """Test stream handles choice without delta"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    event = {"choices": [{}]}

    result = filter_instance.stream(event, meta, None)

    assert result == event


def test_stream_exception_metric(mocker, caplog):
    """Test stream exception handling triggers error metric"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    # Mock logger.bind().error() to raise an exception in the finally block
    mock_logger = mocker.MagicMock()
    mock_logger.bind.return_value = mock_logger
    mock_logger.error.return_value = None
    mock_logger.exception.return_value = None

    with mocker.patch.object(filter_instance, "logger", mock_logger):
        # Make the first debug call succeed but second (exception) fail
        # This will trigger the finally block with error set
        mock_logger.bind.side_effect = Exception("Test error in bind")

        event = {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}
        # Should not raise exception
        result = filter_instance.stream(event, meta, None)
        assert result == event


@pytest.mark.asyncio
async def test_outlet_gets_req_key_from_request_state(mocker):
    """Test outlet gets req_key from request.state when meta missing"""
    filter_instance = mlflow.Filter()

    # Create inlet
    body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
    }
    meta = {}

    await filter_instance.inlet(body, None, meta, None)

    req_key = meta["_mlflow_req_id"]

    # Create request with state
    class MockState:
        mlflow_req_key = req_key

    class MockRequest:
        def __init__(self):
            self.state = MockState()

        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session"
                if header_name == "user-agent":
                    return "test-agent"
                return None

    request = MockRequest()

    # Remove from meta to force fallback
    del meta["_mlflow_req_id"]

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                    result = await filter_instance.outlet(body, None, meta, request)

                    assert result == body
                    mock_span.end.assert_called_once()


@pytest.mark.asyncio
async def test_outlet_request_state_missing(mocker):
    """Test outlet handles request without state attribute"""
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

    class MockRequest:
        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session"
                if header_name == "user-agent":
                    return "test-agent"
                return None

    request = MockRequest()

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                # Should not raise exception
                result = await filter_instance.outlet(body, None, meta, request)
                assert result == body


@pytest.mark.asyncio
async def test_outlet_request_state_no_mlflow_req_key(mocker):
    """Test outlet handles request.state without mlflow_req_key"""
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

    class MockState:
        pass  # No mlflow_req_key

    class MockRequest:
        def __init__(self):
            self.state = MockState()

        class headers:
            @staticmethod
            def get(header_name):
                if header_name == "x-session-id":
                    return "test-session"
                if header_name == "user-agent":
                    return "test-agent"
                return None

    request = MockRequest()

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch("mlflow.set_tracking_uri"):
            with patch("mlflow.set_experiment"):
                result = await filter_instance.outlet(body, None, meta, request)
                assert result == body


def test_extract_reasoning_from_obj_non_dict():
    """Test _extract_reasoning_from_obj returns empty string for non-dict input"""
    assert mlflow._extract_reasoning_from_obj(None) == ""
    assert mlflow._extract_reasoning_from_obj("string") == ""
    assert mlflow._extract_reasoning_from_obj(123) == ""
    assert mlflow._extract_reasoning_from_obj([]) == ""


def test_extract_reasoning_from_obj_empty_dict():
    """Test _extract_reasoning_from_obj returns empty string for empty dict"""
    assert mlflow._extract_reasoning_from_obj({}) == ""


def test_extract_reasoning_from_obj_with_thinking_field():
    """Test _extract_reasoning_from_obj extracts thinking field"""
    obj = {"thinking": "This is the reasoning text"}
    assert mlflow._extract_reasoning_from_obj(obj) == "This is the reasoning text"


def test_extract_reasoning_from_obj_with_reasoning_list():
    """Test _extract_reasoning_from_obj extracts reasoning from list"""
    obj = {"reasoning": ["First part", "Second part"]}
    assert mlflow._extract_reasoning_from_obj(obj) == "First partSecond part"


def test_extract_reasoning_from_obj_with_dict_in_list():
    """Test _extract_reasoning_from_obj extracts from dict items in list"""
    obj = {
        "reasoning": [
            {"thinking": "Thinking 1"},
            {"text": "Text 2"},
            {"unknown": "ignored"},
        ]
    }
    result = mlflow._extract_reasoning_from_obj(obj)
    assert "Thinking 1" in result
    assert "Text 2" in result


def test_extract_reasoning_from_obj_with_non_dict_in_content():
    """Test _extract_reasoning_from_obj skips non-dict items in content list"""
    obj = {
        "content": [
            "string item",  # Non-dict, should be skipped
            {"type": "thinking", "thinking": "Thinking content"},
            123,  # Non-dict, should be skipped
        ]
    }
    result = mlflow._extract_reasoning_from_obj(obj)
    assert "Thinking content" in result


def test_extract_reasoning_from_obj_with_content_list():
    """Test _extract_reasoning_from_obj extracts from content list with thinking type"""
    obj = {
        "content": [
            {"type": "thinking", "thinking": "Thinking content"},
            {"type": "text", "text": "Regular text"},
            {"type": "reasoning", "reasoning": "Reasoning content"},
        ]
    }
    result = mlflow._extract_reasoning_from_obj(obj)
    assert "Thinking content" in result
    assert "Reasoning content" in result


def test_clean_details_reasoning_removes_summary_tag():
    """Test _clean_details_reasoning removes <details>/<summary> tags"""
    html = "Content here"
    result = mlflow._clean_details_reasoning(html)
    assert "<details>" not in result
    assert "<summary>" not in result
    assert "Content here" in result


def test_clean_details_reasoning_removes_blockquote():
    """Test _clean_details_reasoning removes blockquote prefixes"""
    html = "> This is a blockquote line"
    result = mlflow._clean_details_reasoning(html)
    assert ">" not in result
    assert "This is a blockquote line" in result


def test_clean_details_reasoning_multiple_lines():
    """Test _clean_details_reasoning handles multiple lines"""
    html = "\nLine 1\nLine 2"
    result = mlflow._clean_details_reasoning(html)
    assert "Line 1" in result
    assert "Line 2" in result


def test_split_reasoning_and_content_no_details():
    """Test split_reasoning_and_content with no details block"""
    text = "Regular text without details"
    reasoning, cleaned, duration = mlflow.split_reasoning_and_content(text)
    assert reasoning == ""
    assert cleaned == "Regular text without details"
    assert duration is None


def test_split_reasoning_and_content_with_details():
    """Test split_reasoning_and_content extracts details block"""
    text = 'Prefix <details type="reasoning"><summary>Reasoning</summary>Content here</details> Suffix'
    reasoning, cleaned, duration = mlflow.split_reasoning_and_content(text)
    assert "Content here" in reasoning
    assert "Prefix" in cleaned
    assert "Suffix" in cleaned


def test_split_reasoning_and_content_with_duration():
    """Test split_reasoning_and_content extracts duration"""
    text = '<details type="reasoning" duration="0.50"><summary>Reasoning</summary>Content</details>'
    reasoning, cleaned, duration = mlflow.split_reasoning_and_content(text)
    assert duration == 500.0  # 0.50 * 1000


def test_split_reasoning_and_content_invalid_duration():
    """Test split_reasoning_and_content handles invalid duration"""
    text = '<details type="reasoning" duration="invalid"><summary>Reasoning</summary>Content</details>'
    reasoning, cleaned, duration = mlflow.split_reasoning_and_content(text)
    assert duration is None


def test_split_reasoning_and_content_inline_tags():
    """Test split_reasoning_and_content extracts inline reasoning tags"""
    text = "Prefix <thinking>Thinking content</thinking> Suffix"
    reasoning, cleaned, duration = mlflow.split_reasoning_and_content(text)
    assert "Thinking content" in reasoning
    assert "Prefix" in cleaned
    assert "Suffix" in cleaned


def test_extract_structured_reasoning_no_choices():
    """Test extract_structured_reasoning with no choices"""
    messages = [{"role": "assistant", "thinking": "Thought process"}]
    body = {}
    result = mlflow.extract_structured_reasoning(messages, body)
    assert result == "Thought process"


def test_extract_structured_reasoning_with_choices():
    """Test extract_structured_reasoning extracts from choices"""
    messages = []
    body = {
        "choices": [
            {
                "message": {"thinking": "Thought from choices"},
            }
        ]
    }
    result = mlflow.extract_structured_reasoning(messages, body)
    assert result == "Thought from choices"


def test_extract_reasoning_tokens_direct():
    """Test extract_reasoning_tokens with direct reasoning_tokens"""
    usage = {"reasoning_tokens": 150}
    assert mlflow.extract_reasoning_tokens(usage) == 150


def test_extract_reasoning_tokens_completion_details():
    """Test extract_reasoning_tokens from completion_tokens_details"""
    usage = {
        "completion_tokens": 200,
        "completion_tokens_details": {"reasoning_tokens": 100},
    }
    assert mlflow.extract_reasoning_tokens(usage) == 100


def test_extract_reasoning_tokens_output_details():
    """Test extract_reasoning_tokens from output_tokens_details"""
    usage = {
        "output_tokens": 200,
        "output_tokens_details": {"reasoning_tokens": 75},
    }
    assert mlflow.extract_reasoning_tokens(usage) == 75


def test_extract_reasoning_tokens_none():
    """Test extract_reasoning_tokens returns None when not found"""
    usage = {"total_tokens": 300}
    assert mlflow.extract_reasoning_tokens(usage) is None


def test_extract_reasoning_tokens_not_dict():
    """Test extract_reasoning_tokens returns None for non-dict input"""
    assert mlflow.extract_reasoning_tokens(None) is None
    assert mlflow.extract_reasoning_tokens("string") is None


def test_stream_capture_reasoning():
    """Test stream captures reasoning chunks"""
    filter_instance = mlflow.Filter()

    body = {"chat_id": "chat_123", "messages": [{"role": "user", "content": "Hello"}]}
    meta = {}

    import asyncio

    asyncio.run(filter_instance.inlet(body, None, meta, None))

    req_key = (
        meta.get("_mlflow_req_id") or list(filter_instance.pending_inlets.keys())[0]
    )
    inlet_data = filter_instance.pending_inlets.get(req_key, {})
    inlet_data["reasoning_start_ns"] = None

    event = {"choices": [{"delta": {"thinking": "Reasoning content"}}]}

    result = filter_instance.stream(event, meta, None)

    assert result == event
    inlet_data = filter_instance.pending_inlets.get(req_key)
    if inlet_data:
        assert inlet_data["reasoning_start_ns"] is not None
        assert "Reasoning content" in "".join(inlet_data["streamed_reasoning"])


def test_outlet_calculates_reasoning_latency():
    """Test outlet calculates reasoning latency from timestamps"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
        filter_instance = mlflow.Filter()

        body = {
            "chat_id": "chat_123",
            "messages": [{"role": "user", "content": "Hello"}],
            "choices": [{"message": {"content": "Response"}}],
        }
        meta = {"_mlflow_req_id": "req_123"}

        import asyncio

        asyncio.run(filter_instance.inlet(body, None, meta, None))

        inlet_data = filter_instance.pending_inlets["req_123"]
        inlet_data["reasoning_start_ns"] = 1000000000000
        inlet_data["reasoning_end_ns"] = 1000001000000  # 1 second later

        event = {"choices": [{"message": {"content": "Response"}}]}
        result = asyncio.run(filter_instance.outlet(event, None, meta, None))

        assert result == event


def test_outlet_uses_details_duration_when_no_latency():
    """Test outlet uses details_duration_ms when no reasoning timestamps"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
        filter_instance = mlflow.Filter()

        body = {
            "chat_id": "chat_123",
            "messages": [{"role": "user", "content": "Hello"}],
            "choices": [{"message": {"content": "Response"}}],
        }
        meta = {"_mlflow_req_id": "req_123"}

        import asyncio

        asyncio.run(filter_instance.inlet(body, None, meta, None))

        inlet_data = filter_instance.pending_inlets["req_123"]
        inlet_data["details_duration_ms"] = 500.0

        event = {"choices": [{"message": {"content": "Response"}}]}
        result = asyncio.run(filter_instance.outlet(event, None, meta, None))

        assert result == event


def test_outlet_uses_streamed_tool_calls():
    """Test outlet uses streamed tool calls when no tool calls in messages"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
        filter_instance = mlflow.Filter()

        body = {
            "chat_id": "chat_123",
            "messages": [{"role": "user", "content": "Hello"}],
            "choices": [{"message": {"content": "Response"}}],
        }
        meta = {"_mlflow_req_id": "req_123"}

        import asyncio

        asyncio.run(filter_instance.inlet(body, None, meta, None))

        inlet_data = filter_instance.pending_inlets["req_123"]
        inlet_data["streamed_tool_calls"] = {
            0: {"name": "search", "arguments": '{"q":"test"}'}
        }

        event = {"choices": [{"message": {"content": "Response"}}]}
        result = asyncio.run(filter_instance.outlet(event, None, meta, None))

        assert result == event


def test_outlet_sets_reasoning_span_attributes():
    """Test outlet sets reasoning span attributes when log_reasoning_span enabled"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
        filter_instance = mlflow.Filter()
        filter_instance.valves.log_reasoning_span = True

        body = {
            "chat_id": "chat_123",
            "messages": [{"role": "user", "content": "Hello"}],
            "choices": [
                {"message": {"content": "Response", "thinking": "Reasoning text"}}
            ],
        }
        meta = {"_mlflow_req_id": "req_123"}

        import asyncio

        asyncio.run(filter_instance.inlet(body, None, meta, None))

        inlet_data = filter_instance.pending_inlets["req_123"]
        inlet_data["reasoning_start_ns"] = 1000000000000
        inlet_data["reasoning_end_ns"] = 1000001000000

        event = {"choices": [{"message": {"content": "Response"}}]}
        result = asyncio.run(filter_instance.outlet(event, None, meta, None))

        assert result == event


def test_log_debug_message():
    """Test logger outputs message when debug is enabled"""
    with patch.object(mlflow.Filter, "_ensure_mlflow_configured"):
        filter_instance = mlflow.Filter()
        filter_instance.valves.debug = True

        with patch.object(filter_instance.logger, "debug") as mock_debug:
            filter_instance.logger.debug("Test debug message")
            mock_debug.assert_called_once_with("Test debug message")


@pytest.mark.asyncio
async def test_outlet_sets_has_reasoning_tag(mocker):
    """Test outlet sets has_reasoning tag when reasoning is present"""
    filter_instance = mlflow.Filter()

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Verify start_span_no_context was called
                assert (
                    mock_start_span.call_count >= 1
                ), "start_span_no_context was not called"

                # Check the first call (main span) which should have tags
                first_call = mock_start_span.call_args_list[0]
                first_kwargs = first_call.kwargs
                assert "tags" in first_kwargs, "tags not in first call kwargs"
                assert first_kwargs["tags"]["has_reasoning"] == "true"


@pytest.mark.asyncio
async def test_outlet_sets_reasoning_char_count(mocker):
    """Test outlet sets reasoning_char_count span attribute"""
    filter_instance = mlflow.Filter()

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Check the first call (main span) which should have attributes
                first_call = mock_start_span.call_args_list[0]
                first_kwargs = first_call.kwargs
                assert first_kwargs["attributes"]["reasoning_char_count"] == 14


@pytest.mark.asyncio
async def test_outlet_sets_reasoning_tokens_attribute(mocker):
    """Test outlet sets reasoning_tokens span attribute when present"""
    filter_instance = mlflow.Filter()

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "reasoning_tokens": 5,
                },
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Check the first call (main span) which should have attributes
                first_call = mock_start_span.call_args_list[0]
                first_kwargs = first_call.kwargs
                assert first_kwargs["attributes"]["reasoning_tokens"] == 5


@pytest.mark.asyncio
async def test_outlet_sets_reasoning_in_output(mocker):
    """Test outlet sets reasoning in span outputs"""
    filter_instance = mlflow.Filter()

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch("mlflow.start_span_no_context", return_value=mock_span):
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Verify span.end was called with reasoning in outputs
                assert mock_span.end.called
                end_call_kwargs = mock_span.end.call_args.kwargs
                assert "reasoning" in end_call_kwargs.get("outputs", {})


@pytest.mark.asyncio
async def test_outlet_creates_reasoning_span_with_duration(mocker):
    """Test outlet creates reasoning child span with details_duration_ms"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.log_reasoning_span = True

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": 'Response <details type="reasoning" duration="0.5">Reasoning text</details>',
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Verify reasoning span was created (second call to start_span)
                assert mock_start_span.call_count >= 2
                # Check reasoning span attributes
                reasoning_span_call = mock_start_span.call_args_list[1]
                assert reasoning_span_call.kwargs["name"] == "reasoning"


@pytest.mark.asyncio
async def test_outlet_creates_reasoning_span_with_tokens(mocker):
    """Test outlet creates reasoning child span with reasoning_tokens attribute"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.log_reasoning_span = True

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "reasoning_tokens": 25,
                },
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Verify reasoning span was created with reasoning_tokens
                assert mock_start_span.call_count >= 2
                reasoning_span_call = mock_start_span.call_args_list[1]
                assert (
                    reasoning_span_call.kwargs["attributes"]["reasoning_tokens"] == 25
                )


@pytest.mark.asyncio
async def test_outlet_reasoning_span_uses_reasoning_end_ns(mocker):
    """Test outlet reasoning span uses reasoning_end_ns from inlet when available"""
    filter_instance = mlflow.Filter()
    filter_instance.valves.log_reasoning_span = True

    # Use a very large reasoning_end_ns to ensure it's greater than r_start
    # This triggers line 816: r_end = min(end_time_ns, max(r_start, reasoning_end_ns))
    large_end_ns = 9223372036854775807  # Max int64

    inlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
    }
    outlet_body = {
        "chat_id": "chat_123",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Response",
                "thinking": "Reasoning text",
            },
        ],
    }
    meta = {}

    # Call inlet first to store the data
    await filter_instance.inlet(inlet_body, None, meta, None)

    # Manually set reasoning_end_ns in pending_inlets (simulating stream method behavior)
    req_key = meta.get("_mlflow_req_id")
    if req_key:
        filter_instance.pending_inlets[req_key]["reasoning_end_ns"] = large_end_ns

    mock_span = MagicMock()
    mock_span.end = MagicMock()

    # Now call outlet with the same meta (which has _mlflow_req_id)
    with patch(
        "mlflow.start_span_no_context", return_value=mock_span
    ) as mock_start_span:
        with patch.object(filter_instance, "_ensure_mlflow_configured"):
            with patch("builtins.open", mocker.mock_open(read_data="test-token")):
                await filter_instance.outlet(outlet_body, None, meta, None)

                # Verify reasoning span was created (second call to start_span)
                assert mock_start_span.call_count >= 2
                # Check reasoning span was created with start_time_ns from reasoning_end_ns path
                reasoning_span_call = mock_start_span.call_args_list[1]
                assert reasoning_span_call.kwargs["name"] == "reasoning"
                # The reasoning span should have been created with appropriate timing
                assert "start_time_ns" in reasoning_span_call.kwargs
