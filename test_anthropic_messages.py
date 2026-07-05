import json

from multiplex.server import (
    _anthropic_body,
    _anthropic_stream,
    _anthropic_tools,
    _messages_from_anthropic,
)


class Backend:
    model_id = "tiny"

    def stream_message_parts(self, *_args, **_kwargs):
        yield "content", "hello"


def _events(stream):
    out = []
    for raw in stream:
        event = None
        data = None
        for line in raw.strip().splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        out.append((event, data))
    return out


def test_anthropic_messages_translate_text_and_tool_result():
    body = {
        "system": "be direct",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "u1", "content": "ok"}
                ],
            },
        ],
    }

    assert _messages_from_anthropic(body) == [
        {"role": "system", "content": "be direct"},
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "u1", "content": "ok"},
    ]


def test_anthropic_tools_convert_to_function_tools():
    assert _anthropic_tools([
        {"name": "read", "description": "Read file", "input_schema": {"type": "object"}}
    ]) == [{
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read file",
            "parameters": {"type": "object"},
        },
    }]


def test_anthropic_body_maps_tool_use():
    body = _anthropic_body(Backend(), "use tool", [{
        "id": "call_1",
        "function": {"name": "read", "arguments": "{\"path\":\"a.py\"}"},
    }])

    assert body["stop_reason"] == "tool_use"
    assert body["content"][0] == {"type": "text", "text": "use tool"}
    assert body["content"][1]["type"] == "tool_use"
    assert body["content"][1]["input"] == {"path": "a.py"}


def test_anthropic_stream_event_order_for_text():
    events = _events(_anthropic_stream(Backend(), [{"role": "user", "content": "hi"}], 8))
    names = [name for name, _data in events]

    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "hello"}
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"
