import threading
import time

from multiplex.server import SSE_KEEPALIVE, _write_sse


def test_keepalive_while_generator_is_silent():
    def gen():
        yield "a"
        time.sleep(0.35)          # a long prefill
        yield "b"

    out = []
    _write_sse(gen(), out.append, keepalive=0.1)
    assert out[0] == "a" and out[-1] == "b"
    assert SSE_KEEPALIVE in out[1:-1]


def test_no_keepalive_when_events_flow():
    out = []
    _write_sse(iter(["a", "b", "c"]), out.append, keepalive=1.0)
    assert out == ["a", "b", "c"]


def test_generator_error_reaches_writer():
    def gen():
        yield "a"
        raise RuntimeError("boom")

    out = []
    try:
        _write_sse(gen(), out.append, keepalive=1.0)
    except RuntimeError as e:
        assert str(e) == "boom"
    else:
        raise AssertionError("error swallowed")
    assert out == ["a"]


def test_write_failure_closes_generator():
    closed = threading.Event()

    def gen():
        try:
            while True:
                yield "x"
                time.sleep(0.01)
        finally:
            closed.set()

    def write(ev):
        raise BrokenPipeError

    try:
        _write_sse(gen(), write, keepalive=1.0)
    except BrokenPipeError:
        pass
    assert closed.wait(1.0)
