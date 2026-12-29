"""Opt-in process recovery for synchronous RoboFactory Codex reviews only."""

import json
from pathlib import Path
import random
import time
from types import SimpleNamespace


class TransportFailure(RuntimeError):
    """The dispatcher must keep this episode unscored."""


def classify(exc):
    text = str(exc).lower()
    if any(k in text for k in ("usage limit", "usage_limit", "quota", "401", "unauthorized",
                               "429", "rate_limit", "not logged in", "token_expired", "out of credits")):
        return None
    if isinstance(exc, TimeoutError):
        return "deadline" if "turn event" in text else "rpc_timeout"
    if isinstance(exc, (EOFError, ConnectionError)) or "stdout closed" in text:
        return "disconnected"
    if text.startswith("codex review failed:"):
        if "bad request" in text:
            return "bad_request"
        if any(k in text for k in ("websocket", "disconnected", "connection reset",
                                   "stream closed", "timed out", "server error", "unexpected eof")):
            return "disconnected"
        if "context length" in text or "context window" in text:
            return "context_limit"
    return None


def recovering(base):
    """Wrap only the RPC step. The caller still owns validation, R1 and env.step."""
    class RecoveringReviewer:
        def __init__(self, directory, timeout, *, factory, instructions):
            self.cwd = Path(directory)
            self.open = lambda: base(directory, timeout, factory=factory, instructions=instructions)
            self.client = None
            self.rpc = SimpleNamespace(total=None, limits=None)
            self.offset = {}
            self.full_request = None
            self.resets = 0

        def _log(self, event, **fields):
            with (self.cwd / "transport.jsonl").open("a", encoding="utf8") as out:
                print(json.dumps(dict(ts=time.time(), event=event, **fields)), file=out)

        def _meter(self):
            rpc = self.client.rpc
            total = dict(self.offset)
            for key, value in (rpc.total or {}).items():
                if isinstance(value, int):
                    total[key] = total.get(key, 0) + value
            self.rpc.total = total or None
            self.rpc.limits = rpc.limits or self.rpc.limits

        def close(self):
            if self.client is None:
                return
            client = self.client
            client.close()  # StdioAppServer terminates its process group and waits.
            if client.rpc.process.poll() is None:
                raise TransportFailure("Codex RPC process still running")
            self._meter()
            self.offset = dict(self.rpc.total or {})
            self.client = None

        def review_content(self, prompt, images, schema):
            if images:
                self.full_request = (prompt, images, schema)
            payload = (prompt, images, schema)
            for attempt in range(3):
                start = time.monotonic()
                try:
                    if self.client is None:
                        self.client = self.open()
                    reply = self.client.review_content(*payload)
                except (TimeoutError, EOFError, ConnectionError, RuntimeError) as exc:
                    cause = classify(exc)
                    if cause is None:
                        raise
                    self._log("error", error=cause, attempt=attempt + 1,
                              seconds=time.monotonic() - start)
                    self.close()
                    # Never replay a bare validation correction without its original input.
                    if attempt == 2 or self.resets >= 4 or self.full_request is None:
                        raise TransportFailure("Codex RPC recovery exhausted: " + cause) from exc
                    self.resets += 1
                    payload = self.full_request
                    delay = random.uniform(4, 8) * (2 ** attempt)
                    self._log("restart", delay=delay, resets=self.resets)
                    time.sleep(delay)
                else:
                    self._meter()
                    self._log("reply", attempt=attempt + 1, seconds=time.monotonic() - start)
                    return reply

    return RecoveringReviewer
