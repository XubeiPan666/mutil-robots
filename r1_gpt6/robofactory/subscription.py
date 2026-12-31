"""Subscription checks for standard-speed RoboFactory per-arm reviews."""
import hashlib
import tempfile

from ..upstream.transport import StdioAppServer


def check_account(account, expected=None):
    if not account or account.get("type") != "chatgpt" or not account.get("email"):
        raise RuntimeError("ChatGPT subscription required")
    digest = hashlib.sha256(account["email"].strip().lower().encode()).hexdigest()
    if expected and digest != expected:
        raise RuntimeError("Subscription identity changed")
    return digest


def check_tier(config):
    if (config.get("features", {}).get("fast_mode") is not False
            or "service_tier" not in config or config["service_tier"] not in (None, "default")):
        raise RuntimeError("Cannot verify standard speed")


def read_quota(expected):
    """Read subscription metadata only, without a thread, turn or model call."""
    with tempfile.TemporaryDirectory(prefix="rf-quota-") as tmp:
        rpc = StdioAppServer(["/data6/pxb/codex-homes/bin/codex-suger", "-c",
                              "features.fast_mode=false", "app-server", "--stdio"], tmp)
        try:
            rpc.request("initialize", dict(clientInfo=dict(name="rf-quota-check", version="1"),
                                            capabilities=dict(experimentalApi=True)), 15)
            rpc.notify("initialized", {})
            account = rpc.request("account/read", {"refreshToken": False}, 20)["account"]
            digest = check_account(account, expected)
            check_tier(rpc.request("config/read", {"includeLayers": False}, 15)["config"])
            data = rpc.request("account/rateLimits/read", {}, 25)
            limits = (data.get("rateLimitsByLimitId") or {}).get("codex") or data["rateLimits"]
            if limits.get("limitId") != "codex":
                raise RuntimeError("Unexpected rate limit")
            return digest, [limits[name] for name in ("primary", "secondary") if limits.get(name)]
        finally:
            rpc.close()
