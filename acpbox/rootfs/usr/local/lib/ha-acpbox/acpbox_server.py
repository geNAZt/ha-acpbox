"""ACPBox launcher shim exposing Antigravity ACP models and per-request model switching."""

from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Any

import acpbox.acp_stdio as acp_stdio
import acpbox.main as acpbox_main
from acpbox.config import Config

logger = logging.getLogger(__name__)

_MAX_TRACKED_SESSIONS = 64
_PATCHED = False
_SESSION_META: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _extract_session_meta(new_result: dict[str, Any]) -> dict[str, Any]:
    """Extract available models, model configOptions, and modes from ACP session/new."""
    available_models: list[str] = []
    models_obj = new_result.get("models")
    if isinstance(models_obj, dict):
        for item in models_obj.get("availableModels") or []:
            if isinstance(item, dict) and item.get("modelId"):
                available_models.append(str(item["modelId"]))

    config_model_id: str | None = None
    config_model_values: list[str] = []
    for opt in new_result.get("configOptions") or []:
        if not isinstance(opt, dict):
            continue
        if opt.get("category") == "model" or opt.get("id") == "model":
            if opt.get("id"):
                config_model_id = str(opt["id"])
            for choice in opt.get("options") or []:
                if isinstance(choice, dict) and choice.get("value"):
                    config_model_values.append(str(choice["value"]))
            break

    available_modes: list[str] = []
    modes_obj = new_result.get("modes")
    if isinstance(modes_obj, dict):
        for item in modes_obj.get("availableModes") or []:
            if isinstance(item, dict) and item.get("id"):
                available_modes.append(str(item["id"]))

    return {
        "available_models": available_models,
        "config_model_id": config_model_id,
        "config_model_values": config_model_values,
        "available_modes": available_modes,
    }


def _remember_session(session_id: str, meta: dict[str, Any]) -> None:
    """Store session metadata in a bounded LRU map."""
    if session_id in _SESSION_META:
        _SESSION_META.move_to_end(session_id)
    _SESSION_META[session_id] = meta
    while len(_SESSION_META) > _MAX_TRACKED_SESSIONS:
        _SESSION_META.popitem(last=False)


def _rewrite_set_mode(
    method: str,
    params: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Rewrite ACP session/set_mode into session/set_model or session/set_config_option."""
    if method != "session/set_mode" or not isinstance(params, dict):
        return method, params

    sid = params.get("sessionId")
    mode_id = params.get("modeId")
    if not sid or not mode_id:
        return method, params

    sid_str = str(sid)
    requested = str(mode_id)
    meta = _SESSION_META.pop(sid_str, None)

    if meta and requested in meta["available_models"]:
        return "session/set_model", {"sessionId": sid_str, "modelId": requested}

    if (
        meta
        and meta["config_model_id"]
        and requested in meta["config_model_values"]
    ):
        return (
            "session/set_config_option",
            {
                "sessionId": sid_str,
                "configId": meta["config_model_id"],
                "value": requested,
            },
        )

    if meta and requested in meta["available_modes"]:
        return method, params

    return "session/set_model", {"sessionId": sid_str, "modelId": requested}


def apply_patch() -> None:
    """Idempotently patch ACPBox to expose and switch real ACP models."""
    global _PATCHED
    if _PATCHED:
        return

    orig_request = acp_stdio._request

    async def patched_request(
        writer: Any,
        reader: Any,
        msg_id: int,
        method: str,
        params: dict[str, Any] | None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        rewritten_method, rewritten_params = _rewrite_set_mode(method, params)
        result = await orig_request(
            writer,
            reader,
            msg_id,
            rewritten_method,
            rewritten_params,
            timeout=timeout,
        )
        if rewritten_method == "session/new" and isinstance(result, dict):
            sid = result.get("sessionId")
            if sid:
                _remember_session(str(sid), _extract_session_meta(result))
        return result

    async def patched_get_agent_models_unsafe(self: acp_stdio.AcpRunner) -> list[str]:
        if not self._stdin_writer or not self._stdout_reader:
            raise acp_stdio.AcpStdioError("ACP process not started")
        await self._do_initialize()
        new_result = await acp_stdio._request(
            self._stdin_writer,
            self._stdout_reader,
            self._next_id,
            "session/new",
            {"cwd": self._workspace_dir, "mcpServers": []},
            timeout=30.0,
        )
        self._next_id += 1
        meta = _extract_session_meta(new_result if isinstance(new_result, dict) else {})
        for candidate in (
            meta["available_models"],
            meta["config_model_values"],
            meta["available_modes"],
        ):
            if candidate:
                return candidate
        return ["default"]

    acp_stdio._request = patched_request
    acp_stdio.AcpRunner._get_agent_models_unsafe = patched_get_agent_models_unsafe
    _PATCHED = True
    logger.info("Applied HA ACPBox Antigravity model-selection patch")


def create_app(config_path: str | None = None):
    """Create the patched ACPBox FastAPI app (used as uvicorn factory for workers > 1)."""
    apply_patch()
    return acpbox_main.create_app(config_path)


def run() -> None:
    """Start uvicorn with the Antigravity model-selection patch enabled."""
    apply_patch()
    config = Config.load(None)
    import uvicorn

    extra = acpbox_main._uvicorn_extra_kwargs(config)
    if config.gateway.workers > 1:
        uvicorn.run(
            "acpbox_server:create_app",
            factory=True,
            host=config.gateway.host,
            port=config.gateway.port,
            workers=config.gateway.workers,
            **extra,
        )
    else:
        app = create_app(None)
        uvicorn.run(
            app,
            host=config.gateway.host,
            port=config.gateway.port,
            **extra,
        )


if __name__ == "__main__":
    run()
