"""OpenAI-compatible HTTP bridge for the Chat TE backend.

Registered directly on ComfyUI's own PromptServer (same process, same port --
no separate server to run). `POST /v1/chat/completions` intentionally mirrors
the wire format ComfyUI-Workflow-Studio's AI TOOL chat pane already sends to
LM Studio / Lemonade-style backends, so pointing that panel's backend URL at
this ComfyUI instance works without changes on that side.
"""

import asyncio
import contextlib
import json
import logging
import math
import threading
import time
import uuid

from aiohttp import web

from .model_filenames import is_supported_filename, is_wevisone_filename
from .turn import ChatCancelled, TurnTimeoutError, comfy_turn

logger = logging.getLogger(__name__)


def setup_routes(app: web.Application):
    app.router.add_get("/chat_te/text_encoders", handle_list_text_encoders)
    app.router.add_get("/chat_te/status", handle_status)
    app.router.add_post("/chat_te/load", handle_load)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_get("/v1/models", handle_models)


async def handle_list_text_encoders(request: web.Request) -> web.Response:
    import folder_paths

    names = list(folder_paths.get_filename_list("text_encoders"))
    try:
        names += folder_paths.get_filename_list("clip_gguf")
    except Exception:
        pass  # ComfyUI-GGUF not installed -- no .gguf files registered under this key
    names = sorted(set(n for n in names if is_supported_filename(n)))
    return web.json_response({"text_encoders": names})


async def handle_status(request: web.Request) -> web.Response:
    from .chat_state import STATE

    return web.json_response({
        "loaded": STATE.is_loaded(),
        "model_name": STATE.model_name,
        "source": STATE.source,
    })


async def handle_load(request: web.Request) -> web.Response:
    from . import gguf_support
    from .chat_state import STATE, ChatBackendUnsupportedError, load_wevisone_state_dict

    try:
        body = await request.json()
        model_name = body.get("model_name")
        if not model_name:
            return web.json_response({"error": "model_name is required"}, status=400)

        import comfy.sd
        import folder_paths

        path = folder_paths.get_full_path("text_encoders", model_name)
        if not path:
            return web.json_response({"error": f"text encoder not found: {model_name}"}, status=404)

        def _load():
            if gguf_support.is_gguf_path(path):
                return gguf_support.load_gguf_clip(path, comfy.sd.CLIPType.QWEN_IMAGE)
            options = {
                "embedding_directory": folder_paths.get_folder_paths("embeddings"),
                "clip_type": comfy.sd.CLIPType.QWEN_IMAGE,
            }
            if is_wevisone_filename(model_name):
                sd = load_wevisone_state_dict(path)
                clip = comfy.sd.load_text_encoder_state_dicts([sd], **options)
            else:
                clip = comfy.sd.load_clip(ckpt_paths=[path], **options)
            return clip, None  # lm_head, if missing, is read from disk by chat_state.py itself

        def _load_and_register():
            # Turn first, STATE.lock second (inside set_clip): the loader node takes that lock
            # while its workflow holds the turn, so the opposite order could deadlock.
            with comfy_turn():
                clip, lm_head_weight = _load()
                STATE.set_clip(clip, model_name=model_name, source="panel", model_path=path, lm_head_weight=lm_head_weight)

        await asyncio.to_thread(_load_and_register)
        return web.json_response({"status": "ok", "model_name": model_name})
    except (ChatBackendUnsupportedError, gguf_support.GGUFSupportUnavailableError) as e:
        logger.warning("Chat TE: unsupported ComfyUI install: %s", e)
        return web.json_response({"error": str(e)}, status=400)
    except TurnTimeoutError as e:
        return web.json_response({"error": str(e)}, status=503)
    except Exception as e:
        logger.exception("Chat TE: failed to load model")
        return web.json_response({"error": str(e)}, status=500)


async def handle_models(request: web.Request) -> web.Response:
    from .chat_state import STATE

    model_id = STATE.model_name or "qwen2.5-vl-chat-te"
    return web.json_response({"object": "list", "data": [{"id": model_id, "object": "model"}]})


@contextlib.contextmanager
def _locked(lock, cancel):
    """`with lock:` that gives up with ChatCancelled once `cancel` is set."""
    while not lock.acquire(timeout=0.2):
        if cancel.is_set():
            raise ChatCancelled("Stopped")
    try:
        yield
    finally:
        lock.release()


async def _stream_chat(request: web.Request, run, model_id: str) -> web.StreamResponse:
    """Answer with OpenAI-style server-sent events while run(on_start, on_partial, cancel)
    generates in a thread.

    Closing the connection is the way to stop: it ends the generation at the next
    token, or the wait for a running workflow. Two additions to the OpenAI format,
    both ignored by other clients: the comment ": generating" when the wait is over,
    and `chat_te.content`, the complete reply, in the last chunk. The latter matters
    in the rare case that finished output reads differently from its beginning (a
    reply that turns out to have been reasoning, closed by a lone </think>)."""
    response = web.StreamResponse(headers={
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })
    base = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_id}
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()
    cancel = threading.Event()
    sent = {"content": "", "reasoning_content": ""}

    async def send(payload):
        await response.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))

    async def send_delta(delta, finish_reason=None, **extra):
        await send({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}], **extra})

    async def send_growth(key, text):
        if len(text) > len(sent[key]) and text.startswith(sent[key]):
            new, sent[key] = text[len(sent[key]):], text
            await send_delta({key: new})

    def post(event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    task = asyncio.create_task(asyncio.to_thread(
        run, lambda: post(("start",)), lambda content, reasoning: post(("partial", content, reasoning)), cancel))
    task.add_done_callback(lambda _task: events.put_nowait(("end",)))
    try:
        await response.prepare(request)
        await send_delta({"role": "assistant", "content": ""})
        quiet_since = loop.time()
        while True:
            try:
                event = await asyncio.wait_for(events.get(), 0.5)
            except asyncio.TimeoutError:
                if request.transport is None or request.transport.is_closing():
                    raise ConnectionResetError("client went away")
                if loop.time() - quiet_since > 10:
                    await response.write(b": waiting\n\n")
                    quiet_since = loop.time()
                continue
            quiet_since = loop.time()
            if event[0] == "start":
                await response.write(b": generating\n\n")
            elif event[0] == "partial":
                await send_growth("reasoning_content", event[2])
                await send_growth("content", event[1])
            else:
                break

        try:
            result = task.result()
        except (TurnTimeoutError, ChatCancelled) as e:
            await send({"error": {"message": str(e)}})
        except Exception as e:
            logger.error("Chat TE: generation failed", exc_info=e)
            await send({"error": {"message": str(e)}})
        else:
            await send_growth("content", result.content)
            finish_reason = "length" if result.truncated else "stop"
            if result.tool_calls:
                await send_delta({"tool_calls": [{"index": i, **call} for i, call in enumerate(result.tool_calls)]})
                finish_reason = "tool_calls"
            await send_delta({}, finish_reason, chat_te={"content": result.content})
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
    except ConnectionError:
        logger.info("Chat TE: client closed the connection, stopping")
    finally:
        cancel.set()
        # Let the thread finish (and mark its exception as seen) before the handler ends.
        await asyncio.wait([task])
        if not task.cancelled():
            task.exception()
    return response


def _number_option(body, key, default, low, high):
    """An optional number from the request; raises ValueError outside low..high."""
    value = body.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be a number from {low} to {high}")
    return float(value)


async def handle_chat_completions(request: web.Request) -> web.Response:
    from .chat_engine import DEFAULT_REPETITION_PENALTY, run_chat
    from .chat_state import STATE

    if not STATE.is_loaded():
        return web.json_response(
            {"error": {"message": "No chat model loaded. Load a text encoder from the Chat TE panel first."}},
            status=400,
        )

    try:
        body = await request.json()
        messages = body.get("messages", [])
        tools = body.get("tools")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 512
        temperature = body.get("temperature", 0.7)
        top_p = body.get("top_p", 0.9)
        seed = body.get("seed")
        try:
            repetition_penalty = _number_option(body, "repetition_penalty", DEFAULT_REPETITION_PENALTY, 0.5, 2.0)
            presence_penalty = _number_option(body, "presence_penalty", 0.0, -2.0, 2.0)
        except ValueError as e:
            return web.json_response({"error": {"message": str(e)}}, status=400)
        # Default True -- see chat_engine.run_chat()'s docstring for why
        # (explicitly suppressing thinking mode broke generation on at least
        # one real model, Qwen3-VL-4B).
        enable_thinking = bool(body.get("enable_thinking", True))

        def _run(on_start=None, on_partial=None, cancel=None):
            cancel = cancel or threading.Event()
            with comfy_turn(cancel=cancel), _locked(STATE.lock, cancel):  # in this order, see handle_load
                if on_start is not None:
                    on_start()
                return run_chat(
                    STATE.clip,
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    enable_thinking=enable_thinking,
                    on_partial=on_partial,
                    cancel=cancel,
                )

        if body.get("stream") is True:
            return await _stream_chat(request, _run, STATE.model_name or "qwen2.5-vl-chat-te")

        content, tool_calls, _truncated = await asyncio.to_thread(_run)

        message = {"role": "assistant", "content": content}
        finish_reason = "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"

        return web.json_response({
            "id": "chatcmpl-chat-te",
            "object": "chat.completion",
            "model": STATE.model_name or "qwen2.5-vl-chat-te",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        })
    except TurnTimeoutError as e:
        return web.json_response({"error": {"message": str(e)}}, status=503)
    except Exception as e:
        logger.exception("Chat TE: generation failed")
        return web.json_response({"error": {"message": str(e)}}, status=500)
