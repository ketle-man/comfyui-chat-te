"""Runs Qwen2.5-VL / Qwen3-VL chat generation through ComfyUI's own
already-loaded CLIP.

This deliberately does not reconstruct a separate transformers model. ComfyUI's
CLIP object already exposes tokenize()/generate()/decode() (comfy/sd.py) backed
by the exact same weights used for text-to-image text encoding -- including
the vision tower, since CLIPType.QWEN_IMAGE loads it unconditionally (see
comfy/text_encoders/llama.py Qwen25_7BVLI.__init__, or comfy/text_encoders/
qwen3vl.py Qwen3VL.__init__). Routing chat through that same live object is
what actually avoids a second copy in VRAM: there is nothing to alias or
duplicate because it's the same object throughout.
"""

import base64
import contextlib
import inspect
import io as _io
import random
import time
from typing import NamedTuple, Optional

import numpy as np
import torch
from PIL import Image

from . import chat_state, gemma_template
from .chat_template import build_prompt, extract_tool_calls, split_partial, strip_thinking
from .turn import ChatCancelled


DEFAULT_REPETITION_PENALTY = 1.05


def _ensure_prompt_server_progress_state():
    """comfy.utils.ProgressBar (used inside CLIP.generate()'s token loop) reads
    PromptServer.instance.last_prompt_id when no prompt_id is otherwise
    supplied. That attribute is only ever set by main.py's normal queue-worker
    loop, so on a freshly started server that has never executed a queued
    graph, calling generate() straight from an HTTP route raises
    AttributeError. last_node_id is initialized in PromptServer.__init__, but
    last_prompt_id is not -- this fills in that one gap."""
    try:
        from server import PromptServer

        if not hasattr(PromptServer.instance, "last_prompt_id"):
            PromptServer.instance.last_prompt_id = None
    except Exception:
        pass


@contextlib.contextmanager
def _own_model_state(clip):
    """Yields extra kwargs for clip.generate().

    Newer ComfyUI keeps the KV cache in a ModelState. Without one, generate()
    registers its own as "ephemeral", which only the end of a *node* releases:
    after a chat it would stay loaded until some workflow runs, and a node
    ending mid-chat would release it under the running generation. Passing our
    own state avoids both; it is released here."""
    if "state" not in inspect.signature(clip.generate).parameters:
        yield {}
        return
    from comfy.model_state import ModelState

    state = ModelState()
    try:
        yield {"state": state}
    finally:
        state.release()


def _decode_image_ref(ref) -> torch.Tensor:
    """Accepts a data: URL or a bare base64 string. Returns [1,H,W,C] float32 0-1."""
    if isinstance(ref, str) and ref.startswith("data:"):
        ref = ref.split(",", 1)[1]
    raw = base64.b64decode(ref)
    img = Image.open(_io.BytesIO(raw)).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class ChatResult(NamedTuple):
    content: str
    tool_calls: Optional[list]
    truncated: bool  # ended by max_tokens rather than by the model


@contextlib.contextmanager
def _watch_tokens(callback):
    """Calls callback(ids_so_far) after every generated token (ComfyUI v0.47+).
    An exception it raises ends the generation; generate() cleans up after itself.
    On older ComfyUI the callback is never called."""
    try:
        from comfy.text_encoders.token_stream import stream_generated_tokens
    except ImportError:
        yield
        return
    with stream_generated_tokens(callback):
        yield


def _inner_tokenizer(clip):
    """The actual tokenizer inside ComfyUI's per-model wrapper."""
    wrapper = clip.tokenizer
    return getattr(wrapper, getattr(wrapper, "clip", ""), None)


def _interrupted_exception():
    import comfy.model_management

    return comfy.model_management.InterruptProcessingException


def run_chat(
    clip,
    messages,
    tools=None,
    system_prompt=None,
    max_tokens=512,
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    repetition_penalty=DEFAULT_REPETITION_PENALTY,
    presence_penalty=0.0,
    seed=None,
    enable_thinking=True,
    on_partial=None,
    cancel=None,
):
    """Returns a ChatResult.

    on_partial(content, reasoning): called during generation with the reply so
    far, see chat_template.split_partial().
    cancel: threading.Event; once set, generation ends at the next token with
    ChatCancelled.

    enable_thinking defaults to True -- i.e. by default nothing is appended
    to the prompt and the model is left to its own natural behavior. This
    was verified to matter in practice, not just in principle: on
    Qwen3-VL-4B (tied embeddings -- no independent lm_head weight, see
    chat_state.py), explicitly appending the empty <think></think> block
    used to force enable_thinking=False produced broken, echo-like output,
    while leaving the prompt alone (enable_thinking=True) generated
    correctly. Qwen3-VL-8B (real lm_head) handled the no-think block fine.
    Tying embeddings is a legitimate, lower-fidelity way to compute logits
    (see comfy/text_encoders/llama.py BaseQwen3.logits()), and that reduced
    fidelity apparently makes it more sensitive to this particular prompt
    shape -- so True is the safe default across both."""
    _ensure_prompt_server_progress_state()

    transformer = chat_state.find_transformer(clip)
    thinking_capable = transformer is not None and chat_state.supports_thinking_mode(transformer)
    tokenizer = _inner_tokenizer(clip)
    prefix_ids = []
    if gemma := chat_state.is_gemma4(transformer):
        prompt_text, image_refs, reply_prefix = gemma_template.build_prompt(
            messages,
            tools=tools,
            system_prompt=system_prompt,
            thinking=enable_thinking,
            prime_empty_thought=getattr(tokenizer, "prime_empty_thought", False),
        )
        if reply_prefix:
            prefix_ids = tokenizer.tokenizer(reply_prefix)["input_ids"]
    else:
        prompt_text, image_refs = build_prompt(
            messages,
            tools=tools,
            system_prompt=system_prompt,
            append_no_think=thinking_capable and not enable_thinking,
        )

    def decode(ids):
        text = clip.decode(prefix_ids + ids, skip_special_tokens=True)
        return gemma_template.to_qwen_markup(text) if gemma else text

    images = [_decode_image_ref(ref) for ref in image_refs]

    if seed is None:
        # BaseGenerate.generate() always calls torch.Generator().manual_seed(seed),
        # even when do_sample=False, so this must never be None.
        seed = random.randint(0, 2**31 - 1)

    next_partial = 0.0

    def on_token(ids):
        nonlocal next_partial
        if cancel is not None and cancel.is_set():
            raise ChatCancelled("Stopped")
        started = time.monotonic()
        if on_partial is None or started < next_partial:
            return
        on_partial(*split_partial(decode(ids)))
        # Decoding restarts from the first token each time, so long replies cost more:
        # keep it below about a tenth of the time.
        now = time.monotonic()
        next_partial = now + max(0.08, 10 * (now - started))

    if cancel is not None and cancel.is_set():
        raise ChatCancelled("Stopped")
    tokens = clip.tokenize(prompt_text, images=images)
    # inference_mode: the same environment ComfyUI's prompt worker gives a node.
    try:
        with torch.inference_mode(), _own_model_state(clip) as state_kwargs, _watch_tokens(on_token):
            token_ids = clip.generate(
                tokens,
                do_sample=temperature > 0,
                max_length=max_tokens,
                temperature=max(temperature, 0.01),
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                seed=seed,
                **state_kwargs,
            )
    except _interrupted_exception():
        # ComfyUI's Cancel reaches a chat only in versions where it is one global flag. The
        # exception is a BaseException there too, which would escape the HTTP handler.
        raise ChatCancelled("Interrupted by ComfyUI's Cancel") from None
    content, tool_calls = extract_tool_calls(strip_thinking(decode(token_ids)))
    truncated = len(token_ids) >= max_tokens and token_ids[-1] not in transformer.model.config.stop_tokens
    return ChatResult(content, tool_calls, truncated)
