"""Gemma 4 chat prompts and tool-call output.

Follows Google's canonical chat template (chat_template.jinja in the
google/gemma-4-*-it repositories, 2026-07-09). Gemma 4 differs from Qwen in every
marker, in how a tool result is attached (inside the model's own turn) and in the
notation of tool arguments (`{city:<|"|>Tokyo<|"|>}` instead of JSON).
"""

import json
import re

from .chat_template import DEFAULT_SYSTEM_PROMPT, message_text_and_images

QUOTE = '<|"|>'
# ComfyUI's tokenizer replaces <|image|> with the image's embeddings.
IMAGE = "\n\n<|image><|image|><image|>\n\n"
THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_EMPTY = "<|channel>thought\n<channel|>"

# Same purpose as chat_template._sanitize(): request text must not be able to forge
# turns, tool results or image slots.
_MARKER_RE = re.compile(
    r'<\|(?:turn|channel|tool|tool_call|tool_response|image|audio|video|think|")\|?>'
    r"|<(?:turn|channel|tool|tool_call|tool_response|image|audio)\|>"
    r"|<(?:bos|eos|pad|unk|mask)>"
)


def _sanitize(text):
    return _MARKER_RE.sub(lambda m: "[" + m.group().strip("<|>") + "]", text)


def _sorted_items(mapping):
    return sorted(mapping.items(), key=lambda item: str(item[0]).lower())


def _value(value, quote_keys=False):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return QUOTE + _sanitize(value) + QUOTE
    if isinstance(value, dict):
        def key(k):
            k = _sanitize(str(k))
            return QUOTE + k + QUOTE if quote_keys else k
        return "{" + ",".join(f"{key(k)}:{_value(v, quote_keys)}" for k, v in _sorted_items(value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_value(v, quote_keys) for v in value) + "]"
    return str(value)


def _type(value):
    """JSON Schema `type`: a name or a list of names, in upper case."""
    if isinstance(value, list):
        return _value([str(v).upper() for v in value])
    return _value(str(value or "").upper())


_SCHEMA_KEYS = ("description", "type", "properties", "required", "nullable")


def _properties(properties, skip_schema_keys=False):
    out = []
    for name, schema in _sorted_items(properties):
        if not isinstance(schema, dict) or (skip_schema_keys and name in _SCHEMA_KEYS):
            continue
        kind = schema.get("type")
        kind = kind.upper() if isinstance(kind, str) else ""
        parts = []
        if schema.get("description"):
            parts.append("description:" + _value(schema["description"]))
        if kind == "STRING" and schema.get("enum"):
            parts.append("enum:" + _value(schema["enum"], True))
        if kind == "ARRAY" and isinstance(schema.get("items"), dict) and schema["items"]:
            items = []
            for key, value in _sorted_items(schema["items"]):
                if value is None:
                    continue
                if key == "properties":
                    items.append("properties:{" + (_properties(value) if isinstance(value, dict) else "") + "}")
                elif key == "required":
                    items.append("required:" + _value(value))
                elif key == "type":
                    items.append("type:" + _type(value))
                else:
                    items.append(f"{_sanitize(key)}:{_value(value, True)}")
            parts.append("items:{" + ",".join(items) + "}")
        if schema.get("nullable"):
            parts.append("nullable:true")
        if kind == "OBJECT":
            if isinstance(schema.get("properties"), dict):
                parts.append("properties:{" + _properties(schema["properties"]) + "}")
            else:
                parts.append("properties:{" + _properties(schema, True) + "}")
            if schema.get("required"):
                parts.append("required:" + _value(schema["required"]))
        parts.append("type:" + _type(schema.get("type")))
        out.append(_sanitize(name) + ":{" + ",".join(parts) + "}")
    return ",".join(out)


def _declaration(tool):
    fn = tool.get("function") or {}
    text = f"declaration:{_sanitize(fn.get('name', ''))}{{description:{_value(fn.get('description') or '')}"
    params = fn.get("parameters")
    if params:
        parts = []
        if params.get("properties"):
            parts.append("properties:{" + _properties(params["properties"]) + "}")
        if params.get("required"):
            parts.append("required:" + _value(params["required"]))
        parts.append("type:" + _type(params.get("type") or "object"))
        text += ",parameters:{" + ",".join(parts) + "}"
    return "<|tool>" + text + "}<tool|>"


def _call(call):
    fn = call.get("function") or {}
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"value": args}
    if not isinstance(args, dict):
        args = {"value": args}
    return f"<|tool_call>call:{_sanitize(fn.get('name', ''))}{_value(args)}<tool_call|>"


def build_prompt(messages, tools=None, system_prompt=None, thinking=True, prime_empty_thought=False):
    """Returns (prompt_text, image_refs, reply_prefix), see chat_template.build_prompt().

    reply_prefix: the part of the reply already written into the prompt; it has to be
    put before the generated tokens when decoding, or the end of a thought would have
    no beginning.
    prime_empty_thought: 12B and 31B expect an empty thought when thinking is off;
    E2B and E4B must not get one."""
    system = system_prompt or DEFAULT_SYSTEM_PROMPT
    turns = []
    for message in messages:
        if message.get("role") == "system":
            system = message_text_and_images(message)[0] or system
        else:
            turns.append(message)

    parts = ["<|turn>system\n", "<|think|>\n" if thinking else "", _sanitize(system).strip()]
    parts += [_declaration(tool) for tool in tools or []]
    parts.append("<turn|>\n")

    image_refs = []

    def body(message):
        text, images = message_text_and_images(message)
        image_refs.extend(images)
        return IMAGE * len(images) + _sanitize(text).strip()

    model_turn_open = False
    after_tool_result = False
    i = 0
    while i < len(turns):
        message = turns[i]
        i += 1
        after_tool_result = False
        if message.get("role") != "assistant":
            if model_turn_open:
                parts.append("<turn|>\n")
                model_turn_open = False
            # A tool result without its call (a trimmed history) is shown as user text.
            parts.append(f"<|turn>user\n{body(message)}<turn|>\n")
            continue

        if not model_turn_open:
            parts.append("<|turn>model\n")
            model_turn_open = True
        calls = message.get("tool_calls") or []
        parts += [_call(call) for call in calls]
        names = {call.get("id"): (call.get("function") or {}).get("name", "") for call in calls}
        while calls and i < len(turns) and turns[i].get("role") == "tool":
            result = turns[i]
            i += 1
            after_tool_result = True
            name = names.get(result.get("tool_call_id")) or result.get("name") or "unknown"
            text, images = message_text_and_images(result)
            image_refs.extend(images)
            parts.append(f"<|tool_response>response:{_sanitize(name)}{{value:{_value(text)}}}<tool_response|>")
            parts.append(IMAGE * len(images))
        text = body(message)
        parts.append(text)
        if text:
            after_tool_result = False

    if after_tool_result:  # the model goes on in the same turn
        reply_prefix = THOUGHT_OPEN if thinking else ""
    else:
        if model_turn_open:
            parts.append("<turn|>\n")
        parts.append("<|turn>model\n")
        reply_prefix = THOUGHT_EMPTY if prime_empty_thought and not thinking else ""
    return "".join(parts) + reply_prefix, image_refs, reply_prefix


class _ArgumentParser:
    """Reads the argument notation of _value()."""

    _NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
    _KEY_RE = re.compile(r"[^:{}\[\],]+")

    def __init__(self, text):
        self.text = text
        self.pos = 0

    def take(self, token):
        if self.text.startswith(token, self.pos):
            self.pos += len(token)
            return True
        return False

    def expect(self, token):
        if not self.take(token):
            raise ValueError(f"expected {token!r} at {self.pos}")

    def skip_space(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def match(self, pattern):
        m = pattern.match(self.text, self.pos)
        if m is None:
            raise ValueError(f"unexpected text at {self.pos}")
        self.pos = m.end()
        return m.group()

    def string(self):
        end = self.text.index(QUOTE, self.pos)
        value = self.text[self.pos:end]
        self.pos = end + len(QUOTE)
        return value

    def sequence(self, close, item):
        self.skip_space()
        while not self.take(close):
            item()
            self.skip_space()
            if not self.take(","):
                self.expect(close)
                break
            self.skip_space()

    def value(self):
        self.skip_space()
        if self.take(QUOTE):
            return self.string()
        if self.take("{"):
            result = {}

            def pair():
                key = self.string() if self.take(QUOTE) else self.match(self._KEY_RE).strip()
                self.skip_space()
                self.expect(":")
                result[key] = self.value()

            self.sequence("}", pair)
            return result
        if self.take("["):
            result = []
            self.sequence("]", lambda: result.append(self.value()))
            return result
        for word, value in (("true", True), ("false", False), ("null", None)):
            if self.take(word):
                return value
        return json.loads(self.match(self._NUMBER_RE))


_CALL_RE = re.compile(r"<\|tool_call>\s*call:([^{\s]+)\s*(\{.*?\})\s*<tool_call\|>", re.DOTALL)


def _to_qwen_call(match):
    parser = _ArgumentParser(match.group(2))
    try:
        payload = json.dumps({"name": match.group(1), "arguments": parser.value()}, ensure_ascii=False)
    except ValueError:
        return match.group().replace("|", "")  # unreadable: show it rather than hide it
    return f"<tool_call>\n{payload}\n</tool_call>"


def to_qwen_markup(text):
    """Rewrite tool calls in decoded output to Qwen's `<tool_call>{json}</tool_call>`, so
    that chat_template's parsing (also of a reply in progress) serves both families.
    Thoughts need nothing: ComfyUI's Gemma 4 decode() already returns them as <think>."""
    text = _CALL_RE.sub(_to_qwen_call, text)
    # What remains is a call still being written, and the token that ends a turn with calls.
    return text.replace("<|tool_call>", "<tool_call>").replace("<|tool_response>", "")
