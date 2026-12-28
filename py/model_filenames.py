"""Filename heuristics for picking out text encoders this bridge can drive.

Shared by routes.py (the panel's model dropdown) and chat_state.py (the
graph-node path's lm_head-file fallback) so the two don't drift out of sync.
"""

import re

# Matches "2.5"/"2_5"/"25" or "3" between "qwen" and "vl", with "-"/"_"/"."
# as optional separators (e.g. "qwen25VL_7b.safetensors" with no separator
# at all, "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf" which is hyphen-separated, or
# "qwen3vl_8b_fp8_scaled.safetensors"). Deliberately excludes plain "Qwen3"
# (no "vl") -- that's a text-only checkpoint ComfyUI routes to a different,
# non-chat model class entirely (see chat_state.py module docstring).
_QWEN_VL_RE = re.compile(r"qwen[-_.]*(?:2[-_.]?5|3)[-_.]*vl", re.IGNORECASE)

# Qwen3.5 is natively multimodal, so its filenames carry no "vl" ("qwen3.5_9b",
# "Qwen3.5-9B-Q4_K_M.gguf", "qwen35_9b_fp8.safetensors"). The trailing lookahead
# keeps "qwen3.50..." style numbers and "qwen3_5x" from matching.
_QWEN35_RE = re.compile(r"qwen[-_.]*3[-_.]?5(?![0-9])", re.IGNORECASE)

# Qwen3.8 (27B) has the Qwen3.5 layout and loads as such. A "b" must not follow:
# "qwen_3_8b" is the plain, text-only Qwen3 8B.
_QWEN38_RE = re.compile(r"qwen[-_.]*3[-_.]?8(?![0-9b])", re.IGNORECASE)

# E2B/E4B/12B/31B; "gemma-4-12b-it", "gemma4_e2b_it_int8_convrot", ...
_GEMMA4_RE = re.compile(r"gemma[-_.]*4(?![0-9b])", re.IGNORECASE)

# LTX-2.x bundles a Gemma 4 12B with its projections. It loads, but generates only
# noise, in ComfyUI's own Generate Text node as well.
_LTX_RE = re.compile(r"ltx|with[-_.]?proj", re.IGNORECASE)

_WEVISONE_RE = re.compile(r"wevisone", re.IGNORECASE)

# ComfyUI only implements the dense Qwen3.5 sizes (0.8B/2B/4B/9B/27B, see
# comfy/text_encoders/qwen35.py). The MoE releases ("Qwen3.5-35B-A3B", ...)
# have a different layer layout and would fail to load. The same goes for
# Qwen3.8 and for Gemma 4 26B-A4B.
_MOE_RE = re.compile(r"moe|[-_.]a\d+(?:\.\d+)?b(?![a-z0-9])|35b", re.IGNORECASE)


def is_qwen_vl_filename(name: str) -> bool:
    """True for Qwen2.5-VL / Qwen3-VL checkpoint filenames."""
    return "mmproj" not in name.lower() and _QWEN_VL_RE.search(name) is not None


def is_wevisone_filename(name: str) -> bool:
    return _WEVISONE_RE.search(name) is not None


def is_supported_filename(name: str) -> bool:
    """True for checkpoint filenames of a model family Chat TE can chat with.
    Excludes "*mmproj*" files -- those are vision-projector companions to a
    GGUF text encoder, auto-detected and loaded alongside it (see
    gguf_support.py), not something to be selected directly."""
    lname = name.lower()
    if "mmproj" in lname:
        return False
    if is_qwen_vl_filename(lname):
        return True
    if _MOE_RE.search(lname) is not None or _LTX_RE.search(lname) is not None:
        return False
    if _QWEN35_RE.search(lname) is not None:
        return True
    # Not tried as GGUF.
    return not lname.endswith(".gguf") and any(r.search(lname) for r in (_QWEN38_RE, _GEMMA4_RE, _WEVISONE_RE))
