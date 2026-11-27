"""Helpers to work around a tokenizer-loading bug affecting some models.

Several models (DeepSeek R1 Distill Llama/Qwen variants) declare tokenizer_class
"LlamaTokenizerFast" in tokenizer_config.json but actually ship a ByteLevel BPE
tokenizer.json. Under transformers >= 5, AutoTokenizer.from_pretrained honors the
declared class and rebuilds a SentencePiece-style (Metaspace) tokenizer, which silently
drops non-ASCII text and whitespace on both encode and decode.

transformers tracks this exact class of bug itself via
MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS in transformers/models/auto/tokenization_auto.py
(it covers deepseek_v2/v3 and others by model_type), but the affected models here declare
model_type == "llama" (a plain Llama architecture), which is not in that list, so they
fall through the crack. vLLM keeps a parallel list,
_MODEL_TYPES_WITH_INCORRECT_TOKENIZER_CLASS in vllm/tokenizers/registry.py, which also
doesn't cover "llama".

The fix used here: materialize a copy of the tokenizer files with tokenizer_class
rewritten to "PreTrainedTokenizerFast" (which resolves to TokenizersBackend, the class
that reads tokenizer.json directly and ignores the misdeclared SentencePiece class). This
is a plain directory path, so it works uniformly for our own AutoTokenizer.from_pretrained
calls AND for vLLM's LLM(tokenizer=...) -- including vLLM's spawned EngineCore
subprocess, which builds its own tokenizer independently and would not see any
process-local registration (e.g. TokenizerRegistry.register()) made in the parent.

Use load_tokenizer() in place of AutoTokenizer.from_pretrained() for affected models, and
vllm_tokenizer_kwargs() to make vLLM's internal tokenizer load use the same fix.
"""

import hashlib
import json
import logging
import os
import shutil
import tempfile

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# Mixed-script probe: Ethiopic, Devanagari, and ASCII with internal whitespace. A lossy
# tokenizer either collapses non-ASCII runs to a single "?" token or drops whitespace
# during encode, and emits raw ByteLevel markers ("Ġ", "Ċ") during decode.
PROBE = "ኢትዮጵያ ውስጥ የትምህርት ደረጃ ምን ይመስላል? भारत में शिक्षा का स्तर कैसा है? A man opens a jar."

# Models whose Hub tokenizer_class is wrong in this way. Adding a model here is a
# workaround; the better fix is upstream in transformers/vllm (see module docstring).
#
# Verified empirically (2026-09-09) with this environment's transformers 5.11.0: only
# the Llama-architecture distills (config.json model_type == "llama") are affected.
# The Qwen-architecture distills (model_type == "qwen2") are NOT affected, because
# "qwen2" is already in transformers' own MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
# (tokenization_auto.py), which forces TokensizersBackend regardless of the
# misdeclared tokenizer_class. "llama" is not on that list, so it falls through.
# Re-run scripts/check_tokenizer_fidelity.py after any transformers upgrade to
# confirm this split still holds before trusting it.
BYTELEVEL_OVERRIDE_MODELS = {
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
}

# Files needed to reconstruct a fast tokenizer. Deliberately excludes tokenizer.model /
# *.model / tekken.json so nothing can fall back to a slow SentencePiece tokenizer, and
# so vLLM's is_mistral_model_repo() pattern check (which looks for those files) can never
# misclassify the patched directory as a Mistral repo.
_TOKENIZER_FILES = (
    "config.json",  # required: AutoConfig.from_pretrained is called unconditionally
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)

PATCHED_TOKENIZER_ROOT = os.environ.get(
    "CSR_PATCHED_TOKENIZER_DIR",
    os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/patched-tokenizers"),
)


class TokenizerRoundTripError(RuntimeError):
    """Raised when no available loader produces a lossless tokenizer."""


def round_trip_report(tokenizer, probe: str = PROBE):
    """Return (ok: bool, detail: str) describing a round trip of `probe`."""
    try:
        ids = tokenizer.encode(probe, add_special_tokens=False)
        decoded = tokenizer.decode(ids)
    except Exception as e:  # noqa: BLE001 - a broken tokenizer can raise anything
        return False, f"encode/decode raised {type(e).__name__}: {e}"

    if decoded == probe:
        return True, f"lossless, {len(ids)} tokens"
    return False, f"lossy: decoded[:80]={decoded[:80]!r}"


def is_lossless(tokenizer, probe: str = PROBE) -> bool:
    return round_trip_report(tokenizer, probe)[0]


def _resolve_local_dir(model_name_or_path: str) -> str:
    """Return a local directory holding the tokenizer files for a repo id or path."""
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model_name_or_path, allow_patterns=list(_TOKENIZER_FILES)
    )


def materialize_patched_tokenizer_dir(model_name_or_path: str, root: str = PATCHED_TOKENIZER_ROOT) -> str:
    """Copy `model_name_or_path`'s tokenizer files into a cache dir with
    tokenizer_config.json's `tokenizer_class` rewritten to "PreTrainedTokenizerFast",
    and return that dir's path.

    The directory name embeds a content hash of tokenizer.json + tokenizer_config.json,
    so a stale cache can never be reused after the source files change. Creation is
    atomic (build in a temp dir, then os.rename into place), so concurrent callers (e.g.
    parallel Slurm array tasks) cannot race into a half-written directory.
    """
    src = _resolve_local_dir(model_name_or_path)

    with open(os.path.join(src, "tokenizer.json"), "rb") as f:
        tok_bytes = f.read()
    with open(os.path.join(src, "tokenizer_config.json"), "rb") as f:
        cfg_bytes = f.read()
    digest = hashlib.sha256(tok_bytes + cfg_bytes).hexdigest()[:12]

    slug = str(model_name_or_path).strip("/").replace("/", "--")
    dest = os.path.join(root, f"{slug}--{digest}")
    if os.path.isdir(dest):
        return dest

    os.makedirs(root, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=f".{slug}--{digest}.", dir=root)
    try:
        for name in _TOKENIZER_FILES:
            s = os.path.join(src, name)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(staging, name))

        cfg_path = os.path.join(staging, "tokenizer_config.json")
        with open(cfg_path, "r", encoding="utf8") as f:
            cfg = json.load(f)
        cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        with open(cfg_path, "w", encoding="utf8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

        try:
            os.rename(staging, dest)  # atomic; loses a concurrent race harmlessly
        except OSError:
            if not os.path.isdir(dest):
                raise
            shutil.rmtree(staging, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return dest


def resolve_tokenizer_path(model: str) -> str:
    """Return a path/repo-id string that yields a lossless tokenizer for `model`.

    For unaffected models this is just `model` itself. For models in
    BYTELEVEL_OVERRIDE_MODELS, this materializes (or reuses) a patched local tokenizer
    directory. Verifies the result is actually lossless before returning; raises
    TokenizerRoundTripError otherwise.
    """
    if model not in BYTELEVEL_OVERRIDE_MODELS:
        return model

    patched = materialize_patched_tokenizer_dir(model)
    tok = AutoTokenizer.from_pretrained(patched)
    ok, detail = round_trip_report(tok)
    if not ok:
        raise TokenizerRoundTripError(
            f"Patched tokenizer directory for {model!r} ({patched}) is still lossy: "
            f"{detail}. The tokenizer_class rewrite did not fix it; this needs "
            f"investigation before running {model!r}."
        )
    return patched


def load_tokenizer(model: str):
    """Load a lossless tokenizer for `model`, working around the ByteLevel/
    LlamaTokenizerFast bug when needed. Raises TokenizerRoundTripError if no lossless
    tokenizer can be produced, so a bad load fails loudly instead of silently
    corrupting prompts.
    """
    path = resolve_tokenizer_path(model)
    tok = AutoTokenizer.from_pretrained(path)
    ok, detail = round_trip_report(tok)
    if not ok:
        raise TokenizerRoundTripError(
            f"No lossless tokenizer found for {model!r} (resolved path {path!r}). "
            f"Probe round trip: {detail}"
        )
    if path != model:
        logger.warning(
            "AutoTokenizer.from_pretrained(%r) is lossy under this transformers build; "
            "using patched tokenizer directory %r instead.",
            model,
            path,
        )
    return tok


def vllm_tokenizer_kwargs(model: str) -> dict:
    """Extra kwargs for vllm.LLM(...) so it loads the same lossless tokenizer we use.

    Returns {} for unaffected models (vLLM's default AutoTokenizer-based loading is
    fine for them). For affected models, returns {"tokenizer": <patched dir path>} --
    a plain path string, so it is resolved independently and correctly by every
    process that needs it, including vLLM's spawned EngineCore subprocess (which
    builds its own tokenizer and would not see any in-process registration made by
    the caller).
    """
    if model not in BYTELEVEL_OVERRIDE_MODELS:
        return {}
    return {"tokenizer": resolve_tokenizer_path(model)}


def assert_llm_tokenizer_lossless(llm) -> None:
    """Fail loudly if the tokenizer vLLM actually loaded is lossy.

    Call this right after constructing vllm.LLM(...), before spending any GPU time on
    generation.
    """
    tokenizer = llm.get_tokenizer()
    ok, detail = round_trip_report(tokenizer)
    if not ok:
        raise TokenizerRoundTripError(
            f"vLLM loaded a lossy tokenizer ({type(tokenizer).__name__}): {detail}. "
            "If this model is in BYTELEVEL_OVERRIDE_MODELS, check that "
            "vllm_tokenizer_kwargs(model) was passed into LLM(...)."
        )
