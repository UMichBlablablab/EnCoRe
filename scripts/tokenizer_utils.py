"""Helpers to work around a tokenizer-loading bug affecting some models."""

import hashlib
import json
import logging
import os
import shutil
import tempfile

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

PROBE = "ኢትዮጵያ ውስጥ የትምህርት ደረጃ ምን ይመስላል? भारत में शिक्षा का स्तर कैसा है? A man opens a jar."

BYTELEVEL_OVERRIDE_MODELS = {
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
}

_TOKENIZER_FILES = (
    "config.json",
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
    tokenizer_config.json's `tokenizer_class` rewritten to "PreTrainedTokenizerFast", and
    return that dir's path."""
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
            os.rename(staging, dest)
        except OSError:
            if not os.path.isdir(dest):
                raise
            shutil.rmtree(staging, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return dest


def resolve_tokenizer_path(model: str) -> str:
    """Return a path/repo-id string that yields a lossless tokenizer for `model`."""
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
    """Load a lossless tokenizer for `model`, working around the ByteLevel/ LlamaTokenizerFast
    bug when needed."""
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
    """Extra kwargs for vllm.LLM(...) so it loads the same lossless tokenizer we use."""
    if model not in BYTELEVEL_OVERRIDE_MODELS:
        return {}
    return {"tokenizer": resolve_tokenizer_path(model)}


def assert_llm_tokenizer_lossless(llm) -> None:
    """Fail loudly if the tokenizer vLLM actually loaded is lossy."""
    tokenizer = llm.get_tokenizer()
    ok, detail = round_trip_report(tokenizer)
    if not ok:
        raise TokenizerRoundTripError(
            f"vLLM loaded a lossy tokenizer ({type(tokenizer).__name__}): {detail}. "
            "If this model is in BYTELEVEL_OVERRIDE_MODELS, check that "
            "vllm_tokenizer_kwargs(model) was passed into LLM(...)."
        )
