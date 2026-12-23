"""Translate English or Japanese OCR lines into Vietnamese."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import logging
import os
from pathlib import Path
import re
import sys
from threading import Lock
from unicodedata import normalize

from core.translation.live_ct2_assets import CT2_ASSETS, require_ct2_checkpoint
from core.translation.live_ct2_tokenizers import load_nllb_onnx_tokenizer, load_portable_tokenizer as _load_portable_tokenizer
from core.settings.ocr_settings import DEFAULT_JA_MODEL, JA_MODEL_KEYS
from core.setup.setup_models import NLLB_CUSTOM_MODEL_KEY, NLLB_ONNX_FILES, resolve_model
from core.translation.quality import assess_translation, normalize_source

_ROOT = Path(__file__).resolve().parents[2]
_BATCH_SIZE = 32
_MAX_NEW_TOKENS = 96
_CUDA_BLAS_HANDLES = ()
_CUDA_LOCK = Lock()
_LOG = logging.getLogger(__name__)
_LATIN_SCRIPT = re.compile(r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]")
_JAPANESE_SCRIPT = re.compile(
    r"[\u3005\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fd-\u30ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9d"
    r"\U00020000-\U0002fa1f]"
)


def _load_cuda_blas() -> bool:
    """Load the CUDA 12 cuBLAS libraries used by CTranslate2 on Windows."""
    global _CUDA_BLAS_HANDLES

    if sys.platform != "win32":
        return True  # CTranslate2 resolves Linux libraries through the dynamic loader.
    with _CUDA_LOCK:
        if _CUDA_BLAS_HANDLES:
            return True
        try:
            from nvidia import cublas

            directories = [Path(path) / "bin" for path in cublas.__path__]
        except ImportError:
            directories = []
        for directory in (*directories, None):
            try:
                _CUDA_BLAS_HANDLES = tuple(
                    ctypes.WinDLL(str(directory / name) if directory else name)
                    for name in ("cublasLt64_12.dll", "cublas64_12.dll")
                )
            except OSError:
                continue
            return True
        return False


def _cpu_threads() -> int:
    """Choose intra-op CPU threads scaled to host logical CPU count."""
    return max(2, min(6, (os.cpu_count() or 4) // 2))


def _cpu_compute_type(ctranslate2_module) -> str:
    """Return CPU int8 when CTranslate2 supports it, otherwise default."""
    supported = getattr(ctranslate2_module, "get_supported_compute_types", None)
    if supported is not None:
        try:
            if "int8" in supported("cpu"):
                return "int8"
        except (RuntimeError, TypeError, ValueError):
            pass
    return "default"


def _load_portable_ct2(key: str, target_token: str | None = None, input_limit: int | None = None):
    import ctranslate2

    path = require_ct2_checkpoint(_ROOT, key)
    max_positions = CT2_ASSETS[key].max_positions
    tokenizer = _load_portable_tokenizer(path, key, min(max_positions, input_limit or max_positions))
    threads = _cpu_threads()

    def load_cpu():
        return ctranslate2.Translator(
            str(path), device="cpu", compute_type=_cpu_compute_type(ctranslate2), intra_threads=threads,
        )

    model = None
    device = "cpu"
    try:
        if ctranslate2.get_cuda_device_count() > 0 and _load_cuda_blas():
            model = ctranslate2.Translator(str(path), device="cuda", intra_threads=threads)
            device = "cuda"
    except (RuntimeError, OSError, ValueError):
        _LOG.warning("Could not initialize CTranslate2 CUDA for %s; using CPU", key, exc_info=True)
    if model is None:
        model = load_cpu()

    compact = (key in (JA_MODEL_KEYS[DEFAULT_JA_MODEL], "live-translate-en-vi")
               and os.environ.get("LIVE_CT2_COMPACT") != "0")

    def translate(texts: list[str]) -> list[str]:
        nonlocal model, device
        # Greedy CT2 has one fixed target language per model. Share identical
        # rows within this call only. Never merge by tokenized/truncated input.
        inputs = texts
        if compact and len(texts) > 2:
            unique = list(dict.fromkeys(texts))
            # Keep the batched path. Collapsing to one row changed a pronoun
            # in the CUDA Mitsua replay.
            inputs = unique if len(unique) > 1 else texts[:2]
        batch = [tokenizer.encode(text) for text in inputs]
        options = {
            "target_prefix": None if target_token is None else [[target_token] for _ in batch],
            "beam_size": 1,
            "max_decoding_length": _MAX_NEW_TOKENS,
            "max_batch_size": _BATCH_SIZE,
            "suppress_sequences": [["<pad>"]],
            "return_end_token": True,
        }
        try:
            results = model.translate_batch(batch, **options)
        except (RuntimeError, OSError):
            if device != "cuda":
                raise
            _LOG.warning("CTranslate2 CUDA inference failed for %s; using CPU", key, exc_info=True)
            model = load_cpu()
            device = "cpu"
            results = model.translate_batch(batch, **options)
        translations = []
        for result in results:
            tokens = result.hypotheses[0]
            if len(tokens) >= _MAX_NEW_TOKENS and tokens[-1] != "</s>":
                _LOG.warning("Discarding truncated CTranslate2 output for %s", key)
                translations.append("")
            else:
                translations.append(tokenizer.decode(tokens))
        if len(inputs) != len(texts):
            by_input = dict(zip(inputs, translations, strict=True))
            return [by_input[text] for text in texts]
        return translations

    return translate


def _load_mbart_translator():
    return _load_portable_ct2("live-translate-en-vi", target_token="vi_VN")


def _load_mitsua_translator():
    return _load_portable_ct2(JA_MODEL_KEYS[DEFAULT_JA_MODEL])


def _load_nllb_translator():
    return _load_portable_ct2(JA_MODEL_KEYS["nllb"], target_token="eng_Latn", input_limit=512)


def _load_custom_nllb_translator():
    import numpy as np
    import onnxruntime as ort

    checkpoint = Path(resolve_model(_ROOT, NLLB_CUSTOM_MODEL_KEY))
    if not checkpoint.is_dir():
        raise RuntimeError("Install NLLB Custom ONNX from Setup before using this translation flow.")
    config = json.loads((checkpoint / "config.json").read_bytes())
    tokenizer = load_nllb_onnx_tokenizer(checkpoint / "tokenizer.json", max_positions=256)
    vietnamese = tokenizer.token_to_id("vie_Latn")
    if vietnamese is None:
        raise ValueError("The NLLB Custom tokenizer must define the vie_Latn target token")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    encoder, decoder, cached_decoder = (
        ort.InferenceSession(str(checkpoint / name), sess_options=options, providers=["CPUExecutionProvider"])
        for name in NLLB_ONNX_FILES
    )
    decoder_inputs = {session: [item.name for item in session.get_inputs()] for session in (decoder, cached_decoder)}
    decoder_outputs = {
        session: [item.name for item in session.get_outputs()] for session in (decoder, cached_decoder)
    }
    end = config["eos_token_id"]

    def translate(texts: list[str]) -> list[str]:
        translations = []
        for first in range(0, len(texts), _BATCH_SIZE):
            batch = tokenizer.encode_batch(texts[first:first + _BATCH_SIZE])
            input_ids = np.asarray([item.ids for item in batch], dtype=np.int64)
            mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
            hidden, = encoder.run(None, {"input_ids": input_ids, "attention_mask": mask})
            size = len(batch)
            feed = {"encoder_hidden_states": hidden, "encoder_attention_mask": mask}
            token = np.full(size, config["decoder_start_token_id"], dtype=np.int64)
            finished = np.zeros(size, dtype=bool)
            generated = []
            for step in range(_MAX_NEW_TOKENS):
                session = cached_decoder if step else decoder
                feed["input_ids"] = token[:, None]
                outputs = dict(zip(
                    decoder_outputs[session], session.run(None, {key: feed[key] for key in decoder_inputs[session]}),
                    strict=True,
                ))
                # Cached steps update the self-attention keys/values; retain the encoder cache.
                feed.update({
                    name.replace("present.", "past_key_values.", 1): value
                    for name, value in outputs.items() if name.startswith("present.")
                })
                if step == 0:
                    token = np.full(size, vietnamese, dtype=np.int64)
                else:
                    token = np.where(finished, end, outputs["logits"][:, -1, :].argmax(axis=-1))
                generated.append(token)
                finished |= token == end
                if finished.all():
                    break
            decoded = tokenizer.decode_batch(np.stack(generated, axis=1).tolist(), skip_special_tokens=True)
            translations.extend(text if done else "" for text, done in zip(decoded, finished, strict=True))
        return translations

    return translate


def _translate_batch(translator, texts):
    translated = translator(texts)
    if (
        not isinstance(translated, list)
        or len(translated) != len(texts)
        or any(not isinstance(line, str) for line in translated)
    ):
        raise ValueError("The live translator must return one string per input")
    result = []
    for source, output in zip(texts, translated, strict=True):
        assessment = assess_translation(source, output)
        if not assessment.accepted:
            _LOG.warning("Discarding invalid translation output: %s", assessment.issues)
        result.append(output if assessment.accepted else "")
    return result


def load_translator(ja_model=DEFAULT_JA_MODEL, *, direct_japanese=False):
    japanese_loader = _load_custom_nllb_translator if direct_japanese else {
        DEFAULT_JA_MODEL: _load_mitsua_translator, "nllb": _load_nllb_translator,
    }[ja_model]
    from_japanese = None
    en_to_vi = None
    japanese_lock = Lock()
    english_lock = Lock()

    def _ensure_japanese():
        nonlocal from_japanese
        with japanese_lock:
            if from_japanese is None:
                from_japanese = japanese_loader()
            return from_japanese

    def _ensure_english():
        nonlocal en_to_vi
        with english_lock:
            if en_to_vi is None:
                en_to_vi = _load_mbart_translator()
            return en_to_vi

    def preload() -> None:
        loaders = []
        with japanese_lock:
            if from_japanese is None:
                loaders.append(_ensure_japanese)
        with english_lock:
            if en_to_vi is None:
                loaders.append(_ensure_english)
        if len(loaders) == 1:
            loaders[0]()
        elif len(loaders) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(loader) for loader in loaders]
                for future in futures:
                    future.result()

    def translate(texts: list[str]) -> list[str]:
        translations = [""] * len(texts)
        english = {}
        japanese = {}
        for index, text in enumerate(texts):
            text = normalize("NFKC", normalize_source(text, preserve_line_breaks=False))
            if _JAPANESE_SCRIPT.search(text):
                japanese[index] = text
            elif _LATIN_SCRIPT.search(text):
                english[index] = text

        if japanese:
            lines = _translate_batch(_ensure_japanese(), list(japanese.values()))
            if direct_japanese:
                for index, line in zip(japanese, lines, strict=True):
                    translations[index] = line
            else:
                english.update((index, line) for index, line in zip(japanese, lines, strict=True) if line.strip())

        if english:
            positions = sorted(english)
            vietnamese = _translate_batch(_ensure_english(), [english[index] for index in positions])
            for index, line in zip(positions, vietnamese, strict=True):
                translations[index] = line
        return translations

    translate.preload = preload
    return translate
