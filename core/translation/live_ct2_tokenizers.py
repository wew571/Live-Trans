"""Tokenizers for the pinned CTranslate2 checkpoints, without Transformers."""

from contextlib import suppress
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


_MARIAN_SPECIAL = ("</s>", "<unk>", "<pad>")
_MARIAN_SPLIT = re.compile(r"(</s>|<unk>|<pad>)")


class _MitsuaTokenizer:
    def __init__(self, checkpoint: Path, max_positions: int):
        from sentencepiece import SentencePieceProcessor

        self._pieces = SentencePieceProcessor(model_file=str(checkpoint / "source.spm"))
        self._vocab = json.loads((checkpoint / "vocab.json").read_bytes())
        self._max_tokens = max_positions - 1

    def encode(self, text: str) -> list[str]:
        pieces = []
        for segment in _MARIAN_SPLIT.split(text):
            if segment in _MARIAN_SPECIAL:
                pieces.append(segment)
                continue
            if segment.startswith(">>") and (end := segment.find("<<")) >= 0:
                pieces.append(segment[:end + 2])
                segment = segment[end + 2:]
            pieces.extend(self._pieces.encode(segment, out_type=str))
        tokens = [piece if piece in self._vocab else "<unk>" for piece in pieces[:self._max_tokens]]
        return [*tokens, "</s>"]

    def decode(self, tokens: list[str]) -> str:
        # The pinned Marian config shares source and target vocabularies. Its decode uses source SPM.
        text = self._pieces.decode_pieces([token for token in tokens if token not in _MARIAN_SPECIAL])
        text = text.replace("▁", " ").strip()
        for source, replacement in (
            (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"),
            (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"),
        ):
            text = text.replace(source, replacement)
        return text


def _tokenizer_cache_path(checkpoint: Path, max_positions: int) -> Path:
    spm_stat = (checkpoint / "sentencepiece.bpe.model").stat()
    vocab_stat = (checkpoint / "shared_vocabulary.json").stat()
    fingerprint = sha256(
        json.dumps([
            spm_stat.st_size, spm_stat.st_mtime_ns,
            vocab_stat.st_size, vocab_stat.st_mtime_ns,
            max_positions,
        ]).encode("ascii")
    ).hexdigest()
    return checkpoint.parent / ".tokenizer-cache" / f"{checkpoint.name}-{fingerprint}.json"


class _VinAITokenizer:
    def __init__(self, checkpoint: Path, max_positions: int):
        from tokenizers import Tokenizer

        cache_path = _tokenizer_cache_path(checkpoint, max_positions)
        try:
            if cache_path.is_file():
                cached = Tokenizer.from_file(str(cache_path))
                if cached.token_to_id("en_XX") is not None and cached.token_to_id("vi_VN") is not None:
                    self._tokenizer = cached
                    return
        except Exception:
            pass

        from sentencepiece import SentencePieceProcessor
        from tokenizers import AddedToken, decoders, pre_tokenizers, processors
        from tokenizers.models import Unigram

        pieces = SentencePieceProcessor(model_file=str(checkpoint / "sentencepiece.bpe.model"))
        vocabulary = json.loads((checkpoint / "shared_vocabulary.json").read_bytes())
        # mBART reserves four IDs, then offsets the original SentencePiece IDs by one.
        size = pieces.vocab_size()
        specials = [*vocabulary[:4], *vocabulary[size + 1:]]
        if (
            vocabulary[:4] != ["<s>", "<pad>", "</s>", "<unk>"]
            or not {"en_XX", "vi_VN", "<mask>"}.issubset(specials)
            or any(vocabulary[i + 1] != pieces.id_to_piece(i) for i in range(3, size))
        ):
            raise ValueError("The VinAI SentencePiece model does not match the CTranslate2 vocabulary")
        scores = [0.0] * 4 + [pieces.get_score(i) for i in range(3, size)] + [0.0] * (len(vocabulary) - size - 1)
        tokenizer = Tokenizer(Unigram(list(zip(vocabulary, scores, strict=True)), unk_id=3))
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True),
        ])
        tokenizer.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=True)
        tokenizer.add_special_tokens([
            AddedToken(token, special=True, lstrip=token == "<mask>") for token in specials
        ])
        tokenizer.post_processor = processors.TemplateProcessing(
            single="$A </s> en_XX",
            special_tokens=[("</s>", 2), ("en_XX", vocabulary.index("en_XX"))],
        )
        tokenizer.enable_truncation(max_length=max_positions)
        self._tokenizer = tokenizer
        temporary = None
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache_path.parent, encoding="utf-8", mode="w", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(tokenizer.to_str())
            temporary.replace(cache_path)
        except OSError:
            pass
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def encode(self, text: str) -> list[str]:
        return self._tokenizer.encode(text).tokens

    def decode(self, tokens: list[str]) -> str:
        ids = [self._tokenizer.token_to_id(token) for token in tokens]
        return self._tokenizer.decode([3 if token is None else token for token in ids], skip_special_tokens=True)


def _japanese_nllb_tokenizer(path: Path, max_positions: int):
    from tokenizers import Tokenizer, processors

    tokenizer = Tokenizer.from_file(str(path))
    japanese = tokenizer.token_to_id("jpn_Jpan")
    eos = tokenizer.token_to_id("</s>")
    if japanese is None or eos is None or tokenizer.token_to_id("<pad>") is None:
        raise ValueError("NLLB tokenizer must define Japanese and sequence control tokens")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="jpn_Jpan $A </s>", special_tokens=[("jpn_Jpan", japanese), ("</s>", eos)],
    )
    tokenizer.enable_truncation(max_length=max_positions)
    return tokenizer


class _NLLBTokenizer:
    def __init__(self, checkpoint: Path, max_positions: int):
        self._tokenizer = _japanese_nllb_tokenizer(checkpoint / "tokenizer.json", max_positions)
        if self._tokenizer.token_to_id("eng_Latn") is None:
            raise ValueError("The NLLB tokenizer must define the eng_Latn target token")
        self._unk_id = self._tokenizer.token_to_id("<unk>")

    def encode(self, text: str) -> list[str]:
        return self._tokenizer.encode(text).tokens

    def decode(self, tokens: list[str]) -> str:
        ids = [self._tokenizer.token_to_id(token) for token in tokens]
        return self._tokenizer.decode([self._unk_id if token is None else token for token in ids], skip_special_tokens=True)


_PORTABLE_TOKENIZERS = {
    "translate-ja-en": _MitsuaTokenizer,
    "live-translate-en-vi": _VinAITokenizer,
    "translate-ja-en-nllb": _NLLBTokenizer,
}


def load_portable_tokenizer(checkpoint: Path, key: str, max_positions: int):
    return _PORTABLE_TOKENIZERS[key](checkpoint, max_positions)


def load_nllb_onnx_tokenizer(path: Path, max_positions: int):
    tokenizer = _japanese_nllb_tokenizer(path, max_positions)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    return tokenizer
