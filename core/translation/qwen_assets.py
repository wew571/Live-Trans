"""Downloadable Qwen GGUF files pinned to their Hugging Face LFS metadata."""

from dataclasses import dataclass


DEFAULT_QWEN_QUANT = "Q4_K_M"


@dataclass(frozen=True)
class QwenAsset:
    filename: str
    url: str
    size: int
    checksum: str


def _asset(source: str, filename: str, size: int, checksum: str) -> QwenAsset:
    return QwenAsset(filename, f"https://huggingface.co/{source}/{filename}", size, checksum)


_SOAI_2B = "SoAIHQ/Qwen3.5-2B-GGUF/resolve/377fa65bb36aa83414de1ab3b40f6f15b0324cdc"
_GGML_4B = "ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c"
_UNSLOTH_9B = "unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5"
_GGML_27B = "ggml-org/Qwen3.8-27B-GGUF/resolve/c1869413dece09109e55b7dcc2c77ef382b0d0bd"
_BARTOWSKI_2B = "bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/7d26695454df6de5fbcce2e58681e62dae06ce43"
_BARTOWSKI_4B = "bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/4168f45a16a1290d65a4ec0fa312ae917a4c15d6"
_BARTOWSKI_9B = "bartowski/Qwen_Qwen3.5-9B-GGUF/resolve/182be2fd6c7bc44887d88a91cb03ff009cc9f549"
_MRADERMACHER_27B = "mradermacher/Qwen3.8-27B-i1-GGUF/resolve/9eb2d6dbd01fca8d0b97a37b02f4dd8b7b94f69d"

_MODELS = {
    "2b": {
        "IQ3_XS": _asset(_BARTOWSKI_2B, "Qwen_Qwen3.5-2B-IQ3_XS.gguf", 1157483616,
                         "c4ab099f8f4c811bf9638b60558ffa1eb23a3970fcc1e6c4b43403b066c7595c"),
        "IQ4_XS": _asset(_BARTOWSKI_2B, "Qwen_Qwen3.5-2B-IQ4_XS.gguf", 1255066720,
                         "79093b49cad60069a0fbacc55ac7375bc99b7ca68927201daa391f161d5e4be1"),
        "IQ4_NL": _asset(_BARTOWSKI_2B, "Qwen_Qwen3.5-2B-IQ4_NL.gguf", 1296026720,
                         "83f85f1a5f99671a61260b99ef564b74c4bbd30c49076f8a01b6576e5d2e9d7e"),
        "Q4_K_M": _asset(_SOAI_2B, "Qwen3.5-2B-Q4_K_M.gguf", 1312165056,
                         "a8b50de00b780c0f3c16f07cb041a1ecd678b6e22fd8cde91e57fe4b5031523b"),
        "Q6_K": _asset(_BARTOWSKI_2B, "Qwen_Qwen3.5-2B-Q6_K.gguf", 1700990048,
                       "10de944d266877d80281f480b581dc1b9b8d2e72102e4e7e4b30a33f8d07c2de"),
        "Q8_0": _asset(_SOAI_2B, "Qwen3.5-2B-Q8_0.gguf", 2076674976,
                        "742bab3a3d0b521106e14dac9ff7875de316c8e4b3f53289989fd2f20218ee51"),
    },
    "4b": {
        "IQ3_XS": _asset(_BARTOWSKI_4B, "Qwen_Qwen3.5-4B-IQ3_XS.gguf", 2403952608,
                         "ecb30836d260d1e44f09edd2d814c473637ba12345ab474c6cde07af3b84b9be"),
        "IQ4_XS": _asset(_BARTOWSKI_4B, "Qwen_Qwen3.5-4B-IQ4_XS.gguf", 2671339488,
                         "628124c61a806897d3f28dcd416be6daff94f62f731eb900d4381875eac9e412"),
        "IQ4_NL": _asset(_BARTOWSKI_4B, "Qwen_Qwen3.5-4B-IQ4_NL.gguf", 2775541728,
                         "f007c3dbf67df668354d37ae13d87fd5789059704977959187e8342aec03b66f"),
        "Q4_K_M": _asset(_GGML_4B, "Qwen3.5-4B-Q4_K_M.gguf", 3032091584,
                         "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"),
        "Q6_K": _asset(_BARTOWSKI_4B, "Qwen_Qwen3.5-4B-Q6_K.gguf", 3805358048,
                       "5a5bc7a3f9375b395e9f81fb69109038cf160c84606b8192f13cbb8355ca59f2"),
        "Q8_0": _asset(_GGML_4B, "Qwen3.5-4B-Q8_0.gguf", 4482403264,
                       "1b19cef95f45262988c3a82319cc0018022ef4a930ee11182425023587cd2ca5"),
    },
    "9b": {
        "IQ3_XS": _asset(_BARTOWSKI_9B, "Qwen_Qwen3.5-9B-IQ3_XS.gguf", 4819087392,
                         "120ef957b56c90668993d4ea2220ca8608a4b0e48874f3e509ee0c912a330eb9"),
        "IQ4_XS": _asset(_UNSLOTH_9B, "Qwen3.5-9B-IQ4_XS.gguf", 5168653536,
                         "7e918aeca06c52bcb528ea6b04b4ec957e75ee8c0a73138854c0dfcf371ea429"),
        "IQ4_NL": _asset(_UNSLOTH_9B, "Qwen3.5-9B-IQ4_NL.gguf", 5371028704,
                         "12fd6b43e298ae4c8d374e64e8c2406c252d109ead47dffb46e75be3566ed0e5"),
        "Q4_K_M": _asset(_UNSLOTH_9B, "Qwen3.5-9B-Q4_K_M.gguf", 5680522464,
                         "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
        "Q6_K": _asset(_UNSLOTH_9B, "Qwen3.5-9B-Q6_K.gguf", 7458301152,
                       "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59"),
        "Q8_0": _asset(_UNSLOTH_9B, "Qwen3.5-9B-Q8_0.gguf", 9527502048,
                       "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"),
    },
    "27b": {
        "IQ4_XS": _asset(_MRADERMACHER_27B, "Qwen3.8-27B.i1-IQ4_XS.gguf", 15309039584,
                         "148a81b5371174e10bb4a5a97838877183f6d38f4575e3b992cb40894cb6816d"),
        "Q4_K_M": _asset(_GGML_27B, "Qwen3.8-27B-Q4_K_M.gguf", 19403684480,
                         "d15d4b6de55f662ac40e867702d31afe738d032fa06b829b2b1a21a49d4a48ee"),
        "Q6_K": _asset(_MRADERMACHER_27B, "Qwen3.8-27B.i1-Q6_K.gguf", 22431000544,
                       "36eed101e31c5c29b9a3be20b4f5f308010fce488287620a1ca73266ab86abfb"),
        "Q8_0": _asset(_GGML_27B, "Qwen3.8-27B-Q8_0.gguf", 28595763840,
                       "6bc9e7220d8400574fd62df25f04a961cb5cbb0d766cf0118c21c36c0059c35a"),
    },
}
_PROJECTORS = {
    "2b": _asset(_SOAI_2B, "mmproj-Qwen3.5-2B-f16.gguf", 668227136,
                 "044a0ea136cca70711ae16e23b24d754b44eab6f2462d187aee4d7c7a9503d36"),
    "4b": _asset(_GGML_4B, "mmproj-Qwen3.5-4B-BF16.gguf", 675569120,
                 "aebc8a348f0be53d0eb7efc28fd2a42aa224c800a6c83fc9d42d5b96c7fa47c0"),
    "9b": _asset(_UNSLOTH_9B, "mmproj-F16.gguf", 918166080,
                 "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f"),
    "27b": _asset(_GGML_27B, "mmproj-Qwen3.8-27B-BF16.gguf", 931145888,
                  "de2a49866988ea272c43dc2a43ee2662c25725a717ca5b9059ea420a97f53fe8"),
}


def qwen_quant_options(variant: str) -> tuple[str, ...]:
    return tuple(_MODELS.get(variant, ()))


def qwen_asset(variant: str, quant: str) -> QwenAsset:
    try:
        return _MODELS[variant][quant]
    except (KeyError, TypeError):
        raise ValueError(f"Qwen {variant} is unavailable in the {quant} quantization.") from None


def qwen_projector_variants() -> tuple[str, ...]:
    return tuple(_PROJECTORS)


def qwen_projector(variant: str) -> QwenAsset:
    try:
        return _PROJECTORS[variant]
    except (KeyError, TypeError):
        raise ValueError(f"Qwen Vision is unavailable for {variant}.") from None
