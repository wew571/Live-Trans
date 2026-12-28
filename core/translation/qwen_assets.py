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
_UNSLOTH_4B = "unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523"
_UNSLOTH_9B = "unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5"
_GGML_27B = "ggml-org/Qwen3.8-27B-GGUF/resolve/c1869413dece09109e55b7dcc2c77ef382b0d0bd"
_BARTOWSKI_2B = "bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/7d26695454df6de5fbcce2e58681e62dae06ce43"
_BARTOWSKI_4B = "bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/4168f45a16a1290d65a4ec0fa312ae917a4c15d6"
_BARTOWSKI_9B = "bartowski/Qwen_Qwen3.5-9B-GGUF/resolve/182be2fd6c7bc44887d88a91cb03ff009cc9f549"
_MRADERMACHER_27B = "mradermacher/Qwen3.8-27B-i1-GGUF/resolve/9eb2d6dbd01fca8d0b97a37b02f4dd8b7b94f69d"
_DFLASH_4B = "EntityDeletr/Qwen3.5-4B-DFlash-GGUF/resolve/c2e6879b70f5870f389f850934b144fbdb51c8e4"
_EAGLE3_4B = "wew571/Qwen3.5-4B-Eagle3-Live-Trans/resolve/ac4e319c8169bf109ba63f9fd9b311983ca202f5"
_EAGLE3_4B_V3 = "wew571/Qwen3.5-4B-Eagle3-Live-Trans/resolve/b98e5d1f2a43c78fe19ca9dc5a5cdb00a27f16bf"
_LIVE_V1 = "wew571/Qwen3.5-4B-Live-Trans/resolve/dad53dba39995a34ca3b863b587a344e460e5ea3/gguf/v1"
_EAGLE3_LIVE_V1 = "wew571/Qwen3.5-4B-Eagle3-Live-Trans/resolve/117947526594c83b41f048b904f0c7c193b0a7d5"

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
        "Q4_K_M": _asset(_UNSLOTH_4B, "Qwen3.5-4B-Q4_K_M.gguf", 2740937888,
                         "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
        "UD-Q5_K_XL": _asset(_UNSLOTH_4B, "Qwen3.5-4B-UD-Q5_K_XL.gguf", 3250869408,
                             "b4c36a8e14a80c21bcab5a067ce342b2e70e28f60b4aa95ad12203fa17b87426"),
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
    "4b-live-v1": {
        "IQ4_XS": _asset(_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-IQ4_XS.gguf", 2161289536,
                         "aba40651cc868eb50f7a27538a26209defd10b781e2abee24b2c9c8f8661fb1f"),
        "Q4_K_M": _asset(_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Q4_K_M.gguf", 2348927296,
                         "3fe6e7ca34d626d44d6ceea13f420af809b2d5d83a0f022c2e91270bb8d624db"),
        "Q5_K_M": _asset(_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Q5_K_M.gguf", 2699381056,
                         "fefce471d92d33e714f10dff63e2b54ba70c63e220e937e540cbe2db1ae06642"),
        "Q6_K": _asset(_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Q6_K.gguf", 3071738176,
                       "7f467d57f009bd9f0da8863d46a97f12cbf4c41767f1ea18ab3d5c7bb25a5ba7"),
        "Q8_0": _asset(_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Q8_0.gguf", 3976759392,
                       "1abd3df1d5091fc35b2f17a4a44ca0014e798169a2ad5f4eb76ed84d146c7b49"),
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
_LIGHT_PROJECTORS = {
    "4b": _asset(_GGML_4B, "mmproj-Qwen3.5-4B-Q8_0.gguf", 366894560,
                 "5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654"),
}
_DFLASH_MODELS = {
    "4b": _asset(_DFLASH_4B, "Qwen3.5-4B-DFlash.gguf", 454200928,
                 "a46bda8d229760ff330de40a02d948e4d1811c4419a774321588e4355707762b"),
}
_EAGLE3_V1_MODELS = {
    "4b": _asset(_EAGLE3_4B, "Qwen3.5-4B-Eagle3-Live-Trans-v1-Q4_K_M.gguf", 144954944,
                 "5b2cb6e5a5dafe5ef84f818e55a6b0e271438a2450287a1e474b233dd786f454"),
}
_EAGLE3_V2_MODELS = {
    "4b": _asset(_EAGLE3_4B, "Qwen3.5-4B-Eagle3-Live-Trans-v2-Q4_K_M.gguf", 187141696,
                 "593bc83e580dd25d996dbba0e21f1495165998fd49588797b03cec607be6252d"),
}
_EAGLE3_V3_MODELS = {
    "4b": _asset(_EAGLE3_4B_V3, "Qwen3.5-4B-Eagle3-Live-Trans-v3-Q4_K_M.gguf", 135335488,
                 "6d85e9fcec9258df05bb43f65f8f2d18dc1219e058d689746e62b5ffa7a3bfdb"),
}
_EAGLE3_V4_MODELS = {
    "4b-live-v1": {
        "IQ4_XS": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-IQ4_XS.gguf", 116799520,
                         "e66c680f6b57f5dca0455eb94c93c0d50bd032bae3d0ac12745d0c77e439e402"),
        "Q4_K_M": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-Q4_K_M.gguf", 126860320,
                         "f32b5cafdfe9ab75d80cbcb3ffca4def6fd7df7bfc5b4ff009c1e05eec71beda"),
        "Q5_K_M": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-Q5_K_M.gguf", 138083360,
                         "daf12eab431f3c5174f4693148a35c9b5677019aea48fbfbfc337a700ac279e4"),
        "Q6_K": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-Q6_K.gguf", 150007840,
                       "7f33fae2d264525c2914803976f9ce9eb76eaed248a751b39e71016fa35c4ac7"),
        "Q8_0": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-Q8_0.gguf", 193497120,
                       "1072ad2583a1b3e046bdceedda196c5b4d684ba6a476c4cabbd86d8f611441cf"),
    },
}
_EAGLE3_V5_MODELS = {
    "4b-live-v1": {
        "IQ4_XS": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v5-IQ4_XS.gguf", 116799520,
                         "31a50e4908f704006deb97aa130bc3470b295546b32978b168984439d940a1de"),
        "Q4_K_M": _asset(_EAGLE3_LIVE_V1, "Qwen3.5-4B-Live-Trans-v1-Eagle3-v5-Q4_K_M.gguf", 126860320,
                         "5a32b3fb157947242fd78d0c3e3829cf2b14ab8d1dc1635fd487791debd6ec3c"),
    },
}
_EAGLE3_MODELS = _EAGLE3_V3_MODELS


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


def qwen_light_projector(variant: str) -> QwenAsset | None:
    return _LIGHT_PROJECTORS.get(variant)


def qwen_dflash_variants() -> tuple[str, ...]:
    return tuple(_DFLASH_MODELS)


def qwen_dflash_asset(variant: str) -> QwenAsset | None:
    return _DFLASH_MODELS.get(variant)


def qwen_eagle3_v1_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_V1_MODELS)


def qwen_eagle3_v1_asset(variant: str) -> QwenAsset | None:
    return _EAGLE3_V1_MODELS.get(variant)


def qwen_eagle3_v2_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_V2_MODELS)


def qwen_eagle3_v2_asset(variant: str) -> QwenAsset | None:
    return _EAGLE3_V2_MODELS.get(variant)


def qwen_eagle3_v3_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_V3_MODELS)


def qwen_eagle3_v3_asset(variant: str) -> QwenAsset | None:
    return _EAGLE3_V3_MODELS.get(variant)


def qwen_eagle3_v4_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_V4_MODELS)


def qwen_eagle3_v4_quants(variant: str) -> tuple[str, ...]:
    return tuple(_EAGLE3_V4_MODELS.get(variant, ()))


def qwen_eagle3_v4_asset(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> QwenAsset | None:
    return _EAGLE3_V4_MODELS.get(variant, {}).get(quant)


def qwen_eagle3_v5_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_V5_MODELS)


def qwen_eagle3_v5_quants(variant: str) -> tuple[str, ...]:
    return tuple(_EAGLE3_V5_MODELS.get(variant, ()))


def qwen_eagle3_v5_asset(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> QwenAsset | None:
    return _EAGLE3_V5_MODELS.get(variant, {}).get(quant)


def qwen_speculative_asset(speculative: str, variant: str, quant: str = DEFAULT_QWEN_QUANT) -> QwenAsset | None:
    if speculative == "dflash":
        return qwen_dflash_asset(variant)
    if speculative == "eagle3_v1":
        return qwen_eagle3_v1_asset(variant)
    if speculative == "eagle3_v2":
        return qwen_eagle3_v2_asset(variant)
    if speculative == "eagle3_v3":
        return qwen_eagle3_v3_asset(variant)
    if speculative == "eagle3_v4":
        return qwen_eagle3_v4_asset(variant, quant)
    if speculative == "eagle3_v5":
        return qwen_eagle3_v5_asset(variant, quant)
    return None


def qwen_eagle3_variants() -> tuple[str, ...]:
    return tuple(_EAGLE3_MODELS)


def qwen_eagle3_asset(variant: str) -> QwenAsset | None:
    return _EAGLE3_MODELS.get(variant)
