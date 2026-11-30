"""Prepare Flash CTranslate2 bundles offline from pinned MangaLens model snapshots.

Run `py -3.12 -m core.build_live_ct2 --help` for the cache and output options.
Only building new weights requires PyTorch and Transformers.
"""

import argparse
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from core.live_ct2_assets import FLASH_CT2_ASSETS, cached_snapshot, stage_legacy_bundle, write_bundle_manifest


def convert_ctranslate2(model, tokenizer, output: Path) -> int:
    from ctranslate2.converters import transformers as converters

    class MarianLoader(converters.MarianMTLoader):
        # Mitsua's learned <pad> embedding is the initial decoder state in Transformers.
        def get_model_spec(self, model):
            model.config.normalize_before = False
            model.config.normalize_embedding = False
            return converters.BartLoader.get_model_spec(self, model)

        def set_decoder(self, spec, decoder):
            converters.BartLoader.set_decoder(self, spec, decoder)

        def get_vocabulary(self, model, tokenizer):
            return converters.BartLoader.get_vocabulary(self, model, tokenizer)

        def set_config(self, config, model, tokenizer):
            super().set_config(config, model, tokenizer)
            config.decoder_start_token = tokenizer.convert_ids_to_tokens(model.config.decoder_start_token_id)

    loader = {
        "marian": MarianLoader, "mbart": converters.MBartLoader, "m2m_100": converters.M2M100Loader,
    }[model.config.model_type]()
    spec = loader(model, tokenizer)
    spec.validate()
    spec.optimize(quantization="float16")
    spec.save(str(output))
    return model.config.max_position_embeddings


def _build_from_snapshot(root: Path, key: str, stage: Path, cache: Path | None, download: bool) -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    asset = FLASH_CT2_ASSETS[key]
    weights = "model.safetensors" if key == "translate-ja-en" else "pytorch_model.bin"
    required = ("config.json", weights, *asset.tokenizer_files)
    snapshot = cached_snapshot(root, asset, cache, required=required)
    if snapshot is None and download:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(
            repo_id=asset.repository, revision=asset.revision, cache_dir=cache,
            allow_patterns=[*required, "generation_config.json", "tokenizer_config.json", "special_tokens_map.json"],
        ))
    if snapshot is None:
        raise RuntimeError(
            f"Missing local snapshot {asset.repository}@{asset.revision}. "
            "Supply --cache or use --download to fetch the pinned revision."
        )
    options = {"src_lang": "en_XX"} if key == "live-translate-en-vi" else {}
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32)
    if convert_ctranslate2(model, tokenizer, stage) != asset.max_positions:
        raise ValueError(f"Unexpected input length for {asset.repository}@{asset.revision}")
    for name in asset.tokenizer_files:
        copyfile(snapshot / name, stage / name)
    write_bundle_manifest(stage, asset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, help="Override the Hugging Face hub cache searched for pinned snapshots.")
    parser.add_argument("--output", type=Path, help="Bundle directory. Defaults to ROOT/models/live-ct2-assets.")
    parser.add_argument("--model", choices=FLASH_CT2_ASSETS, action="append", help="Model key. Defaults to both models.")
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned source snapshots from Hugging Face.")
    parser.add_argument("--rebuild", action="store_true", help="Reconvert upstream weights even if a verified CT2 cache exists.")
    args = parser.parse_args()

    root = args.root.resolve()
    output = (args.output or root / "models" / "live-ct2-assets").resolve()
    if output == root / "models" / "live-ct2":
        parser.error("Select a separate output directory for portable bundles.")
    output.mkdir(parents=True, exist_ok=True)
    runtime = root / "models" / "live-runtime"
    if runtime.is_dir():
        sys.path.insert(0, str(runtime))
    for key in dict.fromkeys(args.model or FLASH_CT2_ASSETS):
        asset = FLASH_CT2_ASSETS[key]
        destination = output / asset.name
        if destination.exists():
            parser.error(f"Bundle already exists: {destination}. Select a new --output directory.")
        try:
            with TemporaryDirectory(dir=output, prefix=f".{asset.name}-") as directory:
                stage = Path(directory) / asset.name
                stage.mkdir()
                reused = not args.rebuild and stage_legacy_bundle(root, key, stage, args.cache)
                if not reused:
                    _build_from_snapshot(root, key, stage, args.cache, args.download)
                stage.rename(destination)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(destination)


if __name__ == "__main__":
    main()
