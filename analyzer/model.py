from pathlib import Path
from functools import lru_cache
import os
from hashlib import file_digest

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
ROOT = Path(__file__).resolve().parent.parent / "models" / REV
WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


@lru_cache(maxsize=1)
def encoder():
    if not (ROOT / "model.safetensors").is_file():
        raise ValueError("Run python -m analyzer.model first to install MiniLM.")
    with (ROOT / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unexpected MiniLM weights. Reinstall the pinned snapshot.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        import faiss  # Load FAISS before torch on Windows to avoid OpenMP/DLL conflicts
        faiss.omp_set_num_threads(2)
    except ImportError:
        pass
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return SentenceTransformer(str(ROOT), device="cpu", local_files_only=True)


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.txt", "modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
             "config_sentence_transformers.json", "model.safetensors"]
    if not all((ROOT / name).is_file() for name in files):
        snapshot_download(MODEL, revision=REV, local_dir=ROOT, allow_patterns=files)
    print(encoder().encode(["Installation check"]).shape)
