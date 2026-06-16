"""Verify that the official pretrained checkpoint can run on a real cell.

This is intentionally smaller than the full embedding pipeline: it loads the
cell encoder on CPU, selects one real Pancreas cell, and confirms that a 3072-D
cell embedding is produced.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from scfoundation_repro.model_smoke import prepare_single_cell


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "official" / "model"))

from load import gatherData, load_model_frommmf  # noqa: E402


def main() -> None:
    """Load the official checkpoint and run one CPU forward pass."""

    checkpoint = ROOT / "weights" / "models.ckpt"
    test_files = sorted(
        (ROOT / "data" / "raw" / "cell_type_rawdata").rglob(
            "data-test-count.npy"
        )
    )
    if not test_files:
        raise FileNotFoundError("Pancreas test counts were not found")
    counts = np.load(test_files[0], mmap_mode="r")
    sample_limit = min(100, counts.shape[0])
    # Pick a relatively sparse real cell so CPU inference stays lightweight.
    cell_index = int(
        np.count_nonzero(counts[:sample_limit], axis=1).argmin()
    )
    prepared = prepare_single_cell(counts[cell_index])

    started = time.time()
    # The patched official loader accepts device="cpu" as well as CUDA.
    model, config = load_model_frommmf(
        str(checkpoint), key="cell", device="cpu"
    )
    model.eval()
    load_seconds = time.time() - started

    with torch.no_grad():
        values = torch.from_numpy(prepared).unsqueeze(0)
        value_labels = values > 0
        # scFoundation encodes only nonzero values plus the two resolution tokens.
        encoded_values, padding = gatherData(
            values, value_labels, config["pad_token_id"]
        )
        gene_ids = torch.arange(values.shape[1]).repeat(values.shape[0], 1)
        position_ids, _ = gatherData(
            gene_ids, value_labels, config["pad_token_id"]
        )
        tokens = model.token_emb(
            torch.unsqueeze(encoded_values, 2).float(), output_weight=0
        )
        tokens += model.pos_emb(position_ids)
        # The encoder returns gene/context embeddings for all selected tokens.
        gene_embedding = model.encoder(tokens, padding)
        pooled = torch.cat(
            [
                # Match the official "pool_type=all" cell embedding construction.
                gene_embedding[:, -1, :],
                gene_embedding[:, -2, :],
                torch.max(gene_embedding[:, :-2, :], dim=1).values,
                torch.mean(gene_embedding[:, :-2, :], dim=1),
            ],
            dim=1,
        )

    result = {
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_keys": ["gene", "cell", "rde"],
        "device": str(next(model.parameters()).device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "model_type": config.get("model_type"),
        "cell_index": cell_index,
        "cell_nonzero_genes": int(np.count_nonzero(counts[cell_index])),
        "encoder_sequence_length": int(encoded_values.shape[1]),
        "embedding_shape": list(pooled.shape),
        "embedding_l2_norm": float(torch.linalg.vector_norm(pooled)),
        "load_seconds": round(load_seconds, 3),
        "total_seconds": round(time.time() - started, 3),
    }
    output = ROOT / "results" / "model_smoke.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
