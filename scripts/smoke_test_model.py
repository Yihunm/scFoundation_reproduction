"""验证官方预训练权重可以在真实细胞上运行。

这个脚本刻意比完整 embedding 流程更小：它在 CPU 上加载 cell encoder，选择一个
真实 Pancreas 细胞，并确认能生成 3072 维细胞嵌入。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official" / "model"))

from scfoundation_repro.model_smoke import prepare_single_cell
from official.model.load import gatherData, load_model_frommmf  # noqa: E402


def main() -> None:
    """加载官方 checkpoint，并执行一次 CPU 前向传播。"""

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
    # 选择一个相对稀疏的真实细胞，让 CPU 推理保持轻量。
    cell_index = int(
        np.count_nonzero(counts[:sample_limit], axis=1).argmin()
    )
    prepared = prepare_single_cell(counts[cell_index])

    started = time.time()
    # 修改后的官方加载器同时支持 device="cpu" 和 CUDA。
    model, config = load_model_frommmf(
        str(checkpoint), key="cell", device="cpu"
    )
    model.eval()
    load_seconds = time.time() - started

    with torch.no_grad():
        values = torch.from_numpy(prepared).unsqueeze(0)
        value_labels = values > 0
        # scFoundation 只编码非零表达值和两个读深 token。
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
        # 编码器为所有被选中的 token 返回上下文嵌入。
        gene_embedding = model.encoder(tokens, padding)
        pooled = torch.cat(
            [
                # 对齐官方 pool_type=all 的细胞嵌入拼接方式。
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
