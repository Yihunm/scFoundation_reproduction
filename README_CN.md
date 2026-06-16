# scFoundation 论文代码复现

本项目复现 Hao 等人在 Nature Methods 发表的
《Large-scale foundation model on single-cell transcriptomics》
中的细胞类型注释实验。

## 项目内容

- `official/`：作者官方仓库代码，固定于提交
  `397631c495eddf9ad6644fc00c6ea8139e651245`。
- `data/official_annotation/`：作者发布的 Pancreas 与 PBMC 预测、标签和嵌入。
- `data/raw/`：Figshare 发布的原始细胞类型注释数据。
- `weights/models.ckpt`：作者发布的约 1.43 GB 预训练权重。
- `results/`：复算指标、分类报告、混淆矩阵和数据摘要。

## 安装

```powershell
cd D:\pycharm\scfoundation_reproduction
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果 PyCharm 提示 `未解析的引用 'scfoundation_repro'`，请确认当前项目解释器选择的是
`D:\pycharm\scfoundation_reproduction\.venv\Scripts\python.exe`，并运行上面的
`requirements.txt` 安装命令。该文件会以 editable 方式安装本地 `src/scfoundation_repro`
包，同时安装测试和模型推理依赖。

## 下载和复现

```powershell
python scripts\download_assets.py
python scripts\reproduce_annotation.py
python scripts\inspect_raw_data.py
python scripts\smoke_test_model.py
python -m pytest -q
```

当前机器未检测到 NVIDIA GPU。项目已将作者推理主路径中的硬编码 `.cuda()`
改为可选择 CPU/CUDA，并已在 CPU 上完成一个真实 Pancreas 细胞的前向传播。
完整 68K 细胞推理仍建议在 GPU 环境运行。

官方 CLI 示例：

```powershell
cd official\model
..\..\.venv\Scripts\python.exe get_embedding.py `
  --task_name pancreas_demo `
  --input_type singlecell `
  --output_type cell `
  --pool_type all `
  --tgthighres t4 `
  --data_path ..\..\data\raw\cell_type_rawdata\cell_type_rawdata\Segerstolpe\data-test-count.npy `
  --save_path ..\..\results `
  --pre_normalized F `
  --version ce `
  --model_path ..\..\weights\models.ckpt `
  --device cpu `
  --demo
```

`--demo` 会处理前 10 个细胞；CPU 可运行，但 GPU 更适合完整数据。

## 本机复现结果

| 数据集 | 测试细胞 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Pancreas (Segerstolpe) | 427 | 0.9836 | 0.9342 |
| PBMC (Zheng 68K) | 6,595 | 0.8296 | 0.7420 |

PBMC 结果四舍五入后为作者 notebook 报告的 `0.83` accuracy 和 `0.74`
macro-F1。官方 `get_embedding.py` 也已在 CPU 上处理 10 个真实 Pancreas
细胞，输出形状为 `(10, 3072)`。

详细文件位于：

- `results/annotation/summary.json`
- `results/annotation/*/classification_report.txt`
- `results/annotation/*/confusion_matrix.png`
- `results/raw_data/summary.json`
- `results/model_smoke.json`
- `results/verification.txt`

## 官方来源

- 论文 DOI：<https://doi.org/10.1038/s41592-024-02305-7>
- 代码：<https://github.com/biomap-research/scFoundation>
- 数据：<https://doi.org/10.6084/m9.figshare.24049200>
