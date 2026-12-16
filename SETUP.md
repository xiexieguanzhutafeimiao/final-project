# Setup / 运行说明

本仓库只包含代码、报告与小体积数据。以下两个大文件按课程与 GitHub 单文件 100 MB 限制**不入库**，需从课程附件单独获取并放回项目根目录：

- `openclip.npz`（584.6 MB，1.51 亿参数的微调权重 + BPE merges）—— 从课程提供的 `Python_Final_Project.zip` 解压获得，放在项目根目录。
- `data.csv`（23.3 MB，20,000 条源记录）—— 同上，放在项目根目录。

`demo_data/` 内的 10 张图片、`cases.json`、`reference.npz` 已随仓库提供，无需额外恢复。若这些 demo 文件缺失，可运行 `python demo_data/rebuild.py`（需网络下载原始图片并校验 SHA-256）。

实测环境：Windows 11、Python 3.13.14、NumPy 2.4.6、Pillow 12.2.0。无需 PyTorch、open_clip 或 GPU。

```bash
python test.py --check
python test.py --text "a person riding a bicycle"
python test.py --interactive
```

实验报告源文件在 `report/main.tex`，配图在 `report/figs/`，用 XeLaTeX 编译。
