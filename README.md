# Uncertainty-Aware Modality Fusion for Unaligned RGB-T Salient Object Detection (CVPR 2026)

Official PyTorch implementation of the paper: **"Uncertainty-Aware Modality Fusion for Unaligned RGB-T Salient Object Detection"**.
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXX-b31b1b.svg)](https://arxiv.org/abs/xxx.xxx)
---

## 📢 News

* **[2026.03]** 🎉 Accepted by CVPR 2026.
* **[2026.05]** We release a refactored codebase that is cleaner, lighter, easier to use, and achieves better performance: [Code](https://github.com/zitalk/UMFNet).
* **[2026.05]** [[Result链接]](https://pan.baidu.com/s/1AKh-2xs5YKtkQhgrFn2DTQ?pwd=TJUT) 提取码: TJUT
* **[2026.11]** Corrected Tables 3 and 4. [Updated PDF](https://arxiv.org/pdf/2503.XXX).
---

## 📊 Dataset Preparation

Our model is evaluated across RGB-T SOD benchmarks (Unaligned & Aligned) and extended to Light Field SOD benchmarks.

### 1. RGB-T SOD Datasets
| Category | Dataset | Images | Link |
| :--- | :--- | :---: | :---: |
| **Unaligned** | **UVT20K** | 40,000 | [[Download]](https://github.com/KunpengWang-96/PCNet) |
| **Unaligned** | **UVT2000** | 2,000 | [[Download]](https://github.com/KunpengWang-96/SACNet) |
| **Weakly Aligned** | **un-VT5000** | 5,000 | [[Download]](https://github.com/ZhengzheTu/DCNet) |
| **Weakly Aligned** | **un-VT1000** | 1,000 | [[Download]](https://github.com/ZhengzheTu/DCNet) |
| **Weakly Aligned** | **un-VT821** | 821 | [[Download]](https://github.com/ZhengzheTu/DCNet) |
| **Aligned** | **VT5000** | 5,000 | [[Download]](https://github.com/WangXiao2018/VT5000) |
| **Aligned** | **VT1000** | 1,000 | [[Download]](https://github.com/trash-ai/VT1000) |
| **Aligned** | **VT821** | 821 | [[Download]](https://github.com/Zhengzhe-Liu/VT821) |

### 2. Light Field SOD Datasets



| Dataset | Training | Testing | Description | Link |
| :--- | :---: | :---: | :--- | :---: |
| **DUTLF-V2** | 2,957 | 1,247 | Covers ten representative object categories across real-world scenes. | [[Download]](https://github.com/kerenfu/LFSOD-Survey) |
| **PKU-LF** | - | - | The largest publicly available light field dataset with 100+ object categories. | [[Download]](https://github.com/kerenfu/LFSOD-Survey) |

### 3. Data Organization
```text
data/
├── train/
│   ├── RGB/
│   ├── T/
│   └── GT/
├── test/
│   ├── UVT20K/
│   ├── DUTLF-V2/
│   └──
```

## 4. Errata

We identified numerical reporting errors in Tables 3 and 4 of our CVPR 2026 paper, *Uncertainty-Aware Modality Fusion for Unaligned RGB-T Salient Object Detection*, during the preparation of the experimental tables. We have rechecked the experimental records and provide the corrected ablation results below.

**Table 3. Ablation studies of the proposed components.**

| Method | UVT20K Sα | UVT20K ES | UVT20K Fw | UVT2000 Sα | UVT2000 ES | UVT2000 Fw |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.789 | 0.806 | 0.691 | 0.765 | 0.800 | 0.598 |
| w/o CGM | 0.886 | 0.913 | 0.827 | 0.829 | 0.843 | 0.689 |
| w/o UAM | 0.887 | 0.913 | 0.829 | 0.834 | 0.846 | 0.697 |
| w/o DKL | 0.879 | 0.905 | 0.816 | 0.826 | 0.839 | 0.681 |
| w/o Conf | 0.883 | 0.909 | 0.821 | 0.819 | 0.825 | 0.668 |
| w/o CAM | 0.881 | 0.907 | 0.816 | 0.816 | 0.824 | 0.661 |
| w/o SAM | 0.885 | 0.909 | 0.823 | 0.821 | 0.830 | 0.673 |
| w/o Lbd | 0.880 | 0.910 | 0.818 | 0.821 | 0.834 | 0.675 |
| UMFNet | **0.890** | **0.918** | **0.836** | **0.837** | **0.855** | **0.708** |

**Table 4. Ablation studies of different fusion layers.**

| Fusion Layers | UVT20K Sα | UVT20K ES | UVT20K Fw | UVT2000 Sα | UVT2000 ES | UVT2000 Fw |
|---|---:|---:|---:|---:|---:|---:|
| 1, 2, 3, 4 | 0.868 | 0.903 | 0.792 | 0.820 | 0.846 | 0.662 |
| 2, 3, 4 | 0.856 | 0.889 | 0.768 | 0.797 | 0.824 | 0.633 |
| 3, 4 | 0.777 | 0.810 | 0.653 | 0.744 | 0.773 | 0.557 |
| 1, 2, 3 | 0.880 | 0.912 | 0.811 | 0.816 | 0.829 | 0.652 |
| 1, 2 | **0.890** | **0.918** | **0.836** | **0.837** | **0.855** | **0.708** |

The corrected results consistently demonstrate the effectiveness of the proposed components and support the choice of fusion at the first two layers. These corrections do not affect the proposed methodology, the main comparative results reported in Table 1, or the main conclusions of the paper.

We apologize for the reporting errors and any confusion they may have caused.




