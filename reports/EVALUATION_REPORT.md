# MediaTrace — Option C Final Reproducible Evaluation Report

All metrics below are generated directly from logged hardware, audit, training, and evaluation runs on `genimage_clean` (`13,595` images).

## 1. Environment & Hardware Baseline
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6143.5 MB VRAM)
- **Runtime:** Python 3.12.12, PyTorch 2.14.1+cu126, CUDA 12.6

## 2. Dataset Integrity & Shortcut Audit
- **Manifest SHA-256:** `7f83c92ac75fb883f13d3a7e733ce7748a555d0fd7f531751403d901b223ef03`
- **Missing / Corrupt Files:** 0 / 0
- **Cross-Split Leakage (ID / SHA-256 / pHash):** 0 / 0 / 0
- **Metadata-Only Shortcut AUC (Full):** Val=0.9847, Seen=0.9926, Unseen=0.9524
- **Metadata-Only Shortcut AUC (>=224):** Val=0.9869, Seen=0.9913, Unseen=0.9519
- **Interpretation:** Even after JPEG Q=90 format harmonization, fixed square AI generator resolutions vs. varied real aspect ratios remain a measurable metadata signal; both full and `>=224` subset metrics are reported below.

## 3. Multi-Seed Ablation Summary (Mean +/- Std across Seeds)

| Experiment | Params | Seen Acc | Seen AUC | Unseen Acc | Unseen AUC | Unseen >=224 AUC | Unseen ECE | Peak VRAM (MB) | Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_mean_logit` | 30196099 | 0.9260 +/- 0.0029 | 0.9770 +/- 0.0010 | 0.8705 +/- 0.0070 | 0.9535 +/- 0.0039 | 0.9540 +/- 0.0037 | 0.1052 +/- 0.0075 | - | 4.86967 |
| `exp0_mean_prob` | 30196099 | 0.9280 +/- 0.0033 | 0.9754 +/- 0.0008 | 0.8712 +/- 0.0090 | 0.9501 +/- 0.0038 | 0.9506 +/- 0.0036 | 0.0915 +/- 0.0056 | - | 4.86967 |
| `exp0_val_stack` | 30196099 | 0.9297 +/- 0.0034 | 0.9798 +/- 0.0008 | 0.8855 +/- 0.0078 | 0.9599 +/- 0.0037 | 0.9604 +/- 0.0035 | 0.0849 +/- 0.0033 | - | 4.86967 |
| `exp1_cnn` | 24099649 | 0.9095 +/- 0.0028 | 0.9704 +/- 0.0035 | 0.8803 +/- 0.0080 | 0.9526 +/- 0.0033 | 0.9530 +/- 0.0031 | 0.1206 +/- 0.0101 | 1143.7 | 2.08333 |
| `exp2_vit` | 5640897 | 0.8900 +/- 0.0029 | 0.9503 +/- 0.0023 | 0.7967 +/- 0.0079 | 0.8754 +/- 0.0003 | 0.8767 +/- 0.0004 | 0.1530 +/- 0.0029 | 405.0 | 1.49867 |
| `exp3_frequency` | 455553 | 0.8000 +/- 0.0086 | 0.8819 +/- 0.0042 | 0.7705 +/- 0.0076 | 0.8438 +/- 0.0101 | 0.8443 +/- 0.0103 | 0.0822 +/- 0.0104 | 605.0 | 1.28767 |
| `exp4_cnn_vit_stage1` | 29740033 | 0.9175 +/- 0.0089 | 0.9719 +/- 0.0013 | 0.8678 +/- 0.0041 | 0.9467 +/- 0.0055 | 0.9472 +/- 0.0052 | 0.1158 +/- 0.0073 | 257.3 | 2.43467 |
| `exp4_cnn_vit_stage2` | 29740033 | 0.9170 +/- 0.0007 | 0.9709 +/- 0.0012 | 0.8777 +/- 0.0022 | 0.9498 +/- 0.0032 | 0.9504 +/- 0.0030 | 0.1213 +/- 0.0021 | 478.33333 | 2.39433 |
| `exp5_cnn_freq_stage1` | 24554689 | 0.9193 +/- 0.0051 | 0.9758 +/- 0.0020 | 0.8858 +/- 0.0058 | 0.9619 +/- 0.0037 | 0.9623 +/- 0.0034 | 0.1136 +/- 0.0066 | 390.33333 | 3.04133 |
| `exp5_cnn_freq_stage2` | 24554689 | 0.9065 +/- 0.0071 | 0.9743 +/- 0.0032 | 0.8680 +/- 0.0113 | 0.9595 +/- 0.0073 | 0.9597 +/- 0.0072 | 0.1161 +/- 0.0096 | 650.13333 | 3.153 |
| `exp6_vit_freq_stage1` | 6095937 | 0.9048 +/- 0.0073 | 0.9644 +/- 0.0033 | 0.8125 +/- 0.0044 | 0.9084 +/- 0.0052 | 0.9095 +/- 0.0052 | 0.1331 +/- 0.0063 | 318.3 | 1.785 |
| `exp6_vit_freq_stage2` | 6095937 | 0.9092 +/- 0.0035 | 0.9661 +/- 0.0012 | 0.8205 +/- 0.0092 | 0.9126 +/- 0.0011 | 0.9136 +/- 0.0012 | 0.1426 +/- 0.0055 | 379.5 | 1.79067 |
| `exp7_option_c_stage1` | 30195073 | 0.9237 +/- 0.0031 | 0.9778 +/- 0.0013 | 0.8807 +/- 0.0095 | 0.9584 +/- 0.0033 | 0.9588 +/- 0.0031 | 0.1116 +/- 0.0086 | 411.96667 | 3.58533 |
| `exp7_option_c_stage2` | 30195073 | 0.9167 +/- 0.0069 | 0.9756 +/- 0.0023 | 0.8788 +/- 0.0118 | 0.9580 +/- 0.0057 | 0.9584 +/- 0.0055 | 0.1156 +/- 0.0031 | 731.56667 | 3.58667 |

## 4. Per-Generator Breakdown (Option C Stage 2 vs. Standalone Branches)

| Experiment | Split | Generator | Acc (Mean) | ROC-AUC (Mean +/- Std) | F1 (Mean) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `exp0_mean_prob` | test_seen | ADM | 0.9420 | 0.9781 +/- 0.0048 | 0.9411 |
| `exp0_mean_prob` | test_seen | BigGAN | 0.9580 | 0.9912 +/- 0.0015 | 0.9586 |
| `exp0_mean_prob` | test_seen | Midjourney | 0.9073 | 0.9735 +/- 0.0029 | 0.9035 |
| `exp0_mean_prob` | test_seen | stable_diffusion_v_1_4 | 0.9047 | 0.9578 +/- 0.0045 | 0.8993 |
| `exp0_mean_prob` | test_unseen | VQDM | 0.7220 | 0.8933 +/- 0.0086 | 0.6305 |
| `exp0_mean_prob` | test_unseen | glide | 0.9460 | 0.9870 +/- 0.0026 | 0.9450 |
| `exp0_mean_prob` | test_unseen | stable_diffusion_v_1_5 | 0.9580 | 0.9904 +/- 0.0016 | 0.9581 |
| `exp0_mean_prob` | test_unseen | wukong | 0.8587 | 0.9322 +/- 0.0054 | 0.8436 |
| `exp1_cnn` | test_seen | ADM | 0.9400 | 0.9773 +/- 0.0035 | 0.9395 |
| `exp1_cnn` | test_seen | BigGAN | 0.9133 | 0.9751 +/- 0.0064 | 0.9098 |
| `exp1_cnn` | test_seen | Midjourney | 0.8833 | 0.9618 +/- 0.0043 | 0.8768 |
| `exp1_cnn` | test_seen | stable_diffusion_v_1_4 | 0.9013 | 0.9681 +/- 0.0065 | 0.8962 |
| `exp1_cnn` | test_unseen | VQDM | 0.7660 | 0.8955 +/- 0.0081 | 0.7114 |
| `exp1_cnn` | test_unseen | glide | 0.9340 | 0.9851 +/- 0.0014 | 0.9321 |
| `exp1_cnn` | test_unseen | stable_diffusion_v_1_5 | 0.9487 | 0.9848 +/- 0.0022 | 0.9491 |
| `exp1_cnn` | test_unseen | wukong | 0.8727 | 0.9460 +/- 0.0071 | 0.8625 |
| `exp2_vit` | test_seen | ADM | 0.8713 | 0.9470 +/- 0.0030 | 0.8638 |
| `exp2_vit` | test_seen | BigGAN | 0.9433 | 0.9860 +/- 0.0039 | 0.9453 |
| `exp2_vit` | test_seen | Midjourney | 0.8673 | 0.9401 +/- 0.0029 | 0.8589 |
| `exp2_vit` | test_seen | stable_diffusion_v_1_4 | 0.8780 | 0.9318 +/- 0.0013 | 0.8686 |
| `exp2_vit` | test_unseen | VQDM | 0.6040 | 0.7225 +/- 0.0122 | 0.4101 |
| `exp2_vit` | test_unseen | glide | 0.8820 | 0.9538 +/- 0.0041 | 0.8739 |
| `exp2_vit` | test_unseen | stable_diffusion_v_1_5 | 0.9127 | 0.9664 +/- 0.0008 | 0.9126 |
| `exp2_vit` | test_unseen | wukong | 0.7880 | 0.8686 +/- 0.0044 | 0.7621 |
| `exp3_frequency` | test_seen | ADM | 0.7747 | 0.8468 +/- 0.0058 | 0.7725 |
| `exp3_frequency` | test_seen | BigGAN | 0.8333 | 0.9220 +/- 0.0013 | 0.8362 |
| `exp3_frequency` | test_seen | Midjourney | 0.8267 | 0.9208 +/- 0.0051 | 0.8337 |
| `exp3_frequency` | test_seen | stable_diffusion_v_1_4 | 0.7653 | 0.8317 +/- 0.0154 | 0.7642 |
| `exp3_frequency` | test_unseen | VQDM | 0.7213 | 0.8071 +/- 0.0161 | 0.6928 |
| `exp3_frequency` | test_unseen | glide | 0.8700 | 0.9304 +/- 0.0056 | 0.8787 |
| `exp3_frequency` | test_unseen | stable_diffusion_v_1_5 | 0.7853 | 0.8686 +/- 0.0127 | 0.7767 |
| `exp3_frequency` | test_unseen | wukong | 0.7053 | 0.7758 +/- 0.0190 | 0.6742 |
| `exp7_option_c_stage1` | test_seen | ADM | 0.9427 | 0.9820 +/- 0.0006 | 0.9423 |
| `exp7_option_c_stage1` | test_seen | BigGAN | 0.9453 | 0.9870 +/- 0.0027 | 0.9444 |
| `exp7_option_c_stage1` | test_seen | Midjourney | 0.8973 | 0.9733 +/- 0.0018 | 0.8925 |
| `exp7_option_c_stage1` | test_seen | stable_diffusion_v_1_4 | 0.9093 | 0.9696 +/- 0.0013 | 0.9048 |
| `exp7_option_c_stage1` | test_unseen | VQDM | 0.7587 | 0.9124 +/- 0.0074 | 0.6963 |
| `exp7_option_c_stage1` | test_unseen | glide | 0.9380 | 0.9875 +/- 0.0013 | 0.9361 |
| `exp7_option_c_stage1` | test_unseen | stable_diffusion_v_1_5 | 0.9527 | 0.9906 +/- 0.0017 | 0.9531 |
| `exp7_option_c_stage1` | test_unseen | wukong | 0.8733 | 0.9474 +/- 0.0047 | 0.8629 |
| `exp7_option_c_stage2` | test_seen | ADM | 0.9393 | 0.9815 +/- 0.0022 | 0.9386 |
| `exp7_option_c_stage2` | test_seen | BigGAN | 0.9313 | 0.9854 +/- 0.0020 | 0.9296 |
| `exp7_option_c_stage2` | test_seen | Midjourney | 0.8893 | 0.9688 +/- 0.0038 | 0.8833 |
| `exp7_option_c_stage2` | test_seen | stable_diffusion_v_1_4 | 0.9067 | 0.9680 +/- 0.0021 | 0.9012 |
| `exp7_option_c_stage2` | test_unseen | VQDM | 0.7627 | 0.9147 +/- 0.0142 | 0.7009 |
| `exp7_option_c_stage2` | test_unseen | glide | 0.9353 | 0.9864 +/- 0.0013 | 0.9336 |
| `exp7_option_c_stage2` | test_unseen | stable_diffusion_v_1_5 | 0.9473 | 0.9888 +/- 0.0026 | 0.9474 |
| `exp7_option_c_stage2` | test_unseen | wukong | 0.8700 | 0.9457 +/- 0.0065 | 0.8589 |

## 5. Robustness Perturbation Summary (Seed 42)

| Experiment | Split | Perturbation | Param | Accuracy | ROC-AUC | ECE |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `exp1_cnn` | test_seen | clean |   | 0.9135 | 0.9752 | 0.0814 |
| `exp1_cnn` | test_seen | jpeg | 90  | 0.9060 | 0.9690 | 0.0826 |
| `exp1_cnn` | test_seen | jpeg | 70  | 0.8200 | 0.9331 | 0.1694 |
| `exp1_cnn` | test_seen | jpeg | 50  | 0.6900 | 0.8469 | 0.3087 |
| `exp1_cnn` | test_seen | jpeg | 30  | 0.5885 | 0.7634 | 0.4085 |
| `exp1_cnn` | test_seen | resize | 0.75 bilinear | 0.8345 | 0.9095 | 0.1491 |
| `exp1_cnn` | test_seen | resize | 0.75 bicubic | 0.8320 | 0.9137 | 0.1579 |
| `exp1_cnn` | test_seen | resize | 0.5 bilinear | 0.7995 | 0.8895 | 0.1870 |
| `exp1_cnn` | test_seen | resize | 0.5 bicubic | 0.8720 | 0.9368 | 0.1133 |
| `exp1_cnn` | test_seen | resize | 0.25 bilinear | 0.5115 | 0.5061 | 0.4687 |
| `exp1_cnn` | test_seen | resize | 0.25 bicubic | 0.5800 | 0.6821 | 0.3966 |
| `exp1_cnn` | test_seen | noise | 0.01  | 0.8470 | 0.9665 | 0.1508 |
| `exp1_cnn` | test_seen | noise | 0.03  | 0.6865 | 0.9272 | 0.3151 |
| `exp1_cnn` | test_seen | noise | 0.05  | 0.5900 | 0.8902 | 0.4146 |
| `exp1_cnn` | test_seen | crop | 0.9  | 0.8780 | 0.9663 | 0.1199 |
| `exp1_cnn` | test_seen | crop | 0.75  | 0.8680 | 0.9510 | 0.1312 |
| `exp1_cnn` | test_seen | crop | 0.5  | 0.8525 | 0.9399 | 0.1375 |
| `exp1_cnn` | test_unseen | clean |   | 0.8760 | 0.9562 | 0.1221 |
| `exp1_cnn` | test_unseen | jpeg | 90  | 0.8715 | 0.9521 | 0.1218 |
| `exp1_cnn` | test_unseen | jpeg | 70  | 0.7605 | 0.8779 | 0.2319 |
| `exp1_cnn` | test_unseen | jpeg | 50  | 0.6605 | 0.7549 | 0.3350 |
| `exp1_cnn` | test_unseen | jpeg | 30  | 0.6075 | 0.6996 | 0.3897 |
| `exp1_cnn` | test_unseen | resize | 0.75 bilinear | 0.7710 | 0.8409 | 0.2185 |
| `exp1_cnn` | test_unseen | resize | 0.75 bicubic | 0.7690 | 0.8335 | 0.2223 |
| `exp1_cnn` | test_unseen | resize | 0.5 bilinear | 0.7890 | 0.8765 | 0.1876 |
| `exp1_cnn` | test_unseen | resize | 0.5 bicubic | 0.8330 | 0.9126 | 0.1552 |
| `exp1_cnn` | test_unseen | resize | 0.25 bilinear | 0.5050 | 0.5357 | 0.4832 |
| `exp1_cnn` | test_unseen | resize | 0.25 bicubic | 0.5630 | 0.6730 | 0.4153 |
| `exp1_cnn` | test_unseen | noise | 0.01  | 0.7530 | 0.9131 | 0.2476 |
| `exp1_cnn` | test_unseen | noise | 0.03  | 0.6360 | 0.8858 | 0.3646 |
| `exp1_cnn` | test_unseen | noise | 0.05  | 0.5700 | 0.8764 | 0.4326 |
| `exp1_cnn` | test_unseen | crop | 0.9  | 0.8215 | 0.9229 | 0.1735 |
| `exp1_cnn` | test_unseen | crop | 0.75  | 0.8030 | 0.9111 | 0.1894 |
| `exp1_cnn` | test_unseen | crop | 0.5  | 0.8280 | 0.9299 | 0.1638 |
| `exp2_vit` | test_seen | clean |   | 0.8870 | 0.9489 | 0.0683 |
| `exp2_vit` | test_seen | jpeg | 90  | 0.8660 | 0.9317 | 0.0884 |
| `exp2_vit` | test_seen | jpeg | 70  | 0.7545 | 0.8428 | 0.1658 |
| `exp2_vit` | test_seen | jpeg | 50  | 0.6785 | 0.7806 | 0.2446 |
| `exp2_vit` | test_seen | jpeg | 30  | 0.6025 | 0.7333 | 0.3408 |
| `exp2_vit` | test_seen | resize | 0.75 bilinear | 0.8205 | 0.9227 | 0.1475 |
| `exp2_vit` | test_seen | resize | 0.75 bicubic | 0.8710 | 0.9373 | 0.0827 |
| `exp2_vit` | test_seen | resize | 0.5 bilinear | 0.6910 | 0.8694 | 0.3011 |
| `exp2_vit` | test_seen | resize | 0.5 bicubic | 0.8275 | 0.9230 | 0.1545 |
| `exp2_vit` | test_seen | resize | 0.25 bilinear | 0.5045 | 0.6511 | 0.4834 |
| `exp2_vit` | test_seen | resize | 0.25 bicubic | 0.5315 | 0.7265 | 0.4505 |
| `exp2_vit` | test_seen | noise | 0.01  | 0.7995 | 0.9134 | 0.1510 |
| `exp2_vit` | test_seen | noise | 0.03  | 0.6075 | 0.8883 | 0.3534 |
| `exp2_vit` | test_seen | noise | 0.05  | 0.5565 | 0.8569 | 0.4178 |
| `exp2_vit` | test_seen | crop | 0.9  | 0.8630 | 0.9433 | 0.0884 |
| `exp2_vit` | test_seen | crop | 0.75  | 0.8555 | 0.9475 | 0.0918 |
| `exp2_vit` | test_seen | crop | 0.5  | 0.8415 | 0.9376 | 0.1056 |
| `exp2_vit` | test_unseen | clean |   | 0.7890 | 0.8758 | 0.1571 |
| `exp2_vit` | test_unseen | jpeg | 90  | 0.7840 | 0.8722 | 0.1507 |
| `exp2_vit` | test_unseen | jpeg | 70  | 0.7120 | 0.8093 | 0.2094 |
| `exp2_vit` | test_unseen | jpeg | 50  | 0.6525 | 0.7702 | 0.2697 |
| `exp2_vit` | test_unseen | jpeg | 30  | 0.6045 | 0.7598 | 0.3326 |
| `exp2_vit` | test_unseen | resize | 0.75 bilinear | 0.7570 | 0.8344 | 0.1804 |
| `exp2_vit` | test_unseen | resize | 0.75 bicubic | 0.7735 | 0.8555 | 0.1757 |
| `exp2_vit` | test_unseen | resize | 0.5 bilinear | 0.6665 | 0.7968 | 0.3009 |
| `exp2_vit` | test_unseen | resize | 0.5 bicubic | 0.7700 | 0.8527 | 0.1632 |
| `exp2_vit` | test_unseen | resize | 0.25 bilinear | 0.5120 | 0.5937 | 0.4782 |
| `exp2_vit` | test_unseen | resize | 0.25 bicubic | 0.5320 | 0.6649 | 0.4483 |
| `exp2_vit` | test_unseen | noise | 0.01  | 0.6760 | 0.8024 | 0.2832 |
| `exp2_vit` | test_unseen | noise | 0.03  | 0.5740 | 0.8657 | 0.3940 |
| `exp2_vit` | test_unseen | noise | 0.05  | 0.5380 | 0.8752 | 0.4312 |
| `exp2_vit` | test_unseen | crop | 0.9  | 0.7855 | 0.8654 | 0.1668 |
| `exp2_vit` | test_unseen | crop | 0.75  | 0.7775 | 0.8885 | 0.1731 |
| `exp2_vit` | test_unseen | crop | 0.5  | 0.7725 | 0.9089 | 0.1706 |
| `exp3_frequency` | test_seen | clean |   | 0.8105 | 0.8870 | 0.0290 |
| `exp3_frequency` | test_seen | jpeg | 90  | 0.7945 | 0.8757 | 0.0335 |
| `exp3_frequency` | test_seen | jpeg | 70  | 0.7265 | 0.8081 | 0.0808 |
| `exp3_frequency` | test_seen | jpeg | 50  | 0.7500 | 0.8196 | 0.0653 |
| `exp3_frequency` | test_seen | jpeg | 30  | 0.7270 | 0.8151 | 0.0809 |
| `exp3_frequency` | test_seen | resize | 0.75 bilinear | 0.5375 | 0.7764 | 0.2858 |
| `exp3_frequency` | test_seen | resize | 0.75 bicubic | 0.6295 | 0.8129 | 0.1879 |
| `exp3_frequency` | test_seen | resize | 0.5 bilinear | 0.5315 | 0.7404 | 0.3061 |
| `exp3_frequency` | test_seen | resize | 0.5 bicubic | 0.5150 | 0.7226 | 0.2760 |
| `exp3_frequency` | test_seen | resize | 0.25 bilinear | 0.4985 | 0.6219 | 0.3718 |
| `exp3_frequency` | test_seen | resize | 0.25 bicubic | 0.4960 | 0.5868 | 0.3834 |
| `exp3_frequency` | test_seen | noise | 0.01  | 0.7630 | 0.8570 | 0.0992 |
| `exp3_frequency` | test_seen | noise | 0.03  | 0.6170 | 0.6735 | 0.3116 |
| `exp3_frequency` | test_seen | noise | 0.05  | 0.5490 | 0.6057 | 0.4087 |
| `exp3_frequency` | test_seen | crop | 0.9  | 0.8035 | 0.8830 | 0.0268 |
| `exp3_frequency` | test_seen | crop | 0.75  | 0.7975 | 0.8765 | 0.0338 |
| `exp3_frequency` | test_seen | crop | 0.5  | 0.8070 | 0.8862 | 0.0252 |
| `exp3_frequency` | test_unseen | clean |   | 0.7795 | 0.8568 | 0.0700 |
| `exp3_frequency` | test_unseen | jpeg | 90  | 0.7920 | 0.8567 | 0.0321 |
| `exp3_frequency` | test_unseen | jpeg | 70  | 0.7440 | 0.8141 | 0.0741 |
| `exp3_frequency` | test_unseen | jpeg | 50  | 0.7305 | 0.7991 | 0.0861 |
| `exp3_frequency` | test_unseen | jpeg | 30  | 0.7080 | 0.7760 | 0.0840 |
| `exp3_frequency` | test_unseen | resize | 0.75 bilinear | 0.5225 | 0.6969 | 0.2665 |
| `exp3_frequency` | test_unseen | resize | 0.75 bicubic | 0.6025 | 0.7465 | 0.1654 |
| `exp3_frequency` | test_unseen | resize | 0.5 bilinear | 0.5245 | 0.6868 | 0.2876 |
| `exp3_frequency` | test_unseen | resize | 0.5 bicubic | 0.5065 | 0.6321 | 0.2542 |
| `exp3_frequency` | test_unseen | resize | 0.25 bilinear | 0.5025 | 0.6136 | 0.3612 |
| `exp3_frequency` | test_unseen | resize | 0.25 bicubic | 0.4970 | 0.5488 | 0.3748 |
| `exp3_frequency` | test_unseen | noise | 0.01  | 0.7660 | 0.8502 | 0.1168 |
| `exp3_frequency` | test_unseen | noise | 0.03  | 0.6270 | 0.7462 | 0.2867 |
| `exp3_frequency` | test_unseen | noise | 0.05  | 0.5630 | 0.6771 | 0.3825 |
| `exp3_frequency` | test_unseen | crop | 0.9  | 0.7805 | 0.8567 | 0.0713 |
| `exp3_frequency` | test_unseen | crop | 0.75  | 0.7770 | 0.8554 | 0.0709 |
| `exp3_frequency` | test_unseen | crop | 0.5  | 0.7830 | 0.8598 | 0.0609 |
| `exp7_option_c_stage2` | test_seen | clean |   | 0.9220 | 0.9786 | 0.0730 |
| `exp7_option_c_stage2` | test_seen | jpeg | 90  | 0.9170 | 0.9727 | 0.0797 |
| `exp7_option_c_stage2` | test_seen | jpeg | 70  | 0.8460 | 0.9394 | 0.1503 |
| `exp7_option_c_stage2` | test_seen | jpeg | 50  | 0.7150 | 0.8804 | 0.2851 |
| `exp7_option_c_stage2` | test_seen | jpeg | 30  | 0.6110 | 0.8469 | 0.3893 |
| `exp7_option_c_stage2` | test_seen | resize | 0.75 bilinear | 0.8270 | 0.9246 | 0.1562 |
| `exp7_option_c_stage2` | test_seen | resize | 0.75 bicubic | 0.8470 | 0.9324 | 0.1449 |
| `exp7_option_c_stage2` | test_seen | resize | 0.5 bilinear | 0.7570 | 0.8991 | 0.2170 |
| `exp7_option_c_stage2` | test_seen | resize | 0.5 bicubic | 0.8480 | 0.9428 | 0.1288 |
| `exp7_option_c_stage2` | test_seen | resize | 0.25 bilinear | 0.5070 | 0.4996 | 0.4868 |
| `exp7_option_c_stage2` | test_seen | resize | 0.25 bicubic | 0.5470 | 0.6834 | 0.4288 |
| `exp7_option_c_stage2` | test_seen | noise | 0.01  | 0.8735 | 0.9683 | 0.1329 |
| `exp7_option_c_stage2` | test_seen | noise | 0.03  | 0.7120 | 0.9208 | 0.2982 |
| `exp7_option_c_stage2` | test_seen | noise | 0.05  | 0.6115 | 0.8779 | 0.4003 |
| `exp7_option_c_stage2` | test_seen | crop | 0.9  | 0.8975 | 0.9720 | 0.1036 |
| `exp7_option_c_stage2` | test_seen | crop | 0.75  | 0.8875 | 0.9636 | 0.1140 |
| `exp7_option_c_stage2` | test_seen | crop | 0.5  | 0.8830 | 0.9550 | 0.1139 |
| `exp7_option_c_stage2` | test_unseen | clean |   | 0.8840 | 0.9627 | 0.1129 |
| `exp7_option_c_stage2` | test_unseen | jpeg | 90  | 0.8825 | 0.9593 | 0.1095 |
| `exp7_option_c_stage2` | test_unseen | jpeg | 70  | 0.7855 | 0.9001 | 0.2125 |
| `exp7_option_c_stage2` | test_unseen | jpeg | 50  | 0.6750 | 0.8469 | 0.3287 |
| `exp7_option_c_stage2` | test_unseen | jpeg | 30  | 0.6195 | 0.8466 | 0.3812 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.75 bilinear | 0.7555 | 0.8505 | 0.2262 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.75 bicubic | 0.7730 | 0.8626 | 0.2142 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.5 bilinear | 0.7510 | 0.8676 | 0.2140 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.5 bicubic | 0.8295 | 0.9055 | 0.1548 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.25 bilinear | 0.5025 | 0.5014 | 0.4904 |
| `exp7_option_c_stage2` | test_unseen | resize | 0.25 bicubic | 0.5355 | 0.6499 | 0.4443 |
| `exp7_option_c_stage2` | test_unseen | noise | 0.01  | 0.7680 | 0.9184 | 0.2391 |
| `exp7_option_c_stage2` | test_unseen | noise | 0.03  | 0.6585 | 0.8879 | 0.3535 |
| `exp7_option_c_stage2` | test_unseen | noise | 0.05  | 0.5890 | 0.8717 | 0.4220 |
| `exp7_option_c_stage2` | test_unseen | crop | 0.9  | 0.8335 | 0.9330 | 0.1618 |
| `exp7_option_c_stage2` | test_unseen | crop | 0.75  | 0.8225 | 0.9284 | 0.1775 |
| `exp7_option_c_stage2` | test_unseen | crop | 0.5  | 0.8555 | 0.9436 | 0.1412 |

## 6. Explainability Faithfulness (Deletion / Insertion AUC)
- **Grad-CAM (n=100):** Deletion AUC = 0.4378 (Random=0.1071), Insertion AUC = 0.7122 (Random=0.1086)
- **ViT Rollout (n=100):** Deletion AUC = 0.4678 (Random=0.1071), Insertion AUC = 0.5727 (Random=0.1086)

## 7. Known Limitations & Research Caveats
- `genimage_clean` is harmonized to JPEG Q=90 (4:4:4), attenuating extreme high-frequency signals above the Q=90 quantization cutoff relative to raw PNGs.
- Real ImageNet images have varied resolutions/aspect ratios while AI generators emit fixed square dimensions (`128x128` BigGAN up to `1024x1024` Midjourney).
- Grad-CAM, ViT Attention Rollout, and FFT visualizations reveal correlated model sensitivities rather than causal proof of manipulation.
