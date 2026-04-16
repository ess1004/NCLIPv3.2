#!/usr/bin/env bash
set -euo pipefail

# ========== 基本可配 ==========
# 重要：根据你的环境修改这些路径
PRETRAIN_CLIP_ROOT="E:\\DeepLearning\\Pretrains\\cache\\CLIP"        # Windows 路径请在 PowerShell/cmd 里用 .bat；此处示例为 WSL/Linux 建议改成 /data/...
TEST_DATA_NAME="mvtec"
TEST_DATA_PATH="E:\\DeepLearning\\Datasets\\mvtec_anomaly_detection"
# full model
# CHECKPOINT_PATH="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\NCLIPv3.2_RA_RFM_MHAM_TrainVisa_251026_006\\epoch_5.pth"
# base model
CHECKPOINT_PATH="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\NCLIPv3.2_NA_NF_ori_TrainVisa_251026_036\\epoch_5.pth"

# 组件与模型设置（与 test.py 一致）
ADAPTER_NAME="NA"
MULTIFUSION_NAME="NF"
DISCRIMINATOR_NAME="ori"
IMAGE_SIZE=336            # 建议 336（匹配 ViT-L/14@336px），减少额外插值成本；如需与原流程一致可改 518
VVATTEN_LAYERS=20
FEATURES_LIST="6 12 18 24"

# ========== 速度测量相关 ==========
WARMUP_ITERS=20
MEASURE_ITERS=100
SPEED_RUNS=5
AMP=true
TF32=true
NUM_WORKERS=4
PIN_MEMORY=true
PREFETCH_FACTOR=2

# 计时范围：end2end | forward | forward_cached
TIMING_SCOPE="forward_cached"   # forward_cached最有利（纯前向+样本已在GPU）；更贴近真实端到端用 end2end

# 推理工作负载：image | pixel
WORKLOAD="pixel"  # 最快，图像级分数；如需像素图请设 pixel

PY=${PYTHON:-python}

$PY 11_benchtest.py \
  --pretrain_clip_root "$PRETRAIN_CLIP_ROOT" \
  --test_data_name "$TEST_DATA_NAME" \
  --test_data_path "$TEST_DATA_PATH" \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --adapter_name "$ADAPTER_NAME" \
  --multifusion_name "$MULTIFUSION_NAME" \
  --discriminator_name "$DISCRIMINATOR_NAME" \
  --image_size $IMAGE_SIZE \
  --VVatten_layers $VVATTEN_LAYERS \
  --features_list $FEATURES_LIST \
  --benchmark_speed true \
  --warmup_iters $WARMUP_ITERS \
  --measure_iters $MEASURE_ITERS \
  --speed_runs $SPEED_RUNS \
  --timing_scope "$TIMING_SCOPE" \
  --workload "$WORKLOAD" \
  --amp $AMP \
  --enable_tf32 $TF32 \
  --num_workers $NUM_WORKERS \
  --pin_memory $PIN_MEMORY \
  --prefetch_factor $PREFETCH_FACTOR
