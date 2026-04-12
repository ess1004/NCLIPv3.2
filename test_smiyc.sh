#!/bin/bash

# SMIYC Test Script for NCLIPv3.2
# This script tests NCLIPv3.2 model on SMIYC dataset

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Load configuration file
CONFIG_FILE="${SCRIPT_DIR}/smiyc_test/config.sh"

if [ -f "$CONFIG_FILE" ]; then
    source "$CONFIG_FILE"
    echo "Loaded configuration from $CONFIG_FILE"
else
    echo "Warning: Configuration file not found, using default values"
    DATA_PATH="/root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack"
    DATASET_NAME="smiyc"
    CHECKPOINT_PATH="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_5.pth"
    PRETRAIN_CLIP_ROOT="/root/pretrains/CLIP"
    IMAGE_SIZE=518
    DEPTH=9
    N_CTX=12
    T_N_CTX=4
    FEATURES_LIST="6 12 18 24"
    FEATURE_MAP_LAYER="0 1 2 3"
    PAD_N_PRO=3
    PAD_N_CTX=4
    PAD_N_PRO_AB=4
    PAD_N_CTX_AB=1
    ADAPTER_NAME="RA"
    MULTIFUSION_NAME="RFM"
    DISCRIMINATOR_NAME="MHAM"
    METRICS="image-auroc image-ap image-f1max pixel-auroc pixel-ap pixel-f1max"
    SEED=111
    SIGMA=4
    ALIGN_LAMBDA=0.1
    EMA_MODE="cos_similarity"
    SAVE_PATH="./results/smiyc/"
    LOGGER_NAME="smiyc_test_log"
    NEED_VISUALIZATION=false
    SAVE_FIG_DIR="./results/smiyc/figures"
    SINGLE_SCENE=""
fi

# Create results directory if it doesn't exist
mkdir -p ${SAVE_PATH}

# Build single_scene flag
SINGLE_SCENE_FLAG=""
if [ -n "$SINGLE_SCENE" ]; then
    SINGLE_SCENE_FLAG="--single_scene ${SINGLE_SCENE}"
fi

# Build visualization flag
VISUALIZATION_FLAG=""
if [ "$NEED_VISUALIZATION" = "true" ] || [ "$NEED_VISUALIZATION" = "True" ] || [ "$NEED_VISUALIZATION" = "TRUE" ]; then
    VISUALIZATION_FLAG="--need_visualization"
    mkdir -p ${SAVE_FIG_DIR}
fi

# Run the test from the script directory
echo "=========================================="
echo "SMIYC Test Configuration"
echo "=========================================="
echo "Script Directory:   ${SCRIPT_DIR}"
echo "Data Path:        ${DATA_PATH}"
echo "Save Path:        ${SAVE_PATH}"
echo "Checkpoint:        ${CHECKPOINT_PATH}"
echo "Image Size:        ${IMAGE_SIZE}"
echo "Metrics:           ${METRICS}"
echo "Single Scene:      ${SINGLE_SCENE:-all}"
echo "Visualization:      ${NEED_VISUALIZATION}"
echo "=========================================="

cd ${SCRIPT_DIR}

python smiyc_test/test_smiyc.py \
    --pretrain_clip_root ${PRETRAIN_CLIP_ROOT} \
    --test_data_name ${DATASET_NAME} \
    --test_data_path ${DATA_PATH} \
    --save_path ${SAVE_PATH} \
    --checkpoint_path ${CHECKPOINT_PATH} \
    --logfile_name ${LOGGER_NAME} \
    ${SINGLE_SCENE_FLAG} \
    --need_visualization ${NEED_VISUALIZATION} \
    --save_fig_dir ${SAVE_FIG_DIR} \
    --metrics ${METRICS} \
    --image_size ${IMAGE_SIZE} \
    --adapter_name ${ADAPTER_NAME} \
    --multifusion_name ${MULTIFUSION_NAME} \
    --discriminator_name ${DISCRIMINATOR_NAME} \
    --depth ${DEPTH} \
    --n_ctx ${N_CTX} \
    --t_n_ctx ${T_N_CTX} \
    --pad_n_pro ${PAD_N_PRO} \
    --pad_n_ctx ${PAD_N_CTX} \
    --pad_n_pro_ab ${PAD_N_PRO_AB} \
    --pad_n_ctx_ab ${PAD_N_CTX_AB} \
    --VVatten_layers 20 \
    --features_list ${FEATURES_LIST} \
    --feature_map_layer ${FEATURE_MAP_LAYER} \
    --seed ${SEED} \
    --sigma ${SIGMA} \
    --align_lambda ${ALIGN_LAMBDA} \
    --EMA_mode ${EMA_MODE}

echo ""
echo "=========================================="
echo "SMIYC test completed!"
echo "Results saved to: ${SAVE_PATH}"
echo "=========================================="
