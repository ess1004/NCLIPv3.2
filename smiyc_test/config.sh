# SMIYC Test Configuration
# Modify these parameters as needed

# Dataset Configuration
DATA_PATH="/root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack"
DATASET_NAME="smiyc"

# Model Configuration
CHECKPOINT_PATH="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_5.pth"
PRETRAIN_CLIP_ROOT="/root/pretrains/CLIP"
IMAGE_SIZE=518
DEPTH=9
N_CTX=12
T_N_CTX=4

# Feature Configuration
FEATURES_LIST="6 12 18 24"
FEATURE_MAP_LAYER="0 1 2 3"

# Prompt Configuration
PAD_N_PRO=3
PAD_N_CTX=4
PAD_N_PRO_AB=4
PAD_N_CTX_AB=1

# Model Components
ADAPTER_NAME="RA"
MULTIFUSION_NAME="RFM"
DISCRIMINATOR_NAME="MHAM"

# Testing Configuration
METRICS="image-auroc image-ap image-f1max pixel-auroc pixel-ap pixel-f1max"
SEED=111
SIGMA=4
ALIGN_LAMBDA=0.1
EMA_MODE="cos_similarity"

# Output Configuration
SAVE_PATH="/root/autodl-tmp/Outputs/NCLIPv3.2/results/smiyc/"
LOGGER_NAME="smiyc_test_log"
NEED_VISUALIZATION=true
SAVE_FIG_DIR="/root/autodl-tmp/Outputs/NCLIPv3.2/results/smiyc/figures"

# Single Scene Test (optional)
# Set to a scene name to test only that scene, or leave empty to test all
# Available scenes: curvy-street, darkasphalt, darkasphalt2, driveway, gravel, 
#                  motorway, one-way-street, paving, snowstorm1, snowstorm2, validation
SINGLE_SCENE=""
