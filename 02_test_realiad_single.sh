#!/bin/bash

# 测试realiad数据集的单个类别（用于快速验证）

# 配置参数
adapter="RA"
multifusion="RFM"
discriminator="MHAM"
ckpt_epoch_number=5
version="251026_1"

# 动态更新路径和文件名
checkpoint_path="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_${ckpt_epoch_number}.pth"
logfile_name="NCLIPv3.2_${adapter}_${multifusion}_TrainVisa_TestRealiad_Single_log"
save_path="/root/autodl-tmp/Outputs/NCLIPv3.2/results/test_single_realiad"
test_data_path="/root/autodl-tmp/Datasets/realiad"

# 创建保存目录
mkdir -p ${save_path}

# 测试单个类别（audiojack）
echo "Testing single category: audiojack"
python test_realiad.py \
  --pretrain_clip_root "/root/pretrains/CLIP" \
  --adapter_name ${adapter} \
  --multifusion_name "${multifusion}" \
  --discriminator_name ${discriminator} \
  --logfile_name "${logfile_name}" \
  --test_data_name "realiad" \
  --test_data_path "${test_data_path}" \
  --checkpoint_path "${checkpoint_path}" \
  --save_path "${save_path}" \
  --single_category "audiojack" \
  --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"

echo "Single category testing completed!"
echo "Results saved to: ${save_path}"
