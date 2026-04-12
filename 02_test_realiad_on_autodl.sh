#!/bin/bash

# 测试realiad数据集的每个类别并汇总结果

# 配置参数
adapter="RA"
multifusion="RFM"
discriminator="MHAM"
ckpt_epoch_number=5
version="251026_1"
device="0"

# 数据集路径
declare -A dataset_paths
dataset_paths["realiad"]="/root/autodl-tmp/Datasets/realiad"

# 动态更新路径和文件名
base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_TrainVisa_${version}"
checkpoint_path="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_${ckpt_epoch_number}.pth"
logfile_name="NCLIPv3.2_${adapter}_${multifusion}_TrainVisa_TestRealiad_log"
save_path="/root/autodl-tmp/Outputs/NCLIPv3.2/results/${base_dir}/ZS_TrainOnVisa_TestOnRealiad"
test_data_path="/root/autodl-tmp/Datasets/realiad"

# 创建保存目录
mkdir -p ${save_path}

# 执行测试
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
  --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"

echo "RealIAD dataset testing completed!"
echo "Results saved to: ${save_path}"
