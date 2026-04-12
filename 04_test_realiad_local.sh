#!/bin/bash

# 测试realiad数据集的每个类别并汇总结果

# 配置参数
adapter="RA"
multifusion="RFM"
discriminator="MHAM"
ckpt_epoch_number=5
version="251026_re_2"
device="0"
need_visualization=True

# 数据集路径
declare -A dataset_paths
dataset_paths["realiad"]="G:\\DeepLearning\\Datasets\\realiad256"

# 动态更新路径和文件名
base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_TrainVisa_${version}"
# checkpoint_path="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\${base_dir}\\epoch_${ckpt_epoch_number}.pth"
checkpoint_path="E:\DeepLearning\Outputs\NCLIPv3.2\checkpoints\NCLIPv3.2_RA_RFM_MHAM_TrainVisa_251026_re_2\epoch_${ckpt_epoch_number}.pth"
logfile_name="NCLIPv3.2_${adapter}_${multifusion}_TrainVisa_TestRealiad_log"
save_path="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\ZS_TrainOnVisa_TestOnRealiad"
save_fig_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\realiad_figures"
test_data_path="F:\\DeepLearning\\Datasets\\realiad256"

# 创建保存目录
mkdir -p ${save_path}

# 执行测试
python test_realiad.py \
  --need_visualization ${need_visualization} \
  --save_fig_dir "${save_fig_dir}" \
  --pretrain_clip_root "E:\\DeepLearning\\Pretrains\\cache\\CLIP" \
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
