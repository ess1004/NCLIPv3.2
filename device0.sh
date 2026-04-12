#!/bin/bash

: <<'END_COMMENT'
chmod +x /tmp/zyh/projects/NCLIP_v3.1/experiments_215/device0.sh
nohup /tmp/zyh/projects/NCLIP_v3.1/experiments_215/device0.sh \
> /tmp/zyh/logs/device0.log 2>&1 &
END_COMMENT

# 设置参数
# 215
device="0"
adapters=("RA" )  # 选择的适配器
multifusions=("GLCF" )  # 选择的多层融合模块
discriminators=("MHAM")  # 'MHAxT', 'MHAM', 'TTAxT', 'TTAM', 'ori'
train_data="mvtec"  # 训练数据集"visa"  mvtec
test_data="visa"  # 测试数据集
batch_size=4
continue_ckpt=False
epochs=30
fusion_lr=1e-5
adapter_lr=1e-6
promptlearner_lr=1e-5
discriminator_lr=1e-6
version="241228_1"
#fusion_lr=1e-4

# 定义数据集路径的关联数组
declare -A dataset_paths=(
  ["visa"]="/tmp/zyh/datasets/VisA_20220922"
  ["mvtec"]="/tmp/zyh/datasets/mvtec_anomaly_detection"
  ["real-iad"]="/tmp/zyh/datasets/real-iad"
)

train_data_path="${dataset_paths[${train_data}]}"
test_data_path="${dataset_paths[${test_data}]}"
# 循环遍历适配器和多层融合模块
for adapter in "${adapters[@]}"; do
  for multifusion in "${multifusions[@]}"; do
    for discriminator in "${discriminators[@]}"; do
      # 定义路径
      base_dir="NCLIPv3.1_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"
      save_dir="/tmp/zyh/outputs/NCLIPv3.1/checkpoints/${base_dir}/"
      checkpoint_path="${save_dir}epoch_15.pth"
      logfile_name="NCLIPv3.1_${adapter}_${multifusion}_${discriminator}_Train${train_data^}"

      # 执行训练脚本
  #      --fusion_learning_rate ${fusion_lr} \
      python /tmp/zyh/projects/NCLIP_v3.1/train.py \
        --fusion_learning_rate ${fusion_lr} \
        --adapter_learning_rate ${adapter_lr} \
        --promptlearner_learning_rate ${promptlearner_lr} \
        --discriminator_learning_rate ${discriminator_lr} \
        --batch_size "${batch_size}" \
        --device "${device}" \
        --pretrain_clip_root "/tmp/zyh/pretrains" \
        --train_data_name "${train_data}" \
        --train_data_path "${train_data_path}" \
        --need_validation true \
        --test_data_name "${test_data}" \
        --test_data_path "${test_data_path}" \
        --continue_from_checkpoint "${continue_ckpt}" \
        --checkpoint_path "${checkpoint_path}" \
        --epoch ${epochs} \
        --save_path "${save_dir}" \
        --logfile_name "${logfile_name}" \
        --adapter_name "${adapter}" \
        --multifusion_name "${multifusion}" \
        --discriminator_name "${discriminator}" \
        --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"
      wait
    done
  done
done