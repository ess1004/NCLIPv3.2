# train on the VisA dataset
#device='0'

# 设置参数
device="0"
adapters=("RA")  # 选择的适配器
multifusions=("RFM")  # 选择的多层融合模块 avgF maxF
discriminator=("MHAM")  # 'MHAxT', 'MHAM', 'TTAxT', 'TTAM', 'ori'
train_data="visa"  # 训练数据集  "visa"  "mvtec"
test_data="mvtec"  # 测试数据集
continue_ckpt=False
ckpt_epoch_number=20
batch_size=8
epochs=20
version="ab_texd_r2.0"
adapter_lr=1e-4
promptlearner_lr=1e-5
fusion_lr=1e-5
discriminator_lr=1e-6

# 定义数据集路径的关联数组
# declare -A dataset_paths=(
#   ["visa"]="E:\\Deeplearning\\Datasets\\VisA_20220922"
#   ["mvtec"]="E:\\Deeplearning\\Datasets\\mvtec_anomaly_detection"
#   ["real-iad"]="E:\\DeepLearning\\Datasets\\Real-IAD"
#   ["mydata"]="E:\\DeepLearning\\Datasets\\new_test_data"
#   ["mpdd"]="E:\\DeepLearning\\Datasets\\MPDD"
# )
declare -A dataset_paths=(
  ["visa"]="G:\\Deeplearning\\Datasets\\VisA_20220922"
  ["mvtec"]="G:\\Deeplearning\\Datasets\\mvtec_anomaly_detection"
  ["real-iad"]="G:\\DeepLearning\\Datasets\\realiad256"
  ["mydata"]="G:\\DeepLearning\\Datasets\\new_test_data"
  ["mpdd"]="G:\\DeepLearning\\Datasets\\MPDD"
)
train_data_path="${dataset_paths[${train_data}]}"
test_data_path="${dataset_paths[${test_data}]}"
# 循环遍历适配器和多层融合模块
for adapter in "${adapters[@]}"; do
  for multifusion in "${multifusions[@]}"; do
    for discriminator in "${discriminator[@]}"; do
      # 定义路径
      base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"  # ${train_data^} 可以让首字母大写
      save_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\${base_dir}\\"
      checkpoint_path="${save_dir}epoch_${ckpt_epoch_number}.pth"
      logfile_name="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_Train${train_data^}"

      # 执行训练脚本
      python train.py \
        --fusion_learning_rate ${fusion_lr} \
        --adapter_learning_rate ${adapter_lr} \
        --promptlearner_learning_rate ${promptlearner_lr} \
        --discriminator_learning_rate ${discriminator_lr} \
        --EMA_mode "distance"\
        --batch_size "${batch_size}" \
        --device "${device}" \
        --pretrain_clip_root "E:\\DeepLearning\\Pretrains\\cache\\CLIP" \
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


: <<'END_COMMENT'

END_COMMENT
