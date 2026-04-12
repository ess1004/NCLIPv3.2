#!/bin/bash

# source activate zyh
# 定义不同组的数据集和对应的评估指标
declare -A dataset_metrics
dataset_metrics=(
    # 需要图像和像素指标的工业数据集
    ["realiad"]="image-pixel"
    ["mvtec"]="image-pixel"
    ["visa"]="image-pixel"
    ["mpdd"]="image-pixel"
    ["btad"]="image-pixel"
    ["SDD"]="image-pixel"
    ["DTD"]="image-pixel"
    ["DAGM_KaggleUpload"]="image-pixel"

    # 只需要图像指标的医疗数据集
    ["br35h"]="image"
    ["headCT"]="image"
    ["BrainMRI"]="image"

    # 只需要像素指标的医疗分割数据集
    ["ISIC"]="pixel"
    ["clinicDB"]="pixel"
    ["colonDB"]="pixel"
    ["TN3K"]="pixel"
    ["Kvasir"]="pixel"
    ["Endo"]="pixel"
)
declare -A dataset_paths
dataset_paths["realiad"]="/root/autodl-tmp/Datasets/realiad"
dataset_paths["visa"]="/root/autodl-tmp/Datasets/VisA_20220922"
dataset_paths["mvtec"]="/root/autodl-tmp/Datasets/mvtec_anomaly_detection"


# train on the VisA dataset
#device='0'
#CUDA_VISIBLE_DEVICES=${device}
#/root/NCLIP/test_on_autodl.sh
# 配置参数
adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="ori"
ckpt_epoch_number=5
train_data_list=("visa")  # 训练数据集列表
test_data_list=(
    "mvtec" "visa"
)
version="251026_1"
need_visualization=False
device="0"
#test_data_list=("br35h")  # 测试数据集列表
# "mvtec" "mpdd" "btad" "SDD" "DTD" "visa"
# "DAGM_KaggleUpload"
# "br35h" "headCT" "BrainMRI"
# "ISIC" "clinicDB" "colonDB" "TN3K" "Kvasir" "Endo"
# test_data_list=("visa" "mvtec" "mpdd" "btad" "DAGM_KaggleUpload" "SDD" "DTD" "colon" "ISBI" "Chest" "thyroid")  # 测试数据集列表


# 循环测试不同数据集组合
for train_data in "${train_data_list[@]}"; do
  for test_data in "${test_data_list[@]}"; do
    # 动态更新路径和文件名/root/autodl-tmp/Outputs/NCLIPv3.2/checkpoints/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1
    base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"  # ${train_data^} 首字母大写
    ckpt_dir="/root/autodl-tmp/Outputs/NCLIPv3.2/checkpoints/${base_dir}/"
    checkpoint_path="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_${ckpt_epoch_number}.pth"
    logfile_name="NCLIPv3.2_${adapter}_${multifusion}_Train${train_data^}_Test${test_data^}_log"
    save_path="/root/autodl-tmp/Outputs/NCLIPv3.2/results/${base_dir}/ZS_TrainOn${train_data^}_TestOn${test_data^}"
    save_fig_dir="/root/autodl-tmp/Outputs/NCLIPv3.2/results/${base_dir}/figures"
    train_data_path=${dataset_paths[${train_data}]}
    test_data_path=${dataset_paths[${test_data}]}

    # "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"
        # 根据数据集类型选择评估指标
    metrics_type=${dataset_metrics[${test_data}]}
    if [[ "$metrics_type" == "image-pixel" ]]; then
      metrics=("image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max")
    elif [[ "$metrics_type" == "image" ]]; then
      metrics=("image-auroc" "image-ap" "image-f1max")
    elif [[ "$metrics_type" == "pixel" ]]; then
      metrics=("pixel-auroc" "pixel-ap" "pixel-f1max")
    else
      echo "未知的数据集类型: ${test_data}"
      exit 1
    fi

    # 执行测试
    python test.py \
      --metrics "${metrics[@]}" \
      --need_visualization ${need_visualization} \
      --save_fig_dir "${save_fig_dir}" \
      --pretrain_clip_root "/root/pretrains/CLIP" \
      --adapter_name ${adapter} \
      --multifusion_name "${multifusion}" \
      --discriminator_name ${discriminator} \
      --logfile_name "${logfile_name}" \
      --test_data_name "${test_data}" \
      --test_data_path "${test_data_path}" \
      --checkpoint_path "${checkpoint_path}" \
      --save_path "${save_path}"
  done
done

# # 在所有任务完成后执行关机命令
# echo "所有训练任务已完成，将在5s后关机...(取消关机命令 shutdown -c)"
# shutdown -h +5

: <<'END_COMMENT'


END_COMMENT