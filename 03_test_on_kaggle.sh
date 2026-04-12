#!/bin/bash


# 先自己运行Kaggle环境准备脚本
# python /kaggle/working/NCLIPv3.2/utils/prepar_kaggle_env.py

# 然后进行环境配置
# 安装依赖包
echo "开始安装依赖包..."
# 安装setuptools
conda install -y setuptools==69.5.1
# 安装额外的Python包
pip install thop ftfy
# 安装requirements.txt中的依赖（如果存在）
if [ -f "/kaggle/working/NCLIPv3.2/requirements.txt" ]; then
    pip install -r /kaggle/working/NCLIPv3.2/requirements.txt
fi
echo "依赖包安装完成"




# 定义不同组的数据集和对应的评估指标
declare -A dataset_metrics
dataset_metrics=(
    # 需要图像和像素指标的工业数据集
    ["mvtec"]="image-pixel"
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
dataset_paths["visa"]="/root/autodl-tmp/Datasets/VisA_20220922"
dataset_paths["mvtec"]="/root/autodl-tmp/Datasets/mvtec_anomaly_detection"
dataset_paths["mpdd"]="/root/autodl-tmp/Datasets/MPDD"
dataset_paths["btad"]="/root/autodl-tmp/Datasets/BTech_Dataset_transformed"
dataset_paths["SDD"]="/root/autodl-tmp/Datasets/SDD_anomaly_detection"
dataset_paths["DTD"]="/root/autodl-tmp/Datasets/DTD-Synthetic"

dataset_paths["DAGM_KaggleUpload"]="/root/autodl-tmp/Datasets/DAGM2007"

dataset_paths["br35h"]="/root/autodl-tmp/Datasets/Medical/Br35H"
dataset_paths["headCT"]="/root/autodl-tmp/Datasets/Medical/HeadCT"
dataset_paths["BrainMRI"]="/root/autodl-tmp/Datasets/Medical/BrainMRI"

dataset_paths["ISIC"]="/root/autodl-tmp/Datasets/Medical/ISIC"
dataset_paths["clinicDB"]="/root/autodl-tmp/Datasets/Medical/CVC-ClinicDB_png"
dataset_paths["colonDB"]="/root/autodl-tmp/Datasets/Medical/CVC-ColonDB"
dataset_paths["TN3K"]="/root/autodl-tmp/Datasets/Medical/TN3K"
dataset_paths["Kvasir"]="/root/autodl-tmp/Datasets/Medical/Kvasir"
dataset_paths["Endo"]="/root/autodl-tmp/Datasets/Medical/EndoTect_2020_Segmentation_Test_Dataset"


# train on the VisA dataset
#device='0'
#CUDA_VISIBLE_DEVICES=${device}
#/root/NCLIP/test_on_autodl.sh
# 配置参数
adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="MHAM"
ckpt_epoch_number=33
train_data_list=("visa")  # 训练数据集列表
test_data_list=(
    "mvtec" "mpdd" "btad" "SDD" "DTD" "DAGM_KaggleUpload"
    "br35h" "headCT" "BrainMRI"
    "ISIC" "clinicDB" "colonDB" "TN3K" "Kvasir" "Endo"
)
version="251026_1"
need_visualization=False
#test_data_list=("br35h")  # 测试数据集列表
# "mvtec" "mpdd" "btad" "SDD" "DTD"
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
    # checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
    # 临时路径
    checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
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
    python /root/NCLIP/test.py \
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

# 在所有任务完成后执行关机命令
echo "所有训练任务已完成，将在5分钟后关机...(取消关机命令 shutdown -c)"
shutdown -h +5

: <<'END_COMMENT'


END_COMMENT