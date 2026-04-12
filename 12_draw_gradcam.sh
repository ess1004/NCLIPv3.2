#!/usr/bin/env bash
set -e
adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="ori"
ckpt_epoch_number=5
train_data_list=("visa")  # 训练数据集列表
test_data_list=(
  "mvtec"
)
version="251026_1"

need_visualization=True
need_gradcam=True

declare -A dataset_paths
dataset_paths["realiad"]="/root/autodl-tmp/Datasets/realiad"
dataset_paths["visa"]="/root/autodl-tmp/Datasets/VisA_20220922"
dataset_paths["mvtec"]="/root/autodl-tmp/Datasets/mvtec_anomaly_detection"
# dataset_paths["visa"]="E:\\DeepLearning\\Datasets\\VisA_20220922"
# dataset_paths["mvtec"]="E:\\DeepLearning\\Datasets\\mvtec_anomaly_detection"
dataset_paths["mpdd"]="E:\\DeepLearning\\Datasets\\MPDD"
dataset_paths["btad"]="E:\\DeepLearning\\Datasets\\BTAD\\BTech_Dataset_transformed"
dataset_paths["SDD"]="E:\\DeepLearning\\Datasets\\SDD_anomaly_detection"
dataset_paths["DTD"]="E:\\DeepLearning\\Datasets\\DTD-Synthetic\\DTD-Synthetic"
dataset_paths["DAGM_KaggleUpload"]="E:\\DeepLearning\\Datasets\\DAGM2007"
dataset_paths["br35h"]="E:\\DeepLearning\\Datasets\\Medical\\Br35H"
dataset_paths["headCT"]="E:\\DeepLearning\\Datasets\\Medical\\HeadCT"
dataset_paths["BrainMRI"]="E:\\DeepLearning\\Datasets\\Medical\\BrainMRI"
dataset_paths["ISIC"]="E:\\DeepLearning\\Datasets\\Medical\\ISIC"
dataset_paths["clinicDB"]="E:\\DeepLearning\\Datasets\\Medical\\CVC-ClinicDB_png"
dataset_paths["colonDB"]="E:\\DeepLearning\\Datasets\\Medical\\CVC-ColonDB"
dataset_paths["TN3K"]="E:\\DeepLearning\\Datasets\\Medical\\TN3K"
dataset_paths["Kvasir"]="E:\\DeepLearning\\Datasets\\Medical\\Kvasir"
dataset_paths["Endo"]="E:\\DeepLearning\\Datasets\\Medical\\EndoTect_2020_Segmentation_Test_Dataset"
dataset_paths["mydata"]="E:\\DeepLearning\\Datasets\\new_test_data"


for train_data in "${train_data_list[@]}"; do
  for test_data in "${test_data_list[@]}"; do
    base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"
    ckpt_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\${base_dir}\\"
    # checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
    checkpoint_path="/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_${ckpt_epoch_number}.pth"
    logfile_name="NCLIP_${adapter}_${multifusion}_Train${train_data^}_Test${test_data^}_log"
    save_path="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\ZS_TrainOn${train_data^}_TestOn${test_data^}"
    save_fig_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\figures"
    gradcam_save_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\gradcam"

    test_data_path=${dataset_paths[${test_data}]}

    python test.py \
      --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max" \
      --need_visualization ${need_visualization} \
      --save_fig_dir "${save_fig_dir}" \
      --adapter_name ${adapter} \
      --multifusion_name "${multifusion}" \
      --discriminator_name ${discriminator} \
      --logfile_name "${logfile_name}" \
      --test_data_name "${test_data}" \
      --test_data_path "${test_data_path}" \
      --checkpoint_path "${checkpoint_path}" \
      --save_path "${save_path}" \
      --need_gradcam ${need_gradcam} \
      --gradcam_save_dir "${gradcam_save_dir}"
  done
done