# train on the VisA dataset
#device='0'
#CUDA_VISIBLE_DEVICES=${device}


# 定义不同组的数据集和对应的评估指标
declare -A dataset_metrics
dataset_metrics=(
    # 需要图像和像素指标的工业数据集
    ["mvtec"]="image-pixel"
    ["visa"]="image-pixel"
    ["mpdd"]="image-pixel"
    ["btad"]="image-pixel"
    ["SDD"]="image-pixel"
    ["DTD"]="image-pixel"
    ["DAGM_KaggleUpload"]="image-pixel"
    ["mydata"]="image-pixel"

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
dataset_paths["visa"]="E:\\DeepLearning\\Datasets\\VisA_20220922"
dataset_paths["mvtec"]="E:\\DeepLearning\\Datasets\\mvtec_anomaly_detection"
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

# train on the VisA dataset
#device='0'
#CUDA_VISIBLE_DEVICES=${device}
#/root/NCLIP/test_on_autodl.sh
# 配置参数
adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="MHAM"
ckpt_epoch_number=50
train_data_list=("mydata")  # 训练数据集列表
#test_data_list=("mvtec" "visa" "DTD" "btad" "ISIC" "colonDB" "Kvasir")
test_data_list=("mydata")
version="250315"
need_visualization=True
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
    ckpt_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\${base_dir}\\"
    checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
    logfile_name="NCLIPv3.2_${adapter}_${multifusion}_Train${train_data^}_Test${test_data^}_log"
    save_path="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\ZS_TrainOn${train_data^}_TestOn${test_data^}"
    save_fig_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\figures"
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

: <<'END_COMMENT'
# 配置参数
adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="MHAM"
train_data_list=("mvtec")  # 训练数据集列表
test_data_list=("visa" )  # 测试数据集列表
# "mvtec" "mpdd" "btad" "SDD" "DTD"
# "DAGM_KaggleUpload"
# "br35h" "headCT" "BrainMRI"
# "ISIC" "clinicDB" "colonDB" "TN3K" "Kvasir" "Endo"
# test_data_list=("visa" "mvtec" "mpdd" "btad" "DAGM_KaggleUpload" "SDD" "DTD" "colon" "ISBI" "Chest" "thyroid")  # 测试数据集列表
version="251026_006"
ckpt_epoch_number=5
need_visualization=True

declare -A dataset_paths
dataset_paths["visa"]="E:\\DeepLearning\\Datasets\\VisA_20220922"
dataset_paths["mvtec"]="E:\\DeepLearning\\Datasets\\mvtec_anomaly_detection"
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

# 循环测试不同数据集组合
for train_data in "${train_data_list[@]}"; do
  for test_data in "${test_data_list[@]}"; do
    # 动态更新路径和文件名
    base_dir="NCLIPv3.1_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"  # ${train_data^} 首字母大写
    ckpt_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.1\\checkpoints\\${base_dir}\\"
    checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
    logfile_name="NCLIPv3.2_${adapter}_${multifusion}_Train${train_data^}_Test${test_data^}_log"
    save_path="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\ZS_TrainOn${train_data^}_TestOn${test_data^}"
    save_fig_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\figures"
    train_data_path=${dataset_paths[${train_data}]}
    test_data_path=${dataset_paths[${test_data}]}

    # "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"
    # 执行测试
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
      --save_path "${save_path}"
  done
done


END_COMMENT