adapter="RA"  # 选择的adapter
multifusion="RFM"  # 选择的multifusion
discriminator="MHAM"
ckpt_epoch_number=5
train_data="visa"  # 训练数据集列表
#test_data_list=("mvtec" "visa" "DTD" "btad" "ISIC" "colonDB" "Kvasir")
#test_data_list=("mvtec")
version="251026_006"

base_dir="NCLIPv3.2_${adapter}_${multifusion}_${discriminator}_Train${train_data^}_${version}"  # ${train_data^} 首字母大写
ckpt_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\checkpoints\\${base_dir}\\"
checkpoint_path="${ckpt_dir}epoch_${ckpt_epoch_number}.pth"
save_fig_dir="E:\\DeepLearning\\Outputs\\NCLIPv3.2\\results\\${base_dir}\\TestOn_new_data\\figures"
python test_one_example.py \
  --image_dir 'E:/DeepLearning/Datasets/new_test_data/xray/' \
  --save_fig_dir "${save_fig_dir}" \
  --adapter_name ${adapter} \
  --multifusion_name "${multifusion}" \
  --discriminator_name ${discriminator} \
  --checkpoint_path "${checkpoint_path}"
