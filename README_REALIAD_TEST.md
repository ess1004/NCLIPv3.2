# RealIAD Dataset Testing Guide

## Overview

由于RealIAD数据集较大，为了更高效地测试和调试，我们创建了专门的测试脚本 `test_realiad.py`，该脚本可以：

1. **分别测试每个类别** - 避免一次性加载所有数据导致的内存问题
2. **分别计算每个类别的指标** - 便于分析和调试
3. **汇总所有类别的结果** - 生成整体性能报告

## Files Created

1. **test_realiad.py** - 主测试脚本
   - 支持测试单个类别或所有类别
   - 自动汇总结果
   - 生成JSON格式的汇总报告

2. **02_test_realiad_on_autodl.sh** - 测试所有类别的shell脚本
   - 测试RealIAD的所有30个类别
   - 生成完整的汇总报告

3. **02_test_realiad_single.sh** - 测试单个类别的shell脚本
   - 用于快速验证和调试
   - 默认测试audiojack类别

## Usage

### 测试所有类别

```bash
cd /root/NCLIPv3.2
bash 02_test_realiad_on_autodl.sh
```

这将测试RealIAD的所有30个类别，并生成汇总报告。

### 测试单个类别（快速验证）

```bash
cd /root/NCLIPv3.2
bash 02_test_realiad_single.sh
```

默认测试audiojack类别。要测试其他类别，修改脚本中的 `--single_category` 参数。

### 直接使用Python脚本

测试所有类别：
```bash
python test_realiad.py \
  --pretrain_clip_root "/root/pretrains/CLIP" \
  --adapter_name RA \
  --multifusion_name "RFM" \
  --discriminator_name MHAM \
  --test_data_name "realiad" \
  --test_data_path "/root/autodl-tmp/Datasets/realiad" \
  --checkpoint_path "/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_5.pth" \
  --save_path "./results/realiad" \
  --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"
```

测试单个类别：
```bash
python test_realiad.py \
  --pretrain_clip_root "/root/pretrains/CLIP" \
  --adapter_name RA \
  --multifusion_name "RFM" \
  --discriminator_name MHAM \
  --test_data_name "realiad" \
  --test_data_path "/root/autodl-tmp/Datasets/realiad" \
  --checkpoint_path "/root/NCLIPv3.2/99_ckpt_tmp/NCLIPv3.2_RA_GLCF_R_MHAM_TrainVisa_251026_1/epoch_5.pth" \
  --save_path "./results/realiad" \
  --single_category "audiojack" \
  --metrics "image-auroc" "image-ap" "image-f1max" "pixel-auroc" "pixel-ap" "pixel-f1max"
```

## Output

测试完成后，结果将保存在指定的 `save_path` 目录中：

1. **日志文件** - `realiad_test_log.log` 包含详细的测试过程
2. **汇总JSON** - `realiad_summary.json` 包含所有类别的指标和平均值
3. **控制台输出** - 显示每个类别的指标表格和汇总结果

## RealIAD Categories

RealIAD数据集包含以下30个类别：

- audiojack
- bottle_cap
- button_battery
- end_cap
- eraser
- fire_hood
- mint
- mounts
- pcb
- phone_battery
- plastic_nut
- plastic_plug
- porcelain_doll
- regulator
- rolled_strip_base
- sim_card_set
- switch
- tape
- terminalblock
- toothbrush
- toy
- toy_brick
- transistor1
- u_block
- usb
- usb_adaptor
- vcpill
- wooden_beads
- woodstick
- zipper

## Advantages

1. **内存效率** - 每次只加载一个类别的数据，避免内存溢出
2. **并行处理** - 可以轻松修改脚本支持并行测试多个类别
3. **错误隔离** - 单个类别出错不会影响其他类别的测试
4. **调试友好** - 可以快速测试单个类别来验证配置
5. **完整汇总** - 最终生成与原始test.py相同格式的汇总报告
