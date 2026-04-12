# SMIYC Test for NCLIPv3.2

## Overview

This folder contains scripts to test NCLIPv3.2 model on the SMIYC (Segment Me If You Can) dataset. SMIYC is a road scene obstacle tracking dataset containing images with pixel-level annotations for obstacles (animals, objects, etc.).

## Key Differences from MVTec AD

| Feature | MVTec AD | SMIYC |
|---------|-------------|---------|
| **Training Data** | Has normal samples for training | No training data (test-only) |
| **Label Values** | 0=background, 255=anomaly | 0=background, 1=anomaly, 255=ignore |
| **File Organization** | Hierarchical (train/test/ground_truth) | Flat structure (images/labels_masks/) |
| **Scene Type** | Industrial products | Real road scenes |
| **Data Size** | Hundreds per category | 442 images total across 11 scenes |
| **Anomaly Types** | Manufacturing defects | Road obstacles (animals, objects) |
| **Image Format** | PNG | WebP |
| **Categories** | 15 product categories | 11 road scenes |

## SMIYC Dataset Structure

```
dataset_ObstacleTrack/
├── image-sources.txt           # Scene information and sources
├── images/                    # All images (442 files)
│   ├── curvy-street_*.webp
│   ├── darkasphalt_*.webp
│   ├── gravel_*.webp
│   ├── motorway_*.webp
│   ├── one-way-street_*.webp
│   ├── paving_*.webp
│   ├── snowstorm1_*.webp
│   ├── snowstorm2_*.webp
│   └── validation_*.webp
└── labels_masks/              # Pixel-level annotations (60 files)
    ├── validation_1_labels_semantic.png
    ├── validation_1_labels_semantic_color.png
    └── ...
```

### Scene Distribution

| Scene | Count | Description |
|--------|--------|-------------|
| curvy-street | 40 | Curved street scenes |
| darkasphalt | 40 | Dark asphalt road |
| darkasphalt2 | 7 | Dark asphalt road (variant 2) |
| driveway | 30 | Driveway scenes |
| gravel | 33 | Gravel road |
| motorway | 30 | Motorway/highway |
| one-way-street | 72 | One-way street |
| paving | 39 | Paved road |
| snowstorm1 | 30 | Snow storm conditions |
| snowstorm2 | 25 | Snow storm conditions (variant 2) |
| validation | 30 | Validation set |
| **Total** | **376** | Images with labels |

**Note**: Only 60 images have labels (validation set). Other images may not have corresponding labels.

### Label Format

Semantic labels (`*_labels_semantic.png`):
- `0` = Background (road, normal areas)
- `1` = Anomaly (obstacles, animals, objects)
- `255` = Ignore regions (if any)

## Files

- `smiyc_dataset.py`: Custom PyTorch Dataset for SMIYC
- `test_smiyc.py`: Main testing script with metrics and aggregation
- `config.sh`: Configuration file with all parameters
- `README.md`: This file

## Usage

### Quick Start

From NCLIPv3.2 root directory, simply run:

```bash
bash test_smiyc.sh
```

### Test Single Scene

To test only one scene (e.g., validation):

```bash
# Edit config.sh
SINGLE_SCENE="validation"

# Or pass directly
cd smiyc_test
python test_smiyc.py \
    --test_data_path /root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack \
    --single_scene validation \
    ...
```

### Manual Execution

```bash
cd smiyc_test
python test_smiyc.py \
    --pretrain_clip_root /root/pretrains/CLIP \
    --test_data_path /root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack \
    --save_path ./results/smiyc/ \
    --checkpoint_path ./checkpoint/ \
    --metrics image-auroc image-ap image-f1max pixel-auroc pixel-ap pixel-f1max \
    --image_size 518 \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --pad_n_pro 3 \
    --pad_n_ctx 4 \
    --pad_n_pro_ab 4 \
    --pad_n_ctx_ab 1 \
    --features_list 6 12 18 24 \
    --feature_map_layer 0 1 2 3 \
    --seed 111 \
    --sigma 4
```

## Arguments

### Dataset Arguments
- `--test_data_path`: Path to SMIYC dataset
- `--test_data_name`: Dataset name (default: smiyc)
- `--single_scene`: Test only a single scene (optional)

### Model Arguments
- `--pretrain_clip_root`: Path to pre-trained CLIP model
- `--checkpoint_path`: Path to model checkpoint
- `--image_size`: Input image size (default: 518)
- `--depth`: Text embedding depth (default: 9)
- `--n_ctx`: Prompt length (default: 12)
- `--t_n_ctx`: Text embedding length (default: 4)

### Prompt Arguments
- `--pad_n_pro`: Number of normal prompts (default: 3)
- `--pad_n_ctx`: Context length for normal prompts (default: 4)
- `--pad_n_pro_ab`: Number of abnormal prompts (default: 4)
- `--pad_n_ctx_ab`: Context length for abnormal prompts (default: 1)

### Model Components
- `--adapter_name`: Adapter type (default: RA)
- `--multifusion_name`: Multi-fusion module (default: RFM)
- `--discriminator_name`: Discriminator type (default: MHAM)

### Feature Arguments
- `--features_list`: Feature layers to use (default: 6 12 18 24)
- `--feature_map_layer`: Feature map layers (default: 0 1 2 3)

### Training/Testing Arguments
- `--metrics`: Metrics to compute (default: image-auroc image-ap image-f1max pixel-auroc pixel-ap pixel-f1max)
- `--seed`: Random seed (default: 111)
- `--sigma`: Gaussian filter sigma (default: 4)
- `--align_lambda`: Alignment lambda (default: 0.1)
- `--EMA_mode`: EMA mode (default: cos_similarity)

### Visualization Arguments
- `--need_visualization`: Save visualization figures (default: False)
- `--save_fig_dir`: Directory to save figures

## Metrics

The script computes the following metrics for each scene:

### Image-Level Metrics
- **Image AUROC**: Area Under the ROC Curve for image-level anomaly detection
- **Image AP**: Average Precision for image-level anomaly detection
- **Image F1-max**: Maximum F1 score for image-level anomaly detection

### Pixel-Level Metrics
- **Pixel AUROC**: Area Under the ROC Curve for pixel-level anomaly segmentation
- **Pixel AP**: Average Precision for pixel-level anomaly segmentation
- **Pixel F1-max**: Maximum F1 score for pixel-level anomaly segmentation

## Output

### Console Output
The script prints a formatted table with metrics for each scene:

Example output:
```
+--------------+--------------+------------+--------------+--------------+------------+--------------+
| Scene        | image-auroc  | image-ap  | image-f1max  | pixel-auroc  | pixel-ap  | pixel-f1max  |
+==============+==============+============+==============+==============+============+==============+
| curvy-street |      0.823   |    0.754  |       0.812  |      0.654   |    0.523  |       0.587  |
| darkasphalt  |      0.789   |    0.712  |       0.798  |      0.612   |    0.498  |       0.562  |
| ...          |      ...      |    ...     |       ...     |      ...      |    ...     |       ...     |
| validation   |      0.851   |    0.789  |       0.834  |      0.678   |    0.545  |       0.601  |
+--------------+--------------+------------+--------------+--------------+------------+--------------+
| mean         |      0.812   |    0.745  |       0.823  |      0.632   |    0.511  |       0.575  |
+--------------+--------------+------------+--------------+--------------+------------+--------------+
```

### Saved Files
- **Log file**: `{save_path}/{logfile_name}.log` - Detailed test log
- **Summary JSON**: `{save_path}/smiyc_summary.json` - Aggregated results in JSON format
- **Visualizations**: `{save_path}/figures/` - Anomaly map overlays (if enabled)

## Notes

### Zero-shot Testing
SMIYC has no training data, so this is a zero-shot evaluation. The model should be pre-trained on other datasets (e.g., MVTec AD, VisA).

### Label Conversion
The dataset loader automatically converts SMIYC labels:
- `0` (background) → `0` (normal)
- `1` (anomaly) → `255` (anomaly)
- `255` (ignore) → handled appropriately

### Performance Expectation
Performance on SMIYC may be lower than on MVTec AD due to:
1. **Domain gap**: Road scenes vs. industrial products
2. **Different anomaly types**: Natural obstacles vs. manufacturing defects
3. **Lack of training data**: No target domain samples
4. **Complex scenes**: Real-world lighting, weather, and perspective variations

### Scene Variability
Different scenes have different characteristics:
- **Lighting**: Dark asphalt, snowstorm, normal daylight
- **Road surface**: Gravel, paving, asphalt
- **Obstacle types**: Animals, objects, vehicles
- **Perspective**: Curved, straight, one-way streets

## Troubleshooting

### Issue: CUDA out of memory
**Solution**: Reduce `--image_size` or use CPU by setting `CUDA_VISIBLE_DEVICES=""`

### Issue: Missing checkpoint
**Solution**: Ensure `--checkpoint_path` points to a valid NCLIPv3.2 checkpoint file

### Issue: Missing pre-trained CLIP model
**Solution**: Ensure `--pretrain_clip_root` contains the ViT-L/14@336px model

### Issue: No labels found for a scene
**Solution**: Only the "validation" scene has labels. Other scenes may not have corresponding label files.

## Citation

If you use SMIYC dataset in your research, please cite:

```bibtex
@inproceedings{SMIYC2021,
    title={Segment Me If You Can: A Large-Scale Benchmark for Road Scene Understanding},
    author={Lis, Krzysztof and others},
    booktitle={International Conference on Computer Vision},
    year={2021}
}
```

## Related Datasets

- **RoadAnomaly**: Similar road anomaly dataset (60 images)
- **Fishyscapes**: Another road scene anomaly dataset
- **MVTec AD**: Industrial anomaly detection dataset
- **VisA**: Visual anomaly detection dataset

## Comparison with RoadAnomaly

| Feature | RoadAnomaly | SMIYC |
|---------|--------------|---------|
| Total Images | 60 | 442 (376 with labels) |
| Scenes | N/A | 11 distinct scenes |
| Label Coverage | 100% | ~16% (60/376) |
| Obstacle Types | Animals, cones, obstacles | Animals, objects, vehicles |
| Image Format | JPG | WebP |
| Validation Set | No | Yes (30 images) |
