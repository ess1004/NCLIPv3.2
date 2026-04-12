import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

# 数据准备
models = ['SGTF', 'AnomalyCLIP', 'WinCLIP', 'APRIL-GAN', 'AnomalyVLM']
speeds = [16.61, 16.93, 13.06, 14.9, 1.3]       # img/s (X轴：效率)
aurocs = [93.7, 91.8, 83.3, 87.4, 83.3]          # AUROC (Y轴：精度)

# 创建图表
plt.figure(figsize=(5, 3.5), dpi=120)
# Available styles: ['Solarize_Light2', '_classic_test_patch', '_mpl-gallery', '_mpl-gallery-nogrid', 'bmh',
#  'classic', 'dark_background', 'fast', 'fivethirtyeight', 'ggplot', 'grayscale', 'seaborn-v0_8', 'seaborn-v0_8-bright',
#  'seaborn-v0_8-colorblind', 'seaborn-v0_8-dark', 'seaborn-v0_8-dark-palette', 'seaborn-v0_8-darkgrid', 'seaborn-v0_8-deep',
#  'seaborn-v0_8-muted', 'seaborn-v0_8-notebook', 'seaborn-v0_8-paper', 'seaborn-v0_8-pastel', 'seaborn-v0_8-poster', 'seaborn-v0_8-talk', 'seaborn-v0_8-ticks', 'seaborn-v0_8-white', 'seaborn-v0_8-whitegrid', 'tableau-colorblind10']
plt.style.use('seaborn-v0_8-paper')  # 使用干净的网格风格
# available_styles = plt.style.available
# print("Available styles:", available_styles)

# 绘制散点（用不同形状区分模型）
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
markers = ['o', 's', '^', 'D', 'v']

for i in range(len(models)):
    plt.scatter(speeds[i], aurocs[i], 
                color=colors[i], 
                marker=markers[i],
                s=100,  # 点的大小
                zorder=3,
                edgecolor='w',  # 白色边框增强可读性
                linewidth=1.5)

# 添加模型标签（在散点旁标注），自动调整位置避免超出边界
for i, model in enumerate(models):
    # 根据点的位置确定注释的最佳位置
    xytext = (5, 5)  # 默认右上方偏移
    
    # 对于靠近右边界的点，标签放在左边
    if speeds[i] > 10:
        xytext = (-5, 5)
    # 对于靠近上边界的点，标签放在下方
    elif aurocs[i] > 93:
        xytext = (5, -10)
    # 对于靠近左边界的点，标签放在右边
    elif speeds[i] < 3:
        xytext = (5, 5)
    
    plt.annotate(model,
                 (speeds[i], aurocs[i]),
                 xytext=xytext,
                 textcoords='offset points',
                 fontsize=10,
                 fontweight='bold',
                 ha='left' if xytext[0] > 0 else 'right',
                 va='bottom' if xytext[1] > 0 else 'top')

# 设置坐标轴
plt.xlabel('FPS (img/s)', fontsize=12, labelpad=10)
plt.ylabel('AUROC (%)', fontsize=12, labelpad=10)
plt.xlim(0, 18)  # X轴范围（包含所有数据点）
plt.ylim(80, 96)  # Y轴范围（聚焦精度区间）

# 精细调整网格线
plt.gca().xaxis.set_major_locator(MultipleLocator(2))
plt.gca().yaxis.set_major_locator(MultipleLocator(2))
plt.grid(True, linestyle='--', alpha=0.7)

# 添加标题
# plt.title('Model Efficiency vs. Performance (SGTF, AnomalyCLIP, WinCLIP, APRIL-GAN, AnomalyVLM)', 
        #   fontsize=14, pad=15)

# 优化布局
plt.tight_layout()

# 保存高质量图片（可选）
plt.savefig('./assets/FPS.png', dpi=300, bbox_inches='tight')

plt.show()