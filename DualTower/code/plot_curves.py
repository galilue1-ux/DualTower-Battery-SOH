import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np  # 确保导入了 numpy

# 必须存在于同一目录的 4 个电池后缀
batteries = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

# 设置更高清的字体和画布
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

letters = ['(a)', '(b)', '(c)', '(d)']

for i, bat in enumerate(batteries):
    # 自动寻找对应的 CSV 文件
    baseline_file = f'Prediction_Results_TimeSeriesOnlyModel_Fold{i + 1}_{bat}_TimeSorted.csv'
    proposed_file = f'Prediction_Results_DualTowerModel_Fold{i + 1}_{bat}_TimeSorted.csv'

    if os.path.exists(baseline_file) and os.path.exists(proposed_file):
        df_base = pd.read_csv(baseline_file)
        df_prop = pd.read_csv(proposed_file)

        # 【修复】：加上 .values 将 Pandas Series 强制转换为 Numpy Array 解决报错！
        cycle = df_base['Cycle'].values
        true_cap = df_base['True_Capacity'].values
        base_pred = df_base['TimeSeriesOnlyModel_Prediction'].values
        prop_pred = df_prop['DualTowerModel_Prediction'].values

        # 画图：真实值(黑粗线), 单塔(浅蓝), 双塔(红线)
        axes[i].plot(cycle, true_cap, color='black', linewidth=2.5, label='Actual' if i == 0 else "")
        axes[i].plot(cycle, base_pred, color='#3498db', linewidth=1.5, alpha=0.8, label='CNN-LSTM' if i == 0 else "")
        axes[i].plot(cycle, prop_pred, color='#e74c3c', linewidth=2.0, alpha=0.9, label='Proposed' if i == 0 else "")

        # 加上 (a) CS2_35 这种高级标记
        axes[i].text(0.02, 0.95, f"{letters[i]} {bat}", transform=axes[i].transAxes, fontsize=15, fontweight='bold',
                     va='top')

        # 美化坐标轴和网格
        axes[i].grid(True, linestyle='--', alpha=0.5)
        axes[i].set_ylim(0.78, 1.2)  # 统一纵坐标范围使得对比更直观（根据你数据的实际极值可微调）

        if i >= 2:
            axes[i].set_xlabel('Cycle Number', fontsize=14, fontweight='bold')
        if i % 2 == 0:
            axes[i].set_ylabel('Discharge Capacity (Ah)', fontsize=14, fontweight='bold')
    else:
        print(f"⚠️ 找不到 {bat} 的 CSV 文件，跳过绘制该图。")

# 把图例放在正上方中央，调整边框和阴影
fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=3, fontsize=14, frameon=True, shadow=True)
plt.tight_layout(rect=[0, 0, 1, 0.93])

plt.savefig('Final_Prediction_Tracking_Curves_SCI.png', dpi=300)
print("\n✅ 终极画图完成！查看当前文件夹下的 Final_Prediction_Tracking_Curves_SCI.png")
plt.show()