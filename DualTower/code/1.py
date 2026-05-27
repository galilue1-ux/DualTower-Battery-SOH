import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from scipy.signal import savgol_filter
import warnings

warnings.filterwarnings("ignore")

# ================= 学术顶级排版字体设置 (大字号版) =================
# 1. 设置全局英文字体为 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 2. 让图里的数学公式（如 dt/dV）也变成类似 Times 的衬线字体
plt.rcParams['mathtext.fontset'] = 'stix'

# 3. 设置全局默认字体大小 (整体调大，适应 600dpi 缩放)
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 18    # 子图标题大小
plt.rcParams['axes.labelsize'] = 16    # X/Y轴标签大小 (加粗)
plt.rcParams['xtick.labelsize'] = 14   # X轴刻度数字大小
plt.rcParams['ytick.labelsize'] = 14   # Y轴刻度数字大小
plt.rcParams['legend.fontsize'] = 12   # 图例字体大小
# ========================================================

# ================= 1. 配置 =================
DATA_ROOT = r'D:\pycharm\DualTower\dataset'
ALL_BATTERIES = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']
COLORS = ['#2A4B7C', '#D95C14', '#5C8A74', '#C93A40']
LABELS = ['Battery CS2_35', 'Battery CS2_36', 'Battery CS2_37', 'Battery CS2_38']

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), dpi=300, sharex=True)
print(">>> 正在基于真实时间线，精准提取四个电池的首个放电循环绘制对比 IC 曲线...")

def calce_sort_key(filename):
    match = re.search(r'_(\d+)_(\d+)_(\d+)\.xlsx', filename)
    if match:
        m, d, y = map(int, match.groups())
        y = 2000 + y if y < 100 else y
        return (y, m, d)
    return (0, 0, 0)

for idx, prefix in enumerate(ALL_BATTERIES):
    folder = os.path.join(DATA_ROOT, prefix)
    if not os.path.isdir(folder): continue

    raw_files = [f for f in os.listdir(folder) if f.endswith('.xlsx') and not f.startswith('~$')]
    files = sorted(raw_files, key=calce_sort_key)

    success = False
    for file in files:
        if success: break
        try:
            path = os.path.join(folder, file)
            xl = pd.ExcelFile(path, engine='openpyxl')
            target_sheet = next((sn for sn in xl.sheet_names if 'Channel' in sn), None)
            if not target_sheet:
                xl.close()
                continue

            df = pd.read_excel(xl, sheet_name=target_sheet)
            v_col = next((c for c in df.columns if 'Voltage' in c), None)
            c_col = next((c for c in df.columns if 'Current' in c), None)
            t_col = next((c for c in df.columns if 'Time' in c), None)

            if v_col is None or c_col is None or t_col is None:
                xl.close()
                continue

            discharge_idx = np.where(df[c_col] < -0.1)[0]
            if len(discharge_idx) < 100: continue

            blocks = np.split(discharge_idx, np.where(np.diff(discharge_idx) > 1)[0] + 1)

            for block in blocks:
                v_block = df[v_col].iloc[block].values
                t_block = df[t_col].iloc[block].values

                if len(v_block) > 200 and v_block[0] > 4.0 and v_block[-1] < 3.4:
                    mono_idx = np.where(np.diff(v_block) < 0)[0]
                    v_clean = v_block[mono_idx]
                    t_clean = t_block[mono_idx]
                    t_clean = t_clean - t_clean[0]

                    window_length = min(301, len(v_clean) // 2 * 2 + 1)
                    v_smooth = savgol_filter(v_clean, window_length, 3)
                    t_smooth = savgol_filter(t_clean, window_length, 3)

                    dV = np.diff(v_smooth)
                    dt = np.diff(t_smooth)
                    ic_values = np.abs(dt / dV)
                    v_axis = v_smooth[:-1]

                    ic_values = np.clip(ic_values, 0, np.percentile(ic_values, 99.5))

                    ax1.plot(v_axis, t_smooth[:-1] / 60, color=COLORS[idx], lw=2.5, label=LABELS[idx], alpha=0.9)
                    ax2.plot(v_axis, ic_values, color=COLORS[idx], lw=2.5, label=LABELS[idx], alpha=0.9)

                    success = True
                    break

            del df
            xl.close()
            import gc
            gc.collect()

        except Exception as e:
            continue

# ================= 2. 图像精修 (SCI 出版级) =================
ax1.set_ylabel("Discharge Time (Minutes)", fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='upper right', frameon=True)

ax2.set_xlabel("Voltage (V)", fontweight='bold')
ax2.set_ylabel("dt/dV (s/V)", fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.4)
# 【恢复】：将 ax2 的图例取消注释，加回来了！
ax2.legend(loc='upper right', frameon=True)

# 【核心高亮】给 3.9V - 3.4V 加上专业阴影背景
for ax in [ax1, ax2]:
    ax.axvspan(3.4, 3.9, color='#D3E0EA', alpha=0.5, zorder=0)
    ax.axvline(3.9, color='#4A6478', linestyle='-.', lw=1.5)
    ax.axvline(3.4, color='#4A6478', linestyle='-.', lw=1.5)

# 【字号放大】：把这里框内的说明文字从 11 放大了 13
ax2.text(3.65, ax2.get_ylim()[1] * 0.8, "Selected Text Prior Window\n(Main Phase Transition)",
         ha='center', va='center', fontsize=13, fontweight='bold', color='#2B3A42',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))

ax2.set_xlim(4.2, 3.2)
ax1.set_xlim(4.2, 3.2)
ax2.invert_xaxis()

plt.tight_layout()

# 输出为 TIFF 格式，600dpi 高清压缩
file_name = "ICA_Consistency_SCI_600dpi_LargeFont.tiff"
plt.savefig(file_name, format='tiff', dpi=600, bbox_inches='tight')

print(f"✅ 完美的大字号 ICA 叠加图已生成！请查看 '{file_name}'")
plt.show()