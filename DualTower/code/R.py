import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

# ================= 1. 配置信息 =================
WORK_DIR = '.'
ALL_BATTERIES = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

# 定义 4 个模型
MODELS_INFO = [
    {'name': 'Model A: 纯文本 (Text-Only)',
     'pattern': 'Prediction_Results_TextOnlyModel_Fold{fold}_{bat}_TimeSorted.csv',
     'pred_col': 'TextOnlyModel_Prediction'},
    {'name': 'Model B: 单塔基线 (Baseline)',
     'pattern': 'Prediction_Results_TimeSeriesOnlyModel_Fold{fold}_{bat}_TimeSorted.csv',
     'pred_col': 'TimeSeriesOnlyModel_Prediction'},
    {'name': 'Model C: 无脑拼接 (w/o TGRG)',
     'pattern': 'Prediction_Results_DualTower_wo_TGRG_Fold{fold}_{bat}_TimeSorted.csv',
     'pred_col': 'DualTower_wo_TGRG_Prediction'},
    {'name': 'Model D: TGRG 双塔 (Proposed)',
     'pattern': 'Prediction_Results_DualTowerModel_Fold{fold}_{bat}_TimeSorted.csv',
     'pred_col': 'DualTowerModel_Prediction'}
]


def calc_all_metrics(csv_path, pred_col_name):
    if not os.path.exists(csv_path): return None
    df = pd.read_csv(csv_path)
    y_true = df['True_Capacity'].values
    if pred_col_name not in df.columns:
        pred_col_name = [c for c in df.columns if c not in ['Cycle', 'True_Capacity']][0]
    y_pred = df[pred_col_name].values

    # 计算 5 大指标
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    max_err = np.max(np.abs(y_true - y_pred))
    r2 = r2_score(y_true, y_pred)  # 🌟【新增】计算 R²

    return rmse, mae, mape, max_err, r2


# ================= 2. 计算与打印终极大表 =================
print("=" * 105)
print(f"{'🚀 SCI 论文终极 5 大指标汇总表 (含 R²)':^100}")
print("=" * 105)

final_averages = {}

for model in MODELS_INFO:
    fold_metrics = []
    for i, bat in enumerate(ALL_BATTERIES):
        file_path = os.path.join(WORK_DIR, model['pattern'].format(fold=i + 1, bat=bat))
        metrics = calc_all_metrics(file_path, model['pred_col'])
        if metrics: fold_metrics.append(metrics)

    if len(fold_metrics) == 4:
        avg = np.mean(fold_metrics, axis=0)
        final_averages[model['name']] = avg

# 打印最终可抄入论文的 Markdown 格式大表
print(
    f"{'模型变体 (Model Variant)':<35} | {'Avg RMSE':<10} | {'Avg MAE':<10} | {'Avg MAPE':<10} | {'Max Err':<10} | {'Avg R² (↑)':<10}")
print("-" * 105)

for model_name, avg in final_averages.items():
    print(
        f"{model_name:<35} | {avg[0]:<10.5f} | {avg[1]:<10.5f} | {avg[2]:.2f}%{'':<5} | {avg[3]:<10.5f} | {avg[4]:<10.4f}")

print("=" * 105)
print("🎉 R² 计算完成！如果你的双塔 R² > 0.95，准备好在论文里狂吹吧！")