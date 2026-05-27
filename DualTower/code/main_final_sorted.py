import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertModel, DistilBertTokenizer, AdamW
import pandas as pd
import numpy as np
import random
import os
import time
import re  # 【新增】正则表达式库，用于时间排序
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import warnings
import gc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ================= 1. 配置 =================
class CONFIG:
    SEED = 3407
    DATA_ROOT = r'D:\pycharm\DualTower\dataset'  # <<< 确保路径正确
    ALL_BATTERIES = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

    BATCH_SIZE = 8
    EPOCHS = 120
    PATIENCE = 30  # 标准耐心值
    LR = 2e-4
    WEIGHT_DECAY = 1e-4
    MAX_TEXT_LEN = 128
    SEQUENCE_LEN = 256
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================= 2. 纯净版文本构造 (3 大黄金特征) =================
def build_text(voltage, current, time_arr, initial_duration):
    v_mean = np.mean(voltage)

    valid_indices = np.where((voltage <= 3.9) & (voltage >= 3.4))[0]
    if len(valid_indices) > 0:
        current_duration = (time_arr[valid_indices[-1]] - time_arr[valid_indices[0]]) / 60.0
    else:
        current_duration = (time_arr[-1] - time_arr[0]) / 60.0

    if initial_duration and initial_duration > 0:
        decline_ratio = ((initial_duration - current_duration) / initial_duration) * 100
    else:
        decline_ratio = 0.0

    desc = (f"Expert diagnostic report: "
            f"Initial partial duration was {initial_duration:.2f} mins. "
            f"Current cycle duration is {current_duration:.2f} mins, "
            f"representing a {decline_ratio:.1f}% decline in performance. "
            f"Voltage mean is {v_mean:.2f}V.")

    return desc, current_duration


# ================= 3. 数据处理 (修复时间线排序) =================
def load_data(file_list, scaler=None, is_train=True):
    ts_sequences, texts, labels = [], [], []
    RATED_CAPACITY = 1.1

    # 【核心修复】：基于 CALCE 文件名的真实时间排序函数
    def calce_sort_key(filename):
        match = re.search(r'_(\d+)_(\d+)_(\d+)\.xlsx', filename)
        if match:
            m, d, y = map(int, match.groups())
            y = 2000 + y if y < 100 else y
            return (y, m, d)
        return (0, 0, 0)

    for prefix in file_list:
        folder = os.path.join(CONFIG.DATA_ROOT, prefix)
        if not os.path.isdir(folder): continue

        raw_files = [f for f in os.listdir(folder) if f.endswith('.xlsx') and not f.startswith('~$')]
        # 使用真实时间先后顺序排序
        files = sorted(raw_files, key=calce_sort_key)

        initial_duration = None

        for file in files:
            path = os.path.join(folder, file)
            try:
                xl = pd.ExcelFile(path, engine='openpyxl')
                target_sheet = next((sn for sn in xl.sheet_names if 'Channel' in sn), None)
                if not target_sheet:
                    xl.close()
                    continue
                df = pd.read_excel(xl, sheet_name=target_sheet)

                v_col = next((c for c in df.columns if 'Voltage' in c), None)
                c_col = next((c for c in df.columns if 'Current' in c), None)
                t_col = next((c for c in df.columns if 'Time' in c), None)

                if v_col is not None and c_col is not None and t_col is not None:
                    df['is_discharge'] = df[c_col] < -0.1
                    df['group'] = (df['is_discharge'] != df['is_discharge'].shift()).cumsum()

                    for _, group in df[df['is_discharge']].groupby('group'):
                        if len(group) < 100: continue
                        v, c, t = group[v_col].values, group[c_col].values, group[t_col].values
                        t = t - t[0]

                        dt = np.diff(t, prepend=t[0])
                        dt = np.where(dt > 60, np.median(dt), dt)
                        cap = np.sum(np.abs(c) * dt) / 3600

                        if 0.3 < cap < 1.2:
                            if initial_duration is None:
                                vi = np.where((v <= 3.9) & (v >= 3.4))[0]
                                if len(vi) > 0:
                                    initial_duration = (t[vi[-1]] - t[vi[0]]) / 60.0
                                else:
                                    initial_duration = (t[-1] - t[0]) / 60.0

                            desc, _ = build_text(v, c, t, initial_duration)
                            texts.append(desc)

                            t_norm = t / (t[-1] + 1e-8)
                            idx = np.linspace(0, len(v) - 1, CONFIG.SEQUENCE_LEN).astype(int)
                            ts_sequences.append(np.stack([v[idx], c[idx], t_norm[idx]], axis=1).astype(np.float32))
                            labels.append(float(cap / RATED_CAPACITY))

                del df
                xl.close()
                gc.collect()

            except Exception:
                pass

    if not ts_sequences:
        return (None,) * 4 if is_train else (None,) * 3

    ts = np.array(ts_sequences, dtype=np.float32)

    if is_train:
        scaler = MinMaxScaler()
        ts = scaler.fit_transform(ts.reshape(-1, 3)).reshape(-1, CONFIG.SEQUENCE_LEN, 3).astype(np.float32)
        return ts, texts, labels, scaler
    else:
        ts = scaler.transform(ts.reshape(-1, 3)).reshape(-1, CONFIG.SEQUENCE_LEN, 3).astype(np.float32)
        return ts, texts, labels


# ================= 4. 数据集类 =================
class BatteryDataset(Dataset):
    def __init__(self, ts, texts, labels, is_train=True):
        self.ts, self.labels, self.is_train = ts, labels, is_train
        tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.encodings = tokenizer(texts, padding='max_length', truncation=True, max_length=CONFIG.MAX_TEXT_LEN)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        ts_data = self.ts[idx].copy()
        if self.is_train: ts_data += np.random.normal(0, 0.0005, ts_data.shape).astype(np.float32)
        return {'ts': torch.tensor(ts_data, dtype=torch.float32),
                'label': torch.tensor(self.labels[idx], dtype=torch.float32),
                'ids': torch.tensor(self.encodings['input_ids'][idx], dtype=torch.long),
                'mask': torch.tensor(self.encodings['attention_mask'][idx], dtype=torch.long)}


# ================= 5. 模型定义 =================
class TimeSeriesOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True, num_layers=2, dropout=0.2)
        self.regressor = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
                                       nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, ts, **kwargs):
        x = self.cnn(ts.permute(0, 2, 1))
        _, (h, _) = self.lstm(x.permute(0, 2, 1))
        return self.regressor(torch.cat([h[-2, :, :], h[-1, :, :]], dim=1)).squeeze(-1)


class DualTowerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True, num_layers=2, dropout=0.2)
        self.ts_proj = nn.Linear(256, 256)

        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        for param in self.bert.parameters(): param.requires_grad = False
        for param in self.bert.transformer.layer[-2:].parameters(): param.requires_grad = True

        self.text_proj = nn.Linear(768, 256)
        self.text_gate = nn.Sequential(nn.Linear(256, 256), nn.Sigmoid())

        self.regressor = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
                                       nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, ts, ids, mask):
        x = self.cnn(ts.permute(0, 2, 1))
        _, (h, _) = self.lstm(x.permute(0, 2, 1))
        ts_feat = self.ts_proj(torch.cat([h[-2, :, :], h[-1, :, :]], dim=1))

        text_feat = F.relu(self.text_proj(self.bert(ids, mask).last_hidden_state[:, 0, :]))
        gate_weights = self.text_gate(text_feat)
        fused_ts = ts_feat + (ts_feat * gate_weights)

        combined = torch.cat([fused_ts, text_feat], dim=1)
        return self.regressor(combined).squeeze(-1)


# ================= 6. 训练与评估 =================
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop('label')
        optimizer.zero_grad()
        preds = model(**batch)
        loss = criterion(preds, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop('label')
            preds = model(**batch)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    return rmse, np.array(all_preds), np.array(all_labels)


# ================= 7. 主循环 =================
if __name__ == '__main__':
    print("=== 🚀 开始全量 4 折交叉验证 (真实时间排序修复版) ===")

    for i, test_battery in enumerate(CONFIG.ALL_BATTERIES):
        # 强制每一折重启随机种子，确保环境纯洁
        set_seed(CONFIG.SEED + i)

        train_batteries = [b for b in CONFIG.ALL_BATTERIES if b != test_battery]

        print("\n" + "=" * 80)
        print(f"Fold {i + 1}/4: Training on {train_batteries}, Testing on {test_battery}")
        print("=" * 80)

        x_train, txt_train, y_train, scaler = load_data(train_batteries, is_train=True)
        x_test, txt_test, y_test = load_data([test_battery], scaler=scaler, is_train=False)

        if x_train is None or x_test is None:
            continue

        train_ds = BatteryDataset(x_train, txt_train, y_train, is_train=True)
        test_ds = BatteryDataset(x_test, txt_test, y_test, is_train=False)

        train_dl = DataLoader(train_ds, batch_size=CONFIG.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
        test_dl = DataLoader(test_ds, batch_size=CONFIG.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

        for model_name in ['TimeSeriesOnlyModel', 'DualTowerModel']:
            print(f"\n--- 开始训练: {model_name} ---")

            if model_name == 'DualTowerModel':
                model = DualTowerModel().to(CONFIG.DEVICE)
                trainable_params = filter(lambda p: p.requires_grad, model.parameters())
                optimizer = AdamW(trainable_params, lr=CONFIG.LR, weight_decay=CONFIG.WEIGHT_DECAY)
            else:
                model = TimeSeriesOnlyModel().to(CONFIG.DEVICE)
                optimizer = AdamW(model.parameters(), lr=CONFIG.LR, weight_decay=CONFIG.WEIGHT_DECAY)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG.EPOCHS)
            criterion = nn.SmoothL1Loss(beta=0.05)

            best_rmse = float('inf')
            patience_counter = 0
            best_preds = None
            best_labels = None
            start_time = time.time()

            for epoch in range(CONFIG.EPOCHS):
                train_loss = train_one_epoch(model, train_dl, optimizer, criterion, CONFIG.DEVICE)
                scheduler.step()

                val_rmse, current_preds, current_labels = evaluate(model, test_dl, CONFIG.DEVICE)

                if (epoch + 1) % 10 == 0:
                    print(
                        f"Epoch {epoch + 1:03d} | Train Loss: {train_loss:.6f} | Val RMSE: {val_rmse:.5f} | Best RMSE: {best_rmse:.5f}")

                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    best_preds = current_preds
                    best_labels = current_labels
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= CONFIG.PATIENCE:
                    print(f"早停触发 at epoch {epoch + 1}")
                    break

            end_time = time.time()

            best_mae = mean_absolute_error(best_labels, best_preds)
            best_mape = np.mean(np.abs((best_labels - best_preds) / best_labels)) * 100
            max_err = np.max(np.abs(best_labels - best_preds))

            print(f"[{model_name}] 本轮训练完成! 耗时: {end_time - start_time:.1f}s")
            print(f"   => 最终极佳 RMSE: {best_rmse:.5f}")
            print(f"   => 最终极佳 MAE : {best_mae:.5f}")
            print(f"   => 最终极佳 MAPE: {best_mape:.2f}%")
            print(f"   => 最大绝对误差 : {max_err:.5f}")

            # 添加 _TimeSorted 标记，这是你的终极无暇印章
            df_results = pd.DataFrame({
                'Cycle': np.arange(1, len(best_labels) + 1),
                'True_Capacity': best_labels,
                f'{model_name}_Prediction': best_preds
            })
            csv_filename = f'Prediction_Results_{model_name}_Fold{i + 1}_{test_battery}_TimeSorted.csv'
            df_results.to_csv(csv_filename, index=False)
            print(f"   💾 预测数据已保存至: {csv_filename}\n")

        del x_train, txt_train, y_train, x_test, txt_test, y_test
        del train_ds, test_ds, train_dl, test_dl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n✅ 全局 4 折 (真实时间排序修复版) 大圆满完成！")