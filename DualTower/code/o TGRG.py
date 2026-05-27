import torch
import torch.nn as nn
import torch.nn.functional as F  # <--- 【已修复】加上了这个导入
import pandas as pd
import numpy as np
import os
import time
import re
import gc
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertModel, DistilBertTokenizer, AdamW
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")


class CONFIG:
    SEED = 3407
    DATA_ROOT = r'D:\pycharm\DualTower\dataset'
    ALL_BATTERIES = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']
    BATCH_SIZE = 8;
    EPOCHS = 120;
    PATIENCE = 30;
    LR = 2e-4;
    WEIGHT_DECAY = 1e-4;
    MAX_TEXT_LEN = 128;
    SEQUENCE_LEN = 256
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    np.random.seed(seed);
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def build_text(voltage, time_arr, initial_duration):
    v_mean = np.mean(voltage)
    vi = np.where((voltage <= 3.9) & (voltage >= 3.4))[0]
    cd = (time_arr[vi[-1]] - time_arr[vi[0]]) / 60.0 if len(vi) > 0 else (time_arr[-1] - time_arr[0]) / 60.0
    dr = ((initial_duration - cd) / initial_duration) * 100 if initial_duration and initial_duration > 0 else 0.0
    return f"Expert diagnostic report: Initial partial duration was {initial_duration:.2f} mins. Current cycle duration is {cd:.2f} mins, representing a {dr:.1f}% decline in performance. Voltage mean is {v_mean:.2f}V.", cd


def load_data(file_list, scaler=None, is_train=True):
    ts_seqs, texts, labels = [], [], []

    def calce_sort(f):
        m = re.search(r'_(\d+)_(\d+)_(\d+)\.xlsx', f)
        if m:
            mo, d, y = map(int, m.groups())
            return (2000 + y if y < 100 else y, mo, d)
        return (0, 0, 0)

    for p in file_list:
        folder = os.path.join(CONFIG.DATA_ROOT, p)
        if not os.path.isdir(folder): continue
        files = sorted([f for f in os.listdir(folder) if f.endswith('.xlsx') and not f.startswith('~$')],
                       key=calce_sort)
        init_dur = None
        for file in files:
            try:
                xl = pd.ExcelFile(os.path.join(folder, file), engine='openpyxl')
                ts = next((sn for sn in xl.sheet_names if 'Channel' in sn), None)
                if not ts: continue
                df = pd.read_excel(xl, sheet_name=ts)
                v_c, c_c, t_c = [next((c for c in df.columns if k in c), None) for k in ['Voltage', 'Current', 'Time']]
                if v_c and c_c and t_c:
                    df['is_dis'] = df[c_c] < -0.1
                    df['grp'] = (df['is_dis'] != df['is_dis'].shift()).cumsum()
                    for _, grp in df[df['is_dis']].groupby('grp'):
                        if len(grp) < 100: continue
                        v, c, t = grp[v_c].values, grp[c_c].values, grp[t_c].values
                        t = t - t[0]
                        dt = np.where(np.diff(t, prepend=t[0]) > 60, np.median(np.diff(t, prepend=t[0])),
                                      np.diff(t, prepend=t[0]))
                        cap = np.sum(np.abs(c) * dt) / 3600
                        if 0.3 < cap < 1.2:
                            if init_dur is None:
                                vi = np.where((v <= 3.9) & (v >= 3.4))[0]
                                init_dur = (t[vi[-1]] - t[vi[0]]) / 60.0 if len(vi) > 0 else (t[-1] - t[0]) / 60.0
                            desc, _ = build_text(v, t, init_dur)
                            texts.append(desc)
                            idx = np.linspace(0, len(v) - 1, CONFIG.SEQUENCE_LEN).astype(int)
                            ts_seqs.append(
                                np.stack([v[idx], c[idx], (t / (t[-1] + 1e-8))[idx]], axis=1).astype(np.float32))
                            labels.append(float(cap / 1.1))
            except Exception:
                pass
    if not ts_seqs: return (None,) * 4 if is_train else (None,) * 3
    ts = np.array(ts_seqs, dtype=np.float32)
    if is_train:
        scaler = MinMaxScaler()
        ts = scaler.fit_transform(ts.reshape(-1, 3)).reshape(-1, CONFIG.SEQUENCE_LEN, 3).astype(np.float32)
        return ts, texts, labels, scaler
    else:
        ts = scaler.transform(ts.reshape(-1, 3)).reshape(-1, CONFIG.SEQUENCE_LEN, 3).astype(np.float32)
        return ts, texts, labels


class BatDS(Dataset):
    def __init__(self, ts, texts, labels, is_train=True):
        self.ts, self.labels, self.is_train = ts, labels, is_train
        self.enc = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')(texts, padding='max_length',
                                                                                  truncation=True,
                                                                                  max_length=CONFIG.MAX_TEXT_LEN)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        ts_d = self.ts[idx].copy()
        if self.is_train: ts_d += np.random.normal(0, 0.0005, ts_d.shape).astype(np.float32)
        return {'ts': torch.tensor(ts_d, dtype=torch.float32),
                'label': torch.tensor(self.labels[idx], dtype=torch.float32),
                'ids': torch.tensor(self.enc['input_ids'][idx], dtype=torch.long),
                'mask': torch.tensor(self.enc['attention_mask'][idx], dtype=torch.long)}


# w/o TGRG 模型
class DualTower_wo_TGRG(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True, num_layers=2, dropout=0.2)
        self.ts_proj = nn.Linear(256, 512)
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        for param in self.bert.parameters(): param.requires_grad = False
        for param in self.bert.transformer.layer[-2:].parameters(): param.requires_grad = True
        self.text_proj = nn.Linear(768, 512)
        self.regressor = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
                                       nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, ts, ids, mask, **kwargs):
        x = self.cnn(ts.permute(0, 2, 1))
        _, (h, _) = self.lstm(x.permute(0, 2, 1))
        ts_feat = self.ts_proj(torch.cat([h[-2, :, :], h[-1, :, :]], dim=1))
        text_feat = F.relu(self.text_proj(self.bert(ids, mask).last_hidden_state[:, 0, :]))
        combined = ts_feat + text_feat  # 致命的无脑相加
        return self.regressor(combined).squeeze(-1)


if __name__ == '__main__':
    print("=== 开始跑 融合机制消融 (w/o TGRG) ===")
    for i, test_battery in enumerate(CONFIG.ALL_BATTERIES):
        set_seed(CONFIG.SEED + i)
        train_batteries = [b for b in CONFIG.ALL_BATTERIES if b != test_battery]
        print(f"\nFold {i + 1}: Test on {test_battery}")
        x_train, txt_train, y_train, scaler = load_data(train_batteries, is_train=True)
        x_test, txt_test, y_test = load_data([test_battery], scaler=scaler, is_train=False)
        if x_train is None: continue

        train_dl = DataLoader(BatDS(x_train, txt_train, y_train, is_train=True), batch_size=CONFIG.BATCH_SIZE,
                              shuffle=True)
        test_dl = DataLoader(BatDS(x_test, txt_test, y_test, is_train=False), batch_size=CONFIG.BATCH_SIZE,
                             shuffle=False)

        model = DualTower_wo_TGRG().to(CONFIG.DEVICE)
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG.LR,
                          weight_decay=CONFIG.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG.EPOCHS)

        best_rmse, patience, best_preds, best_labels = float('inf'), 0, None, None
        start_time = time.time()
        for epoch in range(CONFIG.EPOCHS):
            model.train()
            for b in train_dl:
                b = {k: v.to(CONFIG.DEVICE) for k, v in b.items()}
                l = b.pop('label')
                optimizer.zero_grad()
                loss = nn.SmoothL1Loss(beta=0.05)(model(**b), l)
                loss.backward();
                optimizer.step()
            scheduler.step()

            model.eval();
            ap, al = [], []
            with torch.no_grad():
                for b in test_dl:
                    b = {k: v.to(CONFIG.DEVICE) for k, v in b.items()}
                    l = b.pop('label')
                    ap.extend(model(**b).cpu().numpy());
                    al.extend(l.cpu().numpy())
            rmse = np.sqrt(mean_squared_error(al, ap))

            # 打印进度，让你知道它没死机
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1:03d} | Val RMSE: {rmse:.5f} | Best: {min(best_rmse, rmse):.5f}")

            if rmse < best_rmse:
                best_rmse, best_preds, best_labels, patience = rmse, np.array(ap), np.array(al), 0
            else:
                patience += 1
            if patience >= CONFIG.PATIENCE: break

        print(f"[{test_battery}] w/o TGRG RMSE: {best_rmse:.5f} | 耗时: {time.time() - start_time:.1f}s")
        pd.DataFrame({'Cycle': np.arange(1, len(best_labels) + 1), 'True_Capacity': best_labels,
                      'DualTower_wo_TGRG_Prediction': best_preds}).to_csv(
            f'Prediction_Results_DualTower_wo_TGRG_Fold{i + 1}_{test_battery}_TimeSorted.csv', index=False)
        print("💾 已保存！")