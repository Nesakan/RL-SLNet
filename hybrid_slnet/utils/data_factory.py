import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class TimeSeriesMissingDataset(Dataset):
    """
    Dataset loader for Long-Term Time Series Forecasting with Missing Values.
    Supports super-long input history, configurable missing ratios, and missing masks.
    """
    def __init__(self, root_path, data_path='ETTh1.csv', flag='train',
                 basic_input=336, pred_len=720, missing_ratio=0.0,
                 missing_type='random', buffer_len=2688):
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.flag = flag

        self.root_path = root_path
        self.data_path = data_path
        self.basic_input = basic_input
        self.pred_len = pred_len
        self.missing_ratio = missing_ratio
        self.missing_type = missing_type
        self.buffer_len = buffer_len

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        full_path = os.path.join(self.root_path, self.data_path)
        if not os.path.exists(full_path):
            fallback_path = os.path.join('./data/ETT/', self.data_path)
            if os.path.exists(fallback_path):
                full_path = fallback_path
            else:
                raise FileNotFoundError(f"Data file not found at: {full_path}")

        df_raw = pd.read_csv(full_path)

        cols = list(df_raw.columns)
        if 'date' in cols:
            cols.remove('date')
            df_data = df_raw[cols]
        elif 'date_time' in cols:
            cols.remove('date_time')
            df_data = df_raw[cols]
        else:
            df_data = df_raw

        self.var_names = list(df_data.columns)
        self.num_variables = len(self.var_names)
        df_value = df_data.values

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test

        border1s = [0, num_train, len(df_raw) - num_test]
        border2s = [num_train, num_train + num_vali, len(df_raw)]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # Standardize based solely on training split
        train_data = df_value[border1s[0]:border2s[0]]
        self.scaler.fit(train_data)
        data = self.scaler.transform(df_value)

        self.data_x = data[border1:border2]
        self.data_train = data[border1s[0]:border2s[0]]
        self.data_train_val = data[border1s[0]:border2s[1]]

    def __getitem__(self, index):
        # Construct SLIS (Super-Long Input Sequence)
        r_end = index + self.basic_input + self.pred_len
        if self.set_type == 0:
            if r_end < self.buffer_len + self.pred_len:
                seq_x = self.data_x[:r_end]
                seq_x_pad = np.zeros([self.buffer_len + self.pred_len - seq_x.shape[0], seq_x.shape[1]])
                seq_x = np.concatenate([seq_x_pad, seq_x], axis=0)
            else:
                seq_x = self.data_x[r_end - self.buffer_len - self.pred_len:r_end]
        elif self.set_type == 1:
            r_end = index + self.pred_len
            seq_x_0 = self.data_train
            seq_x_1 = self.data_x[:r_end]
            seq_x = np.concatenate([seq_x_0, seq_x_1], axis=0)[-self.buffer_len - self.pred_len:]
        elif self.set_type == 2:
            r_end = index + self.pred_len
            seq_x_0 = self.data_train_val
            seq_x_1 = self.data_x[:r_end]
            seq_x = np.concatenate([seq_x_0, seq_x_1], axis=0)[-self.buffer_len - self.pred_len:]

        # Separate historical input and future horizon
        input_history = seq_x[:-self.pred_len, :].copy()
        future_ground_truth = seq_x[-self.pred_len:, :].copy()

        L_in, V = input_history.shape
        missing_mask = np.ones_like(input_history)  # 1 = observed, 0 = missing

        if self.missing_ratio > 0:
            curr_ratio = self.missing_ratio
            if self.set_type == 0:
                # Stochastic ratio during training to enhance model generalization
                curr_ratio = np.random.uniform(0.0, self.missing_ratio)

            if self.missing_type == 'burst':
                # Continuous segment dropouts (burst missing)
                burst_len = max(int(L_in * curr_ratio * 0.5), 1)
                num_bursts = int(curr_ratio * L_in / burst_len) + 1
                for _ in range(num_bursts):
                    st = np.random.randint(0, max(1, L_in - burst_len))
                    input_history[st:st + burst_len, :] = 0.0
                    missing_mask[st:st + burst_len, :] = 0.0
            else:
                # Bernoulli random missing
                rnd = np.random.random((L_in, V))
                missing_mask = (rnd >= curr_ratio).astype(np.float32)
                input_history = input_history * missing_mask

        full_seq = np.concatenate([input_history, future_ground_truth], axis=0)

        return {
            'seq_full': torch.tensor(full_seq, dtype=torch.float32),
            'input_x': torch.tensor(input_history, dtype=torch.float32),
            'ground_truth': torch.tensor(future_ground_truth, dtype=torch.float32),
            'mask_x': torch.tensor(missing_mask, dtype=torch.float32)
        }

    def __len__(self):
        if self.set_type == 0:
            return max(1, len(self.data_x) - self.basic_input - self.pred_len + 1)
        else:
            return max(1, len(self.data_x) - self.pred_len + 1)


def get_data_loader(root_path, data_path, flag='train', batch_size=4,
                    basic_input=336, pred_len=720, missing_ratio=0.0,
                    missing_type='random', buffer_len=2688, num_workers=0):
    dataset = TimeSeriesMissingDataset(
        root_path=root_path,
        data_path=data_path,
        flag=flag,
        basic_input=basic_input,
        pred_len=pred_len,
        missing_ratio=missing_ratio,
        missing_type=missing_type,
        buffer_len=buffer_len
    )

    shuffle = (flag == 'train')
    drop_last = (flag == 'train')

    loader = DataLoader(
        dataset,
        batch_size=batch_size if flag == 'train' else 1,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last
    )

    return dataset, loader
