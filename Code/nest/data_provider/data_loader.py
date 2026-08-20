import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from ..utils.timefeatures import time_features
from ..utils.tools import KmeansDataClassifier
from .data_config import data_ETT_split, data_split, data_testRolling, data_testStamp, data_valiStamp


train_ratio, test_ratio = data_split
testStamp = data_testStamp
valiStamp = data_valiStamp
ETT_Split = data_ETT_split


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 seasonal_patterns=None, input_testStamp=None, input_testRolling=True):
        print("Generating a Dataset")
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.data_testRolling = data_testRolling
        if not input_testRolling:
            self.data_testRolling = input_testRolling
        if self.set_type == 2 and not self.data_testRolling:
            self.rolling = False
        else:
            self.rolling = True

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.train_ratio = train_ratio
        self.test_ratio = test_ratio
        self.testStamp = testStamp
        self.valiStamp = valiStamp
        if input_testStamp is not None:
            self.testStamp = input_testStamp

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        dates = pd.to_datetime(df_raw['date'])

        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]

        num_train = int(len(df_raw) * self.train_ratio)
        num_test = int(len(df_raw) * self.test_ratio)
        num_vali = len(df_raw) - num_train - num_test
        if self.testStamp is not None:
            self.testStamp = pd.to_datetime(self.testStamp)
            num_test = (dates > self.testStamp).sum()
            num_train = int((len(df_raw) - num_test) * self.train_ratio)
            num_vali = int((len(df_raw) - num_test) * self.test_ratio)

            if self.valiStamp is not None:
                self.valiStamp = pd.to_datetime(self.valiStamp)
                num_vali = ((dates > self.valiStamp) & (dates <= self.testStamp)).sum()
                num_train = len(df_raw) - num_test - num_vali

        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        if self.rolling:
            s_begin = index
        else:
            s_begin = index * self.pred_len
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        if self.rolling:
            return len(self.data_x) - self.seq_len - self.pred_len + 1
        return (len(self.data_x) - self.seq_len - self.pred_len) // self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['pred']
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_kmeans(Dataset):
    sub_datasets = None

    def __init__(self, root_path, flag='train', mode=-1, train_sets=None, size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 seasonal_patterns=None, input_testStamp=None, input_testRolling=True,
                 data_splitNum=4, norm_method="minmax", entropy="svden"):
        self.scale = scale
        self.base_data_set = Dataset_Custom(
            root_path=root_path,
            flag=flag,
            size=size,
            features=features,
            data_path=data_path,
            target=target,
            scale=scale,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=seasonal_patterns,
            input_testStamp=input_testStamp,
            input_testRolling=input_testRolling,
        )

        self.base_data_label = Dataset_Custom(
            root_path=root_path,
            flag=flag,
            size=size,
            features=features,
            data_path=data_path,
            target=target,
            scale=False,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=seasonal_patterns,
            input_testStamp=input_testStamp,
            input_testRolling=input_testRolling,
        )

        seq_len, label_len, pred_len = size
        data_name = data_path.replace(".csv", "")
        self.classifier = KmeansDataClassifier(
            K=data_splitNum,
            norm_method=norm_method,
            entropy=entropy,
            des=f"{data_name}_{seq_len}_{pred_len}",
        )

        self.flag = flag
        if self.flag == "train":
            self.mode = mode
        else:
            self.mode = -1

        self.data_splitNum = data_splitNum
        if Dataset_kmeans.sub_datasets is None:
            self._generate_subsets()
        self.distribute_data()

    def _generate_subsets(self):
        label_set = self.base_data_label
        classifier_input = []
        total_num = len(label_set)
        for i in range(total_num):
            seq_x, seq_y, seq_x_mark, seq_y_mark = label_set[i]
            seq_extract = np.concatenate([seq_x, seq_y], axis=0)
            classifier_input.append(seq_extract)

        classifier_input = np.array(classifier_input)
        classifier_label = self.classifier.trainset_classify(classifier_input)
        sub_datasets = {i: [] for i in range(self.data_splitNum)}
        train_set = self.base_data_set

        for i in range(total_num):
            seq_x, seq_y, seq_x_mark, seq_y_mark = train_set[i]
            cluster_label = classifier_label[i]
            sub_datasets[cluster_label].append((seq_x, seq_y, seq_x_mark, seq_y_mark))

        for cluster, samples in sub_datasets.items():
            print(f"data_cluster {cluster}: {len(samples)} samples")

        Dataset_kmeans.sub_datasets = sub_datasets

    def distribute_data(self):
        if self.mode == -1:
            self.dataset = self.base_data_set
        else:
            sub_datasets = Dataset_kmeans.sub_datasets
            self.dataset = sub_datasets[self.mode]

    def __getitem__(self, index):
        seq_x, seq_y, seq_x_mark, seq_y_mark = self.dataset[index]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.dataset)

    def inverse_transform(self, data):
        return self.base_data_set.inverse_transform(data)
