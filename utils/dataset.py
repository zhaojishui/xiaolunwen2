import pickle
import numpy as np
import random
import torch
from torch.utils.data import Dataset, DataLoader

__all__ = ['MMDataLoader']


class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.train_mode = args['train_mode']
        self.datasetName = args['dataset_name']
        self.dataPath = args['featurePath']
        self.missing_rate_eval_test = args['missing_rate_eval_test']
        self.missing_seed = args['missing_seed']

        DATA_MAP = {
            'mosi': self.__init_mosi,
            'mosei': self.__init_mosei,
            'sims': self.__init_sims,
        }
        DATA_MAP[self.datasetName]()

    def __init_mosi(self):
        with open(self.dataPath, 'rb') as f:
            data = pickle.load(f)

        self.data = data

        self.text = data[self.mode]['text_bert'].astype(np.float32)
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)

        self.rawText = data[self.mode]['raw_text']
        self.ids = data[self.mode]['id']
        self.labels = {
            'M': data[self.mode][self.train_mode + '_labels'].astype(np.float32),  # M指回归标签。
            'missing_rate_l': np.zeros_like(data[self.mode][self.train_mode + '_labels']).astype(np.float32),
            'missing_rate_a': np.zeros_like(data[self.mode][self.train_mode + '_labels']).astype(np.float32),
            'missing_rate_v': np.zeros_like(data[self.mode][self.train_mode + '_labels']).astype(np.float32),
        }

        if self.datasetName == 'sims':
            for m in "TAV":
                self.labels[m] = data[self.mode][self.train_mode + '_labels_' + m]

        self.audio_lengths = data[self.mode]['audio_lengths']
        self.vision_lengths = data[self.mode]['vision_lengths']
        self.audio[self.audio == -np.inf] = 0

        if self.mode == 'train':
            missing_rate = [np.random.uniform(size=(len(data[self.mode][self.train_mode + '_labels']), 1)) for i in
                            range(3)]

            for i in range(3):
                sample_idx = random.sample([i for i in range(len(missing_rate[i]))], int(len(missing_rate[i]) / 2))
                missing_rate[i][sample_idx] = 0#这一步的操作表明每个样本一半的数据都置0。表示哪些地方没有缺失，置0的才表示没有缺失。

            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]

        else:
            missing_rate = [self.missing_rate_eval_test * np.ones((len(data[self.mode][self.train_mode + '_labels']), 1)) for i in range(3)]#用于评估和测试
            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]#这里missing_rate本身是一个列表。

        self.text_m, self.text_length, self.text_mask, self.text_missing_mask = self.generate_m(self.text[:, 0, :],#text[:, 0, :]表示input-ids，text[:, 1, :]表示attention_mask！！！！
                                                                                                self.text[:, 1, :],#text[:, 1, :]表示attention_mask，如果是mosi，形状是（1284，50），和text的第一，第三维度相同。
                                                                                                None,
                                                                                                missing_rate[0],
                                                                                                self.missing_seed,
                                                                                                mode='text')
        Input_ids_m = np.expand_dims(self.text_m, 1)
        Input_mask = np.expand_dims(self.text_mask, 1)
        Segment_ids = np.expand_dims(self.text[:, 2, :], 1)
        self.text_m = np.concatenate((Input_ids_m, Input_mask, Segment_ids), axis=1)#这段代码就是重新拼接好text，后续再送入bert模型中去编码。

        self.audio_m, self.audio_length, self.audio_mask, self.audio_missing_mask = self.generate_m(self.audio, None,
                                                                                                    self.audio_lengths,
                                                                                                    missing_rate[1],
                                                                                                    self.missing_seed,
                                                                                                    mode='audio')
        self.vision_m, self.vision_length, self.vision_mask, self.vision_missing_mask = self.generate_m(self.vision,
                                                                                                        None,
                                                                                                        self.vision_lengths,
                                                                                                        missing_rate[2],
                                                                                                        self.missing_seed,
                                                                                                        mode='vision')

    def __init_mosei(self):
        return self.__init_mosi()

    def __init_sims(self):
        return self.__init_mosi()

    def generate_m(self, modality, input_mask, input_len, missing_rate, missing_seed, mode='text'):

        if mode == 'text':
            input_len = np.argmin(input_mask, axis=1)  # 这里获取text的有效长度，input_len是一个数组，里面存储着第一个样本的长度，第二个样本的长度，第三个样本的长度等等
        elif mode == 'audio' or mode == 'vision':
            input_mask = np.array([np.array([1] * length + [0] * (modality.shape[1] - length)) for length in input_len])#以一个为例，效果类似11110000，表示audio和vision的哪些部分是有效的，哪些是填充的。
        np.random.seed(missing_seed)
        missing_mask = (np.random.uniform(size=input_mask.shape) > missing_rate.repeat(input_mask.shape[1],1)) * input_mask  # 比大小获得bool矩阵。true变成1，false变成0，因此missing_mask是一个由1，0组成的矩阵。
        # input_mask.shape[1]是重复的次数，1是维度，表明 missing_rate要在哪个维度上重复。1)).上面的这一行代码是在构建缺失掩码，表明哪些地方缺失率太高就不关注了。哪些地方虽然有缺失，但是mask是1，仍然可以关注。
        assert missing_mask.shape == input_mask.shape#这么做就是后续text还要送入bert模型去处理。如果只是简单的把text的某些维度的值置0，attention-mask没有修改，那它怎么能送入bert模型进行处理呢？

        if mode == 'text':
            # CLS SEG Token unchanged.
            for i, instance in enumerate(missing_mask):
                instance[0] = instance[input_len[i] - 1] = 1  # 这是把1赋值给两个变量，即 instance[0]，instance[input_len[i] - 1]，每执行一次for循环，就会改变一个样本，一直到最后一个样本。input_len[i]表示第i个样本序列的长度。
                modality_m = missing_mask * modality + (100 * np.ones_like(modality)) * (input_mask - missing_mask)  # UNK token: 100.input_mask也就是attention_mask，它的1的个数要多余missing_mask，padding的部分两者都是0，input_mask中部分1变成0就成为了missing_mask。
        elif mode == 'audio' or mode == 'vision':#missing_mask * modality使得缺失的地方变成0，没有缺失的地方还是原来的数字。加上(100 * np.ones_like(modality)) * (input_mask - missing_mask) 就使得缺失的地方变成100了。
                modality_m = missing_mask.reshape(modality.shape[0], modality.shape[1], 1) * modality  # 某一帧被mask → 整个709维/33维全部变0，按时间步（帧）进行mask
                #如果不resahpe，那么就无法和modality做广播，也就无法做乘法。
        return modality_m, input_len, input_mask, missing_mask#input_len表示三种模态的有效长度，input_mask效果类似1111000，表示哪些部分是有效的，哪些部分是填充的。missing_mask是模态经过缺失处理后哪些部分是1，表示仍然可以关注，哪些部分是0，就不再关注了。

    def __len__(self):
        return len(self.labels['M'])

    def __getitem__(self, index):
        if (self.mode == 'train') and (index == 0):
            # missing_rate = [np.random.uniform(0, 0.5, size=(len(self.data[self.mode][self.train_mode+'_labels']), 1)) for i in range(3)]
            missing_rate = [np.random.uniform(size=(len(self.data[self.mode][self.train_mode + '_labels']), 1)) for i in
                            range(3)]

            for i in range(3):
                sample_idx = random.sample([i for i in range(len(missing_rate[i]))], int(len(missing_rate[i]) / 2))
                missing_rate[i][sample_idx] = 0

            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]

            self.text_m, self.text_length, self.text_mask, self.text_missing_mask = self.generate_m(self.text[:, 0, :],
                                                                                                    self.text[:, 1, :],
                                                                                                    None,
                                                                                                    missing_rate[0],
                                                                                                    self.missing_seed,
                                                                                                    mode='text')
            Input_ids_m = np.expand_dims(self.text_m, 1)
            Input_mask = np.expand_dims(self.text_mask, 1)
            Segment_ids = np.expand_dims(self.text[:, 2, :], 1)
            self.text_m = np.concatenate((Input_ids_m, Input_mask, Segment_ids), axis=1)

            self.audio_m, self.audio_length, self.audio_mask, self.audio_missing_mask = self.generate_m(self.audio,
                                                                                                        None,
                                                                                                        self.audio_lengths,
                                                                                                        missing_rate[1],
                                                                                                        self.missing_seed,
                                                                                                        mode='audio')
            self.vision_m, self.vision_length, self.vision_mask, self.vision_missing_mask = self.generate_m(self.vision,
                                                                                                            None,
                                                                                                            self.vision_lengths,
                                                                                                            missing_rate[
                                                                                                                2],
                                                                                                            self.missing_seed,
                                                                                                            mode='vision')

        sample = {
            'text': torch.Tensor(self.text[index]),
            'text_m': torch.Tensor(self.text_m[index]),
            'text_missing_mask': torch.Tensor(self.text_missing_mask[index]),  # ADD THIS
            'audio': torch.Tensor(self.audio[index]),
            'audio_m': torch.Tensor(self.audio_m[index]),
            'audio_missing_mask': torch.Tensor(self.audio_missing_mask[index]),  # ADD THIS
            'vision': torch.Tensor(self.vision[index]),
            'vision_m': torch.Tensor(self.vision_m[index]),
            'vision_missing_mask': torch.Tensor(self.vision_missing_mask[index]),  # ADD THIS
            'index': index,
            'id': self.ids[index],
            'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()}
        }
        # 每次取值v时，取出来的是一个列表，因此用v[index]选取某个对应的值，

        return sample


def MMDataLoader(args, num_workers):
    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test')
    }

    dataLoader = {
        ds: DataLoader(datasets[ds],
                       batch_size=args['batch_size'],
                       num_workers=args['num_workers'],
                       shuffle=True)  # 每轮epoch都会打乱顺序。
        for ds in datasets.keys()
    }

    return dataLoader


def MMDataEvaluationLoader(args):
    datasets = MMDataset(args, mode='test')

    dataLoader = DataLoader(datasets,
                            batch_size=args['batch_size'],
                            num_workers=args['num_workers'],
                            shuffle=False)

    return dataLoader