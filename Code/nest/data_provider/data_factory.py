import torch
from torch.utils.data import DataLoader, Subset

from .data_loader import Dataset_Pred, Dataset_kmeans


data_dict = {
    'Kmeans': Dataset_kmeans,
}


def random_subset(dataset, pct, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    idx = torch.randperm(len(dataset), generator=generator)
    return Subset(dataset, idx[:int(len(dataset) * pct)].long().numpy())


def data_provider_distribute(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    data_split_num = args.data_splitNum
    train_sets = args.train_sets

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        Data = Dataset_Pred
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    data_sets = []
    data_loaders = []
    if flag == 'train':
        modes = list(range(data_split_num)) + [-1]
    else:
        modes = [-1]

    for mode in modes:
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            mode=mode,
            train_sets=train_sets,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            data_splitNum=args.data_splitNum,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )
        data_sets.append(data_set)
        data_loaders.append(data_loader)

    return data_sets, data_loaders
