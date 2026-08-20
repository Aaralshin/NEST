import argparse
import yaml
import torch
import random
import numpy as np
from .data_provider.data_config import data_collection
from .exps.exp_TSF_MoE import Exp_TSF_MoE

model_entrypoints = {
    'NEST': Exp_TSF_MoE,
}

Training_Models = ['NEST']


class NESTModel():
    def __init__(self, exp, args):
        self.exp = exp

        self.args = args
        self.setting = "Setting not set"
        if self.args.model in Training_Models:

            self.setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
                self.args.model, self.args.data_name, self.args.features,
                self.args.seq_len, self.args.label_len, self.args.pred_len,
                self.args.d_model, self.args.n_heads, self.args.e_layers, self.args.d_layers, self.args.d_ff,
                self.args.attn, self.args.factor,
                self.args.embed, self.args.distil, self.args.mix, self.args.des, 0)

    def train(self, itr=0):
        if self.args.model in Training_Models:
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(self.setting))
            self.setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
                self.args.model, self.args.data_name, self.args.features,
                self.args.seq_len, self.args.label_len, self.args.pred_len,
                self.args.d_model, self.args.n_heads, self.args.e_layers, self.args.d_layers, self.args.d_ff,
                self.args.attn, self.args.factor,
                self.args.embed, self.args.distil, self.args.mix, self.args.des, itr)
            self.exp.train(self.setting)

    def test(self, itr=0):
        if self.args.model in Training_Models:
            print('>>>>>>>start testing : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(self.setting))
            self.setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
                self.args.model, self.args.data_name, self.args.features,
                self.args.seq_len, self.args.label_len, self.args.pred_len,
                self.args.d_model, self.args.n_heads, self.args.e_layers, self.args.d_layers, self.args.d_ff,
                self.args.attn, self.args.factor,
                self.args.embed, self.args.distil, self.args.mix, self.args.des, itr)
            self.exp.test(self.setting)


    def load(self):
        if self.args.ckpt_path:
            print('>>>Loading from : {}>>'.format(self.args.ckpt_path))
            self.exp.model.load_state_dict(torch.load(self.args.ckpt_path))
            print('>>>>>>>Load Succeed!>>>>>>>>>>>>>>>>>>>>>>>>>>')
        else:
            raise RuntimeError('Need ckpt_path but get None')


def is_model(model_name):
    return model_name in model_entrypoints.keys()


def create_model(
        model_name: str,
        data_name: str,
        pretrained: bool = False,
        checkpoint_path: str = '',
        config_file: str = '',
        **kwargs,
):
    if checkpoint_path == "" and pretrained:
        raise ValueError("checkpoint_path is mutually exclusive with pretrained")

    args = argparse.Namespace(
        model_name=model_name,
        data_name=data_name,
        pretrained=pretrained,
        checkpoint_path=checkpoint_path,
        config_file=config_file,
        **kwargs
    )
    if args.config_file:
        with open(config_file, 'r') as f:
            config_data = yaml.safe_load(f)
            args.__dict__.update(config_data)
    if hasattr(args, 'model'):
        args.model = model_name
    if hasattr(args, 'data'):
        args.data = data_name
    data_parser = data_collection
    if hasattr(args, 'data') and args.data in data_parser.keys():
        data_info = data_parser[args.data]
        args.data = data_info['dataset']
        if hasattr(args, 'data_path') and hasattr(args, 'target'):
            args.data_path = data_info['data_provider']
            args.target = data_info['T']
        if hasattr(args, 'enc_in') and hasattr(args, 'dec_in') and hasattr(args, 'c_out') and hasattr(args, 'features'):
            args.enc_in, args.dec_in, args.c_out = data_info[args.features]
    print('Args in experiment:')
    print(args)

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
    if hasattr(args, "seed"):
        fix_seed= args.seed
        random.seed(fix_seed)
        torch.manual_seed(fix_seed)
        np.random.seed(fix_seed)

    if not is_model(args.model_name):
        raise RuntimeError(f'Unknown model {args.model_name}, options:{model_entrypoints.keys()}')

    exp = model_entrypoints[args.model_name](args)
    Exp = NESTModel(exp, args)

    if args.pretrained == True and args.checkpoint_path != '':
        Exp.load()

    return Exp
