import os
import argparse
import yaml


def _str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in ('yes', 'true', 't', '1', 'y'):
        return True
    if value in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def _float_list(value):
    if isinstance(value, list):
        return [float(v) for v in value]
    value = str(value).strip().strip('[]')
    if not value:
        return []
    return [float(v.strip()) for v in value.split(',') if v.strip()]


def create_parser():
    parser_config = argparse.ArgumentParser(description='NEST Config', add_help=False)
    parser_config.add_argument('-c', '--config', type=str, default='',
                               help='YAML config file specifying default arguments (default="")')

    parser = argparse.ArgumentParser(description='NEST Training', parents=[parser_config])

    parser.add_argument('--model', type=str, required=True, default='NEST',
                        help='model name; use NEST for the paper model')
    parser.add_argument('--distribute', action='store_true', default=False)
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset key')
    parser.add_argument('--root_path', type=str, default='../Data/dataset/',
                        help='root path of dataset files')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='dataset file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; \
                        M:multivariate predict multivariate, \
                        S:univariate predict univariate, \
                        MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='frequency for time feature encoding, \
                        options:[s:second, t:minute, h:hour, d:day, \
                        b:business day, w:week, m:month]; detailed values such as 15min or 3h are also supported')
    parser.add_argument('--detail_freq', type=str, default='h',
                        help='detailed frequency for time feature encoding')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/',
                        help='location of model checkpoints')
    parser.add_argument('--seq_len', type=int, default=96,
                        help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48,
                        help='decoder warm-up length')
    parser.add_argument('--pred_len', type=int, default=24, help='prediction sequence length')
    parser.add_argument('--ceof', type=float, default=0.5)

    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='model dimension')
    parser.add_argument('--n_heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--e_layers', type=int, default=2, help='number of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='number of decoder layers')
    parser.add_argument('--s_layers', type=str, default='3,2,1', help='number of stacked encoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='feed-forward dimension')
    parser.add_argument('--factor', type=int, default=5, help='attention factor')
    parser.add_argument('--padding', type=int, default=0, help='padding type')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use encoder distillation', default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='prediction head dropout')
    parser.add_argument('--attn', type=str, default='prob',
                        help='attention used in encoder, options:[prob, full]')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu',help='activation')
    parser.add_argument('--output_attention', action='store_true',
                        help='whether to output attention weights')
    parser.add_argument('--do_predict', action='store_true',
                        help='whether to predict unseen future values')
    parser.add_argument('--mix', action='store_false',
                        help='use mixed attention', default=True)
    parser.add_argument('--cols', type=str, nargs='+',
                        help='selected columns from the dataset file as input features')
    parser.add_argument('--num_workers', type=int, default=0, help='data loader workers')
    parser.add_argument('--itr', type=int, default=1, help='number of repeated runs')
    parser.add_argument('--train_epochs', type=int, default=6, help='training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='training batch size')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test',help='experiment description')
    parser.add_argument('--loss', type=str, default='mse',help='loss function')
    parser.add_argument('--lradj', type=str, default='type1',help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true',
                        help='use automatic mixed precision training', default=False)
    parser.add_argument('--inverse', action='store_true', help='inverse output transform',default=False)
    parser.add_argument('--use_gpu', type=_str2bool, default=True, help='use GPU')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id')
    parser.add_argument('--use_multi_gpu', action='store_true',
                        help='use multiple GPUs', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3',
                        help='device ids of multiple GPUs')
    parser.add_argument('--seed',type=int,default=42,help='seed')
    parser.add_argument('--do_train',action='store_true',default=True,help='run training before testing')
    parser.add_argument('--ckpt_path',type=str,default='',help='path of pretrained checkpoints')
    parser.add_argument('--longforecast', type=int, default=0, help='super long forecasting')
    parser.add_argument('--pre_process', type=str, nargs='*', default=[], help='pre-processing modules')
    parser.add_argument('--post_process', type=str, nargs='*', default=[], help='post-processing modules')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length for patch-based models')
    parser.add_argument('--stride', type=int, default=8, help='patch stride for patch-based models')
    parser.add_argument('--padding_patch', type=str, default='end', help='patch padding strategy')
    parser.add_argument('--individual', type=_str2bool, default=False, help='use individual prediction heads')
    parser.add_argument('--revin', type=_str2bool, default=True, help='use RevIN normalization')
    parser.add_argument('--affine', type=_str2bool, default=False, help='use affine parameters in RevIN')
    parser.add_argument('--subtract_last', type=_str2bool, default=False, help='subtract last value in RevIN')
    parser.add_argument('--decomposition', type=_str2bool, default=False, help='use series decomposition')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition kernel size')
    parser.add_argument('--pct_start', type=float, default=0.3, help='OneCycleLR pct_start')
    parser.add_argument('--test_flop', type=_str2bool, default=False, help='profile FLOPs during testing')
    parser.add_argument('--data_splitNum', type=int, default=4, help='number of discovered regimes')
    parser.add_argument('--train_sets', type=_float_list, default=[], help='manual train split ratios')
    parser.add_argument('--complete_mode', type=int, default=-1, help='resume NEST stage from completed mode')
    parser.add_argument('--stage1_checkpoint', type=str, default='', help='stage-1 checkpoint directory')
    parser.add_argument('--freq_factors', type=_float_list, default=[1.0, 0.5, 0.25], help='frequency scale factors')
    parser.add_argument('--freq_d_model', type=int, default=64, help='frequency expert hidden dimension')
    parser.add_argument('--freq_d_ff', type=int, default=128, help='frequency expert feed-forward dimension')
    parser.add_argument('--freq_n_heads', type=int, default=4, help='frequency expert attention heads')
    parser.add_argument('--freq_factor', type=int, default=5, help='frequency expert attention factor')
    parser.add_argument('--freq_dropout', type=float, default=0.05, help='frequency expert dropout')
    parser.add_argument('--freq_activation', type=str, default='gelu', help='frequency expert activation')
    parser.add_argument('--freq_top_k', type=int, default=1, help='top-k frequency experts per regime')
    parser.add_argument('--data_top_k', type=int, default=2, help='top-k regime-frequency experts in router stage')
    parser.add_argument('--shared_num', type=int, default=1, help='number of shared experts')
    parser.add_argument('--shared_top_k', type=int, default=1, help='top-k shared experts')
    parser.add_argument('--router_strategy', type=int, default=10, help='NEST router strategy')

    return parser_config, parser


def _check_cfgs_in_parser(cfgs: dict, parser: argparse.ArgumentParser):
    actions_dest = [action.dest for action in parser._actions]
    defaults_key = parser._defaults.keys()
    for k in cfgs.keys():
        if k not in actions_dest and k not in defaults_key:
            raise KeyError(f"{k} does not exist in ArgumentParser!")


def parse_args(args=None):
    parser_config, parser = create_parser()
    args_config, remaining = parser_config.parse_known_args(args)
    if args_config.config:
        with open(args_config.config, "r") as f:
            cfg = yaml.safe_load(f)

            parser.set_defaults(**cfg)
            parser.set_defaults(config=args_config.config)

    args = parser.parse_args(remaining)
    return args


def save_args(args: argparse.Namespace, filepath: str, rank: int = 0) -> None:
    assert isinstance(args, argparse.Namespace)
    assert filepath.endswith(".yaml")
    if rank != 0:
        return
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w") as f:
        yaml.safe_dump(args.__dict__, f)
