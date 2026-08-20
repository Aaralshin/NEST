import os
from config import parse_args
from nest.model_factory import create_model


def train(args):
    exp = create_model(model_name=args.model, data_name=args.data, pretrained=not args.do_train, checkpoint_path=args.ckpt_path, **vars(args))
    if args.do_train or args.ckpt_path == '':
        os.makedirs("./checkpoints/train_ckpt", exist_ok=True)
        for i in range(args.itr):
            exp.train(i)
            exp.test(i)
    else:
        exp.test(0)


if __name__ == "__main__":
    my_args = parse_args()
    train(my_args)
