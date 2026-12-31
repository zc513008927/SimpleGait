
import os
import argparse
import torch
import torch.nn as nn
from modeling import models
from utils import config_loader, get_ddp_module, init_seeds, params_count, get_msg_mgr

parser = argparse.ArgumentParser(description='Main program for opengait.')
parser.add_argument('--local-rank', '--local_rank', type=int,
                    default=int(os.environ.get('LOCAL_RANK', '0')),
                    help="GPU index assigned by the distributed launcher")
parser.add_argument('--cfgs', type=str,
                    default='config/default.yaml', help="path of config file")
parser.add_argument('--phase', default='train',
                    choices=['train', 'test'], help="choose train or test phase")
parser.add_argument('--log_to_file', action='store_true',
                    help="log to file, default path is: output/<dataset>/<model>/<save_name>/<logs>/<Datetime>.txt")
parser.add_argument('--iter', default=0, help="iter to restore")
parser.add_argument('--train-batch-size', type=int, nargs=2, metavar=('P', 'K'),
                    help="Override the training sampler batch size (P identities, K sequences each)")


def initialization(cfgs, training):
    msg_mgr = get_msg_mgr()
    engine_cfg = cfgs['trainer_cfg'] if training else cfgs['evaluator_cfg']
    if isinstance(cfgs['data_cfg'], list):
        dataset_names = "_".join([d['dataset_name'] for d in cfgs['data_cfg']])
        output_path = os.path.join('output/', dataset_names,cfgs['model_cfg']['model'], engine_cfg['save_name'])
    else:
        output_path = os.path.join('output/', cfgs['data_cfg']['dataset_name'],cfgs['model_cfg']['model'], engine_cfg['save_name'])
    if training:
        msg_mgr.init_manager(output_path, opt.log_to_file, engine_cfg['log_iter'],
                             engine_cfg['restore_hint'] if isinstance(engine_cfg['restore_hint'], (int)) else 0)
    else:
        msg_mgr.init_logger(output_path, opt.log_to_file)

    msg_mgr.log_info(engine_cfg)

    seed = torch.distributed.get_rank()
    init_seeds(seed)


def run_model(cfgs, training):
    msg_mgr = get_msg_mgr()
    model_cfg = cfgs['model_cfg']
    msg_mgr.log_info(model_cfg)
    Model = getattr(models, model_cfg['model'])
    model = Model(cfgs, training)
    if training and cfgs['trainer_cfg']['sync_BN']:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if cfgs['trainer_cfg']['fix_BN']:
        model.fix_BN()
    model = get_ddp_module(model, cfgs['trainer_cfg']['find_unused_parameters'])
    msg_mgr.log_info(params_count(model))
    msg_mgr.log_info("Model Initialization Finished!")

    if training:
        Model.run_train(model)
    else:
        Model.run_test(model)


if __name__ == '__main__':
    opt = parser.parse_args()
    training = (opt.phase == 'train')
    if opt.train_batch_size is not None:
        if not training:
            parser.error("--train-batch-size requires --phase train")
        if min(opt.train_batch_size) < 2:
            parser.error("P and K must each be at least 2 for triplet training")

    visible_gpus = torch.cuda.device_count()
    if not 0 <= opt.local_rank < visible_gpus:
        raise RuntimeError(
            f"Local rank {opt.local_rank} requires a visible CUDA GPU, found {visible_gpus}."
        )
    torch.cuda.set_device(opt.local_rank)

    backend = 'gloo' if os.name == 'nt' else 'nccl'
    if os.name == 'nt':
        os.environ.setdefault('USE_LIBUV', '0')
    torch.distributed.init_process_group(backend, init_method='env://')
    try:
        world_size = torch.distributed.get_world_size()
        if world_size != visible_gpus:
            raise ValueError("Expect number of available GPUs({}) equals to the world size({}).".format(
                visible_gpus, world_size))
        cfgs = config_loader(opt.cfgs)
        if opt.train_batch_size is not None:
            identities, sequences_per_id = opt.train_batch_size
            if (identities * sequences_per_id) % world_size:
                parser.error("P * K must be divisible by the number of training processes")
            cfgs['trainer_cfg']['sampler']['batch_size'] = opt.train_batch_size
        if opt.iter != 0:
            cfgs['evaluator_cfg']['restore_hint'] = int(opt.iter)
            cfgs['trainer_cfg']['restore_hint'] = int(opt.iter)

        initialization(cfgs, training)
        run_model(cfgs, training)
    finally:
        torch.distributed.destroy_process_group()
