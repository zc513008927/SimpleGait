"""Launch selected OpenGait experiments from the repository root."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
FILES = {p.stem.split('_')[0]: p for p in sorted((ROOT/'configs/tpami').glob('Q3_sm_d256_g1.yaml'))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=['train','test'])
    ap.add_argument('ids', nargs='+', choices=sorted(FILES))
    ap.add_argument('--gpus', type=int, default=2, help="Number of processes on this node")
    ap.add_argument('--readout', nargs='+', choices=['1','2','3','4','12','34','123','124','1234'], default=['1234'])
    ap.add_argument('--tag', default='', help='Checkpoint suffix for independent runs, e.g. run2')
    ap.add_argument('--root', help='Override dataset_root for this run')
    ap.add_argument('--sil-index', type=int, choices=[0,1])
    ap.add_argument('--iteration', type=int, default=50000, help='Checkpoint step for test')
    ap.add_argument('--dry-run', action='store_true', help='Validate configs without launching')
    args = ap.parse_args()
    if args.gpus < 1 or args.iteration <= 0:
        ap.error('gpus and iteration must be positive')
    if args.phase == 'train' and (args.readout != ['1234'] or args.iteration != 50000):
        ap.error('Use --readout and --iteration with test only')
    if args.tag and not args.tag.replace('_','').isalnum():
        ap.error('Use letters, numbers, underscores in --tag')
    if not args.dry_run and not (ROOT/'opengait/main.py').is_file():
        ap.error('Place the package at the OpenGait root next to opengait/main.py')
    with tempfile.TemporaryDirectory(prefix='quad_',dir=ROOT) as tmp:
        for key in args.ids:
            cfg=yaml.safe_load(FILES[key].read_text(encoding='utf-8'))
            m=cfg['model_cfg']
            if args.phase == "train" and 64 % args.gpus:
                ap.error("The fixed training batch 8x8 must be divisible by GPU count")
            cfg["evaluator_cfg"]["sampler"]["batch_size"] = args.gpus
            if args.root:
                cfg['data_cfg']['dataset_root']=args.root
            if args.sil_index is not None:
                m['sil_index']=args.sil_index
            if args.phase=='test':
                cfg['evaluator_cfg']['restore_hint']=args.iteration
            if args.tag:
                for section in ('trainer_cfg','evaluator_cfg'):
                    cfg[section]['save_name'] += '_' + args.tag
            for r in args.readout:
                m['eval_heads']=r
                path=Path(tmp)/f'{key}_{r}.yaml'
                path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
                assert yaml.safe_load(path.read_text(encoding='utf-8'))==cfg
                print(key, args.phase, r, cfg['trainer_cfg']['save_name'],
                      'sil_index=', m['sil_index'],flush=True)
                if args.dry_run:
                    continue
                command=[sys.executable,'-m','torch.distributed.run',*(['--rdzv-backend=c10d','--rdzv-conf=store_type=file','--local-addr=127.0.0.1'] if sys.platform == 'win32' else ['--standalone']),
                         f'--nproc_per_node={args.gpus}','opengait/main.py',
                         '--cfgs',str(path.relative_to(ROOT)),'--phase',args.phase]
                subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':
    main()
