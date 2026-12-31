"""Start in this folder or supply --project to point to the OpenGait root."""
import argparse
import csv
import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from protocol import HERE, ROOT, TARGET, digest, frozen, read, resolve, scan, write


@contextmanager
def process_context(dist, world):
    """One GPU needs no networking. Limit local collectives to this process."""
    if world > 1:
        dist.init_process_group("gloo" if os.name == "nt" else "nccl", init_method="env://")
        try:
            yield
        finally:
            dist.destroy_process_group()
        return
    if dist.is_initialized():
        raise RuntimeError("Start the single-device runner outside an existing distributed group")
    # OpenGait calls these four functions even with one device. There is no
    # inter-rank reduction in this branch. Restore the original API on exit.
    def gather(outputs, value):
        if len(outputs) != 1:
            raise ValueError("Expected a single local output")
        outputs[0].copy_(value.detach())
    def broadcast(value, src):
        if src != 0:
            raise ValueError("No other source on one device")
    local = dict(get_rank=lambda: 0, get_world_size=lambda: 1,
                 all_gather=gather, broadcast=broadcast)
    original = {key: getattr(dist, key) for key in local}
    try:
        vars(dist).update(local)
        yield
    finally:
        vars(dist).update(original)


def run_dir(base, size):
    return base / "output/CSCZED/DeepGaitV2" / f"DeepGaitV2_GPS_matched_{size}"


def compare(base):
    results = []
    for size in (100, 50):
        folder = run_dir(base, size)
        result = read(folder / "matched_results.json")
        train = read(folder / "train_run.json")
        if result["train_sha256"] != train["train_sha256"]:
            raise ValueError("Training manifest mismatch")
        results.append(result)
    a_cfg, b_cfg = (read(run_dir(base, size)/"train_run.json") for size in (100, 50))
    for record in (a_cfg, b_cfg):
        record["config"]["data_cfg"].pop("dataset_partition")
        for section in ("trainer_cfg", "evaluator_cfg"):
            record["config"][section].pop("save_name")
    if any(a_cfg[k] != b_cfg[k] for k in ("config", "world_size", "model_sha256", "seed")):
        raise ValueError("Training settings differ beyond the planned subset and save name")
    if results[0]["test_sha256"] != results[1]["test_sha256"] or results[0]["source"] != results[1]["source"]:
        raise ValueError("Results do not use the same test manifest and source")
    a, b = (r["rank1"] for r in results)
    path = base / "output/CSCZED/DeepGaitV2/paired_comparison.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        rows = csv.writer(f)
        rows.writerow(["condition", "rank1_full", "rank1_half", "full_minus_half_pp"])
        for c in TARGET:
            rows.writerow([c, a[c], b[c], a[c]-b[c]])
            print(f"{c}: {a[c]:.3f} / {b[c]:.3f}  difference {a[c]-b[c]:+.3f} pp")
    print(path)


def audit(root, supplement):
    part = read(HERE / "CSCZED.json")
    found = scan(root, part["TRAIN_SET"] + part["TEST_SET"])
    for name in ("train_matched_100", "train_matched_50"):
        keys = frozen(name)
        print(name, "required", len(keys), "missing", len(set(keys) - found.keys()))
    test = frozen("test_matched")
    if supplement:
        found.update(scan(supplement, {k.split("/")[0] for k in test}))
    missing = sorted(set(test) - found.keys())
    print("test_matched required", len(test), "missing", len(missing))
    for k in missing:
        print(k)


def load_model(project):
    # Avoid importing the registry of unrelated experimental models.
    src = project / "opengait/modeling/models/deepgaitv2.py"
    spec = importlib.util.spec_from_file_location("modeling.models.deepgaitv2", src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.DeepGaitV2


def execute(args, project, base):
    import yaml
    yaml_path = HERE / f"DeepGaitV2_matched_{args.size}.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data = raw["data_cfg"]
    root = args.root or (project / data["dataset_root"]).resolve()
    channel = args.gps_channel if args.gps_channel is not None else data["gps_channel"]
    training = args.action in ("train", "smoke")
    name = f"train_matched_{args.size}" if training else "test_matched"
    if data["dataset_partition"] != f"splits/train_matched_{args.size}.json" or data["test_manifest"] != "splits/test_matched.json":
        raise ValueError("Unexpected sequence manifest")
    paths = resolve(root, name, args.supplement)
    print(name, len(paths), "GPS channel", channel, flush=True)
    sys.path.insert(0, str(project / "opengait"))
    import torch
    from torch import distributed as dist
    from matched_data import MatchedDataSet, evaluate, load_gps
    from data.collate_fn import CollateFn
    from data.sampler import TripletSampler, InferenceSampler
    from utils import config_loader, get_msg_mgr, get_ddp_module, init_seeds
    model_type = load_model(project)
    # OpenGait merges relative to ./configs/default.yaml.
    os.chdir(project)
    cfg = config_loader(str(yaml_path))
    base.mkdir(parents=True, exist_ok=True)
    os.chdir(base)
    cfg["data_cfg"].update(dataset_root=str(root), gps_channel=channel)
    tr, ev = cfg["trainer_cfg"], cfg["evaluator_cfg"]
    save = f"DeepGaitV2_GPS_matched_{args.size}"
    if tr["save_name"] != save or ev["save_name"] != save or tr["with_test"]:
        raise ValueError("Keep distinct run names and evaluate separately")
    world, local = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("OpenGait training and inference require CUDA")
    if world > torch.cuda.device_count() or local != int(os.getenv("RANK", "0")):
        raise ValueError("Use a single machine with one local process per selected GPU")
    torch.cuda.set_device(local)
    ev["sampler"]["batch_size"] = world
    if args.batch:
        if min(args.batch) < 2 or not training:
            raise ValueError("--batch requires training and P,K >= 2")
        tr["sampler"]["batch_size"] = args.batch
    if args.action == "smoke":
        if world != 1:
            raise ValueError("Use one GPU for smoke")
        if not args.batch:
            tr["sampler"].update(batch_size=[2, 2], frames_num_fixed=8)
            tr["enable_float16"] = False
        tr.update(total_iter=1, save_iter=2, log_iter=1, save_name=save+"_smoke")
    if tr["sampler"]["batch_size"][0] * tr["sampler"]["batch_size"][1] % world:
        raise ValueError("Training batch must divide evenly across GPUs")
    out = run_dir(base, args.size)
    checkpoint = out / "checkpoints" / f"{save}-{ev['restore_hint']:05d}.pt"
    if args.action == "train" and checkpoint.exists():
        raise FileExistsError(f"Preserving completed run: {checkpoint}. Use another --output-root.")
    if args.action == "test" and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.action == "smoke":
        out = out.with_name(save+"_smoke")
    cls = MatchedDataSet(paths, channel, training)
    for c in sorted({k.split("/")[1].split("-")[0] for k in paths}):
        key = next(k for k in paths if "/" + c + "-" in k)
        a = load_gps(paths[key], channel)
        if a.max() <= 20:
            raise ValueError(f"Check GPS channel. First {c} sample resembles parsing: {key}")
    class MatchedDeepGaitV2(model_type):
        def get_loader(self, data_cfg, train=True):
            if train != training:
                raise ValueError("Use separate train/test runs")
            opt = (tr if train else ev)["sampler"]
            sampler = (TripletSampler(cls, opt["batch_size"], opt["batch_shuffle"]) if train else
                       InferenceSampler(cls, opt["batch_size"]))
            return torch.utils.data.DataLoader(cls, batch_sampler=sampler,
                collate_fn=CollateFn(cls.label_set, opt), num_workers=data_cfg["num_workers"])

    with process_context(dist, world):
        try:
            rank = dist.get_rank()
            init_seeds(rank)
            msg = get_msg_mgr()
            if training:
                msg.init_manager(str(out), True, tr["log_iter"], 0)
            else:
                msg.init_logger(str(out), True)
            meta = dict(action=args.action, size=args.size, source=[str(root), str(args.supplement), channel],
                        train_sha256=digest(HERE / data["dataset_partition"]),
                        test_sha256=digest(HERE / data["test_manifest"]), world_size=world,
                        torch=str(torch.__version__), seed="rank", config_sha256=digest(yaml_path),
                        model_sha256=digest(project / "opengait/modeling/models/deepgaitv2.py"))
            if rank == 0:
                write(out / (args.action+"_run.json"), dict(meta, config=cfg))
            msg.log_info(meta)
            model = MatchedDeepGaitV2(cfg, training)
            if training and tr["sync_BN"] and world > 1:
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            if tr["fix_BN"]:
                model.fix_BN()
            if world > 1:
                model = get_ddp_module(model, tr["find_unused_parameters"])
            if training:
                model_type.run_train(model)
                if rank == 0:
                    if args.action == "smoke":
                        print("Peak allocated GPU MiB:", round(torch.cuda.max_memory_allocated()/2**20))
                    print("Finished", args.action, model.iteration, "iterations", flush=True)
            else:
                with torch.no_grad():
                    features = model.inference(rank)["embeddings"]
                if rank == 0:
                    scores, rows = evaluate(cls.keys, features)
                    write(out / "matched_results.json", dict(meta, checkpoint_sha256=digest(checkpoint),
                                                           rank1=scores))
                    with (out/"view_pairs.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["condition","probe_view","gallery_view","correct","n","rank1"])
                        writer.writerows(rows)
                    msg.log_info(scores)
        finally:
            if training and dist.get_rank() == 0 and "msg" in locals() and hasattr(msg, "writer"):
                msg.writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "smoke", "train", "test", "compare"))
    p.add_argument("size", nargs="?", choices=("100", "50"))
    p.add_argument("--root", type=Path, help="GPS-only or merged directory")
    p.add_argument("--supplement", type=Path, help="Original recovered files, same key structure, test only")
    p.add_argument("--gps-channel", type=int, choices=(0, 1))
    p.add_argument("--batch", type=int, nargs=2, metavar=("P", "K"),
                   help="Override train batch in both runs. Smoke with this flag keeps 30 frames and AMP.")
    p.add_argument("--project", type=Path)
    p.add_argument("--output-root", type=Path)
    args = p.parse_args()
    if args.root:
        args.root = args.root.resolve()
    if args.supplement:
        args.supplement = args.supplement.resolve()
    if args.action == "audit":
        return audit(args.root or ROOT, args.supplement)
    project = args.project.resolve() if args.project else next(
        (f for f in (Path.cwd(), *HERE.parents) if (f/"opengait/main.py").exists()), None)
    if project is None or not (project/"configs/default.yaml").is_file():
        p.error("Supply --project <OpenGait root>")
    base = args.output_root.resolve() if args.output_root else project
    if args.action == "compare":
        return compare(base)
    if args.size is None:
        p.error("Specify 100 or 50")
    execute(args, project, base)


if __name__ == "__main__":
    main()
