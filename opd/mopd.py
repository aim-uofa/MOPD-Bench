"""Six-domain MOPD training, checkpoint evaluation and explicit data preparation."""

import argparse
import json
import math
from pathlib import Path

from opd.benchmarks.catalog import DOMAINS, canonical_domain, expand_benchmarks
from opd.models import resolve_model
from opd.method_names import DEFAULT_METHOD, canonical_method_name
from opd.runtime import PROJECT_ROOT, configure_paths


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parser(*, default_gpus=1):
    main = argparse.ArgumentParser(description=__doc__)
    commands = main.add_subparsers(dest="command", required=True)
    for name in ("train", "eval", "eval-batch", "merge-eval", "prepare", "doctor", "grade"):
        command = commands.add_parser(name)
        command.add_argument("--project-root", default=str(PROJECT_ROOT))
        if name in {"train", "doctor"}:
            command.add_argument("--domains", required=True, help="ordered comma-separated task domains")
            command.add_argument("--teacher", action="append", required=True,
                                 metavar="DOMAIN=HF_PATH", help="one absolute teacher path per domain")
            command.add_argument("--student", required=True, metavar="HF_PATH", help="absolute student checkpoint path")
        if name in {"train", "eval", "eval-batch"}:
            command.add_argument("--gpus", type=positive, default=default_gpus,
                                 help="GPU count; mopd.sh infers it from GPU_ID / CUDA_VISIBLE_DEVICES when omitted")
            command.add_argument("--batch-size", type=positive, default=32 if name == "train" else None,
                                 help="questions per training step (default: 32)" if name == "train" else
                                      "global SearchQA environment batch size only (default: 32 x GPU count); explicit values are not multiplied")
            command.add_argument("--prompt-length", type=positive, default=98304 if name == "train" else 8192)
            command.add_argument("--response-length", type=positive, default=None,
                                 help="override all single-turn training output limits (defaults: code=16384; math/instruction_following=4096)" if name == "train" else
                                      "override output tokens for all single-turn benchmarks (default: 16384)")
            command.add_argument("--agent-response-length", type=positive, default=512,
                                 help="output tokens per agent interaction (default: 512)")
            command.add_argument("--gpu-memory-utilization", type=float, default=.45)
            command.add_argument("--run-name", "--run_name", dest="run_name",
                                 help="experiment name; also names results, checkpoints and console log directories")
            command.add_argument("--output-dir", metavar="PATH",
                                 help=f"absolute results directory inside project root; default: {'train_details' if name == 'train' else 'results_eval'}/<run-name>")
            command.add_argument("--search-url", default="http://127.0.0.1:18081/retrieve")
            command.add_argument("--max-env-steps", type=positive, help="explicit shorter horizon for smoke testing")
        if name == "train":
            command.add_argument("--checkpoint-dir", metavar="PATH",
                                 help="absolute checkpoint directory inside project root; default: checkpoints/<run-name>")
            command.add_argument("--steps", type=positive, default=300, help="total global steps, including resumed steps")
            command.add_argument("--seed", type=int, default=0)
            command.add_argument("--method", type=canonical_method_name, default=DEFAULT_METHOD)
            command.add_argument("--method-option", action="append", default=[])
            command.add_argument("--reference", metavar="HF_PATH",
                                 help="absolute frozen pre-RL teacher base; required by mopd_router/trust_mopd")
            command.add_argument("--top-k", type=positive, default=32,
                                 help="distillation candidate count (default: 32); does not change the method's objective or rollout sampling")
            command.add_argument("--lr", type=float, default=1e-6)
            command.add_argument("--save-every", type=positive, default=25)
            command.add_argument("--val-every", "--validate-every", type=positive, nargs="?", const=10,
                                 help="enable student validation every N updates (flag alone: 10; omitted: disabled)")
            command.add_argument("--val-benchmarks", help="validation benchmarks/domain groups; default: trained domains")
            command.add_argument("--val-limit", type=positive,
                                 help="partial validation for smoke tests; default: complete benchmark datasets")
            command.add_argument("--keep-checkpoints", type=positive, default=3)
            command.add_argument("--slim-old-checkpoints", action="store_true",
                                 help="retain actor/huggingface BF16 exports on all checkpoints while removing .pt resume shards beyond --keep-checkpoints")
            command.add_argument("--no-save", action="store_true", help="skip checkpoints for execution-path smoke tests")
            command.add_argument("--resume", help="completed global_step_N directory with optimizer state")
            command.add_argument("--dry-run", action="store_true", help="print resolved schedule/config without starting workers")
        if name == "eval-batch":
            command.add_argument("--job", action="append", nargs=3, required=True,
                                 metavar=("HF_PATH", "BENCHMARKS", "RUN_NAME"),
                                 help="repeat for each model; share only evaluation environment pools within this batch")
        if name in {"eval", "eval-batch"}:
            if name == "eval":
                command.add_argument("--model", required=True, metavar="HF_PATH", help="absolute HF model or global_step_N path")
                command.add_argument("--benchmarks", default="all", help="comma-separated benchmark names or domain groups")
            command.add_argument("--num-seeds", type=positive, default=1,
                                 help="number of evaluation seeds, using 0..N-1 for regular benchmarks (default: 1)")
            command.add_argument("--comp-math-seeds", type=positive, default=None,
                                 help="optional seed count 0..M-1 for aime24/aime25/hmmt25 (default: same as --num-seeds)")
            command.add_argument("--seeds", type=lambda value: [int(x) for x in value.split(",")],
                                 help="explicit comma-separated seeds; overrides --num-seeds and --comp-math-seeds")
            command.add_argument("--temperature", type=float, default=.4, help="sampling temperature for every benchmark (default: 0.4)")
            command.add_argument("--limit", type=positive, help="partial-coverage smoke evaluation; never a full benchmark score")
            command.add_argument("--tensor-parallel-size", "--tp", type=positive, help="TPU devices per replica (default: 1)")
            command.add_argument("--data-parallel-size", "--dp", type=positive, help="TPU replicas per host (default: all local devices divided by TP)")
            command.add_argument("--max-num-seqs", type=positive, help="vLLM sequence limit (GPU: 64, TPU: 128)")
            command.add_argument("--shard-index", type=int, default=0, help="zero-based evaluation shard index")
            command.add_argument("--shard-world", type=positive, default=1, help="number of evaluation shards")
            command.add_argument("--sync-dir", metavar="PATH", help="fresh shared directory for multi-host TPU teardown")
            command.add_argument("--skip-grading", action="store_true", help="defer single-turn grading to merge-eval")
        if name == "merge-eval":
            command.add_argument("--shards", nargs="+", required=True, metavar="DIR", help="per-model evaluation result directories")
            command.add_argument("--output-dir", required=True, help="new absolute directory inside the project root")
            command.add_argument("--skip-existing-grade", action="store_true", help="reuse a complete single-shard grade")
        if name == "prepare":
            command.add_argument("--domains", default=",".join(DOMAINS))
            command.add_argument("--benchmarks", default="all")
            command.add_argument("--train-only", action="store_true")
        if name == "grade":
            command.add_argument("--benchmark", required=True)
            command.add_argument("--samples", required=True)
            command.add_argument("--output", required=True)
    return main


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    root = configure_paths(args.project_root)
    if args.command in {"train", "doctor"}:
        from opd.training.schedule import parse_routes, route_for_step, schedule_identity
        try:
            routes = parse_routes(args.domains, args.teacher)
            args.student = str(resolve_model(args.student, require=True))
        except (ValueError, FileNotFoundError) as error:
            argument_parser.error(str(error))
        if args.command == "doctor":
            from opd.models import audit_models
            print(json.dumps(audit_models(args.student, {r.domain: r.teacher for r in routes}), indent=2))
        else:
            from opd.training.mopd_runner import make_config, run
            if args.reference is not None:
                args.reference = str(resolve_model(args.reference, require=True))
            if args.val_every is None and (args.val_benchmarks is not None or args.val_limit is not None):
                argument_parser.error("--val-benchmarks/--val-limit require --val-every [N]")
            if args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.gpu_memory_utilization <= 1:
                raise ValueError("Require nonnegative seed, positive learning rate and GPU memory fraction in (0,1]")
            if args.response_length is not None and args.agent_response_length > args.response_length:
                raise ValueError("--response-length must be at least --agent-response-length (engine capacity)")
            if args.dry_run:
                from omegaconf import OmegaConf
                print(OmegaConf.to_yaml(make_config(args, routes)))
                print(json.dumps({"first_steps": [{"step": i, "domain": route_for_step(routes, i).domain}
                    for i in range(1, min(args.steps, 2 * len(routes)) + 1)], "routes": schedule_identity(routes)}, indent=2))
            else:
                print(run(args, routes))
    elif args.command in {"eval", "eval-batch"}:
        if not 0 <= args.shard_index < args.shard_world:
            argument_parser.error("--shard-index must be in [0, --shard-world)")
        from opd.benchmarks.devices import configure_eval_parallelism
        configure_eval_parallelism(args)
        if not 0 < args.gpu_memory_utilization <= 1 or args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature < 0):
            raise ValueError("Invalid memory fraction or sampling temperature")
        if args.seeds is not None and (not args.seeds or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
            raise ValueError("Evaluation seeds must be unique, nonnegative integers")
        if args.command == "eval-batch":
            from opd.benchmarks.eval_batch import run_batch
            print(run_batch(args))
        else:
            try:
                model = resolve_model(args.model, require=True)
            except (ValueError, FileNotFoundError) as error:
                argument_parser.error(str(error))
            from opd.benchmarks.eval_runner import run
            print(run(args, expand_benchmarks(args.benchmarks), model))
    elif args.command == "prepare":
        from opd.benchmarks.datasets import prepare_dataset
        from opd.benchmarks import prepare_benchmark_data, validate_benchmark_assets
        for name in map(canonical_domain, args.domains.split(",")):
            if name in {"alfworld", "webshop", "searchqa"}:
                validate_benchmark_assets(name, root, check_retriever=False)
                prepare_benchmark_data(name, root, "standard", seed=0)
            else:
                prepare_dataset(root, name, train=True)
        if not args.train_only:
            for name in expand_benchmarks(args.benchmarks):
                if name not in {"alfworld", "webshop", "searchqa"}:
                    prepare_dataset(root, name)
    elif args.command == "merge-eval":
        from opd.benchmarks.merge_eval import merge_eval
        print(merge_eval(args))
    elif args.command == "grade":
        from opd.benchmarks.grading import grade
        from opd.benchmarks.datasets import iter_records

        records = iter_records(args.samples)
        if not args.benchmark.startswith("livecodebench_"):
            records = list(records)
        result = grade(args.benchmark, records, root)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
