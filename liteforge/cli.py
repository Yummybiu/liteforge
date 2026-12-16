"""LiteForge CLI：python -m liteforge.cli <command>

常用命令：
  eval-ppl   困惑度评测（wikitext2 或任意文本）
  prune      剪枝（wanda / magnitude），可接 --eval 直接产出剪枝后 PPL
  quant-rtn  用 RTN 舍入权重并还原为浮点数，可接 --eval
  quant-gptq / quant-awq   可部署整数权重量化（需可选依赖）
  speed      前向 / 生成吞吐
  report     聚合 results/*.json 为 Markdown 对照表（可加 --plot 出 trade-off 图）

所有命令输出统一的 JSON 记录到 --out（默认 results/ 下按时间命名）。
"""

import argparse
import time

from .utils import save_json, seed_everything, setup_logging, torch_env_info
import logging

logger = logging.getLogger("liteforge")


def build_record(task, model_id, method, params, metrics):
    return {
        "task": task,
        "model": model_id,
        "method": method,
        "params": params,
        "metrics": metrics,
        "env": torch_env_info(),
    }


def default_out(prefix: str) -> str:
    return "results/{}_{}.json".format(time.strftime("%Y%m%d_%H%M%S"), prefix)


def load_pair(args):
    from .models import load_model_and_tokenizer
    return load_model_and_tokenizer(args.model, device=args.device,
                                    dtype=args.dtype,
                                    trust_remote=args.trust_remote)


def add_model_args(p: argparse.ArgumentParser):
    p.add_argument("--model", required=True, help="Hugging Face 模型名或本地目录")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto",
                   choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--trust-remote", action="store_true", help="允许执行模型仓库的自定义代码，仅用于可信来源")
    p.add_argument("--seed", type=int, default=42)


def add_eval_args(p: argparse.ArgumentParser):
    p.add_argument("--dataset", default="wikitext2",
                   help="默认 wikitext2。也可指定 wikitext2:train 或 file:/path/to.txt")
    p.add_argument("--seqlen", type=int, default=2048, help="每个窗口的 token 数（默认 2048）")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-blocks", type=int, default=None,
                   help="最多评测多少个窗口，省略时使用全部可用窗口")
    p.add_argument("--speed", action="store_true", help="同时测量生成速度（token/s）")


def eval_ppl_and_speed(model, tokenizer, args) -> dict:
    from .eval import compute_perplexity
    res = compute_perplexity(model, tokenizer, dataset=args.dataset,
                             block_size=args.seqlen, batch_size=args.batch_size,
                             max_blocks=args.max_blocks)
    metrics = res.to_dict()
    if args.speed:
        from .eval import benchmark_generate
        metrics.update(benchmark_generate(model, tokenizer, max_new_tokens=128))
    return metrics


# ---------------------------------------------------------------- commands
def cmd_eval_ppl(args):
    model, tokenizer = load_pair(args)
    metrics = eval_ppl_and_speed(model, tokenizer, args)
    rec = build_record("eval-ppl", args.model, "dense", {}, metrics)
    path = save_json(rec, args.out or default_out("dense"))
    logger.info("PPL=%.4f  (%s)", metrics["ppl"], path)
    return rec


def cmd_prune(args):
    from .data.text import BlockBatcher, load_eval_text
    from .prune import MagnitudePruner, WandaPruner

    model, tokenizer = load_pair(args)

    sparsity = args.sparsity
    if args.sparsity_map:
        from .utils import load_json
        sparsity = load_json(args.sparsity_map)
        vals = [v for v in sparsity.values()]
        params = {"sparsity_map": args.sparsity_map,
                  "mean_sparsity": round(sum(vals) / len(vals), 4)}
    else:
        params = {"sparsity": args.sparsity, "structure": args.structure}

    needs_calib = args.method in ("wanda", "obc") or bool(args.sparsity_map)
    calib = None
    if needs_calib:
        text = load_eval_text(args.calib_dataset)
        calib = BlockBatcher(tokenizer, text, block_size=args.seqlen,
                             batch_size=args.batch_size)

    if args.dry_score:
        # 只算敏感度不落刀（SGMix 第一步）
        from .prune import OBCPruner
        from .prune.base import PruneConfig
        pruner = OBCPruner(model, PruneConfig(sparsity=args.sparsity),
                           percdamp=args.percdamp)
        sens = pruner.score_dry(calib, max_batches=args.calib_size)
        save_json(sens, args.dry_score)
        logger.info("敏感度已写入 %s（%d 层）", args.dry_score, len(sens))
        return None

    if args.method == "obc":
        from .prune import OBCPruner
        from .prune.base import PruneConfig
        cfg = PruneConfig(sparsity=sparsity, structure=args.structure)
        pruner = OBCPruner(model, cfg, percdamp=args.percdamp,
                           mask_mode=args.obc_mask)
        result = pruner.run(calib_batches=calib, max_batches=args.calib_size)
    else:
        pruner_cls = WandaPruner if args.method == "wanda" else MagnitudePruner
        from .prune.base import PruneConfig
        cfg = PruneConfig(sparsity=sparsity, structure=args.structure,
                          include=tuple(args.include) if args.include else ())
        pruner = pruner_cls(model, cfg)
        result = pruner.run(calib_batches=calib, max_batches=args.calib_size)
    params.update({"layer_reports_n": len(result.layer_reports),
                   "overall_sparsity": result.overall_sparsity})
    if args.method == "obc":
        params["obc_mask"] = args.obc_mask

    metrics = {}
    if args.eval:
        metrics = eval_ppl_and_speed(model, tokenizer, args)

    if args.save:
        model.save_pretrained(args.save)
        tokenizer.save_pretrained(args.save)
        params["saved_to"] = args.save

    rec = build_record("prune", args.model, args.method, params, metrics)
    path = save_json(rec, args.out or default_out(f"prune_{args.method}"))
    logger.info("剪枝后 overall_sparsity=%.2f%%  %s", result.overall_sparsity * 100, path)
    return rec


def cmd_quant_rtn(args):
    from .quant import RTNConfig, RTNQuantizer

    model, tokenizer = load_pair(args)
    cfg = RTNConfig(bits=args.bits, group_size=args.group_size,
                    symmetric=args.symmetric)
    q = RTNQuantizer(model, cfg)
    report = q.quantize_()
    params = {"bits": args.bits, "group_size": args.group_size,
              "symmetric": args.symmetric}
    metrics = {}
    if args.eval:
        metrics = eval_ppl_and_speed(model, tokenizer, args)
    if args.restore:
        q.restore()
    rec = build_record("quant-rtn", args.model, "rtn", params, metrics)
    rec["quant_report"] = report
    path = save_json(rec, args.out or default_out(f"rtn_w{args.bits}"))
    logger.info("RTN W%d g%d 完成：%s", args.bits, args.group_size, path)
    return rec


def cmd_quant_gptq(args):
    from .utils import save_json
    if args.impl == "scratch":
        from .data.text import BlockBatcher, load_eval_text
        from .quant import GPTQQuantizer, RTNConfig
        model, tokenizer = load_pair(args)
        cfg = RTNConfig(bits=args.bits, group_size=args.group_size)
        calib = BlockBatcher(tokenizer, load_eval_text(args.calib_dataset),
                             block_size=args.seqlen, batch_size=args.batch_size)
        q = GPTQQuantizer(model, cfg, percdamp=args.percdamp, act_order=args.act_order)
        report = q.quantize_(calib, max_batches=args.calib_size)
        metrics = eval_ppl_and_speed(model, tokenizer, args) if args.eval else {}
        if args.restore:
            q.restore()
        rec = build_record("quant-gptq-scratch", args.model, "gptq",
                           {"bits": args.bits, "group_size": args.group_size,
                            "impl": "scratch"}, metrics)
        rec["quant_report"] = report
        return save_json(rec, args.out or default_out("gptq_scratch"))
    # 库版（可部署打包格式）
    from .quant.wrappers import quantize_gptq
    model, tokenizer = load_pair(args)
    from .data.text import load_eval_text
    calib_texts = [load_eval_text(args.calib_dataset)[:args.calib_chars]]
    quantize_gptq(model, tokenizer, calib_texts, bits=args.bits,
                  group_size=args.group_size)
    metrics = eval_ppl_and_speed(model, tokenizer, args) if args.eval else {}
    rec = build_record("quant-gptq-lib", args.model, "gptq",
                       {"bits": args.bits, "group_size": args.group_size,
                        "impl": "lib"}, metrics)
    return save_json(rec, args.out or default_out("gptq_lib"))


def cmd_quant_awq(args):
    from .quant.wrappers import quantize_awq
    from .data.text import load_eval_text
    calib_texts = [load_eval_text(args.calib_dataset)[:args.calib_chars]]
    out_dir = quantize_awq(args.model, args.save or "outputs/awq_model",
                           calib_texts, bits=args.bits, group_size=args.group_size)
    rec = build_record("quant-awq", args.model, "awq",
                       {"bits": args.bits, "group_size": args.group_size,
                        "saved_to": out_dir}, {})
    return save_json(rec, args.out or default_out("awq"))


def cmd_speed(args):
    from .eval import benchmark_forward, benchmark_generate
    model, tokenizer = load_pair(args)
    metrics = benchmark_forward(model, tokenizer, seqlen=args.seqlen)
    metrics.update(benchmark_generate(model, tokenizer, max_new_tokens=128))
    rec = build_record("speed", args.model, "dense", {}, metrics)
    return save_json(rec, args.out or default_out("speed"))


def cmd_report(args):
    from .report import collect_results, plot_ppl_tradeoff, to_markdown, write_csv
    records = collect_results(args.results_dir)
    if not records:
        logger.warning("results/ 下没有可识别的记录")
        return
    table = to_markdown(records)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# LiteForge 实验对照表\n\n" + table)
    write_csv(records, args.out.replace(".md", ".csv"))
    logger.info("\n%s", table)
    if args.plot:
        png = plot_ppl_tradeoff(records)
        logger.info("trade-off 图：%s", png)


# ---------------------------------------------------------------- V2 commands
def cmd_loss_report(args):
    import numpy as np

    from .data.text import BlockBatcher, load_eval_text
    from .lossmeter import DEFAULT_MENU, measure_menus
    from .utils import find_linears

    model, tokenizer = load_pair(args)
    linears = find_linears(model, exclude=("lm_head", "embed_out"))
    calib = BlockBatcher(tokenizer, load_eval_text(args.calib_dataset),
                         block_size=args.seqlen, batch_size=args.batch_size)
    table = measure_menus(model, linears, calib, max_batches=args.calib_size,
                          chunk=args.chunk, quant_impl=args.quant_impl,
                          prune_mode=args.prune_mode)
    rec = build_record("loss-report", args.model, "lossmeter",
                       {"menu": [m["name"] for m in DEFAULT_MENU],
                        "calib_size": args.calib_size,
                        "quant_impl": args.quant_impl,
                        "prune_mode": args.prune_mode}, {})
    rec["table"] = table
    path = save_json(rec, args.out or default_out("losses"))
    n_opts = len(next(iter(table.values()))["options"])
    logger.info("损失表完成：%d 层 × %d 选项 → %s", len(table), n_opts, path)
    return rec


def cmd_allocate(args):
    import numpy as np

    from .allocate import build_bucket_menus, dp_allocate, greedy_allocate, uniform_assign
    from .utils import load_json

    rec_in = load_json(args.losses)
    table = rec_in["table"]
    dims = {l: int(np.prod(v["shape"])) for l, v in table.items()}

    if args.strategy.startswith("uniform:"):
        res = uniform_assign(table, args.strategy.split(":", 1)[1])
    elif args.strategy == "greedy":
        res = greedy_allocate(build_bucket_menus(table, args.granularity),
                              dims, args.target_bits, args.granularity)
    else:  # dp，状态数超限时自动降粒度再回退贪心
        res = None
        for g in (args.granularity, 0.5, 1.0):
            try:
                res = dp_allocate(build_bucket_menus(table, g), dims,
                                  args.target_bits, granularity=g)
                if g != args.granularity:
                    logger.warning("DP 粒度自动放宽至 %s bit", g)
                break
            except MemoryError:
                continue
        if res is None:
            logger.warning("DP 状态数过大，回退贪心")
            res = greedy_allocate(build_bucket_menus(table, args.granularity),
                                  dims, args.target_bits, args.granularity)

    from collections import Counter
    dist = Counter(res["layers"].values())
    rec = build_record("allocate", rec_in.get("model", "?"), res["strategy"],
                       {"target_bits": args.target_bits,
                        "strategy": res["strategy"],
                        "granularity": args.granularity,
                        "losses_file": args.losses},
                       {"predicted_total_loss": res["total_loss"],
                        "achieved_bits": res["achieved_bits"],
                        "distribution": dict(dist)})
    rec["layers"] = res["layers"]
    path = save_json(rec, args.out or default_out("alloc"))
    logger.info("分配完成：目标 %.2f bit，实际 %.3f bit，预测总损失 %.4g\n分布：%s\n→ %s",
                args.target_bits, res["achieved_bits"] or -1, res["total_loss"],
                dict(dist), path)
    if args.plot:
        from .report import plot_allocation_map
        png = plot_allocation_map(table, res["layers"],
                                  path.replace(".json", "_map.png"))
        logger.info("分配地图：%s", png)
    return rec


def cmd_apply_alloc(args):
    from .allocate import apply_allocation
    from .data.text import BlockBatcher, load_eval_text
    from .utils import load_json

    alloc_rec = load_json(args.alloc)
    alloc = alloc_rec["layers"]
    model, tokenizer = load_pair(args)
    calib = BlockBatcher(tokenizer, load_eval_text(args.calib_dataset),
                         block_size=args.seqlen, batch_size=args.batch_size)
    report = apply_allocation(model, alloc, calib, max_batches=args.calib_size,
                              chunk=args.chunk, percdamp=args.percdamp)
    if args.save:
        from .export import export_compressed
        export_compressed(model, tokenizer, args.save,
                          [{"type": "alloc", "alloc_file": args.alloc}])
        logger.info("压缩模型已保存至 %s", args.save)
    metrics = eval_ppl_and_speed(model, tokenizer, args)
    rec = build_record("apply-alloc", args.model, "mixed",
                       {"alloc_file": args.alloc,
                        "strategy": alloc_rec.get("strategy"),
                        "target_bits": alloc_rec.get("params", {}).get("target_bits"),
                        "predicted_total_loss": alloc_rec.get("metrics", {}).get("predicted_total_loss"),
                        "n_applied": len(report["applied"]),
                        "n_fp16": report["skipped_fp16"]}, metrics)
    path = save_json(rec, args.out or default_out("apply_alloc"))
    logger.info("已应用 %d 层（fp16 保留 %d），PPL=%.4f（预测损失 %.4g）→ %s",
                len(report["applied"]), report["skipped_fp16"],
                metrics["ppl"], rec["params"]["predicted_total_loss"] or -1, path)
    return rec


# ---------------------------------------------------------------- V2.1 commands
def cmd_smooth_alpha(args):
    from .smooth import w8a8_alpha_sweep
    from .data.text import BlockBatcher, load_eval_text
    from .utils import find_linears

    model, tokenizer = load_pair(args)
    linears = find_linears(model, exclude=("lm_head", "embed_out"))
    calib = BlockBatcher(tokenizer, load_eval_text(args.calib_dataset),
                         block_size=args.seqlen, batch_size=args.batch_size)
    sweep = w8a8_alpha_sweep(model, linears, calib,
                             alphas=tuple(args.alphas),
                             max_batches=args.calib_size)
    # 聚合：整体最优 α 与"无平滑 vs 最优"的总体比值
    tot = {"no_smooth": 0.0}
    by_alpha = {a: 0.0 for a in args.alphas}
    for name, s in sweep.items():
        tot["no_smooth"] += s["no_smooth"]
        for a, v in s["by_alpha"].items():
            by_alpha[a] += v
    best_a = min(by_alpha, key=by_alpha.get)
    rec = build_record("smooth-alpha", args.model, "smoothquant",
                       {"alphas": list(args.alphas), "calib_size": args.calib_size},
                       {"total_no_smooth": tot["no_smooth"],
                        "total_by_alpha": by_alpha,
                        "best_alpha": best_a,
                        "improvement_ratio": round(tot["no_smooth"] / max(by_alpha[best_a], 1e-9), 2)})
    rec["per_layer"] = sweep
    path = save_json(rec, args.out or default_out("smooth_alpha"))
    logger.info("W8A8 α 扫描：best α=%s，无平滑/最优 = %.2f× → %s",
                best_a, rec["metrics"]["improvement_ratio"], path)
    return rec


def cmd_spec_bench(args):
    import torch

    from .speculative import greedy_generate_baseline, speculative_generate

    from .models import load_model_and_tokenizer
    target, tok = load_model_and_tokenizer(args.model, args.device, args.dtype)
    draft, _ = load_model_and_tokenizer(args.draft, args.device, args.dtype)
    ids = tok(args.prompt, return_tensors="pt")["input_ids"].to(next(target.parameters()).device)
    eos = tok.eos_token_id

    ref = greedy_generate_baseline(target, ids, args.max_new, eos_id=eos)
    out = speculative_generate(target, draft, ids, args.max_new,
                               k=args.k, eos_id=eos)
    exact = bool(torch.equal(out["ids"], ref["ids"]))
    speedup = ref["stats"]["wall_s"] / max(out["stats"]["wall_s"], 1e-9)
    rec = build_record("spec-bench", args.model, "speculative",
                       {"draft": args.draft, "k": args.k,
                        "max_new": args.max_new, "prompt_words": len(args.prompt.split())},
                       {"exact_vs_greedy": exact,
                        "acceptance_rate": out["stats"]["acceptance_rate"],
                        "tokens_per_target_forward": out["stats"]["tokens_per_target_forward"],
                        "speedup_wall": round(speedup, 2),
                        "baseline_wall_s": ref["stats"]["wall_s"],
                        "spec_wall_s": out["stats"]["wall_s"]})
    path = save_json(rec, args.out or default_out("spec"))
    logger.info("投机解码：exact=%s α=%.3f tok/target-fwd=%.2f 加速=%.2f× → %s",
                exact, rec["metrics"]["acceptance_rate"],
                rec["metrics"]["tokens_per_target_forward"], speedup, path)
    return rec


def cmd_eval_mmlu(args):
    from .eval.mmlu import evaluate_mmlu

    model, tokenizer = load_pair(args)
    stats = evaluate_mmlu(model, tokenizer, n=args.n)
    stats["model"] = args.model
    rec = build_record("eval-mmlu", args.model, "dense",
                       {"n": args.n}, stats)
    path = save_json(rec, args.out or default_out("mmlu"))
    logger.info("MMLU-mini: acc=%.3f %s → %s", stats["accuracy"],
                stats["by_bucket"], path)
    return rec


def cmd_report_card(args):
    from .report.card import build_report_card
    text = build_report_card(args.model_key, args.results_dir, args.out)
    logger.info("\n%s", text[:800])
    return text


# ---------------------------------------------------------------- parser
def main(argv=None):
    setup_logging()
    p = argparse.ArgumentParser(prog="liteforge",
                                description="在 PyTorch 中运行语言模型剪枝、量化和评测实验。")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("eval-ppl", help="计算模型在指定文本上的困惑度（PPL）")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_eval_ppl)

    sp = sub.add_parser("prune", help="按 Wanda、权重幅值或 OBC 剪枝")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--method", default="wanda",
                    choices=["wanda", "magnitude", "obc"])
    sp.add_argument("--sparsity", type=float, default=0.5)
    sp.add_argument("--structure", default="unstructured",
                    choices=["unstructured", "2:4"])
    sp.add_argument("--sparsity-map", default=None,
                    help="逐层稀疏度配置（JSON）")
    sp.add_argument("--percdamp", type=float, default=0.01,
                    help="OBC/GPTQ 的 Hessian 阻尼比例")
    sp.add_argument("--obc-mask", default="dynamic",
                    choices=["dynamic", "static"],
                    help="dynamic 按块更新掩码（默认），static 在补偿前固定整层掩码")
    sp.add_argument("--dry-score", default=None,
                    help="只计算 OBS 敏感度并写入该 JSON，不剪枝")
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--calib-size", type=int, default=16,
                    help="Wanda 和 OBC 使用的校准批数（默认 16）")
    sp.add_argument("--include", nargs="*", default=[],
                    help="仅剪枝名称包含指定字符串的层")
    sp.add_argument("--save", default=None, help="保存剪枝后模型的目录")
    sp.add_argument("--eval", action="store_true", help="剪枝后立即评 PPL")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_prune)

    sp = sub.add_parser("quant-rtn", help="用 RTN 舍入权重并还原为浮点数")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--bits", type=int, default=4, help="量化位宽（默认 4）")
    sp.add_argument("--group-size", type=int, default=128, help="每组权重数（默认 128）")
    sp.add_argument("--symmetric", action="store_true")
    sp.add_argument("--eval", action="store_true", help="量化后计算 PPL")
    sp.add_argument("--restore", action="store_true",
                    help="在本次实验结束时恢复原始权重")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_quant_rtn)

    sp = sub.add_parser("quant-gptq", help="用校准数据做 GPTQ 量化")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--impl", default="scratch", choices=["scratch", "lib"],
                    help="scratch 使用仓库中的 PyTorch 实现（默认），lib 调用外部量化库")
    sp.add_argument("--bits", type=int, default=4, help="量化位宽（默认 4）")
    sp.add_argument("--group-size", type=int, default=128, help="每组权重数（默认 128）")
    sp.add_argument("--percdamp", type=float, default=0.01)
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--calib-size", type=int, default=16)
    sp.add_argument("--calib-chars", type=int, default=200_000)
    sp.add_argument("--restore", action="store_true")
    sp.add_argument("--act-order", action="store_true",
                    help="按 Hessian 对角元素从大到小处理权重列（仅 scratch）")
    sp.add_argument("--eval", action="store_true", help="量化后计算 PPL")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_quant_gptq)

    sp = sub.add_parser("quant-awq", help="AWQ（需 autoawq）")
    add_model_args(sp)
    sp.add_argument("--bits", type=int, default=4, help="量化位宽（默认 4）")
    sp.add_argument("--group-size", type=int, default=128, help="每组权重数（默认 128）")
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--calib-chars", type=int, default=200_000)
    sp.add_argument("--save", default="outputs/awq_model")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_quant_awq)

    sp = sub.add_parser("speed", help="分别测量前向计算和生成的吞吐量")
    add_model_args(sp)
    sp.add_argument("--seqlen", type=int, default=1024)
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_speed)

    sp = sub.add_parser("report", help="把实验目录里的 JSON 记录汇总成对照表")
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--out", default="results/table.md")
    sp.add_argument("--plot", action="store_true")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("loss-report", help="逐层估计不同剪枝和量化设置的损失")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--calib-size", type=int, default=16)
    sp.add_argument("--chunk", type=int, default=0,
                    help="每批处理的层数。内存不足时可调小，默认 0 表示一次处理所有层")
    sp.add_argument("--quant-impl", default="rtn", choices=["rtn", "gptq"])
    sp.add_argument("--prune-mode", default="static", choices=["static", "dynamic"])
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_loss_report)

    sp = sub.add_parser("allocate", help="按目标平均位宽为每层选择压缩方案")
    sp.add_argument("--losses", required=True, help="loss-report 产出的 JSON")
    sp.add_argument("--target-bits", type=float, default=2.5)
    sp.add_argument("--granularity", type=float, default=0.25)
    sp.add_argument("--strategy", default="dp",
                    help="dp（默认）、greedy 或固定配置，例如 uniform:w4g128")
    sp.add_argument("--plot", action="store_true", help="绘制每层的压缩配置")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_allocate)

    sp = sub.add_parser("apply-alloc", help="应用逐层配置并测量压缩后的 PPL")
    add_model_args(sp); add_eval_args(sp)
    sp.add_argument("--alloc", required=True, help="allocate 产出的 JSON")
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--calib-size", type=int, default=16)
    sp.add_argument("--chunk", type=int, default=0)
    sp.add_argument("--percdamp", type=float, default=0.01)
    sp.add_argument("--save", default=None, help="保存压缩后的模型和配置清单")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_apply_alloc)

    sp = sub.add_parser("smooth-alpha", help="比较 SmoothQuant W8A8 在不同 α 下的误差")
    add_model_args(sp)
    sp.add_argument("--calib-dataset", default="wikitext2:train")
    sp.add_argument("--seqlen", type=int, default=2048, help="每个窗口的 token 数（默认 2048）")
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--calib-size", type=int, default=8)
    sp.add_argument("--alphas", type=float, nargs="*",
                    default=[0.4, 0.5, 0.6, 0.7, 0.8])
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_smooth_alpha)

    sp = sub.add_parser("spec-bench", help="比较投机解码和贪心解码的输出与耗时")
    sp.add_argument("--model", required=True, help="target 模型")
    sp.add_argument("--draft", required=True, help="draft 模型")
    sp.add_argument("--device", default="auto"); sp.add_argument("--dtype", default="auto")
    sp.add_argument("--prompt", default="The meaning of life is")
    sp.add_argument("--k", type=int, default=4)
    sp.add_argument("--max-new", type=int, default=128)
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_spec_bench)

    sp = sub.add_parser("eval-mmlu", help="按选项的似然评测 MMLU 子集")
    add_model_args(sp)
    sp.add_argument("--n", type=int, default=500)
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_eval_mmlu)

    sp = sub.add_parser("report-card", help="按模型名筛选记录，生成 Markdown 报告")
    sp.add_argument("--model-key", required=True, help="模型名子串，如 0.5B")
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--out", default=None)
    sp.set_defaults(fn=cmd_report_card)

    args = p.parse_args(argv)
    seed_everything(args.seed if hasattr(args, "seed") else 42)
    return args.fn(args)


if __name__ == "__main__":
    main()
