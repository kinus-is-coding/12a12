import argparse
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from workflow import MODEL_ID, SUBMISSION_CONFIG, build_prompt_messages, new_report_dir, write_report_json

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_model_output(raw_text: str):
    if not raw_text or not isinstance(raw_text, str):
        return {}, False
    text = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1] if "{" in text and "}" in text else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass
    return {}, False


def _norm_val(v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    return re.sub(r"\s+", " ", str(v)).strip()


def values_match(p, g, threshold: float = 0.9) -> bool:
    p, g = _norm_val(p), _norm_val(g)
    if g is None:
        return p is None
    if p is None:
        return False
    if isinstance(g, bool):
        return p == g if isinstance(p, bool) else (str(p).lower() == str(g).lower())
    ps, gs = str(p), str(g)
    if ps == gs:
        return True
    ml = max(len(ps), len(gs))
    return (1.0 - Levenshtein.distance(ps, gs) / ml) >= threshold if ml > 0 else True


def _align_flatten(pred, gt, prefix=""):
    pf, gf = {}, {}
    if isinstance(gt, dict):
        pd = pred if isinstance(pred, dict) else {}
        for k in list(gt.keys()) + [x for x in pd.keys() if x not in gt]:
            path = f"{prefix}.{k}" if prefix else str(k)
            a, b = _align_flatten(pd.get(k), gt.get(k), path)
            pf.update(a); gf.update(b)
        return pf, gf
    if isinstance(gt, list):
        pl = pred if isinstance(pred, list) else []
        if all(isinstance(x, dict) for x in gt) and all(isinstance(x, dict) for x in pl) and pl and gt:
            sim = np.zeros((len(pl), len(gt)))
            for i, pr in enumerate(pl):
                for j, gr in enumerate(gt):
                    ks = set(gr.keys())
                    sim[i, j] = sum(1 for k in ks if k in pr and values_match(pr[k], gr[k])) / max(len(ks), len(pr), 1)
            ri, ci = linear_sum_assignment(-sim)
            mp, mg = set(ri.tolist()), set(ci.tolist())
            for r, c in zip(ri, ci):
                a, b = _align_flatten(pl[r], gt[c], f"{prefix}[{c}]")
                pf.update(a); gf.update(b)
            for j in range(len(gt)):
                if j not in mg:
                    _, b = _align_flatten(None, gt[j], f"{prefix}[{j}]"); gf.update(b)
            for i in range(len(pl)):
                if i not in mp:
                    a, _ = _align_flatten(pl[i], None, f"{prefix}[extra_{i}]"); pf.update(a)
            return pf, gf
        for idx in range(max(len(pl), len(gt))):
            a, b = _align_flatten(pl[idx] if idx < len(pl) else None, gt[idx] if idx < len(gt) else None, f"{prefix}[{idx}]")
            pf.update(a); gf.update(b)
        return pf, gf
    if pred is not None:
        pf[prefix] = pred
    if gt is not None or (prefix and pred is None):
        if not (gt is None and pred is not None):
            gf[prefix] = gt
    return pf, gf


def score_part1_sample(pred: dict, gt: dict) -> dict:
    pf, gf = _align_flatten(pred if isinstance(pred, dict) else {}, gt)
    tp = fp = fn = 0
    for k, gv in gf.items():
        if gv is None:
            if k in pf and pf[k] is not None:
                fp += 1
        elif k in pf and pf[k] is not None:
            if values_match(pf[k], gv):
                tp += 1
            else:
                fp += 1; fn += 1
        else:
            fn += 1
    for k, pv in pf.items():
        if k not in gf and pv is not None:
            fp += 1
    if tp == fp == fn == 0:
        return {"score": 1.0}
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"score": (2 * p * r / (p + r)) if (p + r) else 0.0}


def score_part2_sample(pred: dict, gt: dict) -> dict:
    pd = pred if isinstance(pred, dict) else {}
    if not gt:
        return {"f1_schema": 1.0, "f1_pair": 1.0, "score": 1.0} if not pd else {"f1_schema": 0.0, "f1_pair": 0.0, "score": 0.0}
    pf, gf = _align_flatten(pd, gt)
    pk, gk = set(pf.keys()), set(gf.keys())
    ktp = len(pk & gk)
    ps, rs = (ktp / len(pk) if pk else 0.0), (ktp / len(gk) if gk else 0.0)
    f1_s = (2 * ps * rs / (ps + rs)) if (ps + rs) else 0.0
    ptp = sum(1 for k in (pk & gk) if values_match(pf[k], gf[k]))
    pp, rp = (ptp / len(pk) if pk else 0.0), (ptp / len(gk) if gk else 0.0)
    f1_p = (2 * pp * rp / (pp + rp)) if (pp + rp) else 0.0
    return {"f1_schema": f1_s, "f1_pair": f1_p, "score": 0.3 * f1_s + 0.7 * f1_p}


def evaluate_predictions(records: list) -> dict:
    p1 = [r["metrics"]["score"] for r in records if r["task"] == "part1_schema_guided"]
    p2 = [r["metrics"]["score"] for r in records if r["task"] == "part2_schema_induction"]
    m1, m2 = (float(np.mean(p1)) if p1 else 0.0), (float(np.mean(p2)) if p2 else 0.0)
    final = 0.4 * m1 + 0.6 * m2 if (p1 and p2) else (m1 or m2)
    return {"num_samples": len(records), "score_p1": m1, "score_p2": m2, "final_score": final}


def document_features(value):
    if isinstance(value, (dict, list)):
        children = value.values() if isinstance(value, dict) else value
        features = [document_features(child) for child in children]
        table_rows = len(value) if isinstance(value, list) and all(isinstance(x, dict) for x in value) else 0
        return any(has_null for has_null, _ in features), max([table_rows] + [rows for _, rows in features])
    return value is None, 0


def evaluation_report(records):
    report = evaluate_predictions(records)
    report["valid_json_rate"] = float(np.mean([r["valid_json"] for r in records]))
    report["num_at_output_limit"] = sum(r["hit_output_limit"] for r in records)

    subgroups = {
        "with_null": [r for r in records if r["has_null"]],
        "without_null": [r for r in records if not r["has_null"]],
        "table_5_plus_rows": [r for r in records if r["gold_table_rows"] >= 5],
    }
    report["breakdown"] = {name: evaluate_predictions(group) for name, group in subgroups.items() if group}
    report["task_counts"] = {
        task: sum(r["task"] == task for r in records) for task in sorted({r["task"] for r in records})
    }
    report["by_domain"] = {
        domain: evaluate_predictions([r for r in records if r["domain"] == domain])
        for domain in sorted({r["domain"] for r in records})
    }
    report["lowest_scoring_samples"] = [
        {key: sample[key] for key in ("sample_id", "dataset_index", "task", "domain", "valid_json", "metrics")}
        for sample in sorted(records, key=lambda r: r["metrics"]["score"])[:5]
    ]
    return report


def run_evaluation(model, tokenizer, dataset, config=SUBMISSION_CONFIG, max_new_tokens=1024, stage="eval", report_root="eval_reports", model_ref=None):
    if not len(dataset):
        raise ValueError("Tập chấm đang trống.")

    import torch

    report_dir = new_report_dir(report_root, stage)
    print(f"Báo cáo lượt chấm: {report_dir.resolve()}", flush=True)
    records = []
    evaluation_id = hashlib.sha256()
    started = perf_counter()

    with (report_dir / "predictions.jsonl").open("w", encoding="utf-8") as log:
        for index, sample in enumerate(dataset):
            image = sample["image"].convert("RGB")
            schema = sample.get("schema_json")
            gt_dict = json.loads(sample["ground_truth_json"])
            domain = sample.get("domain", "unspecified")
            identity = [sample["sample_id"], sample["task"], domain, schema, gt_dict]
            evaluation_id.update((json.dumps(identity, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))

            msgs = build_prompt_messages(sample, config=config, include_image_obj=False)
            input_text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = tokenizer(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
            sample_started = perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            input_tokens = inputs["input_ids"].shape[1]
            output_ids = out_ids[0][input_tokens:]
            raw_out = tokenizer.decode(output_ids, skip_special_tokens=True)
            pred_dict, valid = parse_model_output(raw_out)
            task = sample["task"]
            score_sample = score_part1_sample if task == "part1_schema_guided" else score_part2_sample
            has_null, gold_rows = document_features(gt_dict)
            _, pred_rows = document_features(pred_dict)

            record = {
                "sample_id": sample["sample_id"],
                "source_image": sample.get("source_image"),
                "dataset_index": index,
                "task": task,
                "domain": domain,
                "schema_json": schema,
                "ground_truth": gt_dict,
                "prediction": pred_dict,
                "raw_output": raw_out,
                "valid_json": valid,
                "metrics": score_sample(pred_dict, gt_dict),
                "has_null": has_null,
                "gold_table_rows": gold_rows,
                "predicted_table_rows": pred_rows,
                "image_size": list(image.size),
                "input_tokens": input_tokens,
                "output_tokens": len(output_ids),
                "hit_output_limit": len(output_ids) >= max_new_tokens,
                "inference_seconds": round(perf_counter() - sample_started, 3),
            }
            records.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(dataset):
                print(f"Đã chấm {index + 1}/{len(dataset)} ảnh", flush=True)

    summary = evaluation_report(records)
    summary.update(
        stage=stage,
        model_ref=model_ref,
        eval_set_id=evaluation_id.hexdigest(),
        dataset_fingerprint=getattr(dataset, "_fingerprint", None),
        evaluation_seconds=round(perf_counter() - started, 2),
        generation={"max_new_tokens": max_new_tokens, "do_sample": False},
        config=config,
    )
    write_report_json(report_dir / "summary.json", summary)
    print("Điểm theo domain:", json.dumps(summary["by_domain"], ensure_ascii=False, indent=2))
    print(f"Đã lưu {report_dir / 'summary.json'}")
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Chấm model gốc hoặc LoRA đã lưu trên GPU.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["quick", "bill_full"], default="quick")
    parser.add_argument("--domain", choices=["bill", "eve"])
    parser.add_argument("--adapter", help="Đường dẫn adapter hoặc model ID trên Hugging Face.")
    parser.add_argument("--config", type=Path, help="Mặc định lấy config cạnh thư mục adapter hoặc dùng prompt gốc.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from unsloth import FastVisionModel
    import torch
    from datasets import load_from_disk

    if not torch.cuda.is_available():
        parser.error("Bật GPU trước khi chấm.")
    if not (args.data / "data_manifest.json").is_file():
        parser.error("Thiếu data_manifest.json. Chạy prepare_data.py trước.")
    dataset = load_from_disk(str(args.data / args.split))
    if args.domain:
        dataset = dataset.filter(lambda domain: domain == args.domain, input_columns=["domain"])
    if not len(dataset):
        parser.error("Tập chấm đang trống sau khi lọc.")

    config_path = args.config
    if config_path is None and args.adapter:
        adjacent = Path(args.adapter).parent / "submission_config.json"
        if adjacent.is_file():
            config_path = adjacent
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path else SUBMISSION_CONFIG
    model_ref = args.adapter or MODEL_ID
    model, tokenizer = FastVisionModel.from_pretrained(
        model_ref, load_in_4bit=torch.cuda.get_device_properties(0).total_memory < 24 * 1024**3,
    )
    FastVisionModel.for_inference(model)
    summary, _ = run_evaluation(
        model, tokenizer, dataset, config=config,
        max_new_tokens=config["sampling_params"]["max_tokens"],
        stage=args.split, report_root=args.output, model_ref=model_ref,
    )
    print("ID tập chấm:", summary["eval_set_id"])


if __name__ == "__main__":
    main()
