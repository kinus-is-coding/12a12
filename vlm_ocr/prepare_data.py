import argparse
from collections import Counter
import json
from pathlib import Path
import random

from datasets import DatasetDict, Image, concatenate_datasets, load_dataset
from huggingface_hub import HfApi

from workflow import write_report_json

BILL_DATASET = "minhduc168/dataset-origin-vlm-extract-bill"
EVE_DATASET = "ysmeta/EVE-Train-NPL-1.1"


def build_data(bill_revision, eve_revision, eve_train_limit=200, bill_eval_limit=10, eve_eval_limit=20):
    ds = load_dataset(
        BILL_DATASET, split="train", revision=bill_revision
    )

    # Chia theo ảnh nguồn trước khi tạo mẫu P1.
    sources = sorted(set(ds["source_image"]))
    random.Random(42).shuffle(sources)
    eval_sources = set(sources[:max(1, len(sources) // 5)])

    train_raw = ds.filter(lambda source: source not in eval_sources, input_columns=["source_image"])
    eval_raw = ds.filter(lambda source: source in eval_sources, input_columns=["source_image"])

    fields = ["ten_dich_vu", "so_luong", "don_gia", "thanh_tien"]
    schema = {"items": [{key: "string | null" for key in fields}]}

    def to_p1(row, idx):
        items = [
            {key: item.get(key) or None for key in fields}
            for item in row["master_data"]
        ]
        return {
            "sample_id": f"{row['source_image']}:{idx}",
            "task": "part1_schema_guided",
            "domain": "bill",
            "schema_json": json.dumps(schema, ensure_ascii=False),
            "ground_truth_json": json.dumps({"items": items}, ensure_ascii=False),
        }


    train_raw = train_raw.shuffle(seed=42)
    eval_raw = eval_raw.shuffle(seed=42)
    if not set(train_raw["source_image"]).isdisjoint(eval_raw["source_image"]):
        raise ValueError("Có ảnh hóa đơn xuất hiện trong cả train và eval.")

    sample_columns = [
        "image", "source_image", "sample_id", "task", "domain",
        "schema_json", "ground_truth_json",
    ]


    def map_samples(raw, converter):
        # Giữ ảnh dưới dạng bytes/path lúc tạo nhãn, chỉ giải mã khi cần dùng.
        mapped = raw.cast_column("image", Image(decode=False)).map(converter, with_indices=True)
        return mapped.select_columns(sample_columns).cast_column("image", Image())


    bill_train_ds = map_samples(train_raw, to_p1)
    bill_eval_full_ds = map_samples(eval_raw, to_p1)
    bill_eval_ds = bill_eval_full_ds.select(range(min(bill_eval_limit, len(bill_eval_full_ds))))

    eve_raw = load_dataset(EVE_DATASET, split="train", revision=eve_revision).cast_column("image", Image(decode=False))
    eve_vi = eve_raw.filter(lambda lang: lang == "vi", input_columns=["lang"])
    eve_fields = ["so_van_ban", "ngay_van_ban", "tieu_de", "hdtd_so", "no_goc", "no_lai", "tong_du_no", "gcn_so"]
    eve_schema = {key: "string | null" for key in eve_fields}


    def to_eve_p1(row, idx):
        path = row["image"].get("path")
        source = Path(path).name if path else f"{row['split_role']}:{idx}"
        return {
            "source_image": source,
            "sample_id": f"eve:{source}",
            "task": "part1_schema_guided",
            "domain": "eve",
            "schema_json": json.dumps(eve_schema, ensure_ascii=False),
            "ground_truth_json": json.dumps({key: row[key] or None for key in eve_fields}, ensure_ascii=False),
        }


    eve_train = eve_vi.filter(lambda role: role == "train", input_columns=["split_role"]).shuffle(seed=42)
    eve_eval = eve_vi.filter(lambda role: role == "heldout", input_columns=["split_role"]).shuffle(seed=42)
    eve_train_ds = map_samples(eve_train.select(range(min(eve_train_limit, len(eve_train)))), to_eve_p1)
    eve_eval_ds = map_samples(eve_eval.select(range(min(eve_eval_limit, len(eve_eval)))), to_eve_p1)
    if not len(eve_train_ds) or not len(eve_eval_ds):
        raise ValueError("Cần ảnh EVE tiếng Việt ở cả train và heldout.")
    if not set(eve_train_ds["source_image"]).isdisjoint(eve_eval_ds["source_image"]):
        raise ValueError("Có ảnh EVE xuất hiện trong cả train và eval.")

    train_ds = concatenate_datasets([bill_train_ds, eve_train_ds]).shuffle(seed=42)
    eval_ds = concatenate_datasets([bill_eval_ds, eve_eval_ds])


    return DatasetDict(train=train_ds, quick=eval_ds, bill_full=bill_eval_full_ds)


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị data P1 hóa đơn + EVE một lần.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eve-train", type=int, default=200)
    parser.add_argument("--bill-eval", type=int, default=10)
    parser.add_argument("--eve-eval", type=int, default=20)
    args = parser.parse_args()
    if min(args.eve_train, args.bill_eval, args.eve_eval) < 1:
        parser.error("Số mẫu phải lớn hơn 0.")
    if args.output.exists():
        parser.error(f"{args.output} đã tồn tại. Dùng đường dẫn mới để giữ tập cũ.")

    hub = HfApi()
    revisions = {name: hub.dataset_info(name).sha for name in (BILL_DATASET, EVE_DATASET)}
    data = build_data(revisions[BILL_DATASET], revisions[EVE_DATASET], args.eve_train, args.bill_eval, args.eve_eval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.save_to_disk(str(args.output))
    manifest = {
        "source_revisions": revisions,
        "split_seed": 42,
        "counts": {split: dict(Counter(ds["domain"])) for split, ds in data.items()},
        "sample_ids": {split: list(ds["sample_id"]) for split, ds in data.items()},
    }
    write_report_json(args.output / "data_manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Data: {args.output.resolve()}")


if __name__ == "__main__":
    main()
