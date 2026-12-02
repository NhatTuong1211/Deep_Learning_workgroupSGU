"""Chia tập train/val/test (stratified theo 37 giống) và kiểm tra rò rỉ dữ liệu.

Chạy từ terminal (ở bất kỳ thư mục nào bên trong dự án):
    python members/TV1_ThuyLinh/code/split_data.py              # chia + ghi file
    python members/TV1_ThuyLinh/code/split_data.py --verify     # chỉ đối chiếu, không ghi
    python members/TV1_ThuyLinh/code/split_data.py --wandb      # ghi thêm nhật ký W&B

Đầu vào : data/raw/, data/splits/split_config.json, data/splits/excluded.txt
Đầu ra  : data/splits/train|val|test.txt   (danh sách tên file ảnh, sản phẩm bàn giao)
          data/splits/train|val|test.csv   (stem, breed, species, img_path, mask_path;
                                            dataset.py đọc các file này)
          data/splits/split_manifest.json  (hash SHA-256 của các file .txt để đóng băng)
          data/splits/split_config.json    (cập nhật thêm split_counts)

Quy tắc an toàn: split chỉ chốt một lần. Nếu đã có split trên đĩa mà kết quả tính lại
KHÁC thì script dừng, trừ khi dùng --force (khi đó phải tăng data_version và báo cả nhóm).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

from PIL import Image
from sklearn.model_selection import train_test_split

try:
    from .preprocessing import find_raw_dirs
except ImportError:
    from preprocessing import find_raw_dirs

SPLIT_NAMES = ("train", "val", "test")
CSV_FIELDS = ["stem", "breed", "species", "img_path", "mask_path"]


def project_root(start=None):
    """Đi ngược lên đến thư mục có cả data/ và members/ (gốc dự án)."""
    cur = os.path.abspath(start or os.path.dirname(os.path.abspath(__file__)))
    while True:
        if (os.path.isdir(os.path.join(cur, "data"))
                and os.path.isdir(os.path.join(cur, "members"))):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return os.getcwd()
        cur = parent


def breed_of(name):
    """Abyssinian_12.jpg -> Abyssinian ; american_bulldog_5.jpg -> american_bulldog"""
    return os.path.splitext(name)[0].rsplit("_", 1)[0]


def stem_of(name):
    return os.path.splitext(name)[0]


def read_excluded(excluded_path):
    """Tập tên file bị loại (excluded.txt do notebook, Bước 2, tạo ra)."""
    if excluded_path and os.path.exists(excluded_path):
        with open(excluded_path, encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}
    return set()


def list_valid_images(raw_dir="data/raw", excluded_path=None):
    """Ảnh hợp lệ = có đủ cặp ảnh-trimap và không nằm trong excluded.txt."""
    images_dir, trimaps_dir = find_raw_dirs(raw_dir)
    excluded_stems = {stem_of(x) for x in read_excluded(excluded_path)}

    names = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith(".jpg") and not f.startswith("._")
    )
    valid = [
        n for n in names
        if stem_of(n) not in excluded_stems
        and os.path.exists(os.path.join(trimaps_dir, stem_of(n) + ".png"))
    ]
    return valid, images_dir, trimaps_dir


def read_species_map(raw_dir="data/raw"):
    """stem -> 'Cat'/'Dog' theo list.txt (cột 3: 1 = mèo, 2 = chó). Ảnh ngoài list.txt = Unknown."""
    species = {}
    found = glob.glob(os.path.join(raw_dir, "**", "list.txt"), recursive=True)
    if not found:
        return species
    with open(sorted(found)[0], encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 3:
                species[parts[0]] = "Cat" if int(parts[2]) == 1 else "Dog"
    return species


def _content_hash(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return hashlib.md5(im.tobytes() + str(im.size).encode()).hexdigest()


def compute_hashes(names, images_dir):
    return {n: _content_hash(os.path.join(images_dir, n)) for n in names}


def find_content_duplicates(valid, hashes):
    """Các ảnh trùng nội dung vẫn còn trong tập hợp lệ (chỉ cảnh báo, không tự loại:
    quyết định loại ảnh nào thuộc về Bước 2 / excluded.txt)."""
    seen, dups = {}, []
    for n in valid:
        h = hashes[n]
        if h in seen:
            dups.append({
                "file": n,
                "duplicate_of": seen[h],
                "same_breed": breed_of(n) == breed_of(seen[h]),
            })
        else:
            seen[h] = n
    return dups


def split_stratified(names, ratios, seed):
    """Chia theo tỷ lệ trong config, stratify theo giống, seed cố định.
    Công thức test_size giữ giống hệt notebook (Bước 5) để cho cùng kết quả."""
    y = [breed_of(n) for n in names]

    train, tmp, _, y_tmp = train_test_split(
        names, y, test_size=(1.0 - ratios["train"]), stratify=y, random_state=seed
    )
    val, test = train_test_split(
        tmp, test_size=ratios["test"] / (ratios["val"] + ratios["test"]),
        stratify=y_tmp, random_state=seed
    )
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def check_leakage(splits, n_valid, hashes=None):
    """Giao của từng cặp tập, mỗi giống có mặt ở cả 3 tập,
    và (nếu có hashes) trùng nội dung ảnh giữa các tập."""
    sets = {k: set(v) for k, v in splits.items()}

    rep = {
        "overlap_train_val": len(sets["train"] & sets["val"]),
        "overlap_train_test": len(sets["train"] & sets["test"]),
        "overlap_val_test": len(sets["val"] & sets["test"]),
        "total_matches_valid": sum(len(v) for v in splits.values()) == n_valid,
    }

    breeds = {k: {breed_of(n) for n in v} for k, v in splits.items()}
    rep["n_breeds_total"] = len(set.union(*breeds.values()))
    rep["n_breeds_in_all_splits"] = len(set.intersection(*breeds.values()))

    if hashes is not None:
        hs = {k: {hashes[n] for n in v} for k, v in splits.items()}
        rep["content_overlap_train_val"] = len(hs["train"] & hs["val"])
        rep["content_overlap_train_test"] = len(hs["train"] & hs["test"])
        rep["content_overlap_val_test"] = len(hs["val"] & hs["test"])

    zero_keys = [k for k in rep if k.startswith(("overlap_", "content_overlap_"))]
    rep["leakage_pass"] = bool(
        all(rep[k] == 0 for k in zero_keys)
        and rep["total_matches_valid"]
        and rep["n_breeds_in_all_splits"] == rep["n_breeds_total"]
    )
    return rep


def failed_checks(report):
    """Trả về dict các kiểm tra thất bại (rỗng nếu đạt)."""
    failed = {
        k: v for k, v in report.items()
        if k.startswith(("overlap_", "content_overlap_")) and v != 0
    }
    if report["n_breeds_in_all_splits"] != report["n_breeds_total"]:
        failed["breeds_in_all_splits"] = (
            f"{report['n_breeds_in_all_splits']}/{report['n_breeds_total']}"
        )
    if not report["total_matches_valid"]:
        failed["total_matches_valid"] = False
    return failed


# ----------------------------------------------------------------------
# Đọc / ghi / đối chiếu với split đã có trên đĩa
# ----------------------------------------------------------------------
def read_existing_stems(splits_dir):
    """Đọc split đang có trên đĩa: ưu tiên .csv, nếu không có thì .txt.
    Trả về {tên_tập: set(stem)} hoặc None nếu chưa có gì."""
    existing = {}
    for name in SPLIT_NAMES:
        csv_path = os.path.join(splits_dir, f"{name}.csv")
        txt_path = os.path.join(splits_dir, f"{name}.txt")
        if os.path.exists(csv_path):
            with open(csv_path, encoding="utf-8", newline="") as f:
                existing[name] = {row["stem"] for row in csv.DictReader(f)}
        elif os.path.exists(txt_path):
            with open(txt_path, encoding="utf-8") as f:
                existing[name] = {stem_of(l.strip()) for l in f if l.strip()}
    return existing or None


def compare_with_existing(splits, existing):
    """'none' | 'identical' | 'different'."""
    if existing is None:
        return "none"
    if set(existing) != set(SPLIT_NAMES):
        return "different"
    for name in SPLIT_NAMES:
        if existing[name] != {stem_of(n) for n in splits[name]}:
            return "different"
    return "identical"


def rel_posix(path):
    return os.path.relpath(path).replace(os.sep, "/")


def build_rows(names, images_dir, trimaps_dir, species_map):
    return [{
        "stem": stem_of(n),
        "breed": breed_of(n),
        "species": species_map.get(stem_of(n), "Unknown"),
        "img_path": rel_posix(os.path.join(images_dir, n)),
        "mask_path": rel_posix(os.path.join(trimaps_dir, stem_of(n) + ".png")),
    } for n in names]


def write_lines(path, items):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(items) + "\n")


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_split(config, raw_dir="data/raw",
              excluded_path="data/splits/excluded.txt",
              splits_dir="data/splits",
              config_path="data/splits/split_config.json",
              check_content=True, force=False, verify=False):
    """Chia tập, kiểm tra rò rỉ, đối chiếu với split cũ rồi (nếu được phép) ghi file."""
    valid, images_dir, trimaps_dir = list_valid_images(raw_dir, excluded_path)

    hashes = compute_hashes(valid, images_dir) if check_content else None
    dups = find_content_duplicates(valid, hashes) if hashes else []

    splits = split_stratified(valid, config["split_ratio"], config["seed"])
    report = check_leakage(splits, len(valid), hashes)

    all_breeds = sorted({breed_of(n) for n in valid})
    report.update({
        "n_valid": len(valid),
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "remaining_duplicates": dups,
        "existing_split": compare_with_existing(splits, read_existing_stems(splits_dir)),
        "written": False,
        "breed_counts": [
            {"breed": b, **{s: sum(breed_of(n) == b for n in splits[s]) for s in SPLIT_NAMES}}
            for b in all_breeds
        ],
    })

    # Không ghi gì nếu chỉ đối chiếu, rò rỉ, hoặc sẽ đổi split đã chốt mà chưa có --force
    if verify or not report["leakage_pass"]:
        return report
    if report["existing_split"] == "different" and not force:
        return report

    os.makedirs(splits_dir, exist_ok=True)
    species_map = read_species_map(raw_dir)
    for name in SPLIT_NAMES:
        write_lines(os.path.join(splits_dir, f"{name}.txt"), splits[name])
        # Split trùng khớp thì giữ nguyên CSV cũ (notebook ghi thêm width/height/aspect_ratio)
        if report["existing_split"] != "identical":
            write_csv(os.path.join(splits_dir, f"{name}.csv"),
                      build_rows(splits[name], images_dir, trimaps_dir, species_map))

    manifest = {
        "data_version": config.get("data_version"),
        "seed": config["seed"],
        "split_ratio": config["split_ratio"],
        "counts": {s: len(splits[s]) for s in SPLIT_NAMES},
        "sha256": {f"{s}.txt": sha256_file(os.path.join(splits_dir, f"{s}.txt"))
                   for s in SPLIT_NAMES},
    }
    with open(os.path.join(splits_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)

    new_config = dict(config)
    new_config["split_counts"] = {
        "total_clean": len(valid),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "excluded": len({stem_of(x) for x in read_excluded(excluded_path)}),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=4, ensure_ascii=False)

    report["written"] = True
    return report


def log_wandb(report, config, entity, project, splits_dir="data/splits"):
    """W&B Run R5_stratified_split (cùng tên với run trong notebook, Bước 5).
    Chỉ dùng khi KHÔNG chạy phần ghi W&B của notebook, để khỏi tạo run trùng."""
    import pandas as pd
    import wandb

    run = wandb.init(
        project=project,
        entity=entity,
        name="R5_stratified_split",
        job_type="split",
        tags=["TV1", "split", f"data_version:{config['data_version']}"],
        config={
            **config,
            "log_id": "P005",
            "work_item": "Stratified Split 70/15/15 & Leakage Check",
            "target_file": "split_data.py",
            "handoff_status": "Pending_Gate2",
        },
        notes=(
            "Chia lại 70/15/15 stratified theo 37 giống, seed=42, không dùng split "
            "chính thức vì chỉ so sánh nội bộ E0-E4 và E0, E3 học từ đầu cần nhiều "
            "dữ liệu train."
        ),
        reinit="finish_previous",
    )

    overlap_total = (report["overlap_train_val"] + report["overlap_train_test"]
                     + report["overlap_val_test"])
    run.log({
        "n_valid": report["n_valid"],
        "n_train": report["n_train"],
        "n_val": report["n_val"],
        "n_test": report["n_test"],
        "overlap_count": overlap_total,
        "content_overlap_total": (
            report.get("content_overlap_train_val", 0)
            + report.get("content_overlap_train_test", 0)
            + report.get("content_overlap_val_test", 0)
        ),
        "remaining_duplicates": len(report["remaining_duplicates"]),
        "n_breeds_in_all_splits": report["n_breeds_in_all_splits"],
        "breed_split_table": wandb.Table(dataframe=pd.DataFrame(report["breed_counts"])),
    })
    run.summary.update({
        "leakage_check": "PASS" if report["leakage_pass"] else "FAIL",
        "decision": "ACCEPT",
        "reason": ("Giao của các tập bằng rỗng, mỗi giống có mặt ở cả 3 tập, "
                   "không trùng nội dung ảnh giữa các tập."),
    })

    artifact = wandb.Artifact(
        name="oxford-pet-splits",
        type="dataset",
        description="Danh sách chia tập train/val/test (stratified 37 giống, seed=42)",
    )
    for fname in ["train.txt", "val.txt", "test.txt", "split_manifest.json", "split_config.json"]:
        artifact.add_file(os.path.join(splits_dir, fname))
    run.log_artifact(artifact)

    run.finish()
    print("[W&B] Hoàn thành Run: R5_stratified_split")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Chia tập + kiểm tra rò rỉ (TV1)")
    ap.add_argument("--config", default="data/splits/split_config.json")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--skip-content-check", action="store_true",
                    help="Bỏ qua băm nội dung ảnh (nhanh hơn, nhưng không phát hiện trùng nội dung)")
    ap.add_argument("--verify", action="store_true",
                    help="Chỉ tính lại và đối chiếu với split trên đĩa, không ghi gì")
    ap.add_argument("--force", action="store_true",
                    help="Cho phép ghi đè split đã có khi kết quả khác (phải tăng data_version)")
    ap.add_argument("--wandb", action="store_true", help="Ghi thêm nhật ký lên W&B")
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    ap.add_argument("--project", default="Oxford-IIIT-Pet-Segmentation")
    args = ap.parse_args()

    os.chdir(project_root())
    print("Thư mục gốc dự án:", os.getcwd())

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    report = run_split(
        config,
        raw_dir=args.raw_dir,
        excluded_path=os.path.join(args.splits_dir, "excluded.txt"),
        splits_dir=args.splits_dir,
        config_path=args.config,
        check_content=not args.skip_content_check,
        force=args.force,
        verify=args.verify,
    )

    brief = {k: v for k, v in report.items()
             if k not in ("breed_counts", "remaining_duplicates")}
    print(json.dumps(brief, indent=2, ensure_ascii=False))

    dups = report["remaining_duplicates"]
    if dups:
        print(f"CẢNH BÁO: còn {len(dups)} ảnh trùng nội dung trong tập hợp lệ "
              "(xử lý bằng excluded.txt ở Bước 2):")
        for d in dups[:20]:
            print("  ", d)
        if any(not d["same_breed"] for d in dups):
            print("CẢNH BÁO: có ảnh trùng nhưng khác giống (xung đột nhãn), nên xem tay.")

    failed = failed_checks(report)
    if failed:
        print("KIỂM TRA RÒ RỈ THẤT BẠI:", failed)
        sys.exit(1)

    status = report["existing_split"]
    if args.verify:
        if status == "identical":
            print("[VERIFY] Khớp hoàn toàn với split trên đĩa.")
            sys.exit(0)
        print(f"[VERIFY] Không khớp: trạng thái split trên đĩa = {status}.")
        sys.exit(3)

    if not report["written"]:
        print("DỪNG: split tính lại KHÁC split đã có trên đĩa. Không ghi đè.\n"
              "Nếu thật sự cần đổi: tăng data_version, báo cả nhóm, rồi chạy lại với --force.")
        sys.exit(2)

    print(f"[Bước 7] Train/Val/Test = {report['n_train']}/{report['n_val']}/"
          f"{report['n_test']} (tổng {report['n_valid']}), Overlap = 0, "
          f"{report['n_breeds_in_all_splits']}/{report['n_breeds_total']} "
          f"giống có mặt ở cả 3 tập")

    if args.wandb:
        log_wandb(report, config, args.entity, args.project, args.splits_dir)


if __name__ == "__main__":
    main()
