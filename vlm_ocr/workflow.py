import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

MODEL_ID = "unsloth/Qwen2-VL-2B-Instruct"

PART1_SYSTEM_PROMPT = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt. "
    "Hãy đọc ảnh tài liệu và điền giá trị vào đúng JSON Schema được cung cấp.\n"
    "Quy tắc: (1) Ánh xạ ngữ nghĩa từ nhãn trên ảnh sang key trong schema; "
    "(2) Trả về null nếu trường không có trên ảnh, bị che hoặc ô trống; "
    "(3) Nếu có trường 'is_total_valid', kiểm tra phép tính tổng trên ảnh và trả về true/false; "
    "(4) Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

PART2_SYSTEM_PROMPT = (
    "Bạn là hệ thống Schema Induction tiếng Việt tuân thủ Hybrid Rulebook.\n"
    "1. Đổi nhãn trên ảnh thành key bằng viết thường, bỏ dấu (đ -> d), thay ký tự đặc biệt/khoảng trắng bằng '_'.\n"
    "2. Chỉ trích xuất 3 vùng không nhãn: 'document_title', 'header_info', 'footer_note' (không có thì không sinh).\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ hoàn toàn -> {}.\n"
    "5. Mục trùng nhãn (Bên A / Bên B) gom thành nested object; bảng biểu dạng List[Dict]; ô trống -> null.\n"
    "Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

SUBMISSION_CONFIG = {
    "base_model": "Qwen/Qwen2-VL-2B-Instruct",
    "lora_path": "qwen2_vl_2b_ocr_lora",
    "prompts": {
        "part1_schema_guided": {
            "system_prompt": PART1_SYSTEM_PROMPT,
            "user_prompt_template": "Hãy trích xuất thông tin từ ảnh tài liệu theo đúng JSON Schema sau:\n{schema}\nChỉ trả về JSON hợp lệ.",
        },
        "part2_schema_induction": {
            "system_prompt": PART2_SYSTEM_PROMPT,
            "user_prompt_template": "Hãy trích xuất toàn bộ thông tin tài liệu trong ảnh thành JSON theo đúng bộ quy tắc. Chỉ trả về JSON hợp lệ.",
        },
    },
    "sampling_params": {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "repetition_penalty": 1.0,
        "max_tokens": 1024,
        "enable_thinking": False,
    },
}

def build_prompt_messages(sample, config=SUBMISSION_CONFIG, include_image_obj=True):
    task = sample["task"]
    if task == "part1_schema_guided":
        p_cfg = config["prompts"]["part1_schema_guided"]
        user_text = p_cfg["user_prompt_template"].replace("{schema}", sample["schema_json"])
    else:
        p_cfg = config["prompts"]["part2_schema_induction"]
        user_text = p_cfg["user_prompt_template"]

    user_content = [{"type": "image", "image": sample["image"]}] if include_image_obj else [{"type": "image"}]
    user_content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": p_cfg["system_prompt"]},
        {"role": "user", "content": user_content},
    ]


def convert_to_conversation(sample):
    msgs = build_prompt_messages(sample, include_image_obj=True)
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": sample["ground_truth_json"]}]})
    return {"messages": msgs}



def new_report_dir(root, label):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{timestamp}_{label}_", dir=root))


def write_report_json(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
