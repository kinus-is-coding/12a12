# VLM/OCR Patch 1.3

Thư mục này tách phần chuẩn bị dữ liệu, fine-tune và chấm model. Notebook baseline cũ nằm ở thư mục gốc repo.

## 1. Chuẩn bị dữ liệu một lần

Mở [train.ipynb trên Colab](https://colab.research.google.com/github/kinus-is-coding/12a12/blob/vlm-ocr-patch-1-3/vlm_ocr/train.ipynb) rồi chạy cell cấu hình để mount Drive và tải mã từ GitHub. Nếu chuẩn bị data trên Colab CPU, thêm cell sau và chạy một lần:

```python
%pip install -q datasets pillow
!python prepare_data.py --output "{DATA_DIR}"
```

Script cũng chạy được trên CPU. Từ thư mục `vlm_ocr` trên máy có Python:

```powershell
python -m pip install datasets pillow
python prepare_data.py --output data_patch_1_3
```

Nếu chạy local, tải nguyên thư mục `data_patch_1_3` lên `MyDrive/vlm_ocr_runs`. Bộ dữ liệu lưu ba tập: `train`, `quick` (10 ảnh bill cũ và tối đa 20 ảnh EVE heldout), `bill_full` (196 ảnh bill). `data_manifest.json` ghi revision nguồn và danh sách mẫu của từng tập. Đổi đường dẫn đầu ra khi tạo bộ dữ liệu mới để giữ nguyên tập chấm cũ.

## 2. Fine-tune trên Colab GPU

Chọn runtime GPU rồi chạy cell cấu hình, cell cài dependencies và cell train. Cấu hình mặc định là một epoch. Đặt `MAX_STEPS = 10` trong cell cấu hình nếu chỉ cần kiểm tra lượt chạy ngắn. Notebook lưu adapter, config, manifest và log loss trong một thư mục riêng dưới `MyDrive/vlm_ocr_runs`.

## 3. Chấm adapter đã lưu

Dùng Colab GPU khác, hoặc restart session sau khi lưu adapter để giải phóng VRAM. Chạy lại cell mount Drive và cài dependencies nếu runtime mới chưa có. Thay đường dẫn `ADAPTER` bằng đường dẫn đã in khi lưu model:

```python
ADAPTER = "/content/drive/MyDrive/vlm_ocr_runs/THU_MUC_RUN/adapter"
!python evaluate.py --data "{DATA_DIR}" --adapter "{ADAPTER}" --split quick --output "{PROJECT_DIR / 'eval_reports'}"
```

- Chấm mốc EVE bằng adapter 1.2 với `--split quick --domain eve`. Dùng lại lựa chọn đó khi chấm 1.3 để so trực tiếp.
- Chấm cả bill và EVE bằng `--split quick`, hoặc đủ 196 ảnh bill bằng `--split bill_full`.
- Bỏ `--adapter` để chấm model gốc. Ghi đè config bằng `--config` nếu adapter cũ dùng prompt riêng. Đổi `lora_path` sang ID repo Hugging Face khi đóng gói bài nộp.

`summary.json` ghi điểm và số mẫu từng domain. `predictions.jsonl` ghi đáp án, dự đoán, điểm và token từng ảnh. So sánh hai lượt có cùng `eval_set_id`. Hàm tính điểm được lấy từ notebook BTC để giữ mốc so sánh cũ.
