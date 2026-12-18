# AIC Frame Explorer

Hệ thống tìm khoảnh khắc trong kho video tin tức (AIC/HCMAI) bằng mô tả tiếng Việt hoặc
tiếng Anh, ảnh mẫu, chữ trên màn hình (OCR) và lời nói (ASR). Hình ảnh được mã hóa bằng
**SigLIP2 giant-opt-patch16-384** (vector 1536 chiều).

## Cần gì để chạy

1. **Mã nguồn**: repo này.
2. **Vector đã trích sẵn**: tải file `siglip2-giant-opt-patch16-384_features.tar` (~970 MB) tại
   https://drive.google.com/drive/folders/19vCJ04MLzUIs5NDUS6rJ1OhUr3hDDEMT?usp=sharing
   rồi giải nén:
   ```
   tar -xf siglip2-giant-opt-patch16-384_features.tar -C data/features_v2
   ```
3. **Dữ liệu gốc của cuộc thi** đặt trong `data/`: `manifest.json`, `metadata/`, `keyframe/`,
   `videos/`, `ocr/`, `asr/`, `shot_additions/{keyframe,metadata}/`.
4. **Python** có NumPy, PyTorch, Pillow, Transformers; **FFmpeg/ffprobe** trong PATH.
   Nên có GPU NVIDIA (đã chạy tốt trên RTX 4050 6 GB, RAM 16 GB).

## Chạy

```
python app.py --download-model                        # lần đầu: tải model (~7 GB)
python -X utf8 -B app.py --device cuda --open         # mở http://127.0.0.1:8765
```

Lần chạy đầu tự tạo chỉ mục trong `.aic-runtime/v2` (khoảng 1–2 phút).
Trên Windows có thể nhấp đúp `START-AIC-GPU.cmd` (dùng môi trường conda `jetbot`).
Muốn dùng **Tìm với LLM**, tạo file `.env` cạnh `app.py` với dòng `OPENAI_API_KEY=...`.

## Dùng

- Nhập mô tả cảnh, mỗi lần nhập là một sự kiện; chọn **Sau sự kiện trước** để nối chuỗi cảnh.
- Ô **Chữ hoặc lời nói** tìm trong OCR/ASR; dán ảnh bằng `Ctrl+V` để tìm cảnh giống ảnh.
- **Bộ lọc** giới hạn theo video (`L01_V001`), cụm (`L24`) hoặc nhiều mục (`L23, L24`).
- Bấm **Chọn frame đang xem** để lấy Video ID, mili giây hoặc JSON nộp bài (KIS / Hỏi đáp).

Kiểm tra nhanh: `python -X utf8 -B check_aic.py --encoder --cuda`.
