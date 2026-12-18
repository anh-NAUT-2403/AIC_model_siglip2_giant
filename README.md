# AIC Frame Explorer

**Vector SigLIP2 giant đã trích sẵn (Google Drive):**
https://drive.google.com/drive/folders/19vCJ04MLzUIs5NDUS6rJ1OhUr3hDDEMT

Repo này chỉ chứa mã nguồn. Thư mục Drive trên chỉ chứa file vector
`siglip2-giant-opt-patch16-384_features.tar` (khoảng 970 MB, 315.801 vector 1536 chiều,
float16), để không phải chạy lại bước trích xuất trên Colab. Giải nén vào `data/features_v2/`:

```
tar -xf siglip2-giant-opt-patch16-384_features.tar -C data/features_v2
```

- Phần còn lại của `data/` (`manifest.json`, `metadata/`, `keyframe/`, `videos/`, `ocr/`, `asr/`,
  `shot_additions/{keyframe,metadata}/`) lấy từ bộ dữ liệu gốc của cuộc thi.
- Model `google/siglip2-giant-opt-patch16-384`: chạy `python app.py --download-model`
  (khoảng 7 GB, lưu vào `.aic-runtime/huggingface`).
- Chỉ mục `.aic-runtime/v2` tự tạo ở lần chạy đầu (khoảng 1,5 phút).
- Tạo file `.env` với dòng `OPENAI_API_KEY=` nếu dùng **Tìm với LLM**.

Nhấp đúp `START-AIC.cmd` hoặc chạy `python -X utf8 -B app.py` rồi mở
`http://127.0.0.1:8765`. Giữ cửa sổ dòng lệnh mở trong lúc sử dụng.

Ứng dụng dùng Python, NumPy, PyTorch, Pillow, Transformers và FFmpeg/ffprobe
trong PATH. Lần đầu, ứng dụng tạo chỉ mục từ `data` vào `.aic-runtime/v1`.
Nếu chưa có checkpoint SigLIP2, chạy `python app.py --download-model`.

Để chạy cả hai encoder trên GPU, nhấp đúp `START-AIC-GPU.cmd`. Launcher dùng
Python trong môi trường Miniconda `jetbot` và báo lỗi nếu PyTorch không thấy
CUDA. Nếu đã kích hoạt môi trường `jetbot`, có thể chạy trực tiếp
`python -X utf8 -B app.py --device cuda --open`. Lệnh
`python -X utf8 -B check_aic.py --encoder --cuda` kiểm tra cả hai encoder
trên dữ liệu thật. Chỉ mục vector và tìm OCR/ASR dùng lại dữ liệu local.

- **Tìm bằng tiếng Việt** · Dán nguyên đề hoặc dán ảnh bằng `Ctrl+V`. Mỗi lần nhập là
  một sự kiện; hệ thống không tự tách thành nhiều cảnh. Các dấu hiệu như “nhắc đến” và
  dấu ngoặc kép giúp tách cụm chữ trên màn hình hoặc lời nói khỏi phần mô tả hình ảnh.
  Xem kết quả trong **Chuỗi gợi ý**. Mặc định câu mới bắt đầu lượt tìm mới.
  Chọn **Sau sự kiện trước** hoặc **Cùng sự kiện** để bổ sung vào lượt hiện tại.
- **Tìm với LLM** · Bấm **Tìm với LLM ↗** để mở tab riêng, dán nguyên đề rồi
  bấm **Viết lại và tìm**. Máy chủ gửi phần đề bài tới OpenAI và dùng bản viết
  lại bằng tiếng Việt để tìm trên kho video cục bộ. LLM tự chọn và phối hợp
  tìm hình ảnh (vector), chữ trên màn hình (OCR) và lời nói (ASR) cho từng cảnh. Có thể sửa mô tả cảnh hoặc
  chữ và lời nói rồi bấm **Tìm lại với bản đã sửa**. Bước sửa dùng bộ tìm cục bộ.
  Mở file `.env` cạnh `app.py`, dán khóa sau `OPENAI_API_KEY=` rồi lưu.
  Mỗi lượt viết lại ưu tiên khóa trong file, sau đó mới dùng biến môi trường. Mặc định dùng
  `gpt-6.2-sol`. Đặt `AIC_LLM_MODEL` để chọn mô hình OpenAI hỗ trợ Structured Outputs.
  Trên Windows, sau khi đổi khóa trong biến môi trường người dùng, đóng máy chủ AIC
  và mở lại bằng `START-AIC.cmd` hoặc `START-AIC-GPU.cmd`.
- **Chữ hoặc lời nói trong video** · Nhập phần câu bạn nhớ để tìm cả chữ trên
  màn hình lẫn lời nói. Các thẻ kết quả có bằng chứng chữ sẽ hiện đoạn trích và
  tô sáng phần khớp. **Bộ lọc** cho phép giới hạn khoảng cách giữa các cảnh và phạm vi tìm:
  một video (`L01_V001`), một cụm (`L24`) hoặc nhiều mục cách nhau bằng dấu phẩy (`L23, L24`).
- **Kiểm tra kết quả** · Bấm ảnh để mở video gốc, kéo thanh tua hoặc bấm
  **Xem từ 10 giây trước**. Bấm mốc đề xuất để trở lại frame tìm thấy. Dùng
  phím mũi tên để bước từng frame, hoặc nhập số frame rồi nhấn Enter.
- **Chốt đáp án** · Bấm **Chọn frame đang xem**, rồi sao chép riêng Video ID,
  mili giây, cả hai giá trị hoặc JSON theo form KIS.
- **QA** · Chuyển sang **Hỏi đáp**, tìm đoạn bằng chứng, chọn dòng OCR/ASR hoặc
  nhập câu trả lời, chọn frame và sao chép JSON theo form QA.
