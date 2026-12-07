# LAB 21 · Báo cáo (1 trang)

Nhóm: Đỗ Văn Ngọc (cá nhân · MSSV `2A202603391` · lớp `L3A`) · Máy: Google Colab Pro (Tesla T4 GPU 15 GB) · Adapter: `live` (tự train)
Đường: LogiX (train contract A `tool`, đo regression contract B `sql`) · Model: `Qwen/Qwen3-0.6B` (Apache-2.0)
Repo: `K5-L3A-Track3-Day21-DoVanNgoc-2A202603391-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [Folder gốc Drive](https://drive.google.com/drive/folders/1brTzzLES-PY4eC5z9sedj3KcCFSw0urt) ([adapter `n21-lora`](https://drive.google.com/drive/folders/1YqHuYnX2Anbum2NaOxSmHivsOG7N2bOF) · [GGUF `f16`/`Q8_0`/`Q4_K_M`](https://drive.google.com/drive/folders/1uFB9W80KmP9NFcdQUVR9DlXHvUUYREcK)) · Công cụ AI đã dùng: Antigravity (hỗ trợ đọc tài liệu lab, vận hành notebook Colab, tổng hợp bảng số liệu từ `results/` và biên tập báo cáo; toàn bộ số liệu đo `live` từ `results/`).

## 1 · Mask audit
Trên row mẫu `A-0002` (quyết định 3/4), mode `decision` chỉ tính loss trên **37 / 1,194 token (3.1%)** tương ứng duy nhất quyết định cuối `<tool_call>…</tool_call><|im_end|>` (so với `106` ở `all-assistant` và `1,194` ở `everything`). Toàn bộ 1,157 token context phía trước (`system`, schema, `user`, lượt trước, `<tool_response>` và `<think></think>`) được mask `-100` (`tool results supervised? = False`, `prompt_alignment_ok = True`), vì `<tool_response>` là dữ liệu từ database/môi trường chứ không phải phát ngôn của model — tính loss lên nó sẽ dạy model tự bịa observation và pha loãng gradient. Việc cắt mỗi quyết định thành một row riêng còn đảm bảo khớp prefix lúc inference (render cả trajectory chỉ khớp prefix ở `1/4` lượt do Qwen3 chỉ chèn `<think></think>` ở lượt assistant cuối).

## 2 · Train
Config: `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (`10,092,544 / 606,142,464` tham số = `1.67%`), `lr = 2e-4` (cosine, `warmup = 10`), `effective_batch = 8`, `epochs = 1.0` (`130` steps), `max_length = 1536`, `seed = 21`, `fp16` · rows: **1,040** (`1,058` trajectory train → `782` PASS checker v3 → `727` sau dedupe → `1,040` row contract `tool`; `34,400 / 1,118,648` token supervised = `3.08%`; tách theo `task_id` `360 train / 60 dev`, `assert_no_leak` đảm bảo 0 task dev lọt vào train) · thời gian: **11.2 phút** (`669.6s`; smoke test 32 dòng trước đó `0.5 phút`, `train_loss = 0.6873`).
Train loss giảm từ `0.6458` (step 5) xuống `0.0040` (step 130), trung bình epoch `0.05791`; nhưng không dùng train loss để kết luận hay chọn adapter vì loss giảm chỉ cho biết model khớp token trên tập train (vẫn có thể overfit hoặc gãy logic multi-turn trên dev) — cần đo end-state thật trên SQLite ở bước 3.

## 3 · Base vs adapted trên cùng dev task IDs (`k = 3`, 60 task/contract, tất cả run `live`)

| | prompt | pass^3 (`pass^k`) | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất; `zero` đạt `0.07`, `15,714` tok) | `few` (4 ví dụ) | `0.25` (`pass^1 = 0.28`) | `14,207` |
| adapted | `zero` | `0.92` (`0.9167`; `pass^1 = 0.96`) | `3,496` |
| regression: contract B (`sql`) | `base (few)` → `adapted (few)` | `0.17` (`0.1667`) → `0.15` (`delta = -0.0167`) | `1,816` → `1,871` |

*(Ghi chú: lần chạy CP3 đầu ở mặc định `--batch 16` bị `CUDA out of memory` tại `base · tool · few` round 2; toàn bộ bảng trên chạy sạch trên cùng 60 dev task IDs với `--batch 8`.)*

Kết luận: LoRA SFT **thắng vượt trội** baseline prompt mạnh nhất (`few`) của chính base 0.6B trên contract `tool`: `pass^3` tăng từ **`0.25` (15/60 task) → `0.92` (`0.9167`, 55/60 task)** (+0.6667, ~3.7×), chỉ còn 8/180 lượt hỏng (3 lỗi chưa đổi trạng thái xe, 2 lỗi gọi `assign_vehicle` trước `get_shipment`, 2 lỗi thiếu ticket, 1 lỗi báo đã gán nhưng DB không đổi), đồng thời giảm chi phí **`tokens / solved` từ `14,207 → 3,496`** (~4.1×) nhờ bỏ 4 ví dụ khỏi system prompt (`1,917 → 1,052` prompt tok/call) và giảm mạnh lượt hỏng. Đổi lại, trên contract không được train (`sql`), `pass^3` giảm rất nhẹ **`0.1667 → 0.15` (`delta = -0.0167`, tương đương 1/60 task)** trong khi tỷ lệ đúng format ```` ```sql ```` tăng mạnh từ `0.67 → 0.93` (lỗi sai format giảm từ `59` xuống `9` lượt), cho thấy adapter hầu như không làm hỏng năng lực nền.

## 4 · Export (`--limit 30` dev task, `k = 3`, `llama.cpp b12977`, `live`)
| file | MB | pass^3 (`pass^k`) |
|---|---:|---|
| trước export (HF · cùng 30 task) | — | `0.93` (`0.9333`; `pass^1 = 0.98`, `format = 1.00`) |
| `n21-f16.gguf` | `1,198.2` | `0.93` (`0.9333`; `pass^1 = 0.98`, `format = 1.00`) |
| `n21-Q8_0.gguf` | `639.4` | `0.93` (`0.9333`; `pass^1 = 0.98`, `format = 1.00`) |
| `n21-Q4_K_M.gguf` | `396.7` | `0.87` (`0.8667`; `pass^1 = 0.94`, `format = 1.00`) |

Chat template đã được nhúng đầy đủ trong file GGUF (`template_in_gguf = true`, 4,168 ký tự; `same_task_ids = true`, `template_kwargs_sent = true`). Export sang `f16` và nén `Q8_0` (giảm gần một nửa dung lượng) **không làm mất điểm nào** so với bản HF trước export (cùng chỉ 2/90 lượt lỗi); riêng `Q4_K_M` (nhỏ hơn ~3×) giữ `format = 1.00` nhưng làm giảm nhẹ `pass^3` xuống `0.8667` (`-0.0667`, 5/90 lượt lỗi — tăng thêm 2 lỗi chọn nhầm `truck` thay vì `reefer`).

## 5 · Điều chúng tôi chưa chắc
- Quy mô dev còn nhỏ (`60` task/contract ở CP3, `30` task ở CP4 — sai lệch 1 task đã đổi `pass^3` khoảng `0.017–0.033`), chỉ chạy với `k = 3`, `temperature = 0.7`, một seed train (`seed = 21`) và một cấu hình LoRA cố định (chưa sweep `r`, `lr`, `epochs` hay so sánh `q_proj,v_proj`).
- Baseline cho base mới thử `zero` và `few` (4 ví dụ), chưa chạy `many-shot` (`--many`, 12 ví dụ) do giới hạn VRAM T4 (mặc định `--batch 16` đã OOM ở `few`).
- CP3 đánh giá qua HF (`fp32` trên GPU T4) còn CP4 chạy qua `llama-server` (rơi về CPU trên Colab, ~101 phút cho 3 bản GGUF) với cơ chế sampling khác nhau; ngoài ra toàn bộ dữ liệu là synthetic trong thế giới đóng LogiX-VN nên chưa kiểm chứng khả năng tổng quát khi luật vận hành hoặc tool schema thay đổi.
