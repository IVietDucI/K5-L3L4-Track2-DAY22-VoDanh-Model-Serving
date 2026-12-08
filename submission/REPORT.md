# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: VoDanh · Máy: Windows 11, CPU Intel Core i7-11800H (16 luồng), RAM 7.71 GiB (~8 GB), GPU NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM) · Engine + phiên bản: llama.cpp version 1.1.1-dev (build 13059, commit dd3417bdc, bin-win-vulkan-x64, Vulkan1)
Model: Qwen3-0.6B (tier `smoke`, nhỏ hơn Qwen3-8B của đề do giới hạn 7.71 GiB RAM & 4 GiB VRAM) · Ngày đo: 08–09/12/2026

## Khuyến nghị

Trên máy Windows 11 với GTX 1650 Max-Q 4 GiB VRAM, chúng tôi khuyến nghị chạy `llama-server` (`llama.cpp` b13059, backend Vulkan1) với bản **`Qwen3-0.6B-Q8_0.gguf`**, **`-np 1`** (`-c 4096`), và bố cục prompt **A** (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO đã chốt trước (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`), cấu hình `-np 1` đạt knee **2.0** req/s (goodput cực đại **1.860** req/s, ITL p50 `11.6–12.6` ms), vượt xa `-np 2` (knee **0.35** req/s) và `-np 4` (knee **0.3** req/s). Bản `Qwen3-0.6B-Q8_0.gguf` **QUA** toàn bộ gate (Cửa 1 KLD `0.0014`, top-1 `97.65` %; Cửa 3 đạt `22/30` = `73.33` %); bản `Qwen3-0.6B-Q4_K_M.gguf` decode nhanh hơn 38 % (`152.0` vs `110.2` t/s) nhưng **TRƯỢT** Cửa 3 (`17/30` = `56.67` %, tụt `13.33` điểm % so với `BF16`) nên không được chọn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA, không sliding window / MLA / hybrid): `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_elem` (với `f16` = 2 B/phần tử, `q8_0` = 34/32 B/phần tử). Áp dụng trên 5 file trong `data/configs/` (`-c 4096`):

- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (`28 × 8 × 128`): **114688** B/token (`112` KiB/token) → **448.0** MiB ở `-c 4096`.
- `Qwen3-4B.json` và `Qwen3-8B.json` (`36 × 8 × 128`): **147456** B/token (`144` KiB/token) → **576.0** MiB ở `-c 4096`.
- `Qwen3-14B.json` (`40 × 8 × 128`): **163840** B/token (`160` KiB/token) → **640.0** MiB ở `-c 4096`.

Đối chiếu trực tiếp với `llama-server -v -c 4096 -np 1` trên `Qwen3-0.6B-Q4_K_M.gguf` (bỏ qua dòng dry-fit `0.00 MiB` đầu tiên và đọc dòng cấp phát thực `llama_kv_cache: size = ...`):
- KV `f16` (`-ctk f16 -ctv f16`): tính **448.0** MiB · server báo **448.0** MiB · lệch **0.0 %**.
- KV `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.0** MiB · server báo **238.0** MiB · lệch **0.0 %**.

Độ lệch đúng `0.0 %` (≤ 2 %) vì Qwen3 dùng GQA full-attention đồng nhất ở mọi tầng; với kiến trúc MLA (`kv_lora_rank`) hoặc hybrid (`layer_types` có linear attention), `servekit/kv.py` chủ động từ chối thay vì trả số sai.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục B (đặt mốc giờ ở đầu prompt) sẽ làm mất prefix cache nên chậm hơn A khoảng 10–40 lần, và cờ `--cache-reuse 256` sẽ cứu được phần khối 3k token cố định phía sau cho B.

Đo 20 lượt/biến thể (`-c 8192 -np 1`, `n_predict = 8`, `temperature = 0`, 1 lượt warm-up không tính) trên `Qwen3-0.6B-Q4_K_M.gguf`:

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| `A·reuse 0` | **80** (79.8) | 106.2 | 42.5 | 2990 |
| `B·reuse 0` | **3388** (3388.4) | 4025.6 | 3018.5 | 14 |
| `B·reuse 256` | **3436** (3436.0) | 4475.6 | 3018.5 | 14 |

Kết quả **trái với nửa sau dự đoán**: B chậm hơn A khoảng **42 lần** (`3388` ms vs `80` ms) vì chỉ giữ lại được `14` token cache thay vì `2990` token, và `--cache-reuse 256` **không cứu được B** (`3436` ms, `cache_n` vẫn là `14`, phải tính lại `3018.5` token). Nguyên nhân là cơ chế `--cache-reuse` của `llama-server` chỉ bỏ qua đoạn token thừa trong cache khi prompt mới bị *cắt bớt* ở đầu, chứ không bỏ qua token thay đổi mới chèn vào prompt. Thí nghiệm `--trim-demo` xác nhận điều này: khi bỏ ghi chú ở đầu prompt, `reuse 0` vẫn phải tính `prompt_n = 3000` (`cache_n = 3`, TTFT `2792` ms), còn `reuse 256` tái sử dụng được `cache_n = 3002` (`prompt_n = 1`), kéo TTFT từ `2792` ms xuống **707** ms.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi vào `submission/gate.json` lúc `2026-12-08T17:49:51`, trước lúc đo `2026-12-09T00:01:38`): `max_mean_kld = 0.10`, `min_same_top_pct = 85 %`, `max_vi_drop_pts = 5` điểm %. Lý do: model 0.6B nhạy cảm hơn khi lượng tử hóa 4-bit nên nới ngưỡng phân phối so với 8B, nhưng vẫn giữ chặt giới hạn sụt giảm chất lượng trên 30 task tiếng Việt (tối đa 1–2 câu so với bản tham chiếu `BF16`).

Đo bằng `llama-bench` (`-p 512 -n 128 -r 5`), `llama-perplexity --kl-divergence` (`-c 512 --chunks 8`, base logits `Qwen3-0.6B-BF16.kld` tự sinh từ `BF16` trên `data/logix/kld_text.txt`), và 30 task tiếng Việt (`data/logix/vi_tasks.jsonl`, greedy `temperature = 0`):

| Bản quant | GiB | `tg128` (t/s) | `pp512` (t/s) | Mean KLD | Top-1 (%) | PPL ratio | VN (/30) | Drop vs BF16 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | 0.37 | **152.0 ± 2.1** | 2418.1 ± 30.2 | 0.0576 | 85.15 | 1.0406 | 17/30 (56.67%) | +13.33 pts | **TRƯỢT** (Cửa 3) |
| `Qwen3-0.6B-Q8_0.gguf` | 0.60 | **110.2 ± 1.7** | 1919.5 ± 6.5 | 0.0014 | 97.65 | 0.9988 | 22/30 (73.33%) | -3.33 pts | **QUA** |
| `Qwen3-0.6B-BF16.gguf` | 1.12 | **93.9 ± 0.4** | 1614.8 ± 4.4 | 0.0000 | 100.00 | 1.0000 | 21/30 (70.00%) | 0.00 pts | **QUA** |

**Nhận xét pha tăng tốc & kết quả gate:** Quant hóa tăng tốc rất rõ ở pha **decode** (`tg128`: `93.9 → 110.2 → 152.0` t/s, tức `Q8_0` nhanh hơn `BF16` 17 % và `Q4_K_M` nhanh hơn `BF16` 62 %) do decode bị nghẽn băng thông đọc trọng số. Đáng chú ý trên GTX 1650 Max-Q (`matrix cores: none` trên Vulkan, model nhỏ 0.6B), `pp512` cũng tăng theo độ nén trọng số (`1614.8 → 1919.5 → 2418.1` t/s) thay vì đi ngang như các GPU có tensor/matrix cores mạnh — chứng tỏ ở cỡ 0.6B, prefill trên GPU Turing thiếu tensor cores cho Vulkan vẫn chịu ảnh hưởng băng thông nạp trọng số. Về gate: `Q4_K_M` lách sát qua Cửa 1 (`top-1 = 85.15 % ≥ 85 %`) nhưng **trượt nặng Cửa 3** (tụt 4 câu = `13.33` điểm % > `5`), nên phải loại; `Q8_0` giữ phân phối gần như nguyên vẹn (`KLD = 0.0014`, `top-1 = 97.65 %`) và đạt `22/30` (hơn `BF16` 1 câu nằm trong nhiễu mẫu nhỏ 30 câu), là lựa chọn duy nhất vừa nhanh hơn `BF16` vừa **QUA** gate.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo trên bản đạt gate **`Qwen3-0.6B-Q8_0.gguf`** với tải **open-loop Poisson** (`seed = 22`, `burstiness = 1.0`, `20` request/mức, `n_predict = 32`, `ignore_eos = true`, `prefix = shared`, warm-up đủ mọi slot, `-c = 4096 × -np`), SLO đặt trước là `TTFT p95 ≤ 2.0 s` và `ITL ≤ 100 ms`, lưới 7 mức rate `[0.3, 0.35, 0.4, 0.5, 1.0, 1.5, 2.0]` req/s (`--stop-factor 10.0`):

| `-np` | `-c` | Số mức đo | Knee dưới SLO (req/s) | Goodput max (req/s) | ITL p50 (ms) | Chi tiết p95 TTFT theo rate |
|---:|---:|---:|---:|---:|---:|---|
| `1` | 4096 | 7 | **2.0** | **1.860** | `11.6–12.6` | `0.3→0.59s`, `0.35→0.60s`, `0.4→0.60s`, `0.5→0.69s`, `1.0→0.96s`, `1.5→0.91s`, `2.0→1.17s` (tất cả `stable=True`, `err=0`) |
| `2` | 8192 | 6 | **0.35** | 0.469 | `14.0–19.3` | `0.3→0.50s`, `0.35→1.52s`, `0.4→2.10s` (vượt SLO), `0.5→1.95s`, `1.0→7.16s` (`unstable`), `1.5→28.53s` (`unstable`, 8/20 lỗi timeout) |
| `4` | 16384 | 4 | **0.3** | 0.297 | `17.6–27.1` | `0.3→1.23s`, `0.35→2.85s` (vượt SLO), `0.4→4.80s`, `0.5→23.80s` (`unstable`) |

Trái với kỳ vọng lý thuyết rằng thêm slot sẽ tăng thông lượng, trên máy Windows này **`-np 1` thắng áp đảo** (`knee = 2.0` req/s, goodput `1.860` req/s), còn tăng lên `-np 2` và `-np 4` làm knee tụt mạnh xuống `0.35` và `0.3` req/s. Giá phải trả của việc thêm slot thể hiện rõ ở cả hai phía: nhịp decode chậm dần (`ITL p50` tăng từ `11.6–12.6` ms ở `-np 1` lên `14.0–19.3` ms ở `-np 2` và `17.6–27.1` ms ở `-np 4`), đồng thời khi nhiều slot phục vụ song song với `-c 8192`/`16384` trên GTX 1650 Max-Q 4 GiB VRAM và RAM hệ thống 7.71 GiB (kèm prompt cache mặc định của `b13059`), tranh chấp bộ nhớ/compute làm TTFT p95 vọt nhanh ngay từ `0.35–0.4` req/s. Ở `-np 2`, điểm `0.5` req/s có p95 `1.95` s hơi thấp hơn `0.4` req/s (`2.10` s) do dao động mẫu nhỏ 20 request, nhưng `knee()` dừng đúng ở điểm trượt đầu tiên nên knee là `0.35` req/s.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề:** Do máy chỉ có **7.71 GiB RAM** (~8 GB) và **4096 MiB VRAM** (GTX 1650 Max-Q, chạy `llama.cpp` b13059 Vulkan trên Windows 11), không thể tải và chạy `Qwen3-8B` của đề mà phải đo trên tier `smoke` (`Qwen3-0.6B`). Thứ tự `-np` tối ưu và mức knee trên máy 16 GB+ hoặc với model 8B sẽ khác đáng kể.
- **Đỉnh knee của `-np 1` chưa chạm ngưỡng vỡ SLO trong lưới rate chung:** Vì cần lưới rate chung bắt đầu từ `0.3` req/s để đo đủ `≥ 4` mức và bắt được knee cho `-np 2` (`0.35`) và `-np 4` (`0.3`), mức cao nhất `2.0` req/s ở `-np 1` vẫn cho `p95 TTFT = 1.17 s` (`stable = True`); do đó `2.0` req/s là cận dưới bảo thủ của knee `-np 1` (knee thực có thể cao hơn chút ít).
- **Nhiễu môi trường laptop & cỡ mẫu nhỏ:** Mỗi mức rate chỉ gồm `20` request (`p95` là giá trị lớn thứ 19 nên dễ có răng cưa như `0.4` vs `0.5` req/s ở `-np 2`); laptop mỏng có dao động nhiệt độ GPU/CPU giữa các lượt đo kéo dài, và RAM khả dụng hệ thống thấp khi `llama-server` b13059 bật prompt cache mặc định (`--cache-ram`) có thể làm chậm đột biến khi nhiều slot đồng thời hoạt động.
- **Giới hạn bộ đánh giá chất lượng:** KLD chỉ tính trên `8 chunk × 512 token` văn bản LogiX tự sinh (`data/logix/kld_text.txt`); bộ Cửa 3 chỉ gồm `30` câu tiếng Việt (chênh 1 câu như `Q8_0` 22/30 so với `BF16` 21/30 không có ý nghĩa thống kê); Cửa 2 (context dài / needle-in-a-haystack) chưa được đo.
- **Điều chỉnh tương thích Windows:** Các script starter được vá tối thiểu ở `servekit/server.py` và `steps/` để chạy ổn định trên Windows (tìm `.exe` qua `LLAMA_BIN_DIR`, dừng `llama-server` bằng `CTRL_BREAK_EVENT`/fallback `terminate`, encoding UTF-8 và thu metadata RAM/GPU trên Windows) mà không thay đổi thuật toán hay công thức đo.
