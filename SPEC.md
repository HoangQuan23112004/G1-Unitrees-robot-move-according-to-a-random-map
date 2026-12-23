# Spec: G1 VLN, bản nâng cấp v3

Trạng thái: **đã làm xong** (23/12/2026), trừ các mục nêu ở "Kết quả".

## Mục tiêu

Dự án hiện chạy tốt: 14/14 test v2 và test v1 đều đạt. Bản này không viết lại, mà nhắm ba việc:

1. Robot đi đúng hơn và ít va chạm hơn, chứng minh bằng số đo khép kín.
2. Hiểu được câu chỉ dẫn do người viết, không chỉ câu do chương trình sinh.
3. Mã và thư mục gọn hơn, cài lại được từ đầu, và có kiểm tra tự động cho những lỗi đã gặp.

Người dùng: tác giả dự án, và người đọc repo trên GitHub muốn chạy lại.

## Hiện trạng đo được

Bộ mô-đun, tập val, 30 văn phòng (seed 900–929), 1 người đi lại: **SR 80%, OSR 87%, SPL 0,59, CR 10%**.

| # | Phát hiện | Bằng chứng |
|---|---|---|
| 1 | Cả 3 văn phòng có va chạm (0904, 0914, 0917; 28 lần chạm) đều là chạm **vách kính** | Dò từng bước: vật gần nhất luôn là kính, cách tâm robot 0,18–0,47 m |
| 2 | `ScanMapper.mark_blocked` luôn đánh dấu phía trước mặt robot, kể cả khi robot đang trượt ngang | 0904: 14 lần chạm, đa số với `vy = -0,25` |
| 3 | Bộ đọc câu bỏ qua số thứ tự cửa ("**second** door") | `RoutePlan` không có trường này |
| 4 | Câu bắt đầu từ hành lang ("Enter the first door on your right…") không tạo ra gợi ý hướng nào | `_language_bias` trả 0 khi chưa qua cửa đầu tiên; 0901 và 0925 hỏng ở dạng câu này |
| 5 | Bộ đọc câu không hiểu cách nói thường ngày | Thử 8 câu: `fridge`, `couch`, `TV`, `take a left` không nhận ra; "Go to the refrigerator, not the microwave" chọn nhầm `microwave`; "beside the printer near the desk" chọn nhầm `desk` |
| 6 | 2 lượt hỏng (0901, 0923) đã tới cách đích ≤ 1 m nhưng không dừng, đều tìm `microwave` | OSR = 1, SR = 0. Nguyên nhân chưa xác định |
| 7 | Notebook Colab **lệch mã nguồn** ở `sim/mujoco_office.py` | So từng file nhúng trong notebook (35/36 khớp) |
| 8 | Tập val có thể lấn sang test: seed val là 900 + i, test bắt đầu từ 1000 | `rollout.py`: không có kiểm tra khi quá 100 văn phòng |
| 9 | Cảnh bị lỗi bị loại khỏi trung bình; file số liệu không ghi lại và lệnh vẫn báo thành công | `rollout.py: main` |
| 10 | `CageReport.certified` luôn là `True`, kể cả khi không tìm được lệnh an toàn | `cage.py: command`, nhánh "boxed in" |
| 11 | Không có file khai báo thư viện; `__init__.py` của các package con vẫn export mã v1 | |

## Kết quả

| Tiêu chí | Kết quả |
|---|---|
| 1. Test | 63 test đạt |
| 2. Val: CR ≤ 5%, SR không giảm | CR 4%, SR 74% → 86%. CR trước khi sửa cũng là 4% khi đo đủ 100 lượt (10% là số của 30 lượt đầu) |
| 3. SR tăng ≥ 5 điểm | +12 ± 4 trên val, +9 ± 5 trên test |
| 4. Câu viết tay giữ lại | đích, hướng rẽ, phía cửa đều 20/20; tên phòng 19/20, đã sửa câu sai |
| 5–7 | đạt |

Chưa làm được: phát hiện 3 mới xong một nửa (đọc được số thứ tự cửa, bộ điều hướng chưa dùng). Phát hiện 4 đã thử và bỏ vì không có lợi. Chi tiết trong README của package.

## Phạm vi

| Module | Nội dung | Phụ thuộc |
|---|---|---|
| `foundation` | `pyproject.toml`, test chạy song song, chặn val/test lẫn nhau, ghi lại cảnh lỗi, kiểm tra notebook khớp mã | không |
| `restructure` | Tách v1, gom hằng số bản đồ, dọn thư mục. Không đổi hành vi | `foundation` |
| `safety-glass` | Sửa phát hiện 1, 2, 10 | `foundation` |
| `language` | Sửa phát hiện 3, 4, 5 | `foundation` |
| `stop-verify` | Tìm nguyên nhân rồi sửa phát hiện 6 | `foundation` |
| `release` | Đo test một lần, cập nhật tài liệu, tạo lại notebook, review cuối | tất cả |

Thứ tự làm: `foundation` → `restructure` → `safety-glass` → `language` → `stop-verify` → `release`.

## Công nghệ

Python 3.11 ở máy local; mã mà Habitat import phải chạy được trên Python 3.9. Thư viện chạy giữ nguyên: mujoco, numpy, scipy, opencv-python-headless, imageio-ffmpeg. Thư viện phát triển **thêm mới**: pytest, pytest-xdist, ruff.

## Lệnh

```bash
pip install -e .[dev]                                      # cài đặt
python -m pytest -n auto                                   # toàn bộ test, chạy song song
python -m pytest -n auto -m "not slow"                     # test nhanh
python -m ruff check .                                     # lint
python -m g1_office_vln_vla.build_notebook --check         # báo lỗi nếu notebook lệch mã
python -m g1_office_vln_vla.rollout --split val --policy modular --episodes 100 --per-scene 1 --workers 8 --out runs/val
python -m g1_office_vln_vla.live_demo --seed 1000
```

## Cấu trúc thư mục

```
pyproject.toml            mới
SPEC.md, tasks/           spec, kế hoạch và danh sách việc
docs/                     demo_vla.gif; demo.mp4 chuyển từ gốc vào đây
g1_office_vln_vla/
  baselines/v1/           mới: 5 file v1, notebook v1 và run_v1 tách từ benchmark.py
  tests/                  mới: test_v2 chia theo module, kèm test v1
  perception/grid.py      mới: FREE / OCCUPIED / UNKNOWN dùng chung
  (các thư mục còn lại giữ nguyên)
```

Test nằm trong package vì notebook Colab chỉ nhúng package và chạy test ở mục 2.

## Phong cách mã

Giữ phong cách hiện có: tên và chú thích bằng tiếng Anh, tài liệu bằng tiếng Việt, dòng dài tối đa 180 ký tự, có type hint, chú thích giải thích *vì sao*.

```python
def mark_blocked(self, pose, motion=(1.0, 0.0), reach: float = 0.45) -> None:
    """Bump memory: the robot touched something its sensors did not show, in the direction it was moving."""
```

Không chạy công cụ định dạng tự động trên toàn repo: diff sẽ lớn và che mất thay đổi thật.

## Kiểm thử

- Mỗi lỗi sửa có một test tái hiện, viết trước và phải hỏng trước khi sửa.
- `language` có bộ câu viết tay, chia sẵn hai phần: phần để phát triển, và phần giữ lại chỉ chạy một lần ở cuối.
- `restructure` phải cho kết quả val trùng khớp từng lượt với trước khi tách.
- Thay đổi hành vi được so **theo cặp trên cùng 100 văn phòng val** (seed 900–999), báo kèm số lượt thắng/thua và sai số.

## Ranh giới

**Luôn làm**
- Chạy test sau mỗi bước; commit từng bước nhỏ trên nhánh `upgrade/v3`.
- Giữ nguyên prompt, cú pháp hành động và `render_bev`, có test so ảnh, để LoRA hiện có vẫn dùng được.
- Chọn mọi tham số bằng val.

**Hỏi trước**
- Xoá bất kỳ file nào không nằm trong git, nhất là `checkpoints/`.
- Thêm thư viện ngoài danh sách trên; push lên GitHub; đổi cấu hình git toàn cục.

**Không làm**
- Sửa `unitree_mujoco/`; chỉnh theo tập test; đưa thông tin đặc quyền vào policy; bỏ test đang hỏng.

## Tiêu chí hoàn thành

1. Mọi test cũ và mới đều đạt; test chạy song song nhanh hơn mức 35 giây hiện tại.
2. Trên 100 văn phòng val: CR ≤ 5%, và SR không thấp hơn mốc đo ở bước đầu.
3. Mục tiêu phấn đấu, không cam kết: SR tăng ≥ 5 điểm so với mốc. Nếu không đạt thì báo đúng số đo được.
4. Bộ câu viết tay phần giữ lại: đọc đúng đích ≥ 90%, đúng hướng rẽ và phía cửa ≥ 80%.
5. `build_notebook --check` đạt; val quá 100 văn phòng bị từ chối; cảnh lỗi được ghi vào JSON và lệnh trả mã lỗi.
6. Không file v2 nào import từ `baselines/v1`.
7. Số liệu test đo **một lần** ở cuối, cập nhật vào cả hai README.

## Giới hạn cần biết

- Máy này không có CUDA nên **không đo lại được VLA và Habitat**. Số liệu VLA trong README là của mã cũ và sẽ được ghi chú như vậy.
- Sửa `mark_blocked` làm ảnh bản đồ khác đi sau mỗi lần va chạm, tức là đầu vào của VLA đổi nhẹ trong các lượt có va chạm. Cần đo lại trên Colab để biết ảnh hưởng.

## Để lại cho bản sau

- Train lại VLA với câu chỉ dẫn đa dạng: cần GPU Colab.
- Chạy thử `yolo_detector.py` và chạy trọn notebook: cần Colab.
- GitHub Actions: chỉ kiểm chứng được sau khi push.
- Bộ điều khiển thăng bằng, robot thật.

## Câu hỏi mở

1. **`checkpoints/*.tgz` (329 MB, không có trong git).** `g1_loraB.tgz` trùng với `loraB/` đã giải nén, trừ 2 file log chỉ có trong đó. `g1_lora0.tgz` và `g1_loraA.tgz` là bản duy nhất của hai vòng train trước. Mặc định: **giữ nguyên cả ba**.
2. **`results/colab/g1_results_all.tgz` (21 KB, có trong git)** trùng hoàn toàn với các file đã giải nén. Mặc định: xoá khỏi repo, vẫn lấy lại được từ git.
