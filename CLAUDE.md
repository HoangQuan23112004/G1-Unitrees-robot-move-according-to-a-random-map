# Dự án G1 VLN

Robot Unitree G1 (mô phỏng) nhận một câu chỉ dẫn bằng tiếng Anh và tự đi tới đích trong toà nhà chưa từng thấy, chỉ dùng camera RGB-D của mình. VLN ở đây là vision-language **navigation**, không phải VLM: đánh giá thay đổi bằng kết quả chạy khép kín (SR, SPL, nDTW, CR), không bằng loss hay độ chính xác nhãn.

Kết quả đầy đủ, ablation và giới hạn nằm trong `g1_office_vln_vla/README.md`. `README.md` ở gốc là trang giới thiệu trên GitHub. Khi có số liệu mới, cập nhật cả hai.

## Thư mục

- `g1_office_vln_vla/`: toàn bộ mã của dự án (một Python package).
- `unitree_mujoco/`: mã của Unitree, chỉ dùng để lấy mô hình G1 (`unitree_robots/g1/g1_29dof.xml`). Không sửa.
- `run_demo.bat`: mở demo trực tiếp trên trình duyệt.
- Git: nhánh `main`, remote `origin` trên GitHub. `.gitignore` bỏ qua `unitree_mujoco/`, `runs/` và trọng số trong `checkpoints/`: các file đó chỉ có trên máy này, không khôi phục được từ git.

## Môi trường

- **Máy local** (Windows, Python 3.11, `.venv`, không có CUDA): chạy mô phỏng MuJoCo, test, bộ điều hướng mô-đun, demo. Cài bằng `pip install -e .[dev]`. Không có `torch`, `transformers`, `PIL`, `trimesh`, `habitat_sim`, `ultralytics`, nên `vla_policy/{modeling,train,serve}.py`, `sim/habitat_office.py` và `embodiment/g1_glb.py` không import được ở đây.
- **Google Colab L4**: mọi việc train, chạy VLA và Habitat. Habitat nằm trong môi trường riêng `/opt/hab_env` (**Python 3.9**, `numpy<2`), gọi VLA qua HTTP cổng 8011. Mã mà Habitat import phải chạy được trên Python 3.9.
- Colab cần file `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`. Thiếu nó, mô phỏng lặng lẽ render bằng CPU, chậm khoảng 15 lần. Mục 1 của notebook tạo file này.

## Lệnh

Luôn chạy từ `E:\PythonProject` bằng `.venv\Scripts\python.exe`, dạng `-m g1_office_vln_vla.<module>`:

```bash
python -m pytest -n 4                               # toàn bộ test, chạy song song; -m "not slow" bỏ các test cần mô phỏng
python -m ruff check .                              # lint
python -m g1_office_vln_vla.build_notebook --check  # notebook có khớp mã nguồn không
python -m g1_office_vln_vla.runner --seed 100 --task route --policy modular --video runs/demo.mp4   # một lượt
python -m g1_office_vln_vla.rollout --split val --policy modular --episodes 30 --per-scene 1 --out runs/val
python -m g1_office_vln_vla.live_demo --seed 1000   # http://127.0.0.1:8020, không dùng VLA
python -m g1_office_vln_vla.build_notebook          # tạo lại colab_g1_vln_v2.ipynb
```

`rollout` ghi `metrics_<backend>_<split>_<policy>.json` vào `--out`. Cảnh bị lỗi nằm ở mục `failed` của file đó và lệnh trả mã lỗi 1. Lệnh chạy VLA và train: xem README và notebook.

## Luồng xử lý (`runner.py: run_episode`)

1. Trình mô phỏng trả `Observation` (rgb, depth, pose, detections). Mỗi bước là 0,25 giây.
2. `perception/scan_mapper.py` dựng bản đồ và theo dõi người; `object_memory.py` gộp nhãn vật thể từ nhiều góc nhìn.
3. Policy ra quyết định `GOAL` / `TURN` / `STOP`, mỗi 3 bước với VLA và 2 bước với các policy khác:
   - `modular` (`ModularNavigator`): luật viết sẵn, không train, chỉ dùng thứ robot đã thấy. Phần đọc câu chỉ dẫn ở `vln_planner/instruction.py`.
   - `expert` (`RouteExpert`): biết trước mặt bằng, dùng làm thầy gán nhãn cho task `route`. Task khác dùng `modular` làm thầy.
   - `vla`: Qwen3-VL-4B + LoRA. Prompt, cú pháp hành động và cách tạo nhãn ở `vla_policy/pixel_goal.py`.
4. Với VLA, `GOAL(u,v)` (toạ độ ảnh 0–1000) được đổi thành điểm trên sàn nhờ depth, rồi tìm đường trên bản đồ tự dựng.
5. `safety/cage.py` (MPPI + điều kiện rào chắn) chọn vận tốc. Policy chỉ đề xuất đích, không ra lệnh vận tốc.

Hai trình mô phỏng `sim/mujoco_office.py` và `sim/habitat_office.py` có cùng giao diện; kiểu dữ liệu chung ở `sim/base.py`. Hệ toạ độ thế giới: x tới trước, y sang trái, z lên, mét và radian.

## Mã v1, chỉ giữ làm mốc so sánh

Nằm gọn trong `baselines/v1/`. Đừng phát triển tiếp ở đó. Chỉ `benchmark.py` và test của v1 được import; có test canh việc này. Notebook v1 trong thư mục đó dùng đường dẫn import cũ, giữ để tham khảo.

Các `__init__.py` không export gì, trừ `embodiment`, `sim` và `visualization`: import thẳng từ module (ví dụ `from g1_office_vln_vla.safety.cage import SafetyCage`).

## Quy tắc phải giữ

- **Không chỉnh theo tập test.** Seed văn phòng: train từ 10000, val 900–999, test 1000–9999; `rollout` từ chối chạy lấn sang tập khác. Chọn mô hình và tham số bằng val. Habitat không có val riêng: ngoài `--split train`, mọi split đều lấy cảnh test (`v3_sc3`).
- **Policy không được nhận thông tin đặc quyền**: không ảnh camera tổng quan, không mặt bằng thật, không gợi ý của expert trong prompt.
- **Đổi prompt, ảnh bản đồ (`render_bev`) hay cú pháp hành động là đổi đầu vào của mô hình**: LoRA hiện có không còn khớp, phải train lại. `test_policy_inputs_have_not_changed` so với mẫu lấy từ mã gốc; chỉ chạy `tests/make_golden.py` khi đã train lại.
- **Kiểm tra nhãn trước khi train**: `rollout --split val --policy vla --beta 1.1 --record <thư mục>` cho robot làm đúng theo nhãn, không cần GPU. SR ở đây là trần của mô hình (lần gần nhất trên val: 12/12).
- **Sửa file `.py` nào cũng phải chạy lại `build_notebook`**, vì notebook nhúng nguyên mã nguồn. Có test báo khi quên. Sửa nội dung notebook trong `build_notebook.py`, không sửa file `.ipynb`.
- **So hai phiên bản theo cặp**, trên cùng 100 văn phòng val. Mô phỏng chạy lại cho kết quả giống hệt, nên chênh lệch từng văn phòng là do mã.
- **Báo kèm số lượt chạy và sai số.** Với 45 lượt, SR lệch khoảng ±7 điểm là nhiễu.

## Trạng thái (23/12/2026)

- Mô hình tốt nhất: `checkpoints/loraB` (đã giải nén). `g1_lora0.tgz` và `g1_loraA.tgz` là các vòng trước.
- Test: VLA đạt SR 69% ở văn phòng và 88% ở Habitat (mã trước v3); bộ mô-đun v3 đạt 91% ở văn phòng, trước v3 là 84% và 96%. VLA **chưa** vượt bộ mô-đun.
- Bản v3 đổi bộ nhớ vật thể và dấu va chạm, nên nhãn vẽ trên ảnh bản đồ khác đi so với lúc train LoRA (định dạng ảnh và prompt không đổi). Cần đo lại VLA và Habitat trên Colab.
- Lỗi đã biết: `make_episode` tính đích xuyên tường, khoảng 15% câu văn phòng nêu sai phòng. Sửa cùng lần train lại tiếp theo, trên Colab.
- `results/colab/` giữ script (`chain*.py`), log và số liệu gốc của lần train này. `colab_g1_vln_v2.ipynb` viết lại theo quy trình đó nhưng chưa được chạy trọn từ đầu tới cuối.
- Chưa làm: đo với câu chỉ dẫn do người viết, chạy thử `yolo_detector.py`, bộ điều khiển thăng bằng, robot thật.
