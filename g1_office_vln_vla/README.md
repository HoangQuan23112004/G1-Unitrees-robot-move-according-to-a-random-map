# G1 VLN: Unitree G1 đi theo chỉ dẫn bằng ngôn ngữ

Robot nhận một câu chỉ dẫn, ví dụ *"Leave the room, turn left into the hallway, take the second door on the right, stop next to the microwave"*, và tự đi tới đích trong toà nhà nó chưa từng thấy, chỉ dùng camera RGB-D của mình.

## Kết quả (23/12/2026)

Tập test: 45 văn phòng MuJoCo sinh tự động và 24 lượt trong cảnh ReplicaCAD (Habitat). Cả hai không dùng để train hay chọn mô hình. **SR** là tỷ lệ tự dừng cách đích ≤ 1 m. **CR** là tỷ lệ lượt có ít nhất một va chạm.

| Cách lái | Văn phòng SR | SPL | CR | Habitat SR | SPL | CR |
|---|---|---|---|---|---|---|
| **VLA đã train** (Qwen3-VL-4B + LoRA) | **69%** | 0,60 | 7% | **88%** | 0,76 | 21% |
| VLA, tắt bản đồ | 27% | 0,24 | 0% | 54% | 0,47 | 29% |
| VLA, tắt lớp an toàn | 78% | 0,70 | 38% | 75% | 0,68 | 54% |
| VLA, tắt chống quay vòng | 64% | 0,60 | 7% | chưa đo | | |
| Bộ điều hướng mô-đun, trước v3 | 84% | 0,63 | 2% | 96% | 0,81 | 4% |
| **Bộ điều hướng mô-đun, v3** | **91%** | 0,65 | 2% | chưa đo | | |

Các dòng VLA và cột Habitat đo bằng mã trước v3, trên Colab. Dòng v3 đo trên máy local.

Sai số (1 sigma) khoảng ±7 điểm ở văn phòng và ±7–10 điểm ở Habitat.

- **VLA chưa vượt bộ điều hướng mô-đun.** Bộ mô-đun đọc câu bằng luật viết sẵn, và các luật này hợp với kiểu câu mà bộ sinh dữ liệu tạo ra. Bản v3 đã hiểu nhiều cách nói đời thường (xem dưới); VLA chưa được đo với kiểu câu đó.
- **Bản đồ tự dựng là phần quan trọng nhất.** Mô hình luôn được train có bản đồ, nên phép thử này có thể phóng đại tác dụng của nó.
- **Lớp an toàn giảm mạnh va chạm** (38% → 7%, 54% → 21%). Ở văn phòng nó có vẻ làm giảm SR, nhưng chênh lệch này còn trong sai số.
- **Chống quay vòng** chỉ hơn 5 điểm, trong sai số. Phần lớn tiến bộ đến từ sửa nhãn và DAgger.

Quá trình trên 30 văn phòng val: vòng 0 đạt 23%, train lại với nhãn đã sửa 43%, thêm DAgger và chống quay vòng 70%.

So với bản cũ (v1), đo riêng trên 30 văn phòng test: v1 đạt SR 0%, CR 87%; bộ mô-đun mới đạt SR 90%, CR 3%. Xem `results/test_benchmark.json`.

## Bản v3 thay đổi gì (bộ mô-đun, văn phòng MuJoCo)

So theo cặp, cùng văn phòng, cùng máy, trước và sau. Số liệu gốc ở `results/v3/`.

| Phép đo | Số lượt | SR trước | SR sau | Chênh lệch |
|---|---|---|---|---|
| Test | 45 | 82% | **91%** | +9 ± 5 |
| Val | 100 | 74% | **86%** | +12 ± 4 |
| Val, câu nói đời thường ("take a left", "fridge", "couch") | 100 | 9% | **86%** | +77 ± 4 |

- **Bộ nhớ vật thể** từng gộp lò vi sóng vào mặt bếp bên dưới, nên robot tới nơi mà không dừng. Gần như toàn bộ phần tăng SR đến từ sửa lỗi này.
- **Vách kính:** chỗ đã va nay được nhớ đúng hướng và không bị ảnh depth xoá đi. Số lần chạm trên val giảm từ 30 xuống 7; tỷ lệ lượt có va chạm vẫn là 4%.
- **Đọc câu:** câu "đời thường" ở bảng trên được tạo bằng cách thay từ tự động. Ngoài ra có 44 câu viết tay trong `tests/golden/instructions.json`; 20 câu giữ lại đều đọc đúng đích, hướng rẽ và phía cửa. Các câu này do trợ lý lập trình AI viết, chưa phải câu của người dùng thật.
- **Đã thử và bỏ** vì không có lợi trên val: dùng phía cửa khi xuất phát từ hành lang (SR −2 ± 2,5), đòi bằng chứng về loại phòng trước khi nhận kệ sách (−5 ± 2,6), bỏ qua đích khi chưa rời phòng đầu (−6 ± 3,1), xoá dấu va chạm trước khi bỏ cuộc (SR không đổi, chạm nhiều hơn).

**Lỗi đã biết của bộ sinh câu:** 7/45 lượt test và 14/100 lượt val có câu chỉ dẫn sai phòng, vì đích được tính xuyên qua tường. Ở 38 lượt test còn lại, bộ mô-đun v3 đạt 38/38 và VLA (mã cũ) đạt 74%. Chưa sửa, vì sửa sẽ đổi thước đo và dữ liệu train; nên sửa cùng lần train lại tiếp theo.

## Các phần

| Tầng | File |
|---|---|
| Policy: chỉ dẫn + ảnh + bản đồ → `GOAL(u,v)`, `TURN_*`, `STOP()` | `vla_policy/pixel_goal.py`, `train.py`, `serve.py` |
| Bản đồ, người, vật thể | `perception/scan_mapper.py`, `object_memory.py` |
| Lớp an toàn (MPPI + điều kiện rào chắn) | `safety/cage.py` |
| Đọc câu chỉ dẫn | `vln_planner/instruction.py` |
| Bộ điều hướng mô-đun và expert | `vln_planner/modular.py` |
| Hai trình mô phỏng | `sim/mujoco_office.py`, `sim/habitat_office.py` |
| Video tổng quan | `visualization/render.py` |

Camera tổng quan chỉ dành cho người xem. Policy không bao giờ nhận ảnh đó, vì robot thật không có camera trên trần.

## Chạy

Từ thư mục gốc của repo:

```bash
python -m pytest -n 4                                                                         # toàn bộ test, chạy song song
python -m g1_office_vln_vla.rollout --split test --policy modular --episodes 2 --videos 2 --out runs/demo
python -m g1_office_vln_vla.benchmark --policies modular v1 --tasks route object --episodes 30
```

Demo trực tiếp trên trình duyệt, không cần GPU: bấm vào bản đồ để chọn điểm đến, thả thêm vật cản khi robot đang đi.

```bash
python -m g1_office_vln_vla.live_demo --seed 1000
```

Demo này **không dùng VLA**: điểm đến lấy từ cú bấm, đường đi từ Dijkstra, vận tốc từ lớp an toàn. Robot biết trước tường và vách kính (sơ đồ toà nhà); đồ đạc, người và thùng mới đặt thì phải tự thấy bằng camera.

VLA cần GPU khoảng 12 GB trở lên (đo trên Colab L4):

```bash
python -m g1_office_vln_vla.vla_policy.serve --no-4bit --adapter g1_office_vln_vla/checkpoints/loraB
python -m g1_office_vln_vla.rollout --split test --policy vla --workers 12 --per-scene 1 --episodes 45 --out runs/eval
```

Train từ đầu: mở `colab_g1_vln_v2.ipynb` trên Colab với GPU L4. Notebook này theo quy trình đã chạy ngày 23/12, nhưng bản thân nó chưa được chạy trọn từ đầu tới cuối.

## Bài học khi train

- **Kiểm tra nhãn trước khi train.** Chạy `rollout --policy vla --beta 1.1 --record ...`: robot làm đúng y theo nhãn, không cần mô hình. SR ở đây là trần của mô hình. Bản nhãn đầu tiên cho SR 0% vì nó ra lệnh quay khi đích nằm trong vùng mù sát chân robot.
- **Colab không khai báo driver EGL của NVIDIA**, nên mô phỏng lặng lẽ render bằng CPU, chậm hơn khoảng 15 lần. Mục 1 của notebook đã xử lý.
- Trên L4: train khoảng 0,5 giây/mẫu; suy luận khoảng 0,3 giây/lần gọi khi gom lô.

## Giới hạn

- Dáng đi là hoạt hình động học, không phải bộ điều khiển thăng bằng. Kết quả chưa nói gì về robot thật.
- Bộ phát hiện vật thể lấy nhãn từ trình mô phỏng có thêm nhiễu; vị trí robot là chính xác tuyệt đối. `perception/yolo_detector.py` chưa được chạy thử.
- Câu chỉ dẫn do chương trình sinh, bằng tiếng Anh.
- Toàn bộ cảnh Habitat test dùng chung một kiểu mặt bằng với nhiều cách bày đồ khác nhau.
- Lớp an toàn chỉ bảo vệ khỏi vật cản đã có trên bản đồ. Vách kính vẫn là điểm yếu.
