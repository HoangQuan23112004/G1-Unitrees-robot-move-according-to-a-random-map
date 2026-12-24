# G1 VLN: Unitree G1 đi theo chỉ dẫn bằng ngôn ngữ

*Vision-language navigation for a simulated Unitree G1 humanoid: it follows natural-language route instructions through unseen buildings using only its own RGB-D camera.*

Robot nhận một câu chỉ dẫn bằng tiếng Anh, ví dụ *"Leave the room, turn left into the hallway, take the second door on the right, stop next to the microwave"*, rồi tự đi tới đích trong toà nhà nó chưa từng thấy. Toàn bộ dự án chạy trong mô phỏng (MuJoCo và Habitat), chưa thử trên robot thật.

![G1 đi theo câu "Pass the plant, and wait by the refrigerator" trong Habitat, do VLA điều khiển](docs/demo_vla.gif)

*Một lượt thành công trong tập test, do VLA lái. Camera tổng quan và mặt bằng chỉ để người xem; robot chỉ dùng camera và bản đồ của chính nó.*

## Cách hoạt động

1. **Bản đồ:** ảnh depth được dựng thành bản đồ, kèm vị trí vật thể và người.
2. **Policy:** Qwen3-VL-4B + LoRA đọc câu chỉ dẫn, ảnh camera và bản đồ, rồi chọn điểm cần tới, góc cần quay hoặc dừng.
3. **Lớp an toàn:** bộ điều khiển MPPI chọn vận tốc để tránh vật cản đã có trên bản đồ và giữ khoảng cách với người. Khi người không nhường robot, vẫn có 26% số lượt va chạm.

Dự án còn có một bộ điều hướng mô-đun dùng luật viết sẵn, không cần train và không cần GPU, để so sánh.

## Kết quả

Đo trên 45 lượt ở văn phòng MuJoCo và 24 lượt trong Habitat, đều là cảnh không dùng để train. SR là tỷ lệ dừng cách đích ≤ 1 m; CR là tỷ lệ lượt có va chạm.

| Cách lái | Văn phòng SR | CR | Habitat SR | CR |
|---|---|---|---|---|
| VLA (Qwen3-VL-4B + LoRA) | 69% | 7% | 88% | 21% |
| Bộ điều hướng mô-đun, bản v3 | **91%** | 2% | chưa đo | |
| Bộ điều hướng mô-đun, trước v3 | 84% | 2% | **96%** | 4% |

**Robot có làm theo câu không?** Trên 100 văn phòng test khác, SR của ba cách lái khi câu giữ nguyên, chỉ còn "Go to the sofa.", và bị đảo trái/phải:

| Văn phòng | Cách lái | Câu gốc | Chỉ tên vật | Đảo trái/phải |
|---|---|---|---|---|
| Kiểu cũ: tìm được vật là đủ | VLA | 78% | 55% | 56% |
| | Bộ mô-đun v3 | 79% | 83% | 78% |
| | Bộ luật biết đếm cửa | **87%** | 83% | 74% |
| Kiểu mới: chỉ lộ trình phân biệt được đích | VLA (chưa train trên kiểu này) | 52% | 28% | 21% |
| | Bộ mô-đun v3 | 11% | 11% | 12% |
| | Bộ luật biết đếm cửa | **92%** | 11% | 40% |

VLA có dùng câu chỉ dẫn, nhưng không hơn bộ mô-đun ở kiểu cũ và kém xa bộ luật biết đếm cửa ở kiểu mới.

Lượt thăm dò train lại VLA trên văn phòng kiểu mới (một lần train, 100 văn phòng test khác) đạt 54%, còn VLA cũ đạt 61% trên cùng văn phòng. Chênh lệch này nằm trong sai số, nên chưa kết luận được gì về cách train.

Ở bảng đầu, số liệu VLA và Habitat đo bằng mã trước v3; bảng thứ hai đo bằng mã v3. Sai số khoảng ±7–10 điểm. Phép thử tắt từng phần, bài học khi train và các giới hạn nằm trong [README của package](g1_office_vln_vla/README.md).

## Cài đặt

Đã chạy trên Windows với Python 3.11, không cần GPU:

```bash
git clone https://github.com/HoangQuan23112004/G1-Unitrees-robot-move-according-to-a-random-map.git
cd G1-Unitrees-robot-move-according-to-a-random-map

python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

Tải mô hình robot G1 của Unitree vào thư mục gốc của repo:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco
git -C unitree_mujoco sparse-checkout set unitree_robots/g1
```

## Chạy thử

Chạy từ thư mục gốc của repo:

```bash
# Toàn bộ test, chạy song song
python -m pytest -n 4

# Demo trên trình duyệt: bấm vào bản đồ để chọn đích, thả thêm vật cản
python -m g1_office_vln_vla.live_demo --seed 1000

# Bộ mô-đun đi theo câu chỉ dẫn, xuất video vào runs/demo
python -m g1_office_vln_vla.rollout --split test --policy modular --episodes 2 --videos 2 --out runs/demo
```

Trên Windows có thể bấm đúp `run_demo.bat` để mở demo. Demo này không dùng VLA: đích đến lấy từ cú bấm chuột.

## Train và chạy VLA

Mở [`colab_g1_vln_v2.ipynb`](g1_office_vln_vla/colab_g1_vln_v2.ipynb) trên Google Colab với GPU L4. Notebook chưa được chạy trọn từ đầu tới cuối. Ba notebook khác: `colab_g1_language_eval.ipynb` đo xem VLA có dùng câu chỉ dẫn không (đã chạy, kết quả ở bảng trên), `colab_g1_experiments.ipynb` train lại từng phần (đã chạy một seed của một nhóm), `colab_g1_from_loraB.ipynb` train tiếp từ VLA hiện có trên văn phòng kiểu mới và kiểu cũ (chưa chạy).

Trọng số LoRA đã train không có trong repo vì vượt giới hạn 100 MB mỗi file của GitHub.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `g1_office_vln_vla/sim/` | Hai trình mô phỏng và bộ sinh văn phòng ngẫu nhiên |
| `g1_office_vln_vla/perception/` | Bản đồ, bộ nhớ vật thể |
| `g1_office_vln_vla/vla_policy/` | Prompt, train và phục vụ VLA |
| `g1_office_vln_vla/vln_planner/` | Đọc câu chỉ dẫn, bộ điều hướng mô-đun và expert gán nhãn |
| `g1_office_vln_vla/safety/` | Lớp an toàn |
| `g1_office_vln_vla/results/` | Số liệu, log và video |
| `g1_office_vln_vla/tests/` | Test |
| `g1_office_vln_vla/baselines/v1/` | Bản đầu tiên, giữ để so sánh |

## Nguồn sử dụng

[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (mô hình G1), [MuJoCo](https://mujoco.org), [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) và bộ cảnh ReplicaCAD, [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## Giấy phép

Mã nguồn của dự án dùng giấy phép [MIT](LICENSE). Các thành phần ở mục trên giữ giấy phép riêng của chúng.
