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

- **VLA chưa vượt bộ điều hướng mô-đun.**
- **Các điểm số này đo việc tìm đúng vật và dừng nhiều hơn việc làm theo lộ trình.** Xem mục kế tiếp.
- **Bản đồ tự dựng là phần quan trọng nhất.** Mô hình luôn được train có bản đồ, nên phép thử này có thể phóng đại tác dụng của nó.
- **Lớp an toàn giảm mạnh va chạm** (38% → 7%, 54% → 21%), nhưng chỉ khi người xung quanh nhường robot. Xem mục "Lớp an toàn". Ở văn phòng nó có vẻ làm giảm SR, nhưng chênh lệch này còn trong sai số.
- **Chống quay vòng** chỉ hơn 5 điểm, trong sai số. Phần lớn tiến bộ đến từ sửa nhãn và DAgger.

Quá trình trên 30 văn phòng val: vòng 0 đạt 23%, train lại với nhãn đã sửa 43%, thêm DAgger và chống quay vòng 70%.

So với bản cũ (v1), đo riêng trên 30 văn phòng test: v1 đạt SR 0%, CR 87%; bộ mô-đun mới đạt SR 90%, CR 3%. Xem `results/test_benchmark.json`.

## Robot có thật sự làm theo câu không?

Phép thử: giữ nguyên toà nhà, điểm xuất phát và nhiễu, chỉ đổi câu. `label_only` là *"Go to the sofa."*; `lr_swapped` là câu gốc bị đảo left/right. Nếu robot làm theo lộ trình, SR phải giảm ở cả hai. Mỗi ô là SR trên cùng 100 văn phòng test chưa từng dùng (3000–3099), sai số khoảng ±4–5 điểm. Dấu * là khác câu gốc có ý nghĩa thống kê (McNemar theo cặp, p < 0,05 sau hiệu chỉnh Holm cho 16 phép so). Số liệu gốc ở `results/v4/`.

| Văn phòng | Cách lái | Câu gốc | Chỉ tên vật | Đảo trái/phải |
|---|---|---|---|---|
| Phiên bản 1 (dùng cho mọi số liệu ở trên) | VLA (loraB) | 78% | 55%* | 56%* |
| | mô-đun v3 | 79% | 83% | 78% |
| | mô-đun bám lộ trình (`follower`) | **87%** | 83% | 74%* |
| Phiên bản 2 | VLA (loraB) | 52% | 28%* | 21%* |
| | mô-đun v3 | 11% | 11% | 12% |
| | mô-đun bám lộ trình (`follower`) | **92%** | 11%* | 40%* |
| | expert (biết mặt bằng) | 100% | | |

- **VLA có dùng câu chỉ dẫn:** sửa câu làm nó giảm 22–31 điểm. Nhưng nó không hơn bộ mô-đun ở phiên bản 1 (14 văn phòng chỉ VLA đạt, 15 ngược lại), và kém xa `follower` ở phiên bản 2 (4 và 44).
- **Cách VLA hỏng ở phiên bản 2** (phân tích sau khi đã xem kết quả): 46/48 lượt thất bại là tự dừng, 39 lượt trong đó cách đích hơn 3 m. Lượt đo này không lưu vị trí cuối nên chưa biết nó dừng cạnh vật nào; từ nay số liệu có `end_pose` và `trail`, và `failures.py` phân loại được.
- **Phiên bản 1 không đòi hỏi lộ trình:** vật đích thường là vật duy nhất thuộc loại đó, nên chỉ cần tìm ra nó. Ngoài ra phần nhận hướng rẽ và phía cửa của bộ mô-đun gần như không bao giờ được kích hoạt.
- **Phiên bản 2** (`--office-version 2`) có hai loại phòng, mỗi loại ba phòng, nên chỉ lộ trình mới phân biệt được đích. Bản này cũng sửa lỗi nêu sai phòng và đòi robot dừng trong đúng phòng.
- **`follower`** (`vln_planner/route.py`) đếm cửa trên bản đồ robot tự dựng. Nó được phát triển trên văn phòng 950–999, rồi đo một lần trên 900–949 (90%) và một lần trên tập test.
- loraB được train trên phiên bản 1, nên SR thấp ở phiên bản 2 có thể chỉ do lệch phân bố. Lượt thăm dò dưới đây chưa trả lời được điều đó.

**Lượt thăm dò: train lại từ đầu trên phiên bản 2** (24/12/2026, một seed, test 4000–4099, câu gốc, 100 văn phòng). Một seed không cho biết cách train nào tốt hơn.

| Mô hình | Bước train | SR | Hết giờ |
|---|---|---|---|
| loraB (train trên phiên bản 1 và Habitat) | 1280 | 61% [51–70] | 1 |
| `map_full_0`: chỉ dữ liệu thầy lái | 600 | 38% [29–48] | 34 |
| `more_0`: như trên, train thêm trên dữ liệu cũ | 840 | 46% [37–56] | 23 |
| `dagger_0`: như trên, train thêm có DAgger | 840 | 54% [44–63] | 9 |

- `dagger_0` so với loraB: −7 điểm; so với `more_0`: +8 điểm. Cả hai đều chưa phân định được (p sau Holm 0,64).
- `dagger_0` có dùng câu chỉ dẫn: 25% khi chỉ còn tên vật, 23% khi đảo trái/phải (p sau Holm 0,0003).
- Lỗi chính không đổi: dừng cạnh vật đúng loại ở phòng sai, 33 lượt so với 36 của loraB.
- Có lượt robot kẹt tại chỗ, vẫn được tính trong SR: xem [docs/loi_ket_tai_cho.md](../docs/loi_ket_tai_cho.md). Số liệu gốc ở `results/v4/test_4000-4099_*`.

```bash
python -m g1_office_vln_vla.language_ablation --split val --policy follower --office-version 2 --n 50
```

## Lớp an toàn: phần nào có tác dụng?

Bộ mô-đun v3, 100 văn phòng val. "Gần người" là tỷ lệ lượt có lúc cách người dưới 0,55 m.

| Rào chắn (`--barrier`) | Người nhường: SR | CR | Gần người | Không nhường (`--people-fixed`): SR | CR | Gần người |
|---|---|---|---|---|---|---|
| `hard`: phạt trong chi phí và lọc cứng (mặc định) | 86% | 4% | 3% | 76% | 26% | 44% |
| `soft`: chỉ phạt | 85% | 4% | 3% | 82% | 23% | 41% |
| `none`: MPPI không biết vật cản | 55% | 80% | 15% | 54% | 82% | 34% |

- Tác dụng đến từ số hạng phạt. Không thấy bằng chứng bước lọc cứng ("chứng nhận") giúp thêm.
- Khi người không nhường, va chạm tăng từ 4% lên 26% số lượt. Mọi số liệu khác trong trang này đều đo với người biết nhường.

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

**Lỗi đã biết của bộ sinh câu:** 7/45 lượt test và 14/100 lượt val có câu chỉ dẫn sai phòng, vì đích được tính xuyên qua tường. Ở 38 lượt test còn lại, bộ mô-đun v3 đạt 38/38 và VLA (mã cũ) đạt 74%. Phiên bản 1 giữ nguyên lỗi này để số liệu cũ còn so được; phiên bản 2 đã sửa.

## Các phần

| Tầng | File |
|---|---|
| Policy: chỉ dẫn + ảnh + bản đồ → `GOAL(u,v)`, `TURN_*`, `STOP()` | `vla_policy/pixel_goal.py`, `train.py`, `serve.py` |
| Bản đồ, người, vật thể | `perception/scan_mapper.py`, `object_memory.py` |
| Lớp an toàn (MPPI + điều kiện rào chắn) | `safety/cage.py` |
| Đọc câu chỉ dẫn | `vln_planner/instruction.py` |
| Bộ điều hướng mô-đun và expert | `vln_planner/modular.py` |
| Bám lộ trình trong câu | `vln_planner/route.py` |
| Phép thử ngôn ngữ, phân loại lượt hỏng, thí nghiệm train nhiều seed | `language_ablation.py`, `failures.py`, `vla_policy/experiments.py` |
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

Thí nghiệm train lại từng phần, nhiều seed: `colab_g1_experiments.ipynb` (đã chạy nhóm `dagger`, seed 0; xem thời gian bằng `python -m g1_office_vln_vla.vla_policy.experiments --list`). Train tiếp từ loraB trên phiên bản 2 và phiên bản 1: `colab_g1_from_loraB.ipynb` (đã soạn, chưa chạy), kế hoạch ở [docs/colab_goi3.md](../docs/colab_goi3.md).

Train từ đầu: mở `colab_g1_vln_v2.ipynb` trên Colab với GPU L4. Notebook này theo quy trình đã chạy ngày 23/12, nhưng bản thân nó chưa được chạy trọn từ đầu tới cuối.

## Bài học khi train

- **Kiểm tra nhãn trước khi train.** Chạy `rollout --policy vla --beta 1.1 --record ...`: robot làm đúng y theo nhãn, không cần mô hình. SR thấp ở đây nghĩa là nhãn sai. Bản nhãn đầu tiên cho SR 0% vì nó ra lệnh quay khi đích nằm trong vùng mù sát chân robot. Đây không phải trần của mô hình: mô hình học từ bộ nhãn đó vẫn đạt 23%.
- **Chạy VLA với OpenCV 4.** OpenCV 5 vẽ tên vật trên bản đồ bằng phông khác với lúc train.
- **Colab không khai báo driver EGL của NVIDIA**, nên mô phỏng lặng lẽ render bằng CPU, chậm hơn khoảng 15 lần. Mục 1 của notebook đã xử lý.
- Trên L4: train khoảng 0,5 giây/mẫu; suy luận khoảng 0,3 giây/lần gọi khi gom lô.

## Giới hạn

- Dáng đi là hoạt hình động học, không phải bộ điều khiển thăng bằng. Kết quả chưa nói gì về robot thật.
- Bộ phát hiện vật thể lấy nhãn từ trình mô phỏng có thêm nhiễu; vị trí robot là chính xác tuyệt đối. `perception/yolo_detector.py` chưa được chạy thử.
- Câu chỉ dẫn do chương trình sinh, bằng tiếng Anh.
- Toàn bộ cảnh Habitat test dùng chung một kiểu mặt bằng với nhiều cách bày đồ khác nhau.
- Lớp an toàn chỉ bảo vệ khỏi vật cản đã có trên bản đồ. Vách kính vẫn là điểm yếu.
