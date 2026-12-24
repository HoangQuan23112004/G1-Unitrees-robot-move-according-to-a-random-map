# Gói hai, lượt thử một seed: trạng thái và cách bắt đầu

Cập nhật: chiều 24/12/2026. **Đã chạy xong** (seed 0, 10:03–14:31, 4,5 giờ L4 chưa kể cài đặt và chạy thử). SR trên test 4000–4099 phiên bản 2: loraB 61%, `map_full_0` 38%, `more_0` 46%, `dagger_0` 54% (chỉ tên vật 25%, đảo trái/phải 23%). Hai câu hỏi chính chưa phân định được. Bảng ở README của package, số liệu ở `results/v4/`, trọng số ở `MyDrive/g1_experiments` và `runs/goi2_colab/`. Seed 1 và 2 chưa chạy, phải hỏi riêng.

## Phạm vi

- Chỉ nhóm `dagger`, seed 0, kèm loraB đo trên cùng văn phòng test 4000–4099 (phiên bản 2). Khoảng 6,1 giờ L4, cộng 0,5 giờ cài đặt và chạy thử. Đây là ước tính từ log lần train trước.
- Tab "Phản biện RL Kresling và G1 Unitree" chuyển lời người dùng: hẹn chạy sáng 24/12. Trước khi mở Colab, chờ người dùng tự bảo bắt đầu.
- Seed 1 và 2 phải hỏi riêng. Quy ước ghi trước nằm ở đầu `g1_office_vln_vla/vla_policy/experiments.py`.

## Notebook đã duyệt

`runs/colab_goi2/colab_g1_experiments_f65dfe2.ipynb`, SHA-256 `1cab3eb4f9b5ac89e86135645981da5436fd08f901f6dec13ca5f369cfc2bb08`.
`runs/` không nằm trong git; mất file thì lấy lại đúng từng byte bằng Git Bash:

```bash
git show f65dfe2:g1_office_vln_vla/colab_g1_experiments.ipynb > colab_g1_experiments_f65dfe2.ipynb
```

## Các bước

1. Kiểm SHA-256, chép notebook vào Google Drive. `g1_loraB.tgz` đã có ở gốc Drive (SHA-256 `9a413f831a6af6f171b47e1e2579ff0989c7e3296ce96cb356084652a0743668`).
2. Mở notebook trên Colab, chọn **L4 GPU**, chạy mục 1 (cho phép truy cập Drive) và mục 2 (cài đặt, chạy test).
3. Mục 3 lấy loraB. Mục 4 in danh sách bước: phải là 11 bước, 6,1 giờ, bắt đầu bằng `eval_loraB_full`.
4. Mục 5 chạy thử mọi bước trên văn phòng val, khoảng 20 phút. Hỏng thì dừng, chưa chạy mục 6.
5. Báo thời gian thật của từng bước và ước tính lại tổng giờ. **Tổng vượt 8 giờ thì dừng và hỏi người dùng.** Lượt thử quá nhỏ nên phần lớn thời gian là nạp mô hình: tính tốc độ mỗi bước train và mỗi lượt đo từ `/content/quick/log_*.txt`, không nhân thẳng thời gian của cả bước.
6. Mục 6 chạy thật. Kết quả và log ở `MyDrive/g1_experiments`.
7. Xong `eval_loraB_full` (bước đầu): báo SR và kết quả `python -m g1_office_vln_vla.failures <file metrics>`, không dừng chuỗi train.
8. Xong hoặc hỏng: báo ngay để người dùng bấm **Runtime → Disconnect and delete runtime**. Notebook không tự trả GPU được.

Colab ngắt giữa chừng: chạy lại từ mục 1. Phần đã xong nằm trên Drive và được bỏ qua; ảnh train được thu lại.

## So sánh khi có kết quả

- Mục 7 in báo cáo. Hai câu hỏi chính: train trên phiên bản 2 có giúp không (`dagger - loraB`), và có phải nhờ DAgger không (`dagger - more`).
- Cùng 100 văn phòng, câu gốc, đã đo tại máy: chuyên gia 100%, `follower` 92%, mô-đun 15% (`g1_office_vln_vla/results/v4/test_4000-4099_*_v2.json`).
- `dagger - loraB` không chỉ khác dữ liệu: loraB đã train 1280 bước (640 + 400 + 240) và có dữ liệu Habitat, `dagger_0` train 840 bước (600 + 240). Bảng đầy đủ và cách so công bằng hơn ở [colab_goi3.md](colab_goi3.md).
- Một seed chỉ cho biết về một mô hình, không cho biết quy trình train nào tốt hơn.
- Không đổi số bước train sau khi xem kết quả test.
