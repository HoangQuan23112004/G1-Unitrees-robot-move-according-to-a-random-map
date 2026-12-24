# Gói ba (đề xuất): train tiếp từ loraB, dữ liệu phiên bản 2 so với phiên bản 1

Soạn trưa 24/12/2026, khi gói hai đang chạy, **trước khi có kết quả của `more_0` và `dagger_0`**. Người dùng chọn hướng này chiều 24/12/2026. Mã đã viết, **chưa chạy**, giờ GPU chưa được duyệt.

Kết quả sau đó: `dagger_0` 54%, loraB 61%, p chưa sửa 0,29. Theo quy tắc ở mục "Khi nào làm", gói ba được ưu tiên.

## Vì sao cần

Gói hai so `dagger_0` với loraB, nhưng hai mô hình khác nhau nhiều thứ cùng lúc, không chỉ dữ liệu văn phòng:

| | loraB | dagger_0 |
|---|---|---|
| Các vòng, từ mô hình gốc | lora0 640 + loraA 400 + loraB 240 bước | map_full_0 600 + dagger_0 240 bước |
| Tổng số bước (16 mẫu mỗi bước) | 1280 bước, 20 480 lượt mẫu | 840 bước, 13 440 lượt mẫu |
| Số mẫu trong kho dữ liệu từng vòng | 27 376 / 20 736 / 17 302 | 20 723 / 28 822 |
| Văn phòng | phiên bản 1 | phiên bản 2 |
| Dữ liệu Habitat | có | không |
| Ảnh bản đồ và nhãn lúc thu | mã trước v3; vòng lora0 dùng nhãn cũ còn lỗi | mã hiện tại |

Nguồn: `train_info.json` trong `g1_lora0.tgz`, `g1_loraA.tgz`, `g1_loraB.tgz` và trong `MyDrive/g1_experiments`. Lệnh train của lora0 không còn trong log, nên 16 mẫu mỗi bước ở vòng đó là giả định theo giá trị mặc định của `train.py`; số bước và số mẫu trong kho thì có ghi.

Vì vậy `dagger_0` thua loraB thì chưa kết luận được rằng dữ liệu phiên bản 2 không giúp, và thắng cũng chưa chắc là nhờ phiên bản 2.

## Câu hỏi và hai nhánh

Từ cùng một mô hình loraB, train thêm bằng dữ liệu phiên bản 2 có tốt hơn train thêm bằng dữ liệu phiên bản 1 không, khi đo ở văn phòng phiên bản 2?

| | Nhánh 1 (`from_loraB_v2`) | Nhánh 2 (`from_loraB_v1`) |
|---|---|---|
| Điểm xuất phát | loraB | loraB |
| Thầy lái | 480 lượt, phiên bản 2 | 480 lượt, phiên bản 1 |
| DAgger, loraB lái, `--beta 0.25` | 200 lượt, phiên bản 2 | 200 lượt, phiên bản 1 |
| Train | 240 bước, `--lr 5e-5` | giống hệt |

- Hai nhánh dùng cùng số thứ tự văn phòng, chưa lần train nào dùng: thầy lái 30000–30079 và 31000–31079, DAgger từ 36000 + 1000 × seed. Cùng tỉ lệ nhiệm vụ route và object.
- Số mẫu thu được sẽ khác nhau, vì độ dài đường đi khác nhau. Cắt ngẫu nhiên về số nhỏ hơn, riêng cho phần thầy lái và phần DAgger. Số lượt mẫu mô hình thật sự học bằng nhau sẵn: 240 × 16 = 3840.
- Hai nhánh cùng dùng mã hiện tại và cùng không có Habitat, nên hai khác biệt này triệt tiêu trong phép trừ giữa hai nhánh.

Số bước, tốc độ học và việc có DAgger lấy nguyên từ vòng loraB cũ. Các giá trị này được chốt ở đây, không chọn theo kết quả test 4000–4099 của gói hai.

## Đo

1. **Val 900–929, phiên bản 2, mỗi nhánh 30 lượt.** Chỉ để phát hiện hỏng kỹ thuật: cảnh lỗi, hành động sai cú pháp, robot đứng yên. Không dừng vì SR thấp.
2. **Test 5000–5199, phiên bản 2, câu gốc, một lần duy nhất**: loraB và hai nhánh. Chưa mô hình hay luật nào được đo ở các văn phòng này. Đo thêm `follower`, mô-đun và chuyên gia tại máy, không tốn GPU.

Đề xuất 200 văn phòng thay vì 100: nếu khoảng 30% văn phòng cho kết quả khác nhau giữa hai nhánh, 100 văn phòng chỉ phát hiện chắc (công suất 80%) chênh lệch từ khoảng 15 điểm, 200 văn phòng từ khoảng 11 điểm.

3. **Kiểm tra quên, chỉ khi định thay loraB**: nhánh có SR cao hơn ở mục 2 và loraB, mỗi mô hình 100 lượt trên văn phòng phiên bản 1 chưa dùng (test 5200–5299), câu gốc, so theo cặp. Chưa đo xong phần này thì không nói "thay loraB".

So theo cặp, sửa Holm cho ba phép so ở mục 2:

- **Chính: nhánh 1 − nhánh 2.** Dữ liệu phiên bản 2 có giúp hơn dữ liệu phiên bản 1 không.
- Phụ: nhánh 1 − loraB, tức lợi ích thật khi thay mô hình.
- Phụ: nhánh 2 − loraB, tức phần do train thêm và do mã mới.

Nếu một số nào vào bài báo thì chạy cả seed 1 và 2, dù seed 0 cao hay thấp, và báo mọi seed.

**Nếu muốn chọn thêm số bước (không khuyên).** Train cả hai nhánh ở 240 và 480 bước, đo trên val 900–999, lấy số bước có SR trung bình **của hai nhánh** cao nhất rồi dùng chung. Tốn thêm khoảng 2,6–3,6 giờ cho seed 0, mà 100 văn phòng val khó phân biệt hai lựa chọn chênh dưới 15 điểm.

## Thời gian trên L4

Tốc độ đo hôm nay: train 0,111 phút mỗi bước (map_full_0 và more_0 như nhau); thầy lái 480 lượt hết 5,3 phút; đo 100 lượt hết 13,0 phút (loraB, 86 bước mỗi lượt) đến 27,7 phút (map_full_0, 179 bước mỗi lượt). DAgger 200 lượt hết 30,4 phút (`map_full_0` lái); loraB đi nhanh hơn nên lấy 25–31 phút.

| Phần, tính bằng phút | Seed 0 | Mỗi seed thêm |
|---|---|---|
| Cài đặt và chạy thử | 30 | 0 |
| Thầy lái, hai phiên bản | 11 | 0 |
| DAgger, hai phiên bản | 50–62 | 50–62 |
| Train hai nhánh | 54 | 54 |
| Val, 2 × 30 lượt | 8–17 | 8–17 |
| Test loraB, 200 lượt | 26 | 0 |
| Test hai nhánh, 2 × 200 lượt | 52–111 | 52–111 |
| **Tổng** | **3,9–5,2 giờ** | **2,7–4,1 giờ** |
| Kiểm tra quên ở phiên bản 1, 2 × 100 lượt (nếu cần) | thêm 26–41 phút | thêm 13–28 phút |

Ba seed trong cùng một phiên: **9,3–13,3 giờ**. Dùng 100 văn phòng test: seed 0 còn 3,2–4,0 giờ, ba seed 7,8–10,3 giờ. Mỗi phiên Colab mở lại tốn thêm khoảng 40 phút cài đặt và thu lại ảnh thầy lái, cộng phần DAgger nếu mô hình của seed đó chưa train xong.

## Khi nào làm, khi nào không

**Ưu tiên gói ba** khi `dagger_0` không hơn loraB rõ (p chưa sửa từ 0,05 trở lên) và mục đích là cải thiện mô hình. `dagger_0` thua rõ cũng vậy, vì thua có thể do ít bước train hơn. Dù chọn hướng nào, số gói hai đã vào bài báo thì vẫn phải chạy đủ seed 1 và 2 của gói hai.

**Không làm, hoặc chưa làm**, khi:

- Người dùng không cần câu trả lời "dữ liệu phiên bản 2 có giúp không", hoặc muốn dành GPU cho việc khác.
- `dagger_0` hơn loraB rõ (p chưa sửa dưới 0,05). Khi đó nên chạy seed 1 và 2 của gói hai trước, vì quy trình train từ đầu trên phiên bản 2 đã đáng theo.
- Mục tiêu là vượt `follower` (92%). loraB mới đạt 61%, và không có gì cho thấy 240 bước bù được 31 điểm. Mục tiêu đó cần một kế hoạch khác, nhiều dữ liệu và nhiều bước hơn.
- Trần của nhãn không đạt. Trước khi thuê GPU, cho robot làm đúng theo nhãn trên val ở cả hai phiên bản (`--beta 1.1`, chạy tại máy): SR dưới 95% thì sửa nhãn trước. Đã đo ngày 24/12/2026, 100 văn phòng val mỗi loại: phiên bản 1 đạt 96% [90–98], phiên bản 2 đạt 99% [95–100], nên điều kiện này qua. Cả 5 lượt hỏng đều là robot kẹt tại chỗ (từ giây 0–12 trên 75, không đi xa quá 0,5 m nữa) trong khi lồng an toàn liên tục giảm tốc; nguyên nhân ở [loi_ket_tai_cho.md](loi_ket_tai_cho.md). Đã sửa nhãn cùng ngày; đo lại đạt 98% và 100%. Cả hai nhánh dùng nhãn đã sửa.
- Lượt chạy thử cho thấy seed 0 vượt 6,5 giờ: dừng và hỏi lại người dùng.

Dùng kết quả gói hai để quyết định có làm gói ba hay không thì không phải chỉnh theo test: công thức train đã chốt ở trên, và lần đo cuối dùng văn phòng mới.

## Giới hạn biết trước

- Phiên bản 1 và 2 khác nhau nhiều điểm: phiên bản 2 có nhiều vật cùng loại, và khoảng 15% câu phiên bản 1 nêu sai phòng. Hiệu hai nhánh cho biết cả gói dữ liệu có giúp không, không cho biết nhờ điểm nào.
- Mọi seed đều bắt đầu từ cùng loraB. Ba seed chỉ thay văn phòng DAgger, thứ tự mẫu và phép lật ảnh, nên kết luận chỉ đúng khi train tiếp từ loraB.
- Hai nhánh có số mẫu bằng nhau và cùng seed, nhưng thứ tự rút mẫu không giống hệt nhau, vì trọng số rút tính theo tỉ lệ hành động của từng kho.
- Hai nhánh không hiệu nghĩa là không thấy khác biệt ở mức 240 bước, không phải là dữ liệu phiên bản 2 vô ích.
- Trước khi thay loraB bằng nhánh nào, phải đo lại cả ở Habitat, vì hai nhánh không học thêm Habitat và có thể quên. Phần Habitat chưa tính vào giờ ở trên.

## Mốc đã đo tại máy (24/12/2026)

Test 5000–5199, phiên bản 2, câu gốc, 200 lượt mỗi bộ, không cảnh nào hỏng. Số liệu gốc: `g1_office_vln_vla/results/from_loraB/`. Công thức gói ba đã đóng băng (commit 5361920) trước khi có các số này và không đổi theo chúng.

| Bộ | SR (khoảng tin cậy 95%) | SPL | nDTW | Lượt có va chạm | Lượt kẹt ≥ 30 giây |
|---|---|---|---|---|---|
| Chuyên gia (biết trước mặt bằng) | 99,5% (97,2–99,9) | 0,992 | 0,952 | 6 | 2 |
| `follower` | 94,0% (89,8–96,5) | 0,853 | 0,858 | 6 | 0 |
| Mô-đun | 17,5% (12,9–23,4) | 0,155 | 0,439 | 2 | 0 |

Hai lượt kẹt của chuyên gia là 5011 (vẫn tới đích) và 5157 (hết 300 bước, tức 75 giây; lượt trượt duy nhất). Ở 5157 lồng an toàn bắt đi chậm 268 trên 300 bước. Chưa tìm nguyên nhân, và không sửa bộ điều khiển theo văn phòng test.

## Mã và cách chạy

**Chỉ dùng bản đóng băng** `runs/colab_goi3/colab_g1_from_loraB_5361920.ipynb` (SHA-256 `0e22669a95fc24aa7a596b974062f54c7dae9eb7ce61c7f3f5b50cf34b6dbfcb`), kết quả ở `MyDrive/g1_from_loraB`. File `g1_office_vln_vla/colab_g1_from_loraB.ipynb` trong kho đã được sinh lại từ mã mới hơn (có `--fixes`), không dùng để train gói ba. Mất bản đóng băng thì lấy lại bằng Git Bash: `git show 5361920:g1_office_vln_vla/colab_g1_from_loraB.ipynb`. Kế hoạch từng bước nằm trong `vla_policy/experiments.py` (`plan_continue`), xem mà không chạy gì:

```bash
python -m g1_office_vln_vla.vla_policy.experiments --groups continue --seeds 0 --baseline <thư mục loraB> --list
```

- **Số mẫu bằng nhau**: `train.py --match` cắt từng phần về số nhỏ hơn của hai nhánh. `train_info.json` (`parts`) ghi số mẫu trước và sau khi cắt.
- **Nhãn quay bị chặn** (như văn phòng 917 trong [loi_ket_tai_cho.md](loi_ket_tai_cho.md)): mỗi nhãn quay có ghi `turn_blocked`, và `parts` ghi tổng số. Chỉ để báo cáo, không lọc bỏ mẫu.
- **Log quyết định của VLA**: `decisions` trong file số liệu ghi hành động, có tìm được đường không, lồng an toàn giữ robot vì lý do gì. Bật hay tắt log cho kết quả y hệt.
- **Lỗi kỹ thuật trên val** (`--check`): có cảnh hỏng, không có log quyết định, hơn 5% câu trả lời không phải hành động, hoặc quá nửa số robot đi dưới 1 m. Gặp một trong bốn thì chuỗi dừng trước khi động tới văn phòng test.
- **Hai nhánh lệch số mẫu** (`--same-samples`, cùng bước với `--check`): so số mẫu đã dùng của từng phần trong hai file `train_info.json`, lệch thì dừng. Chuyện này có thể xảy ra khi Colab ngắt giữa lúc train hai nhánh, vì dữ liệu DAgger phải thu lại. Khi đó train lại nhánh trước trên dữ liệu đang có, không so tiếp.
- **Giới hạn 6,5 giờ** (chưa kể cài đặt và chạy thử): lượt chạy thử đo tốc độ train; khi chạy thật, trước mỗi bước chuỗi tính lại tổng giờ theo tốc độ đã đo và tự dừng nếu vượt. Thời gian được cộng dồn qua các lần Colab ngắt.
- Bộ điều khiển không đổi: 19 lượt chạy lại (6 `follower`, 6 mô-đun, 7 làm theo nhãn, có văn phòng 917) khớp từng vị trí với kết quả đã lưu.
