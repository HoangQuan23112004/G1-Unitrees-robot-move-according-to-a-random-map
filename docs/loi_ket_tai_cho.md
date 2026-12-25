# Robot kẹt tại chỗ khi làm theo nhãn: chẩn đoán

24/12/2026. **Đã sửa nhãn (cách 1 bên dưới). Đã thử sửa bộ điều khiển (`--fixes`) nhưng không qua phép thử lệnh sai, nên ba công tắc vẫn tắt (25/12/2026, xem "Kết luận").** Gói hai chạy bản mã f65dfe2, trước khi sửa. Mọi LoRA tới nay đều train bằng nhãn chưa sửa.

## Hiện tượng

Khi robot làm đúng theo nhãn (`--policy vla --beta 1.1`) trên val 900–999, 5 trong 200 lượt hết giờ vì robot nhích qua lại trong vòng 0,5 m: văn phòng 914, 936, 961, 983 (phiên bản 1) và 943 (phiên bản 2). Văn phòng 935 cũng kẹt 52 giây rồi thoát được và tới đích. Theo tiêu chí ở phần số liệu bên dưới, văn phòng 926 (phiên bản 2) cũng kẹt rồi thoát được. Chạy lại sáu lượt này, có ghi từng bước, cho kết quả y hệt.

Lúc xuất phát mọi giá trị rào chắn h đều dương (vật cản từ 0,73 m, người từ 1,65 m), nên robot không xuất phát quá sát vật hay người. Nó đi được một đoạn rồi mới kẹt.

`path_m` không phát hiện được lỗi này: robot nhích liên tục nên các lượt kẹt vẫn ghi 5,5–13,9 m. Phải xem `trail`.

## Ba nguyên nhân

| Văn phòng | Rào chắn giữ robot | Nguyên nhân |
|---|---|---|
| 914, 936, 943 | vật cản | Nhãn chỉ ngược hướng đường đi của thầy (lệch 72–136 độ, giá trị giữa). Đường của thầy bắt đầu ở ngoài ảnh rồi vòng lại; `decision_to_label` bỏ đoạn ngoài ảnh và chọn đoạn sau, nhìn thấy được ở phía bên kia vật cản. |
| 935, 961 | người, đứng cách khoảng 0,85–0,95 m | Người chặn lối, bản đồ không còn đường tới điểm được chọn. |
| 983 | vật cản | Robot đứng sát tường kính. Camera không thấy mép dưới của tấm kính, nên bản đồ coi kính là lối đi và robot cứ hướng vào đó. *Sửa ngày 25/12: trước đây ghi nguyên nhân là dấu va chạm. Đó không phải nguyên nhân gốc, và khi thử cho dấu hết hạn thì robot va vào kính nhiều hơn.* |

Năm lượt đầu có chung một điểm: khi không tìm được đường tới điểm ảnh, `runner._execute` thay bằng đoạn thẳng tới điểm đó, xuyên qua vật cản. Lồng an toàn chặn đúng, nhưng nhãn và đường thẳng không đổi, nên robot không thoát ra được. Cờ báo kẹt bật 10–18 lần mỗi lượt mà không làm nhãn thay đổi.

Ba nguyên nhân này suy ra từ nhật ký từng bước của mỗi lượt, chưa kiểm bằng cách bỏ từng nguyên nhân rồi chạy lại; riêng lỗi nhãn đã được xác nhận khi sửa nhãn (xem dưới).

Văn phòng 926 khác cả ba: người ở xa (từ 2,4 m), không có va chạm, và lần nào cũng tìm được đường. Robot lắc qua lại trong chỗ hẹp, cách điểm cuối của đường khoảng 0,2–0,4 m, rồi thoát ra và tới đích sau 184 bước. Nguyên nhân tìm ra ngày 25/12: bộ tìm đường đổi qua đổi lại giữa một lối ngắn (6 ô) và một đường vòng (115 ô), vì nó ưu tiên lối rộng dù dài hơn nhiều. Cách `path` bên dưới sửa đúng chỗ này.

## Ảnh hưởng tới số liệu đã có

Tiêu chí: từ 30 giây trở lên, mọi vị trí đều nằm trong vòng 0,5 m quanh tâm của đoạn đó.

| Tập đo | Kết quả |
|---|---|
| 4000–4099 phiên bản 2: chuyên gia, `follower`, mô-đun | 0 lượt |
| 5000–5199 phiên bản 2: chuyên gia | 2/200 lượt: 5011 (vẫn tới đích) và 5157 (hỏng). Chưa tìm nguyên nhân |
| 5000–5199 phiên bản 2: `follower`, mô-đun | 0/200 lượt mỗi bộ |
| 3000–3099, câu gốc: `follower` và mô-đun, chạy lại 27 lượt hết giờ | 0 lượt, dài nhất 22 giây (tính từ điểm đầu đoạn); kết quả chạy lại khớp bản đã lưu |
| 3000–3099, VLA | Không kiểm được: chưa lưu `trail`. Trong 21 lượt hết giờ (câu gốc), 1 lượt bị lồng an toàn giảm tốc hơn nửa thời gian |
| 4000–4099 phiên bản 2: loraB | 2 lượt, cả hai hỏng |
| 4000–4099 phiên bản 2: `map_full_0` | 14 lượt, 13 hỏng |
| 4000–4099 phiên bản 2: `more_0` | 6 lượt, 5 hỏng |
| 4000–4099 phiên bản 2: `dagger_0` | 3 lượt, cả ba hỏng |

- Số của `follower` và mô-đun không bị ảnh hưởng ở các lượt đã kiểm. Chuyên gia có 2 lượt kẹt ở 5000–5199.
- Các mô hình VLA có đứng một chỗ lâu, nhưng **chưa biết có cùng nguyên nhân hay không**, vì lượt đo VLA không ghi quyết định từng bước. Một phần chắc chắn khác: `map_full_0` có 4 lượt và `more_0` có 3 lượt hỏng khi robot đã ở cách đích dưới 1 m mà không ra lệnh dừng.
- Không được trừ các lượt này khỏi kết quả. Đó là hành vi của cả hệ thống, và mọi mô hình VLA dùng chung bộ điều khiển.

**Nhãn train hầu như không bị lỗi khi thầy lái.** Trên 20 văn phòng train mỗi phiên bản, nhãn GOAL lệch quá 45 độ so với đường của thầy là 1/536 (phiên bản 1) và 0/707 (phiên bản 2).

**Trong dữ liệu DAgger lỗi này nhiều hơn.** Chạy lại 200 lượt DAgger của gói hai từ các hành động đã ghi, không cần mô hình: 160/3146 nhãn GOAL của nhiệm vụ route (5,1%) lệch quá 45 độ, ở 19/167 lượt, riêng một lượt chiếm 110 nhãn. Đây là ước lượng: chỉ tính 4436/5762 nhãn có vị trí chạy lại lệch dưới 0,15 m so với bản gốc. Nhãn đã sửa đổi 147/160 trường hợp thành lệnh quay.

## Cách sửa

1. **`decision_to_label`, đã làm**: nếu hướng tới điểm ảnh lệch quá 45 độ so với đoạn đầu đường của thầy thì ra nhãn quay về phía đoạn đầu đó. Chỉ đổi nhãn, không đổi cách chạy mô hình đã có. Đo lại trên val 900–999, cùng 100 văn phòng:

   | | Trước | Sau |
   |---|---|---|
   | Phiên bản 1 | 96/100 | 98/100 |
   | Phiên bản 2 | 99/100 | 100/100 |

   Ba lượt được sửa đúng là 914, 936, 943. Không lượt nào từ đạt thành hỏng. Còn hỏng 961 (người chắn) và 983 (dấu va chạm). Một tác dụng phụ: ở văn phòng 917 nhãn mới bảo quay khi robot sát vật cản, lồng an toàn không cho quay, nên robot đứng 40 giây rồi mới đi tiếp và vẫn tới đích (241 bước, trước là 112).
2. **`runner._execute`, đề xuất, chưa thử**: khi không có đường tới điểm ảnh, đi tới điểm gần đó nhất mà bản đồ cho là tới được; không có điểm nào thì đứng yên và báo bị chặn, thay cho đoạn thẳng xuyên vật cản. Đổi kết quả của **mọi** mô hình VLA.
3. **Dấu va chạm, đề xuất, chưa thử**: cho hết hạn sau một thời gian, hoặc thu nhỏ khi nó bịt lối đi duy nhất. Đổi kết quả của mọi policy.

Cách 2 và 3 phải tăng phiên bản và đo lại mọi bên, nên chỉ làm khi có dịp đo lại tất cả, từng cách một, thử trên val.

Từ gói sau, lượt đo VLA phải ghi quyết định từng bước: loại hành động, điểm ảnh, có tìm được đường không, lý do lồng an toàn giảm tốc. Thiếu log này thì không phân biệt được robot kẹt vì bộ điều khiển hay vì mô hình.

Log từng bước: `runs/goi3_local/trace_v1`, `trace_v2`; số đếm nhãn: `runs/goi3_local/labels_v1`, `labels_v2`. Các file này chỉ có trên máy.

## Sửa bộ điều khiển: `--fixes` (24/12/2026)

Ba công tắc trong `runner.run_episode`, mặc định tắt, nên mọi số đã công bố và notebook gói ba không đổi. Mã khoá ở commit ad250d1.

| Công tắc | Làm gì |
|---|---|
| `path` (chỉ VLA) | Không chọn đường dài hơn 1,5 lần đường ngắn nhất cộng 0,5 m. Không có đường tới điểm ảnh thì đi tới chỗ gần đó nhất tới được, không đi thẳng xuyên vật cản |
| `aside` | Không quay được thì nhích ra xa vật cản rồi quay tiếp; kéo dài 4 giây thì báo cho policy là bị kẹt |
| `back_off` | Quanh quẩn trong 0,5 m suốt 10 giây thì lùi 1,2 m theo đường vừa đi (lần sau 1,8 m, rồi 2,4 m), nhìn lại chỗ cũ và quyết định lại |

### Kết quả trên val (mã ad250d1, tới 17:35 ngày 24/12)

| Phép thử | SR trước → sau | Hỏng → đạt | Đạt → hỏng | Kẹt ≥ 30 giây | Lượt có va chạm |
|---|---|---|---|---|---|
| Làm theo nhãn, 900–999, hai phiên bản (200 lượt), cả ba cách | 198 → 199 | 1 (961) | 0 | 5 → 0 | 8 → 8 |
| Lệnh sai: 30% các đoạn 5 giây giữ một điểm ảnh ngẫu nhiên, 900–949 (100 lượt), cả ba cách | 98 → 95 | 0 | 3 (917 phiên bản 1; 911 và 927 phiên bản 2) | 1 → 1 | 3 → 3 |
| Chỉ `aside`, 2 văn phòng có thể kích hoạt | 2 → 2 | 0 | 0 | | |
| Chỉ `back_off`, 8 văn phòng có thể kích hoạt | 6 → 6 | 1 (961) | 1 (926) | | |
| Chỉ `path`, làm theo nhãn, 200 lượt | 198 → 199 | 1 (961) | 0 | 5 → 2 (còn 917 và 983) | 8 → 8 |

**Phép thử lệnh sai cho thấy cách sửa có thể gây hại**, dù 3 lượt chưa đủ để kết luận (p = 0,25). Đọc kết quả thì 911 và 927 hết giờ sau khi đi lạc xa hơn; giả thuyết là `path` giúp robot tới được cả những điểm sai mà trước đây vật cản chặn lại. 917 vẫn quanh quẩn một chỗ dù đã lùi 2 lần. Cũng có thể chỉ là hết giờ vì lùi tốn thời gian: cả ba lượt đều hết 300 bước, đều có lùi 1–2 lần, và bản không sửa vốn đã cần 253, 259 và 169 bước. Để phân biệt: chạy lại ba lượt với từng cách riêng, và với giới hạn 400 bước cho cả hai bên (chỉ để chẩn đoán). Phải xem hai việc này **trước** lần xác nhận. Nếu sửa mã thì khoá lại, đo lại val, rồi mới xác nhận.

Đã chẩn đoán với giới hạn 400 bước (25/12; ô ghi số bước khi tới đích):

| Lượt | Không sửa | `path` | `aside` | `back_off` | Cả ba |
|---|---|---|---|---|---|
| 917 phiên bản 1 | 169 | hỏng | 169 | hỏng | hỏng |
| 911 phiên bản 2 | 259 | 307 | 259 | 286 | 331 |
| 927 phiên bản 2 | 253 | 229 | 253 | 310 | 310 |

Vậy 911 và 927 chỉ thiếu thời gian. 917 là lượt hỏng thật: robot đứng cạnh tường kính của phòng họp, cửa ở bên phải.

Không làm, vì đã dừng: `follower`, mô-đun, chuyên gia trên val; lần xác nhận.

Chạy tiếp (bỏ qua lượt đã xong): `bash runs/goi3_local/back_off/all.sh`. So từng cặp: `python runs/goi3_local/back_off/compare.py <không sửa> <có sửa>`.

### Đo thêm phép thử lệnh sai, ghi trước khi chạy (25/12, 9:25)

Lệnh sai được rút theo văn phòng và số lần robot hỏi lệnh. Cách sửa làm đổi số lần hỏi, nên sau khi hai bên đi khác nhau thì chúng gặp lệnh sai ở những chỗ khác nhau. Một phần của kết quả 98 → 95 vì vậy là may rủi.

- Chạy thêm 2 hạt giống lỗi trên cùng 100 lượt val (900–949, hai phiên bản), không sửa và cả ba cách, mã ad250d1. Lưu số lệnh sai và số lần hỏi của mỗi lượt.
- Gộp cả 3 hạt giống, kể cả bộ đã có: 300 cặp. Báo số lượt đạt → hỏng và hỏng → đạt; khoảng tin cậy 95% của hiệu SR lấy mẫu lại theo văn phòng (số 900–949, gồm cả hai phiên bản), không theo lượt.
- Đọc kết quả: đạt → hỏng nhiều hơn hỏng → đạt trên 300 cặp thì mã hiện tại không qua, và chỉ còn một vòng sửa. Ngược lại thì đi tiếp tới lần xác nhận.
- Đây là đo thêm, không tính là vòng sửa mã.

### Kết luận (25/12/2026): không dùng `--fixes`

Gộp 3 hạt giống lỗi, 300 cặp, mã ad250d1:

| Hạt giống | SR trước → sau | Hỏng → đạt | Đạt → hỏng | Kẹt ≥ 30 giây | Lượt có va chạm |
|---|---|---|---|---|---|
| đầu | 98 → 95 | 0 | 3 | 1 → 1 | 3 → 3 |
| thêm 1 | 99 → 99 | 1 (917 phiên bản 1) | 1 (942 phiên bản 2) | 1 → 0 | 4 → 5 |
| thêm 2 | 98 → 98 | 1 (901 phiên bản 2) | 1 (943 phiên bản 2) | 0 → 0 | 6 → 6 |
| **Gộp** | **295 → 292** | **2** | **5** | 2 → 1 | 13 → 14 |

Hiệu SR −1,0 điểm, khoảng tin cậy 95% theo văn phòng [−2,7; 0,3], p McNemar 0,45. Số bước trung vị ở các cặp cả hai bên cùng đạt: 96 → 92. Tỉ lệ lệnh sai ở hai hạt giống thêm: 0,301 và 0,300 (hạt giống đầu không lưu). Tab phản biện tính lại bằng script riêng, khớp.

**Cách đọc: không thấy lợi, có thể hơi hại, chưa phân biệt được với 0.** Theo quy ước đã ghi (đạt → hỏng nhiều hơn hỏng → đạt), mã này không qua.

Xem lại từng bước của 5 lượt hỏng, cả 5 đều hết 300 bước:

| Lượt | Cách làm hỏng | Diễn biến |
|---|---|---|
| 917 phiên bản 1 | `path` hoặc `back_off` riêng | Bản đồ thiếu gần hết tấm kính bên trái cửa, vì camera chỉ định vị được kính khi thấy mép dưới của nó. Hai dấu va chạm làm hẹp cửa thật. Bộ tìm đường lúc chọn cửa, lúc chọn lối giả xuyên kính. Không sửa cũng gặp lỗi này: 917 hỏng ở hạt giống thêm 1 khi không sửa |
| 942 phiên bản 2 | `path` | Lệnh sai đưa robot ra khỏi phòng đích. Quay lại thì có người đứng ở cửa; robot chờ, hoặc đi vòng tới 8 m |
| 943 phiên bản 2 | `back_off` | Robot đang lách chậm qua cửa hẹp thì bị kéo lùi. Bản không sửa đứng ở đó khoảng 11 giây rồi tự qua |
| 911 phiên bản 2 | `path` | Chỉ thiếu thời gian (tới đích ở 307 bước, cả ba cách: 331) |
| 927 phiên bản 2 | `back_off` | Chỉ thiếu thời gian (tới đích ở 310 bước) |

**Không dùng vòng sửa mã cuối.** Điều kiện đặt ra trước khi dò là phải có một nguyên nhân chung trong mã giải thích từ 2 lượt trở lên. Năm lượt này không có. Có thể kéo dài ngưỡng 10 giây của `back_off` để cứu 943, nhưng đó là chỉnh tham số theo một văn phòng, dựa trên chênh lệch chưa khác 0.

Vì vậy:

- `--fixes` giữ trong mã, mặc định tắt. Không chạy lần xác nhận; dải 40000–40099 vẫn chưa ai dùng.
- Khi robot làm đúng theo nhãn, ba cách có tác dụng trên val (kẹt 5 → 0, SR 198 → 199). Lợi ích đó mất đi khi có lệnh sai, mà VLA thì hay chọn sai.
- Lợi ích tối đa với VLA vốn nhỏ: ở 4000–4099, loraB kẹt 2/100 lượt, còn phần lớn lượt hỏng là dừng ở phòng sai.
- Việc đáng làm hơn, chưa thử: cho bản đồ nhớ trọn tấm kính. Nó liên quan tới 917 và 983, nhưng làm đổi ảnh bản đồ, tức đầu vào của mô hình, nên phải làm cùng một lần train lại.

Dữ liệu: `runs/goi3_local/back_off/` (`stress*.json`, `pool.py`, `diagS34-*.json`, `trace3.py`, `mapcheck.py`), chỉ có trên máy.

### Quy ước cho lần xác nhận, ghi trước khi chạy (không chạy, xem kết luận ở trên)

Ba cách được thiết kế và chỉnh trên val 900–999, nên số trên val không phải bằng chứng độc lập. Xác nhận **một lần** trên văn phòng 40000–40099, phiên bản 1 và 2. Dải này thuộc tập train, chưa ai dùng, và nằm ngoài gói ba.

- **Cách nào vào lần xác nhận:** cách nào chạy riêng trên val làm hỏng nhiều lượt hơn số lượt nó cứu thì bỏ trước. Các cách còn lại được bật cùng lúc.
- **Chỉ số chính:** SR khi robot làm theo nhãn, 200 lượt, có sửa so với không sửa, theo cặp từng văn phòng. Báo số lượt hỏng thành đạt, đạt thành hỏng và p McNemar chính xác.
- **Chỉ số phụ:** số lượt kẹt từ 30 giây, số lượt có va chạm, số bước trung vị ở các lượt cả hai bên cùng đạt. Phép thử lệnh sai ở 40000–40049 (100 lượt) và `follower` ở 40000–40099 (200 lượt), cùng cách báo.
- **Giữ** nếu cả bốn điều đúng: số lượt đạt thành hỏng không nhiều hơn số lượt hỏng thành đạt, ở cả ba phép thử (làm theo nhãn, lệnh sai, `follower`); số lượt kẹt giảm; số lượt có va chạm tăng không quá 4 trên 200; không có lỗi phần mềm. Sai một điều thì không đề xuất dùng.
- *Sửa quy ước lúc 17:35 ngày 24/12, sau khi thấy số val và trước khi có số xác nhận:* thêm phép thử lệnh sai vào điều kiện giữ, vì nó gần với lỗi của VLA hơn làm theo nhãn. Sửa đổi này chỉ làm quy ước chặt hơn.
- Chỉ sửa mã thêm một vòng. Nếu sau đó phép thử lệnh sai trên val vẫn xấu đi thì dừng, giữ `--fixes` tắt, và báo là đã thử mà không đủ tốt.
- Sau lần này không chỉnh mã nữa. Phải chỉnh thì dùng dải văn phòng mới.
- Kết quả chỉ nói về bộ điều khiển. Có giúp VLA hay không thì phải đo với VLA.
- Bật các cách này cho số liệu chính thức nghĩa là đo lại mọi bên, do người dùng quyết.
