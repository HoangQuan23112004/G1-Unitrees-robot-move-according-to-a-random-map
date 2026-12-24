# Robot kẹt tại chỗ khi làm theo nhãn: chẩn đoán

24/12/2026. Chỉ chẩn đoán, **chưa sửa mã**. Bộ điều khiển và cách tạo nhãn giữ nguyên tới khi gói hai đo xong.

## Hiện tượng

Khi robot làm đúng theo nhãn (`--policy vla --beta 1.1`) trên val 900–999, 5 trong 200 lượt hết giờ vì robot nhích qua lại trong vòng 0,5 m: văn phòng 914, 936, 961, 983 (phiên bản 1) và 943 (phiên bản 2). Văn phòng 935 cũng kẹt 52 giây rồi thoát được và tới đích. Chạy lại sáu lượt này, có ghi từng bước, cho kết quả y hệt.

Lúc xuất phát mọi giá trị rào chắn h đều dương (vật cản từ 0,73 m, người từ 1,65 m), nên robot không xuất phát quá sát vật hay người. Nó đi được một đoạn rồi mới kẹt.

`path_m` không phát hiện được lỗi này: robot nhích liên tục nên các lượt kẹt vẫn ghi 5,5–13,9 m. Phải xem `trail`.

## Ba nguyên nhân

| Văn phòng | Rào chắn giữ robot | Nguyên nhân |
|---|---|---|
| 914, 936, 943 | vật cản | Nhãn chỉ ngược hướng đường đi của thầy (lệch 72–136 độ, giá trị giữa). Đường của thầy bắt đầu ở ngoài ảnh rồi vòng lại; `decision_to_label` bỏ đoạn ngoài ảnh và chọn đoạn sau, nhìn thấy được ở phía bên kia vật cản. |
| 935, 961 | người, đứng cách khoảng 0,85–0,95 m | Người chặn lối, bản đồ không còn đường tới điểm được chọn. |
| 983 | vật cản | Sau một lần va chạm, dấu va chạm làm khe đi qua chỉ còn 0,32 m tính từ tim robot. Thân robot cần 0,30 m, và robot không lách vào được. |

Năm lượt đầu có chung một điểm: khi không tìm được đường tới điểm ảnh, `runner._execute` thay bằng đoạn thẳng tới điểm đó, xuyên qua vật cản. Lồng an toàn chặn đúng, nhưng nhãn và đường thẳng không đổi, nên robot không thoát ra được. Cờ báo kẹt bật 10–18 lần mỗi lượt mà không làm nhãn thay đổi.

## Ảnh hưởng tới số liệu đã có

Tiêu chí: robot ở trong vòng 0,5 m từ 30 giây trở lên.

| Tập đo | Kết quả |
|---|---|
| 4000–4099 phiên bản 2: chuyên gia, `follower`, mô-đun | 0 lượt |
| 3000–3099, câu gốc: `follower` và mô-đun, chạy lại 27 lượt hết giờ | 0 lượt, dài nhất 22 giây; kết quả chạy lại khớp bản đã lưu |
| 3000–3099, VLA | Không kiểm được: chưa lưu `trail`. Trong 21 lượt hết giờ (câu gốc), 1 lượt bị lồng an toàn giảm tốc hơn nửa thời gian |
| 4000–4099 phiên bản 2: loraB | 2 lượt, cả hai hỏng |
| 4000–4099 phiên bản 2: `map_full_0` | 14 lượt, 13 hỏng |
| 4000–4099 phiên bản 2: `more_0` | 6 lượt, 5 hỏng |

- Số của `follower`, mô-đun và chuyên gia không bị ảnh hưởng ở các lượt đã kiểm.
- Các mô hình VLA có đứng một chỗ lâu, nhưng **chưa biết có cùng nguyên nhân hay không**, vì lượt đo VLA không ghi quyết định từng bước. Một phần chắc chắn khác: `map_full_0` có 4 lượt và `more_0` có 3 lượt hỏng khi robot đã ở cách đích dưới 1 m mà không ra lệnh dừng.
- Không được trừ các lượt này khỏi kết quả. Đó là hành vi của cả hệ thống, và mọi mô hình VLA dùng chung bộ điều khiển.

**Nhãn train hầu như không bị lỗi khi thầy lái.** Trên 20 văn phòng train mỗi phiên bản, nhãn GOAL lệch quá 45 độ so với đường của thầy là 1/536 (phiên bản 1) và 0/707 (phiên bản 2). Dữ liệu DAgger có thể nhiều hơn, vì mô hình hay đứng ở chỗ lạ; chưa đo.

## Đề xuất sửa

Chưa cách nào được thử.

1. **`decision_to_label`**: nếu hướng tới điểm ảnh lệch quá 45 độ so với đoạn đầu đường của thầy thì ra nhãn quay về phía đoạn đầu đó. Chỉ đổi nhãn, không đổi cách chạy mô hình đã có.
2. **`runner._execute`**: khi không có đường tới điểm ảnh, đi tới điểm gần đó nhất mà bản đồ cho là tới được; không có điểm nào thì đứng yên và báo bị chặn, thay cho đoạn thẳng xuyên vật cản. Đổi kết quả của **mọi** mô hình VLA.
3. **Dấu va chạm**: cho hết hạn sau một thời gian, hoặc thu nhỏ khi nó bịt lối đi duy nhất. Đổi kết quả của mọi policy.

Làm sau khi gói hai xong, từng cách một, thử trên val. Cách 2 và 3 phải tăng phiên bản và đo lại mọi bên. Nếu làm gói ba thì nên sửa cách 1 trước khi thu dữ liệu, cho cả hai nhánh như nhau.

Log từng bước: `runs/goi3_local/trace_v1`, `trace_v2`; số đếm nhãn: `runs/goi3_local/labels_v1`, `labels_v2`. Các file này chỉ có trên máy.
