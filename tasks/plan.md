# Kế hoạch v3

Spec: `SPEC.md`. Làm tuần tự theo module; mỗi việc gồm test tái hiện, sửa, chạy lại test, commit.

- Mốc so sánh: mã gốc (`ab952a2`) trên 100 văn phòng val, seed 900–999. So theo cặp, từng văn phòng.
- `restructure` không được đổi hành vi: kết quả từng lượt phải trùng khớp với mốc.
- Thay đổi hành vi nào không có lợi trên val thì bỏ, và ghi lại số đo.
- Tập test chỉ chạy một lần, ở `release`.

Rủi ro chính: LoRA hiện có phụ thuộc prompt và `render_bev`. Có test so ảnh và prompt với mẫu lấy từ mã gốc.
