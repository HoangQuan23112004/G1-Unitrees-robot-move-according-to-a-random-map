# Danh sách việc v3

## foundation
- [x] `pyproject.toml`; pytest chạy song song
- [x] Mẫu prompt và `render_bev` từ mã gốc
- [x] Từ chối val/test lấn sang nhau
- [x] Ghi cảnh lỗi vào JSON, trả mã lỗi
- [x] `build_notebook --check`

## restructure
- [x] `perception/grid.py`; mã v1 vào `baselines/v1`
- [x] Chia `test_v2.py` theo module
- [x] Kết quả val trùng khớp với mốc

## safety-glass
- [x] `mark_blocked` theo hướng di chuyển
- [x] `certified` phản ánh đúng thực tế
- [x] Đo val

## language
- [x] Từ đồng nghĩa, cách nói thường ngày, phủ định, vật mốc
- [ ] Số thứ tự cửa: đọc được, bộ điều hướng chưa dùng
- [x] Câu bắt đầu từ hành lang: đã thử, bỏ vì không có lợi
- [x] Bộ câu viết tay (phát triển / giữ lại)
- [x] Đo val

## stop-verify
- [x] Tìm nguyên nhân tới đích mà không dừng, rồi sửa

## release
- [x] Đo test một lần, cập nhật README và CLAUDE.md, tạo lại notebook, review
