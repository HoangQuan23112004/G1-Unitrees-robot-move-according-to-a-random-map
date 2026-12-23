# Danh sách việc v3

## foundation
- [ ] `pyproject.toml`; pytest chạy song song
- [ ] Mẫu prompt và `render_bev` từ mã gốc
- [ ] Từ chối val/test lấn sang nhau
- [ ] Ghi cảnh lỗi vào JSON, trả mã lỗi
- [ ] `build_notebook --check`

## restructure
- [ ] `perception/grid.py`; mã v1 vào `baselines/v1`
- [ ] Chia `test_v2.py` theo module
- [ ] Kết quả val trùng khớp với mốc

## safety-glass
- [ ] `mark_blocked` theo hướng di chuyển
- [ ] `certified` phản ánh đúng thực tế
- [ ] Đo val

## language
- [ ] Từ đồng nghĩa, cách nói thường ngày, phủ định, vật mốc
- [ ] Số thứ tự cửa; câu bắt đầu từ hành lang
- [ ] Bộ câu viết tay (phát triển / giữ lại)
- [ ] Đo val

## stop-verify
- [ ] Tìm nguyên nhân tới đích mà không dừng, rồi sửa

## release
- [ ] Đo test một lần, cập nhật README và CLAUDE.md, tạo lại notebook, review
