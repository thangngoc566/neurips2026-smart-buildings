# Nộp GNN v6 với RLS học trực tuyến

Dùng file `SUBMIT_GNN_V6_ONLINE.ipynb`. Notebook đã chứa trọng số GNN vòng 8
và mạng dự báo thời tiết lấy từ checkpoint bạn cung cấp. Không cần đính kèm
`archive.zip` hay upload checkpoint riêng.

1. Import notebook vào Kaggle.
2. Đính kèm dataset chính thức của cuộc thi Smart Buildings.
3. Đặt Internet OFF và Accelerator None / CPU.
4. Save & Run All. Lượt chạy thường kiểm tra gateway công khai trong 48 bước.
5. Khi chạy thành công, chọn phiên bản đó để Submit.

Khi Kaggle chấm lại trên test ẩn, notebook khởi động inference server đầy đủ.
Giới hạn 48 bước được bỏ trong chế độ chấm.

GNN dùng trọng số đã train để chọn chiến lược. OnlineThermalID cập nhật bốn
hệ số nhiệt riêng của mỗi phòng từ các quan sát đã nhận được. GNN và mạng dự
báo thời tiết giữ nguyên trọng số. Mỗi scenario mới đặt lại trạng thái RLS.

Checkpoint gốc có `use_rls_override=False`. Notebook giữ cờ này để khớp
cấu hình train. RLS cung cấp đặc trưng cho GNN, không trực tiếp ghi đè các
tham số của bộ chấp hành nhiệt. Đây là kiến trúc v6.0 của nhánh ngot.

Đã kiểm tra trọng số nhúng bằng trọng số gốc, hành động bằng hành động của
checkpoint gốc trên các đầu vào đã kiểm tra, RLS thực sự cập nhật và không
có thay đổi trọng số GNN sau khi điều khiển. Kiểm tra luồng gateway ở máy
cá nhân dùng gateway giả lập.

Bản này chưa được đo trọn validation 8.640 bước mỗi scenario hoặc chấm test
ẩn trên Kaggle. Chưa có cơ sở kết luận điểm tốt hơn V7 Thermal.

Các file `release.json` và `hierarchical_gnn_inference.pt` phục vụ kiểm tra
nguồn gốc. Notebook đã nhúng trọng số của file inference này.
