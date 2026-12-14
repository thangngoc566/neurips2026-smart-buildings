# Notebook nhỏ và dataset trọng số riêng

Notebook là `SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb`, khoảng 176 KB.
File trọng số là `weights/hierarchical_gnn_inference.pt`, khoảng 1,58 MB.
Trọng số GNN và dự báo thời tiết giữ nguyên so với notebook đã nhúng.
RLS tiếp tục học hệ số nhiệt trong từng scenario.

1. Trong Kaggle, tạo một Dataset mới và chọn Private.
2. Upload file `hierarchical_gnn_inference.pt`. Giữ nguyên tên và đuôi
   `.pt`. Đây là một file, hãy giữ nguyên file khi tải lên.
3. Import `SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb` vào notebook cuộc thi.
4. Add Input dataset trọng số vừa tạo và dataset chính thức của cuộc thi.
5. Đặt Internet OFF, Accelerator None / CPU, rồi Save & Run All.
6. Khi chạy thành công và có dòng `GATEWAY SMOKE PASSED`, chọn Submit.

Notebook tự tìm file trong các dataset đã gắn và kiểm tra SHA-256.
Không cần sửa đường dẫn theo tên dataset. Không cần upload `archive.zip`
hoặc file `hierarchical_gnn_latest_fixed.pt`.

Giữ nguyên smoke 48 bước. Khi chấm test ẩn, notebook chạy inference server
đầy đủ và bỏ giới hạn smoke.

Nếu notebook báo thiếu model, kiểm tra dataset trọng số đã được Add Input
và bên trong có file `hierarchical_gnn_inference.pt`, thay vì thư mục giải
nén chứa `data.pkl`. Nếu sai checksum, tải lại đúng file của bản đóng gói này.

Notebook này thay đổi cách nạp trọng số. Trọng số GNN, mạng dự báo thời tiết,
cách cập nhật RLS và các tham số điều khiển đều được giữ nguyên. Bản model
vòng 8 chưa được đo trọn validation hoặc chấm test ẩn trên Kaggle.
