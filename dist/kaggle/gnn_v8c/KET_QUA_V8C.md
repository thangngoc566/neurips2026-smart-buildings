# V8-C · GNN và hiệu chỉnh nhiệt độ trực tuyến

**Nên giữ V6 làm mốc.** Trong 4 lần thử ngắn, dự báo nhiệt độ trước 5 phút của V8-C chính xác hơn ở cả 4 ca. Điểm phạt chỉ giảm ở Denver. Chưa có bằng chứng để ưu tiên V8-C khi nộp Kaggle.

## Thay đổi so với V6

1. Giữ 4 hệ số nhiệt `U_ext`, `U_mass`, `Q_occ_delta`, `Q_base` cùng cách tạo đặc trưng cho GNN. Tệp trọng số vòng 8 và cả hai mạng nơ-ron giữ nguyên.
2. Mỗi phòng học thêm một hệ số β riêng, khởi tạo bằng 0. Sai số e là nhiệt độ vừa đo trừ dự báo RLS gốc đã lưu từ bước trước. RLS một biến học quan hệ giữa hai sai số liên tiếp. Lần dự báo tiếp theo cộng β × e vào dự báo RLS, giới hạn phần bù ở ±0,40 °C. Hệ số quên là 0,999 và P khởi tạo bằng 2. Mọi trạng thái được đặt lại khi đổi kịch bản.
3. So sánh hai dự báo đã lưu với nhiệt độ vừa nhận của từng phòng. Khi dự báo RLS có bù sai số tốt hơn dự báo vật lý của V6 theo trung bình trượt, bộ điều khiển trộn tối đa 50% dự báo mới vào nhiệt độ dùng để tính lệnh. Mức trộn tăng dần từ sau lần cập nhật 8 đến lần 56. Thay đổi cuối cùng bị chặn ở ±0,10 °C.
4. Chỉ hiệu chỉnh nhiệt độ trước khi lập kế hoạch cấp gió, sưởi và làm mát. Giữ `use_rls_override=False` như lúc huấn luyện. Cơ chế mới hoạt động độc lập với cờ đó và không ghi đè mô hình tải nhiệt cũ.

## Kết quả trên máy

Mỗi ca gồm 576 bước ở `building_train_1`, tương đương 2 ngày. V8-C chạy trực tiếp trong mô phỏng của starter-kit. Điểm V6 lấy từ lượt chạy đã lưu cùng seed 0. Phát lại V8-C khi tắt hiệu chỉnh cho kết quả trùng toàn bộ 2.304 lệnh đã lưu của V6. MAE là sai số tuyệt đối trung bình của dự báo nhiệt độ trước 5 phút. Cả điểm phạt lẫn MAE càng nhỏ càng tốt.

| Kịch bản | Điểm V6 | Điểm V8-C | MAE V6 (°C) | MAE V8-C (°C) |
|---|---:|---:|---:|---:|
| Phoenix 5 | 0,008067815 | 0,008068318 | 0,006159 | 0,005136 |
| Denver 7 | 0,000229551 | 0,000229528 | 0,003325 | 0,003043 |
| Fairbanks 1 | 0,002585771 | 0,002585800 | 0,004670 | 0,004545 |
| Singapore 8 | 0,003431036 | 0,003431068 | 0,002789 | 0,002578 |
| **Trung bình** | **0,003578543** | **0,003578679** | **0,004236** | **0,003825** |

Sai số dự báo trung bình giảm 9,68%. Chi phí năng lượng và phát thải tăng nhẹ, vượt phần giảm phạt tiện nghi. Điểm trung bình tăng 0,0038%. Chênh lệch này rất nhỏ. Bốn ca cùng một tòa nhà và chỉ một phần thời gian có người. Cần chạy đủ 8.640 bước trên các tòa nhà validation trước khi kết luận về khả năng cải thiện điểm.

Mỗi ca có 574 lượt cập nhật hệ số nhiệt và 573 cặp sai số để học β. Không có dự báo không hợp lệ hay lần chuyển sang bộ điều khiển dự phòng. Gateway chính thức của starter-kit đã chạy thử 48 bước trên một bản sao dữ liệu train Phoenix 5 và xuất được một hàng kết quả. Chưa gửi bài lên Kaggle. [Xem số liệu và mã băm](verification.json).

## Dùng lại dữ liệu Kaggle

Import [SUBMIT_GNN_V8C.ipynb](SUBMIT_GNN_V8C.ipynb). Giữ dataset cuộc thi và dataset riêng chứa [hierarchical_gnn_inference.pt](../gnn_v6_online_separate/weights/hierarchical_gnn_inference.pt). Không cần tải lại trọng số nếu dataset này đã được gắn. Dùng CPU, tắt Internet và giữ nguyên giới hạn 48 bước của lượt chạy thử. Notebook tự bỏ giới hạn ở lượt chấm chính thức.

## Kiểm tra lại

Chạy từ thư mục gốc của repo với Python có các phụ thuộc starter-kit và PyTorch. Lệnh cuối tạo lại cả hai lượt V6 và V8-C. Có thể thêm `--reuse-v6` để dùng lượt V6 đã lưu nếu có.

```powershell
python package_gnn_v8c.py
python -m unittest gnn_v8c_test -v
python evaluate_gnn_v8c.py --steps 576 --scenarios building_train_1/phoenix_5 building_train_1/denver_7 building_train_1/fairbanks_1 building_train_1/singapore_8
```

Để kiểm tra riêng gateway, chạy `python smoke_gnn_v8c_gateway.py` sau khi đóng gói. Môi trường kiểm thử trên máy này dùng thêm `grpcio-tools==1.70.0`, `polars==1.31.0` và `opentelemetry-api==1.35.0` trong `training_runs/gnn_v8c/sdk_packages`. Notebook nộp bài sử dụng SDK và thư viện có sẵn của Kaggle.
