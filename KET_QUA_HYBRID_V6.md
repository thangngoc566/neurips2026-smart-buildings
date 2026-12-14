# Kết quả Hybrid V6 hoàn tất ngày 13/12/2026

Hybrid Energy thắng Adaptive V5 trên cả 15 validation và 15 holdout. Điểm holdout giảm từ 0,016182 xuống 0,011417, tương ứng 29,45%. Kết quả ủng hộ việc dùng Hybrid Energy làm đối chứng cho vòng tiếp theo. Điểm phạt tiện nghi giảm mạnh trong thời tiết lạnh, trong khi điểm phạt chi phí và carbon trên holdout tăng nhẹ.

Pipeline hoàn tất lúc 12 giờ 49 phút ngày 13/12/2026, giờ Việt Nam, với hai worker. Smoke hoàn tất 20 lượt, validation 60 lượt và holdout 30 lượt. Một kịch bản holdout được chạy một lần bằng V5 và một lần bằng Energy. Tổng cộng có 15 kịch bản holdout độc lập về cặp building/weather, trên 3 building và 5 trajectory thời tiết.

Đã đọc lại toàn bộ 90 summary validation và holdout, đối chiếu cấu hình, nhận dạng artifact, dấu kiểm tra mã nguồn, môi trường chạy, số bước và điểm tính lại. Tất cả có đủ 8.640 bước. Bảng so sánh và lựa chọn đã lưu khớp kết quả tính lại. Mã notebook khớp SHA-256 trong báo cáo cuối. Không ghi đè kết quả study.

## So sánh với V5

| Tập | Số kịch bản mỗi bản | V5 | Energy | Giảm điểm | Thắng/thua |
|---|---:|---:|---:|---:|---:|
| Validation | 15 | 0,016874 | 0,015457 | 8,39% | 15/0 |
| Holdout | 15 | 0,016182 | 0,011417 | 29,45% | 15/0 |

Energy được khóa sau validation rồi mới chạy holdout. Cả hai tập đều không có fallback hoặc quan sát không hợp lệ ở Energy và V5.

TeamV2 ngot tại commit f933c94 có điểm validation 0,015070, thấp hơn Energy. Bản này thua V5 ở 4 ca, trong đó 2 ca vượt ngưỡng suy giảm đã đặt. Geometry đạt 0,015516, chậm hơn và điểm hơi cao hơn Energy. Vòng này chỉ đưa Energy và V5 sang holdout. Chưa có phép so sánh TeamV2, Geometry hay TeamV2 v4.2 mới nhất trên holdout này.

## Mức cải thiện khác nhau theo thời tiết

| Trajectory holdout | V5 | Energy | Giảm điểm |
|---|---:|---:|---:|
| Atlanta gap | 0,004381 | 0,004152 | 5,22% |
| Denver gap | 0,010092 | 0,008665 | 14,14% |
| Fairbanks gap | 0,050449 | 0,029112 | 42,29% |
| Phoenix gap | 0,003530 | 0,003315 | 6,09% |
| Singapore gap | 0,012457 | 0,011840 | 4,95% |

Mỗi dòng lấy trung bình trên cùng 3 building. Fairbanks đóng góp 89,56% phần giảm điểm tổng. Khi bỏ Fairbanks khỏi cả hai bản để phân tích độ nhạy, Energy vẫn tốt hơn V5 8,17% trên 12 ca còn lại. Con số 29,45% vì vậy chịu ảnh hưởng lớn của một trajectory lạnh.

Mỗi building đều tốt hơn trên cả 5 thời tiết. Mức giảm điểm trung bình của building 1620 là 34,12%, building 1631 là 36,15% và building 1634 là 12,38%. Ca cải thiện ít nhất là 1631/Atlanta, giảm 0,33%. Ca cải thiện nhiều nhất là 1631/Fairbanks, giảm 48,18%.

## Phần nào làm giảm điểm

Các cột dưới là điểm phạt đã chuẩn hóa và nhân trọng số. Chúng không phải số đo kWh hoặc kg CO₂ trực tiếp.

| Thành phần holdout | V5 | Energy | Thay đổi phần phạt |
|---|---:|---:|---:|
| Tiện nghi | 0,007227 | 0,002196 | Giảm 69,62% |
| Chi phí năng lượng | 0,003841 | 0,003878 | Tăng 0,96% |
| Carbon | 0,005113 | 0,005343 | Tăng 4,50% |

Mức giảm phạt tiện nghi lớn hơn toàn bộ mức giảm điểm, bù lại hai phần tăng còn lại. Riêng Fairbanks, phần phạt tiện nghi giảm từ 0,028346 xuống 0,004926. Cùng nhóm đó, chi phí tăng từ 0,006286 lên 0,006999 và carbon tăng từ 0,015817 lên 0,017187.

Ở Atlanta, Phoenix và Singapore, cả chi phí lẫn carbon đều giảm. Tại Denver và Fairbanks, Energy giữ tiện nghi tốt hơn với điểm phạt năng lượng cao hơn. Kết luận phù hợp là Energy cân bằng mục tiêu tốt hơn trên các ca đã đo. Chưa có cơ sở kết luận bản này tiết kiệm năng lượng đồng đều mọi khí hậu.

Trên validation, phần phạt tiện nghi giảm 31,04%, chi phí giảm 3,54% và carbon giảm 3,96%. Khác biệt giữa hai tập cho thấy cần kiểm tra từng chế độ nhiệt khi phát triển tiếp.

Trong phần điểm Energy còn mất trên holdout, chi phí và carbon chiếm 80,77%. Fairbanks vẫn chiếm 51,00% tổng điểm dù đã cải thiện. Đích tiếp theo là giảm chi phí ở ca lạnh trong khi bảo vệ khả năng giữ nhiệt độ vừa đạt được.

## Độ tin cậy và thời gian chạy

Bootstrap theo nhóm building cho chênh lệch Energy trừ V5 trên holdout có trung bình −0,004765, khoảng 95% từ −0,007134 đến −0,001475. Ba building đều cải thiện. Với chỉ ba building, khoảng này có ít khả năng mô tả các tòa nhà ẩn khác. Không coi 15 cặp là 15 building độc lập.

Các building holdout mới có seed 1620, 1631 và 1634. Trajectory thời tiết lấy từ các giờ nằm ngoài cả tám preset đã dùng của mỗi thành phố, với dấu kiểm tra nguồn trong manifest. Dữ liệu dư thiên về mùa đông và thời tiết ôn hòa. Một số trajectory nối tháng 12 và tháng 1 bằng dữ liệu cùng năm 2023. Đây là dữ liệu ghép qua chu kỳ năm. Giới hạn 450.000 ô sàn danh nghĩa để kiểm soát RAM cũng làm giảm mức phủ building lớn. Không suy diễn 29,45% thành cải thiện chắc chắn trên test ẩn.

Mean inference 96,16 ms trong bảng holdout bị kéo lên bởi ngoại lệ. Tại building 1620/Fairbanks, một lần gọi policy ghi nhận khoảng 10.887.602 ms, tương đương 3,02 giờ. Simulator của cả Energy và V5 cũng có các ngoại lệ xấp xỉ 3 giờ. Mỗi episode đó có wall-clock khoảng 9 giờ. Chưa xác định nguyên nhân các khoảng gián đoạn.

Phân vị 95 của Energy trong từng episode holdout nằm từ 7,14 đến 41,61 ms. Trung bình inference của 14 episode không có ngoại lệ lớn này là 11,76 ms. Số đó chỉ là thống kê mô tả có loại ngoại lệ được nêu rõ. Cần đo thời gian gateway trên Kaggle để kiểm tra giới hạn thực tế. Các điểm số đã đối chiếu đủ bước và cấu hình.

## Bản xuất và hướng tiếp theo

Notebook đã xuất tại [SUBMIT_HYBRID_V6.ipynb](dist/kaggle/hybrid_v6/SUBMIT_HYBRID_V6.ipynb). Bản xuất chưa được chạy smoke qua gateway thật và chưa nộp Kaggle. Mã notebook có SHA-256 0fb0b31c3e2784068073d5a6badfb0a912e4935a95f4613710322969fcfd9c98. Mã policy có SHA-256 35f2cba24b366ddc094f9721c3212436094be68b41dbcf8b1aafca90397fdcc3.

Giữ V6 Energy làm đối chứng. Vòng phát triển sau nên đo năng lượng theo giờ vắng người, khởi động và có người. Thử điều chỉnh bật/tắt, nhiệt độ cấp và ngân sách nhiệt bồn để giảm chi phí trong ca lạnh mà vẫn đạt tiện nghi. Đánh giá TeamV2 v4.2 mới nhất bằng một thí nghiệm riêng trước khi ghép. Sau khi đã xem kết quả holdout V6, các lựa chọn phát triển dựa trên nó cần được xác nhận bằng tập chưa dùng khác.

Nếu tỷ lệ cải thiện validation 8,39% chuyển nguyên sang Kaggle từ mốc V5 0,01872, dự báo là 0,01715. Nếu tỷ lệ holdout 29,45% chuyển nguyên, dự báo là 0,01321. Hai con số là phép tính theo giả định, không tạo thành khoảng tin cậy hay cam kết điểm. Thành phần khí hậu và building ẩn quyết định mức nào có thể chuyển được.

Các số liệu gốc nằm trong [final_report.json](training_runs/hybrid_v6_round/final_report.json), [holdout_comparison.json](training_runs/hybrid_v6_round/holdout_comparison.json) và [scores.csv](training_runs/hybrid_v6_round/holdout/scores.csv).
