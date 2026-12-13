# Hướng cải tiến sau Hybrid V6 Energy

**Ưu tiên học thời điểm tắt và bật lại từng cụm điều hòa (AHU).** Giữ bộ ước lượng nhiệt của V6 làm điểm xuất phát. Đo chi phí trong thời gian vắng người, lúc khởi động lại và khi đã có người để tránh tiết kiệm ban đêm rồi mất nhiều điểm hơn vào buổi sáng.

Tài liệu ngày 13/12/2026. V7 ở đây là tên dự kiến cho vòng phát triển kế tiếp. Version 7 trên Kaggle là lượt nộp Adaptive V5 đã đạt 0,01872. Phân tích dưới đây dùng train và validation, giữ nguyên lựa chọn V6 đã khóa và không dùng kết quả holdout để điều chỉnh.

## 1. Phần điểm có thể cải thiện

Đã đối chiếu đủ 60 kết quả với cấu hình, mã nguồn và bảng xếp hạng đã lưu. Mỗi bản chạy 15 kịch bản × 8.640 bước. Ba cột điểm phạt đã nhân trọng số. [Kaggle công bố cách tính điểm](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview/description) với trọng số tiện nghi, chi phí và carbon lần lượt là 0,6, 0,2 và 0,2. Điểm càng thấp càng tốt.

| Bản | Tiện nghi | Chi phí | Carbon | Điểm local |
|---|---:|---:|---:|---:|
| Adaptive V5 | 0,002863 | 0,006401 | 0,007610 | 0,016874 |
| Hybrid Energy | 0,001974 | 0,006175 | 0,007308 | 0,015457 |
| Hybrid Geometry | 0,002034 | 0,006174 | 0,007308 | 0,015516 |
| TeamV2 ngot f933c94 | 0,002832 | 0,005860 | 0,006378 | 0,015070 |

Hybrid Energy thắng V5 trên cả 15 kịch bản. Cải thiện tiện nghi đóng góp 62,75% mức giảm điểm. Tuy nhiên, chi phí và carbon hiện chiếm 87,23% phần phạt còn lại. Ngay cả khi xóa toàn bộ phạt tiện nghi mà giữ hai thành phần kia, điểm local vẫn khoảng 0,01348.

| Cửa sổ thời tiết | Hybrid Energy | TeamV2 | Số tòa TeamV2 thắng Energy |
|---|---:|---:|---:|
| Atlanta 4 | 0,00967 | 0,00855 | 3/3 |
| Denver 1 | 0,02544 | 0,02619 | 1/3 |
| Fairbanks 3 | 0,02175 | 0,02418 | 1/3 |
| Phoenix 7 | 0,00770 | 0,00604 | 3/3 |
| Singapore 2 | 0,01273 | 0,01040 | 3/3 |

Denver và Fairbanks đóng góp 61,06% tổng điểm từ 6/15 kịch bản. TeamV2 tiết kiệm carbon trung bình ở hai nhóm này nhưng mất nhiều điểm tiện nghi hơn. Nên thử cơ chế giảm gia nhiệt lại khi trời nóng của TeamV2 và giữ khả năng phục hồi phòng lạnh của V6. Ước lượng trạng thái từ cảm biến ngoài trời, độ lệch nhiệt và tốc độ phục hồi từng phòng. Tên trạm chỉ dùng để phân tích.

Nếu biết trước điểm cuối và chọn một bản tốt nhất cho từng kịch bản trong bốn bản, trung bình chỉ xuống 0,014090, giảm 8,85% so với Energy. Đây là phép tính nhìn lại. Một bộ điều khiển có thể vượt mốc này bằng cách thay đổi quyết định trong từng bước. Trung bình cộng các lệnh van và quạt có thể cho lưu lượng khác dự kiến vì áp suất và độ mở cùng quyết định lưu lượng.

## 2. Phép thử train đã chạy

Nguồn là 60 lượt PID và PID có thêm nhiễu điều khiển, 30 cặp tòa nhà và thời tiết, mỗi lượt 2.016 bước. Tổng cộng 120.960 bước từ 6 tòa train. Trong mỗi lượt kiểm tra, mô hình Ridge học trên 5 tòa và đo trên tòa còn lại. Hai phiên bản điều khiển của cùng một tòa luôn thuộc cùng một nhóm. Khi tính MAE, mỗi kịch bản có trọng số bằng nhau, tiếp theo chia đều cho các phiên bản có mẫu, các thời điểm và các phòng.

| Tập đo sau 60 phút | Số mốc | Giữ nhiệt độ hiện tại | Ridge học ở mốc tròn giờ | Ridge học đúng sự kiện |
|---|---:|---:|---:|---:|
| Các mốc tròn giờ đủ điều kiện | 2.413 | 0,202°C | 0,021°C | — |
| Vừa gửi lệnh tắt, cảm biến còn trễ một bước | 486 | 1,017°C | 5,590°C | 0,452°C |
| Tại thời điểm quyết định tắt | 389 | 0,881°C | — | 0,369°C |

**Phát hiện về lấy mẫu.** Không có mốc nào trong 486 lần vừa tắt rơi đúng lưới lấy mẫu tròn giờ. Cùng 13 đặc trưng, đổi cách lấy mẫu train theo sự kiện giảm sai số từ 5,590°C xuống 0,452°C trên cùng các thời điểm vừa tắt. Kết quả này áp dụng cho thí nghiệm Ridge mới. V6 đang học online từng bước, không dùng mô hình Ridge lấy mẫu tròn giờ này.

**Giới hạn.** Ở 389 quyết định tắt, 357 đến từ phiên bản có thêm nhiễu, chỉ 32 đến từ PID gốc và chỉ 20 có nhiệt độ ngoài trời dưới 0°C. Ridge theo sự kiện tốt hơn giữ nguyên nhiệt độ ở cả 6 tòa nhưng sai số tuyệt đối phân vị 95 gộp các phòng còn 1,19°C. Thêm một đặc trưng công suất ước lượng từ lệnh trước cho MAE 0,370°C, chưa tốt hơn 0,369°C. Dữ liệu dùng lịch sử nhiệt độ, tín hiệu chế độ và đồng hồ công khai. Lệnh tương lai chỉ lọc những ví dụ thực tế có đủ một giờ tắt. Dữ liệu kiểu này không trả lời được điều gì sẽ xảy ra nếu tắt tại các mốc mà PID luôn bật.

Tại thời điểm t, cảm biến phòng phản ánh nhiệt độ vật lý t−1. Khi quyết định tắt ở t trong 12 bước, đích đo nằm ở quan sát t+13. Nhóm vừa ra lệnh tắt có lệnh t−1 đang chờ phản ánh, đích ở quan sát t+12. Hai nhóm có thể trùng sự kiện, không cộng số mẫu và không coi từng phòng là một phép thử độc lập. Đây là kiểm tra dự báo trên train, chưa đo hiệu quả điều khiển vòng kín.

## 3. Thứ tự triển khai và tiêu chí dừng

1. **Đo và sửa căn chỉnh thời gian.** Trong `smart_buildings/baselines/hybrid_energy_policy.py` dòng 204–210, bộ lọc ứng viên dự báo từ nhiệt độ ước lượng ở t nhưng dùng nhiệt độ quan sát vòng trước, tương ứng t−2. Trong `adaptive_inverse_policy.py` dòng 275–282, phép tính yêu cầu nhiệt dùng đúng cặp t và t−1. Thử dùng `state.temperatures` làm nhiệt độ trước cho bộ lọc ứng viên. Kiểm tra với chuỗi có xu hướng nhiệt khác 0, giữ nguyên quy tắc học từ lệnh t−2. Đo riêng thay đổi này trước khi gộp.
2. **Thêm thống kê theo chế độ.** V6 thực hiện 114.684 lần tìm phương án trên 129.600 bước. Ít nhất 65.294 lần xảy ra lúc tín hiệu báo vắng người và không bật trước. Số này đếm quyết định, chưa đo năng lượng lãng phí. Ghi tổng ba khoản phạt theo ca vắng, làm nóng/lạnh trước, 60 phút đầu có người và phần còn lại. Ghi cả thời gian AHU chạy, số lần chuyển trạng thái, năng lượng quạt, làm lạnh, lò hơi, bơm và nhiệt độ phòng xấu nhất. Chỉ lưu tổng theo nhóm và một số đoạn quanh lần chuyển để hạn chế dung lượng.
3. **Lấy mẫu theo sự kiện trên train.** Chạy từ cùng điều kiện ban đầu với biến thể bật sớm hoặc trễ, tắt ngắn hoặc dài, giữ V6 làm đối chứng. Chọn mốc theo độ lạnh ngoài trời, độ thiếu nhiệt, tỷ lệ phòng đang cần nhiệt, lịch làm việc và số phòng mỗi AHU. Bổ sung các ca dưới 0°C, ca vừa tắt sau công suất cao và sáng đầu tuần. Thu cả lúc khởi động lại. Giữ đủ 30 cặp gốc, bổ sung bằng generator nếu một nhóm còn thiếu. Đối chiếu số sự kiện theo tòa, thời tiết và chế độ, tránh nhân bản các dòng liền kề. Cân bằng mẫu để học và giữ cách tính điểm chính thức khi so sánh.
4. **Tách điều khiển theo hai khoảng thời gian.** Mỗi 5 phút, V6 vẫn điều khiển từng phòng. Tầng lập lịch so sánh tiếp tục chạy, nghỉ thêm và khởi động lại trên 30, 60, 120 phút. Ước lượng thời gian phục hồi nóng và lạnh riêng theo từng AHU. V6 hiện giới hạn khởi động trước 60 phút và chỉ cập nhật tốc độ phục hồi từ các bước sưởi. Dùng biên dự phòng tính từ sai số theo nhóm, quay về V6 khi độ tin cậy thấp hoặc có phòng phục hồi chậm. [ASHRAE Guideline 36, mục 5.3.7](https://www.ashrae.org/file%20library/technical%20resources/standards%20and%20guidelines/standards%20addenda/g36_2021_e_20240229.pdf#page=5) mô tả cách ước lượng thời gian khởi động theo phòng. Các tham số cho cuộc thi cần đo lại trên simulator.
5. **Đổi hàm chọn hành động.** V6 chấm công suất gần đúng với hệ số nhiên liệu cố định 0,65 và phạt bám yêu cầu nhiệt. Thử dự báo chi phí và carbon theo công thức chuẩn hóa của `setpoint_energy_carbon_regret.py`, dùng số AHU và dữ liệu giờ có sẵn. Ước lượng hoặc lấy trung bình phần thông tin lịch không quan sát được. Mô hình hóa nhiệt tích trong bồn theo `boiler.py` để tính cả năng lượng cần nạp lại. Thử giảm gia nhiệt lại cho phòng đang trong dải cho phép. Chặn ứng viên có rủi ro vượt ngưỡng tiện nghi, nhất là lúc sắp có người. Thử riêng phương án chọn cho từng AHU rồi giải áp suất nước chung.
6. **Giữ thời gian suy luận thấp.** Nhánh `capacity` được chọn 0 lần trong 114.684 lượt tìm trên validation. Nó đặt nước 348 K nhưng sàng lọc hiện nhìn một bước với nhiệt độ bồn đo được. Thử chỉ xét nhánh này khi sắp có tải sưởi lớn và dự báo nhiều bước. Tái sử dụng kết quả `_plant` trong cùng ứng viên thay vì tính lại. Đối chiếu lệnh đầu ra, phân vị 95 và thời gian toàn lượt. Phần này chủ yếu giảm rủi ro timeout.
7. **Chỉ thêm học tăng cường khi đã có đối chứng.** Trước tiên thử Ridge và cây hồi quy nhỏ cho nhiệt độ trôi, thời gian hồi phục và lựa chọn giữa các lệnh khả thi. Nếu sai số dự báo giảm nhưng điểm vòng kín đứng yên, kiểm tra hàm mục tiêu và hành động khả thi. PPO có thể học hiệu chỉnh nhỏ về thời điểm, biên nhiệt hoặc nhiệt độ cấp. Giữ bộ ước lượng cập nhật bằng lệnh thực tế đã thực thi.

**Cách chọn bản.** Dùng train để sàng lọc và xem từng thay đổi riêng. Đo các ứng viên còn lại trên đủ 15 validation, 8.640 bước mỗi ca cùng V6 Energy. Ưu tiên giảm trung bình, không phát sinh lỗi dự phòng và không tăng quá mức lớn hơn giữa 0,002 và 10% điểm V6 trong từng ca. Tổng hợp cả kết quả theo tòa và thời tiết. Khóa một ứng viên rồi kiểm tra trên các tòa mới chưa dùng, ghi rõ mức trùng thời tiết. 15 validation đã qua nhiều vòng lựa chọn có thể cho ước lượng lạc quan. Không dùng holdout V6 làm tập chọn V7.

## 4. Dự báo điểm và đích kiểm chứng

Mốc so sánh là Adaptive V5 đạt 0,01872 trên Kaggle và 0,016874 trên validation. Nếu tỷ lệ cải thiện của V6 giữ nguyên, dự báo bằng 0,01872 × 0,015457 / 0,016874 ≈ **0,01715**. Nếu giữ mức giảm tuyệt đối, dự báo là **0,01730**. Nếu chỉ giữ một nửa tỷ lệ cải thiện, kết quả thành **0,01793**. Điểm có thể xấu hơn V5 trên các tòa và trạm thời tiết mới.

Phép kiểm tra ngược cho thấy giới hạn của phép nhân tỷ lệ. Lấy Fast làm chuẩn với 0,03741 Kaggle và 0,037987 validation thì dự báo V5 là 0,01662, trong khi thực tế là 0,01872. Đây là một ví dụ sai số 0,00210, chưa đủ dữ liệu để xây dựng khoảng tin cậy. [Bộ chấm chính thức](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview/description) dùng 6 tòa mới và 5 trạm thời tiết mới. Các mốc dưới đây là điều kiện để đạt mục tiêu theo cùng phép nhân tỷ lệ.

| Đích Kaggle | Cần đạt trên validation | Giảm tổng điểm so với V6 | Cần giảm chi phí + carbon nếu phạt tiện nghi giữ nguyên |
|---|---:|---:|---:|
| 0,016 | 0,01442 | 6,70% | 7,68% |
| 0,015 | 0,01352 | 12,53% | 14,36% |
| 0,014 | 0,01262 | 18,36% | 21,05% |
| 0,012 | 0,01082 | 30,02% | 34,42% |
| 0,008 | 0,00721 | 53,35% | 61,16% |

Chọn 0,01352 local làm mốc phát triển đầu tiên. Riêng Denver và Fairbanks đã đóng góp 0,00944 vào trung bình local của V6. Vì thế chỉ cải tiến các ca nóng sẽ không đủ để đạt 0,00721 local trên tập đang dùng.

## 5. Tái lập từ thư mục starter-kit

```powershell
.\.venv\Scripts\python.exe -X utf8 .\analyze_v7_options.py
.\.venv\Scripts\python.exe -X utf8 .\probe_v7_coast.py
.\.venv\Scripts\python.exe -X utf8 -m unittest -v probe_v7_coast_test
```

Hai tệp kết quả là [score_options.json](training_runs/v7_analysis/score_options.json) và [coast_probe.json](training_runs/v7_analysis/coast_probe.json). Các lệnh cần bộ kết quả V6 và dữ liệu train trên máy này. Chúng không khởi chạy thêm mô phỏng và không thay đổi policy V6.
