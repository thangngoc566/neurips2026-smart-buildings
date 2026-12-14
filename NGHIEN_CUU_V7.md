# Cải thiện điểm điều khiển tòa nhà sau Hybrid V6

Ngày 13/12/2026 · Thử nghiệm local · V7 trong tài liệu là tên vòng phát triển. Version 7 trên Kaggle là lần nộp trước đã đạt 0,01872.

## Nên dành công sức vào đâu?

Trên 15 ca validation đã kiểm tra lại, Hybrid V6 Energy đạt **0,0154573**. Ba phần phạt trung bình đã nhân trọng số là 0,0019741 cho tiện nghi, 0,0061748 cho chi phí và 0,0073085 cho carbon. Hai phần năng lượng cộng lại là **0,0134832**. Nếu giữ nguyên mức sử dụng năng lượng, ngay cả khi mọi phòng luôn đủ tiện nghi thì điểm vẫn cao hơn 0,008. Để đạt 0,008 trên chính tập này, tổng phạt chi phí và carbon cần giảm ít nhất 40,7% trong trường hợp lý tưởng đó. Nếu giữ nguyên phạt tiện nghi của V6, mức giảm cần thiết là khoảng 55,3%.

Mục tiêu cho vòng này là giảm tổng điểm, ghi lại cả ba thành phần và so từng kịch bản với hai mốc. Mốc thứ nhất là V6 Energy. Mốc thứ hai là TeamV2 v4.2 ở commit `fd7cff9` trên nhánh `ngot`. Đây là bản khác với TeamV2 cũ từng thử từ `main`. Các bản thử đều đóng gói riêng. Không có thay đổi trên nhánh dùng làm đối chứng.

## Cách thử

- **TeamV2 v4.2** dùng hai trạng thái nhiệt cho không khí và khối vật liệu trong phòng. Mô hình bù trễ quan sát, dự báo khi tắt điều hòa và phân bổ gió, nhiệt theo nhu cầu từng phòng.
- **v7_thermal** điều chỉnh biên an toàn theo sai số nhiệt từng phòng, tối ưu đồng thời nhiệt độ gió cấp, áp suất và tỷ lệ gió hồi. Khi sưởi, bộ điều khiển dùng nhiệt độ nước đo được để tính độ mở van và hạ mục tiêu nhiệt độ bồn khi tải nhỏ.
- **v7_online** giữ nguyên bộ phân bổ của TeamV2, thêm hồi quy bình phương tối thiểu đệ quy (RLS) riêng từng phòng. Thuật toán dự báo nhiệt độ sau lệnh trước đó, chỉ cập nhật trọng số khi cảm biến trả về kết quả của lệnh đó. Hiệu chỉnh nằm trong ±0,4°C và bộ nhớ được đặt lại ở đầu mỗi kịch bản.
- **v7_coast** xuất phát từ V6. Khi phòng trống, cho phép nhiệt độ trôi xa hơn và kiểm tra nhiệt độ dự kiến trước khi ngắt sưởi lại. Bản này giữ khả năng khởi động sớm vào buổi sáng lạnh.

Việc thử khởi động sớm dựa trên nhiệt độ phòng và nhiệt độ ngoài trời phù hợp với cách tính thời gian chuẩn bị của [ASHRAE Guideline 36](https://www.ashrae.org/file%20library/technical%20resources/standards%20and%20guidelines/standards%20addenda/g36_2021_e_20240229.pdf#page=5). [Thử nghiệm độc lập của ShrineTech](https://shrinetech.io/posts/2026-11-09-doing-less-transfers-smart-buildings-paper) gợi ý giảm áp quạt và tránh cấp nhiệt thừa, đồng thời ghi nhận chênh lệch lớn giữa đánh giá nội bộ và test ẩn. Các số liệu bên dưới lấy từ dự án này.

## Dữ liệu train và dự báo nhiệt độ

Chạy `probe_v7_residual.py` trên 60 lịch sử điều khiển PID thuộc 30 cặp tòa nhà và thời tiết. Đánh giá 1.295.230 mẫu phòng theo thời gian. Mỗi lịch sử có trọng số bằng nhau, các phòng cùng thời điểm có tương quan. Mỗi lượt Ridge học trên 5 tòa nhà và đo trên tòa còn lại. RLS bắt đầu từ 0 ở từng lượt, học dần từ các sai số đã quan sát. Cả hai dự báo trước khi nhìn thấy nhãn của bước hiện tại. Bảng dùng cùng tập mốc đo, mỗi mốc cách nhau 25 phút, với mục tiêu dự báo trước một bước 5 phút.

| Phương pháp | Sai số tuyệt đối trung bình | Khi có gió cấp |
|---|---:|---:|
| Mô hình nhiệt hai trạng thái dựng lại từ log | 0,02646°C | 0,04437°C |
| Thêm Ridge dùng chung cho các phòng | 0,02605°C | 0,04487°C |
| Thêm RLS từng phòng, cập nhật 25 phút | 0,01386°C | 0,02182°C |
| Thêm RLS từng phòng, cập nhật 5 phút | **0,01261°C** | **0,02005°C** |

RLS cập nhật 5 phút cải thiện dự báo trên cả 6 tòa. Khi đo từ log, lệnh điều khiển đã cố định. Đổi bộ điều khiển sẽ làm thay đổi cả chuỗi nhiệt độ tiếp theo. Dự báo chính xác hơn chỉ có giá trị về điểm khi tạo ra lệnh tốt hơn. Kết quả từng tòa nằm ở `training_runs/v7_research/residual_cv.json`.

## Đánh giá trên simulator

Phép thử ngắn dùng 864 bước đầu trên 4 ca train được chọn để thử nóng và lạnh. Các ngày đầu có thể bao gồm cuối tuần hoặc ngày nghỉ. Bốn ca này không đại diện cho trung bình tất cả khí hậu. Cần so sánh trong cùng bảng và cùng độ dài.

### Kết quả thử ngắn

Đã chạy đủ 20 lượt. Bảng tổng hợp trong `training_runs/v7_research/stress_comparison.json`. Điểm nhỏ hơn tốt hơn.

| Bản | Điểm | Phạt tiện nghi | Phạt chi phí | Phạt carbon | Thắng V6 | Thắng TeamV2 |
|---|---:|---:|---:|---:|---:|---:|
| v7_thermal | 0,01439283 | 0,000241 | 0,006560 | 0,007592 | 4/4 | 2/4 |
| TeamV2 v4.2 | 0,01439297 | 0,000200 | 0,006568 | 0,007625 | 4/4 | — |
| v7_online | 0,01440138 | 0,000204 | 0,006570 | 0,007628 | 4/4 | 1/4 |
| Hybrid V6 Energy | 0,02288240 | 0,002186 | 0,009704 | 0,010993 | — | 0/4 |
| v7_coast | 0,02436109 | 0,003696 | 0,009871 | 0,010794 | 1/4 | 0/4 |

| Ca train | V6 | TeamV2 v4.2 | v7_thermal | v7_online | v7_coast |
|---|---:|---:|---:|---:|---:|
| Tòa 1, Fairbanks 1 | 0,027233 | 0,018730 | 0,018665 | 0,018761 | 0,028375 |
| Tòa 2, Fairbanks 2 | 0,028906 | 0,019551 | 0,019564 | 0,019542 | 0,026673 |
| Tòa 1, Phoenix 5 | 0,019756 | 0,010909 | 0,010892 | 0,010911 | 0,025634 |
| Tòa 8, Phoenix 4 | 0,015635 | 0,008382 | 0,008450 | 0,008391 | 0,016763 |

**TeamV2 v4.2 đã giảm 37,10% so với V6 trên bốn ca ngắn.** Mức giảm thêm của v7_thermal so với TeamV2 chỉ khoảng 0,001%, thắng hai ca và thua hai ca. Phần phạt năng lượng giảm 0,00004043 nhưng phần phạt tiện nghi tăng 0,00004028. v7_online kém TeamV2 khoảng 0,058% dù dự báo tốt hơn khi đo từ log. v7_coast làm tăng tổng phạt 6,46% so với V6 nên được loại khỏi lượt chạy dài.

### Validation đầy đủ

Dùng 3 tòa validation 0611, 0651 và 0690 với 5 cửa sổ thời tiết tại Atlanta, Denver, Fairbanks, Phoenix và Singapore. Mỗi bản chạy 15 ca × 8.640 bước. Dùng lại V6 đã hoàn thành sau khi xác minh mã đánh giá, môi trường, dữ liệu, cấu hình và chữ ký từng kết quả. Trình chạy ghép theo tòa và thời tiết. Trình tự hoàn thành của các worker không ảnh hưởng phép so sánh.

Điểm cần đọc là tổng điểm, số ca thắng và độ ổn định khi bỏ từng tòa hoặc nhóm thời tiết. Nếu mức giảm chỉ do một nhóm, cần kiểm tra thêm trên kịch bản độc lập. Tập holdout cũ đã được dùng để đánh giá V6. Vòng này dừng ở validation. Không dùng lại holdout để chọn tham số hay tự động gửi bài.

## Hướng nghiên cứu sau phép so sánh

1. Nếu ba bản vẫn sát nhau trên 15 ca, lấy TeamV2 v4.2 nguyên bản làm mốc. Tách riêng từng thay đổi về van, nhiệt bồn, biên tiện nghi và làm lạnh để xác định phần nào tiết kiệm điện mà giữ được tiện nghi.
2. Thử lập kế hoạch cho 6–12 bước kế tiếp, tương ứng 30–60 phút. So sánh các lựa chọn nghỉ, duy trì và khởi động sớm theo điện quạt, chiller, bơm và nhiệt thực sự phải cấp vào bồn. Tính cả chi phí khôi phục sau khi tắt máy. Chỉ áp dụng hành động đầu tiên rồi lập kế hoạch lại theo cảm biến.
3. Để huấn luyện phần dự báo cho phương án này, thu thêm cặp quỹ đạo trên tập train có cùng trạng thái ban đầu, thay đổi một quyết định điều khiển tại một thời điểm. Đo riêng 60 phút trước khi có người, giờ làm việc và giờ đóng cửa. So sánh theo tòa và nhóm khí hậu, tránh nhân bản các giờ nghỉ dễ dự báo. Chọn theo điểm simulator và kiểm tra độ trễ trước khi đóng gói.

## Cách theo dõi

Từ PowerShell trong `starter-kit`, mở một terminal khác và chạy

```powershell
.\.venv\Scripts\python.exe -X utf8 run_v7_research.py --watch
```

Thay `--watch` bằng `--once` để đọc một lần. Ctrl+C trong terminal theo dõi chỉ đóng màn hình theo dõi. Số bước được cập nhật mỗi 288 bước. Sau khi hoàn tất, đọc `training_runs/v7_research/validation_report.md` và `training_runs/v7_research/comparison.json`.

Để tạm dừng lượt validation, tạo tệp `training_runs/v7_research/STOP`. Khi muốn tiếp tục, đổi tên tệp này rồi chạy lệnh dưới đây. Các ca đã hoàn thành được kiểm tra và dùng lại. Ca dở dang bắt đầu lại từ đầu.

```powershell
.\.venv\Scripts\python.exe -X utf8 run_v7_research.py --run --workers 2
```

Để tái hiện trên workspace này cần còn các snapshot trong `training_runs`, gồm bộ dữ liệu PID, manifest V6, kết quả đối chứng V6 và bản TeamV2 đã ghim hoặc commit tương ứng trong Git. Mỗi bản xuất có mã SHA-256, trình chạy từ chối ghi đè khi mã khác bản đã đo.
