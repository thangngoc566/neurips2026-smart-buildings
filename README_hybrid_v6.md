# Hybrid V6: chạy và theo dõi

Pipeline chạy local, hiện đã tăng lên **2 worker mô phỏng** theo yêu cầu; CLI mặc định vẫn là 1 nếu không truyền tham số. Mỗi episode có tiến trình mới để giải phóng bộ nhớ. Log, cache và dữ liệu mới nằm trong dự án trên ổ D. Bản Adaptive V5 đã đạt 0,01872 và các notebook V5 được giữ nguyên.

Lần chuyển từ 1 sang 2 worker giữ nguyên 20 episode smoke và 7 episode validation đã hoàn thành; chỉ các episode chưa hoàn thành chạy lại. Hash đối chiếu nằm trong `worker_upgrade_2_requested.json` và `worker_upgrade_2_verified.json`. Lượt chạy hiện tại ghi log ngoài vào `runner_2w_stdout.log`, `runner_2w_stderr.log`, `finalizer_2w_stdout.log`, `finalizer_2w_stderr.log`; log engine vẫn được nối tiếp.

Sau đó Windows gặp lỗi khóa file khi thay `status.json` ở mốc 19/60 validation. Lượt tiếp tục hiện dùng **`resume_hybrid_v6.py --workers 2`**, ghi log mới vào `runner_iofix_stdout.log` và `runner_iofix_stderr.log`. Lớp I/O thử lại thao tác thay file khi gặp lỗi chia sẻ tạm thời, tối đa 10 giây, chỉ trong thư mục kết quả V6. Các lỗi không liên quan vẫn được báo. 20 smoke và 19 validation được giữ nguyên; hash và lớp sửa được ghi trong `io_repair_preserved_results.json`, `io_retry_protocol.json`. Mã mô hình, simulator, cách tính điểm và giao thức đã đóng băng không đổi. Các log cũ được giữ để tra cứu lịch sử lỗi.

Theo dõi trong terminal tại thư mục `starter-kit`:

```powershell
.\.venv\Scripts\python.exe -X utf8 run_hybrid_v6.py --watch
```

Chỉ đọc tiến độ một lần:

```powershell
.\.venv\Scripts\python.exe -X utf8 run_hybrid_v6.py --once
```

Pipeline hiện được agent khởi động nền. Không chạy thêm một bản `--run` trong lúc nó còn hoạt động; file lock sẽ ngăn chạy đôi.

**Các bước tự động**

1. Đóng băng 4 policy: Adaptive V5, Hybrid Energy, Hybrid Geometry và TeamV2 nguyên bản tại commit ngot `f933c94`.
2. Smoke: 4 policy × 5 scenario train × 864 bước. Chỉ kiểm tra lỗi, action và fallback; không chọn model bằng điểm ngắn hạn.
3. Validation: 4 policy × toàn bộ 15 scenario validation × 8.640 bước = 60 episode. Baseline được chạy cùng runtime, không lấy điểm Linux/Kaggle để ghép với lượt Windows.
4. Chọn giữa hai bản Hybrid nếu thắng V5 về trung bình, không có fallback, không scenario nào tăng quá `max(0.002, 10% điểm baseline của scenario)`. Geometry phải giải mã được diện tích. TeamV2 được đo để đối chiếu, chưa tự động thăng hạng do các vấn đề observer đã xác định trong phân tích.
5. Nếu không Hybrid nào qua cổng, kết thúc và giữ V5; không tiêu thụ holdout.
6. Nếu có ứng viên qua cổng, khóa lựa chọn rồi chạy ứng viên đó cùng V5 trên 15 holdout mới, mỗi scenario 8.640 bước. Không chọn một ứng viên khác bằng điểm holdout.
7. Launcher tiếp tục tự gọi `finalize_hybrid_v6.py` khi study hoàn tất: xác minh các kết quả có chữ ký, tính khoảng bootstrap theo building, và chỉ xuất `dist/kaggle/hybrid_v6/SUBMIT_HYBRID_V6.ipynb` nếu ứng viên cũng qua kiểm tra holdout. Không tự upload hoặc Submit Kaggle.

**Hai bản Hybrid khác nhau thế nào?**

- Energy giữ mô hình nhiệt V5, thử ba điểm vận hành quạt/SAT/nước khả thi bên cạnh action gốc. Nó chấm khả năng đáp ứng nhiệt, comfort dự báo và một proxy năng lượng. Proxy là prior kỹ thuật, không phải điểm Kaggle chính xác.
- Geometry thêm tỷ lệ diện tích thực giữa các phòng. Nhiệt dung trên m² được hiệu chỉnh để giữ prior nhiệt dung tổng trung bình gần mức V5, trong giới hạn cấu hình, rồi tiếp tục học online. Không chỉ thay diện tích 40 m² bằng diện tích thật trong khi giữ nguyên mọi tham số khác.
- Cả hai giữ timeline causal, confidence gate, PI dự phòng và ghi nhận action cuối của V5. Việc thử action dự báo không cập nhật RLS bằng dữ liệu tưởng tượng.

**Dữ liệu holdout**

Ba building mới dùng seed **1620, 1631, 1634**, rút từ dải generator gốc; có giới hạn 450.000 ô sàn danh nghĩa để kiểm soát RAM. Đây là một mẫu nhỏ, có điều kiện về tài nguyên, không bảo đảm phủ toàn bộ phân bố building ẩn.

Cả 8 weather preset của từng thành phố đã xuất hiện trong suite V5. Holdout mới dùng các giờ dư trong CSV, nằm ngoài cả 8 cửa sổ 30 ngày, có thêm khoảng đệm cho nội suy. Mỗi thành phố giữ một trajectory 30 ngày, ghép với cả ba building. Không có giờ nguồn trùng 8 preset; mapping từng giờ nằm trong `training_runs/hybrid_v6_round/data/weather/*_provenance.json`.

Atlanta, Denver và Phoenix cần nối tháng 12 sang tháng 1 bằng chu kỳ năm. Đó là trajectory được nối từ dữ liệu 2023, không phải thời tiết 2024 mới thu thập. Các khoảng chưa dùng thiên về mùa đông/ôn hòa; validation vẫn có các trường hợp nóng. Kết quả holdout này kiểm tra thêm khả năng tổng quát hóa, không đại diện chắc chắn cho test ẩn.

**Kết quả và log**

- `training_runs/hybrid_v6_round/status.json`: trạng thái và tài nguyên gần nhất.
- `smoke_engine.log`, `validation_engine.log`, `holdout_engine.log`: log mô phỏng.
- `comparison.json`: xếp hạng validation và các nhóm building/climate.
- `selection.json`: ứng viên đã khóa trước holdout.
- `holdout_comparison.json`: kết quả xác nhận.
- `final_report.json`: báo cáo đã xác minh và đường dẫn notebook nếu đủ điều kiện.
- `runner_stderr.log`, `finalizer_stderr.log`: lỗi gốc nếu tiến trình dừng.
- `runner_iofix_stdout.log`, `runner_iofix_stderr.log`: log launcher đang dùng sau bản sửa khóa file; `io_retry_*.jsonl` ghi các lần thử lại nếu phát sinh.

Mô hình học online trong từng episode; vòng này không train PPO offline. Smoke chưa cho biết bản nào tốt hơn. Điểm validation/holdout cũng không phải điểm Kaggle.

**Tạm dừng và tiếp tục**

Tạo tín hiệu dừng:

```powershell
New-Item -ItemType File -Path .\training_runs\hybrid_v6_round\STOP -Force
```

Pipeline dừng tiến trình do nó sở hữu, giữ mọi episode đã hoàn thành. Episode dang dở sẽ chạy lại từ bước 0 khi tiếp tục. Sau khi trạng thái đã là `paused`, chạy:

```powershell
Remove-Item -LiteralPath .\training_runs\hybrid_v6_round\STOP
.\.venv\Scripts\python.exe -X utf8 -u resume_hybrid_v6.py --workers 2
```

Nếu có lỗi code, không sửa trực tiếp policy hoặc runtime của một lượt đang chạy rồi tiếp tục ghép kết quả. Các hash sẽ từ chối thay đổi đó; dùng một round mới. Mất RAM hoặc ổ đĩa sắp đầy sẽ làm pipeline đợi hoặc ngắt episode để bảo toàn kết quả đã lưu.
