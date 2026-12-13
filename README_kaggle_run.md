# Chạy đánh giá Fast và V5 trên Kaggle

Đây là gói đánh giá phát triển trên CPU Kaggle, không phải notebook submission.
Không có hành động tự nạp bài, không tự huấn luyện lại các mô hình.
Fast và V4 Physical đã chứa trọng số trong nguồn inference đóng băng;
V5 Demand/Adaptive giữ đúng bản đã xuất. Adaptive học online trong từng episode.

Để tiếp tục checkpoint đã có **17/45 episode validation**, nhập riêng notebook
`RESUME_VALIDATION_KAGGLE.ipynb`. File này đã đặt validation, 2 worker,
tự khôi phục checkpoint và kiểm tra tối thiểu 17 episode trước khi chạy.
Giữ Input `smartbuildingdata` cũ và phiên bản mới nhất của `sbv5checkpoint`.
Tên ZIP có `(1)` và dạng Dataset đã giải nén đều được nhận. Bật Internet,
chọn CPU, rồi Save Version → Save & Run All; không cần chỉnh các cell.

## 1. Các file cần dùng

- `smart_buildings_kaggle_bundle.zip`: mã mô phỏng, 30 scenario train,
  15 validation tự sinh, 10 holdout cũ và bốn policy đã đóng băng.
- `RUN_ON_KAGGLE.ipynb`: notebook điều khiển chạy đánh giá.
- `RESUME_VALIDATION_KAGGLE.ipynb`: tiếp tục validation đã có ít nhất 17 episode.
- `HUONG_DAN_KAGGLE.md`: bản hướng dẫn này.

Gói được tạo từ danh sách file cho phép, có hash SHA-256. Không mang theo
`.git`, `.venv`, token Kaggle, cache, dữ liệu rollout huấn luyện cũ hoặc kết quả
Windows. Không cần tải lại starter-kit hay sửa đường dẫn ổ D trên Kaggle.

## 2. Tạo Dataset và notebook

1. Vào Kaggle → Datasets → New Dataset. Tải lên
   `smart_buildings_kaggle_bundle.zip`, chọn **Private**, rồi Create.
   Kaggle có thể tự giải nén ZIP; notebook xử lý được cả ZIP lẫn thư mục đã giải nén.
2. Tạo một notebook Python mới. Dùng **File → Import Notebook/Upload Notebook**
   để nhập `RUN_ON_KAGGLE.ipynb` từ máy.
3. Dùng **Add Input / Add Data**, đính kèm Dataset vừa tạo.
4. Chọn **Accelerator: None/CPU**, bật **Internet** để pip cài các phiên bản
   dependency đã ghim. Đây là notebook phát triển, chưa phải bài submit.
5. Mô phỏng dùng Python **3.12.10** với NumPy 2.0.2 và Numba 0.60.0. Kernel
   notebook có thể dùng phiên bản Python khác. Ô setup dùng uv 0.9.18 để tải
   Python 3.12.10 và tạo `/tmp/sb-env-py31210` riêng; không cần đổi kernel hay
   restart notebook. Thư viện của kernel không được trộn vào môi trường mô phỏng.
   Bước setup cần Internet; mọi file tải về nằm trong `/tmp` trên máy Kaggle.

Tên menu có thể thay đổi nhẹ theo giao diện Kaggle. Không cần kết nối VS Code
với Jupyter proxy; mọi bước đều chạy trực tiếp trong notebook Kaggle.

Nếu đang dùng notebook đời đầu và gặp lỗi chặn Python khác 3.12, thay toàn bộ
ô setup bằng nội dung file `KAGGLE_SETUP_PY312.py` đi kèm bản sửa. Giữ nguyên
Dataset cũ và các ô còn lại, chạy lại ô setup rồi ô đánh giá. Không cần cập nhật
gói Dataset chỉ để áp dụng sửa setup; thay ô code không sửa file gói trên đĩa.
Ô setup cũng tự tìm gói trong `/kaggle/input`, giải nén/copy vào working và
bổ sung file còn thiếu trước khi cài thư viện. Nếu báo chưa tìm thấy gói, cần
đính kèm Dataset chứa ZIP đầy đủ bằng Add Input, rồi chạy lại ô setup.

## 3. Chạy smoke trước

Giữ các thiết lập trong ô cấu hình:

```python
PHASE = "smoke"
WORKERS = 1
MAX_MINUTES = 420
WITH_PHYSICAL = False
```

Chạy từ đầu notebook. Khi đã thấy setup thành công, có thể dùng **Save Version →
Save & Run All** để Kaggle thực thi trong phiên nền và lưu output khi hoàn tất.
Phiên nền là một lượt thực thi mới, không tiếp quản tiến trình interactive cũ;
hãy dừng lượt interactive đang chạy trước khi tạo lượt chạy nền để tránh chạy đôi.

Smoke gồm **3 policy × 3 scenario train × 864 bước = 9 episode**.
Ba policy là Fast, V5 Demand và V5 Adaptive. Đây chỉ là kiểm tra code,
độ hợp lệ hành động và fallback, chưa dùng điểm ngắn hạn để chọn policy.

Theo dõi dòng `Completed: ...` và tiến độ `.../864` trong output ô chạy.
Trạng thái `complete` và `fallbacks=0` là điều kiện để chuyển sang validation.
Lưu/tải `sb_v5_checkpoint.zip` trong Output sau lượt smoke.

## 4. Validation đầy đủ

1. Đính kèm output từ **phiên smoke đã hoàn tất và được lưu** bằng Add Input
   (Notebook Outputs). Nếu không chọn được output, tải `sb_v5_checkpoint.zip`
   về máy, đưa vào một Dataset Private riêng rồi đính kèm Dataset đó.
2. Đổi cấu hình thành `PHASE = "validation"`.
3. Để `AUTO_RESTORE = True`. Notebook tự tìm checkpoint trong `/kaggle/input`,
   gồm ZIP nguyên vẹn hoặc `checkpoint.json` cùng cây kết quả đã được Dataset
   giải nén. Với dạng đã giải nén, cell 4 kiểm tra hash rồi dựng lại ZIP để khôi phục.
   Nếu có nhiều checkpoint, đặt `CHECKPOINT_INPUT` thành đường dẫn chính xác tới
   bản mới nhất muốn tiếp tục, hoặc chỉ đính kèm một bản.
4. Dùng Save Version → Save & Run All và theo dõi log.

Nếu đang dùng cell 4 cũ chỉ nhận ZIP, thay riêng cell 4 bằng toàn bộ nội dung
`KAGGLE_RUN_CELL4.py` đi kèm bản sửa. Giữ nguyên Dataset gói mã đã dùng khi smoke,
vì checkpoint kiểm tra đúng hash gói đó. Khi tiến trình lỗi, cell mới in `STATUS`
và 60 dòng cuối `LAST ENGINE LOG` để thấy lỗi gốc, thay vì chỉ mã thoát tiến trình.

Validation gồm **3 policy × đúng 15 scenario × 8.640 bước = 45 episode**.
Chạy lại Fast trong cùng môi trường Linux/Kaggle để làm đối chứng với V5.
Không gộp 120 kết quả Windows cũ vào lượt Linux mới, không sửa chữ ký kết quả.
Các bản inference, scenario và công thức điểm được giữ nguyên; khác môi trường
thì có mã thí nghiệm và kết quả riêng. Điểm càng thấp càng tốt.

Mặc định 1 worker. Nếu kiểm tra cho thấy ít nhất **12 GiB RAM còn trống**, có thể
đặt `WORKERS = 2`. Không cần GPU. Số worker không nằm trong chữ ký thí nghiệm,
nên có thể giảm từ 2 xuống 1 ở phiên tiếp tục mà vẫn tái sử dụng episode hợp lệ.
Thời gian thực tế phụ thuộc CPU Kaggle và kích thước scenario; xem tiến độ
smoke/episode đầu để ước lượng, không đảm bảo 45 episode xong trong một phiên.

Muốn so sánh thêm V4 Physical trên validation, đặt `WITH_PHYSICAL = True`
ngay từ smoke và giữ nguyên khi chạy validation. Khi đó smoke là 12 episode,
validation là 60 episode. Giữ nguyên cấu hình trong các phiên tiếp tục.

## 5. Checkpoint và tiếp tục qua nhiều phiên

Mỗi lượt chỉ dùng tối đa `MAX_MINUTES` phút đánh giá, mặc định **420 phút**.
Khi hết ngân sách, chương trình dừng nhóm mô phỏng do nó tạo và ghi
`state: budget_reached`, rồi notebook kết thúc bình thường để có thể lưu output.
Đây chưa phải lỗi và chưa có bảng điểm cuối nếu còn episode thiếu.

Checkpoint được cập nhật theo tiến độ và khi kết thúc lượt. Nó chỉ chứa kết quả,
log, chữ ký và trạng thái; không chứa môi trường Python hay dữ liệu mô phỏng.
Episode hoàn tất sẽ được tái sử dụng; episode bị dừng giữa chừng bắt đầu lại từ
bước 0. Không phải checkpoint của trạng thái nhiệt ở từng bước.

Sau khi phiên nền được lưu:

1. Giữ/tải file `/kaggle/working/sb_v5_checkpoint.zip` từ Output.
2. Ở phiên mới, đính kèm cùng gói mã và **checkpoint mới nhất**.
3. Giữ nguyên `PHASE`, `WITH_PHYSICAL` và các dependency; chạy lại notebook.
4. Nếu Kaggle đổi Python/package khiến chữ ký môi trường khác, chương trình sẽ
   báo lỗi thay vì trộn kết quả. Giữ checkpoint cũ, khôi phục đúng môi trường
   hoặc chạy thí nghiệm mới trong workspace mới.

Chỉ có file trong phiên interactive chưa lưu không bảo đảm tồn tại sau khi
phiên bị thu hồi. Checkpoint cần được tải về hoặc lưu trong output của phiên
notebook/Dataset trước khi kết thúc. Một lần `Save & Run All` tạo phiên mới nên
cần đính kèm checkpoint đã lưu nếu muốn tái sử dụng kết quả interactive.

## 6. Đọc kết quả

- `state: complete`: tất cả episode của phase đã hoàn tất.
- `state: budget_reached`: còn episode thiếu, tiếp tục bằng checkpoint.
- `state: failed`: đọc `error` trong status và `<phase>_engine.log`.
- `training_runs/kaggle_v5/validation/comparison.json`: bảng điểm, số scenario
  thắng/thua, fallback và thành phần comfort/energy/carbon, kèm phân tích theo
  khí hậu và tòa nhà.
- `scores.csv`, `ranking.json`, `evaluation.json`: báo cáo gốc của evaluator.

Thư mục kết quả nằm dưới `/kaggle/working/smart-buildings/` và cũng có trong ZIP
checkpoint. Chỉ chọn policy sau khi validation đủ 45/45 episode, fallback bằng 0.
Điểm validation phát triển không thay thế điểm test ẩn Kaggle.

## 7. Tùy chọn: đánh giá holdout V4

Đặt `PHASE = "holdout_v4"`. Chương trình chạy **Fast và V4 Physical** trên
10 scenario holdout cũ, 8.640 bước mỗi episode: 20 episode mới trên Linux.
Không mang 9 episode Windows sang ghép; chúng vẫn được giữ trên máy.
Đây là holdout đã từng dùng thời tiết trước đây, không phải bộ test ẩn mới.
Chế độ này không tự chọn hay tối ưu V5 theo điểm holdout.

## 8. Submission là bước riêng

Gói có sẵn các `submission_notebook.ipynb` của Fast, V4 Physical, V5 Demand và
V5 Adaptive trong thư mục policy tương ứng. Các notebook này chứa inference;
notebook `RUN_ON_KAGGLE.ipynb` chứa công việc đánh giá phát triển.
Lượt này không kiểm chứng gateway hay thời gian chạy test ẩn.
Chỉ nạp bài thi sau khi chọn được bản phù hợp và kiểm tra môi trường competition;
submission của cuộc thi yêu cầu Internet tắt và tuân thủ thời gian chạy quy định.

## 9. Sau validation: holdout và submission Adaptive

Validation đã hoàn tất 45/45 trong `sb_v5_checkpoint (2).zip`: Adaptive đạt
0.01687356223974362, Fast đạt 0.037987072390559935, không có fallback.
Giữ nguyên source Adaptive SHA-256
`661e853e096f886bad2644793f5381094d458f71ad3f204621a26e15e859d92b`.

1. Cập nhật Dataset `sbv5checkpoint` bằng checkpoint **45/45**, giữ nguyên
   Dataset `smartbuildingdata` cũ. Nhập `HOLDOUT_V5_ADAPTIVE_KAGGLE.ipynb`,
   chọn CPU, Internet ON, Save Version → Save & Run All. Đã đặt `WORKERS="auto"`:
   tối đa 4 worker, giới hạn theo CPU/quota và RAM còn trống thực tế; dự phòng
   khởi động 6 GiB/worker, một luồng BLAS mỗi worker. Có thể đặt tay 1–4 trong
   giới hạn tài nguyên. Thay số worker không thay policy hoặc scenario; checkpoint
   holdout của bản 2 worker cũ được giữ khi giao thức khoa học vẫn khớp.
   Chỉ chạy 20 episode holdout mới, không chạy lại 45 validation. Kết quả nằm
   ở `training_runs/kaggle_v5/holdout_v5/comparison.json`; checkpoint mới tên
   `sb_v5_holdout_checkpoint.zip`. Khi cần tiếp tục, đính kèm checkpoint holdout
   mới nhất. Giữ ứng viên cố định, không tự chỉnh tham số theo holdout.
2. Nhập `GATEWAY_SMOKE_ADAPTIVE.ipynb` vào notebook khác; đính kèm **Dataset
   chính thức của cuộc thi**, CPU, Internet OFF. Không cần hai Dataset riêng
   ở bước 1. Chạy Save & Run All để kiểm tra relay/SDK trên 48 bước cho mỗi
   scenario công khai. Lưu `adaptive_gateway_smoke.json` và log. Đây là kiểm
   tra khả năng chạy, không dùng điểm 48 bước để so sánh policy.
3. Khi đã xem kết quả holdout và gateway thành công, nhập
   `SUBMIT_V5_ADAPTIVE.ipynb`, giữ Dataset chính thức, CPU, Internet OFF.
   Save & Run All kiểm tra draft ngắn; khi Kaggle chấm thật, nhánh rerun gọi
   `server.run()` không đặt giới hạn smoke và gateway chạy đủ các episode ẩn.
   Sau khi version thành công, người dùng tự bấm Submit; không có tự nạp bài.

Gateway release 2 sửa trường hợp chọn nhầm file SMOKE để Submit: nhánh chấm
thật của cả hai notebook đều khởi động server, không còn dừng vì smoke-only.
Chọn `SUBMIT_V5_ADAPTIVE.ipynb` làm file nộp chính thức. Log bản mới có nhãn
`ADAPTIVE_GATEWAY_RELEASE=2`; log Save & Run All vẫn là kiểm tra công khai ngắn,
không chứng minh lượt chấm ẩn đã thành công. Source controller giữ nguyên.

Các notebook gateway/submission chứa toàn bộ inference NumPy, không chạy uv,
pip hay tải Python. Runtime kernel dùng thư viện sẵn có của môi trường cuộc thi.
Không cần truyền checkpoint validation/holdout vào notebook submission.
Code có kiểm tra SDK thực tế hỗ trợ giới hạn smoke trước khi chạy draft,
nhằm tránh bắt đầu một sweep dài khi phiên bản SDK không tương thích.

Gói ZIP mã nguồn được giữ nguyên khi tạo các notebook này để checkpoint cũ
vẫn khớp. Trình điều phối holdout được nhúng riêng vào notebook; nó không sửa
evaluator, dữ liệu scenario, source inference hoặc trọng số đã đóng băng.
Holdout dùng lại 10 scenario cũ và các cửa sổ thời tiết từng được dùng trước
đây; không phải test ẩn Kaggle mới. Holdout/gateway thật phải được chạy trên
Kaggle trước khi kết luận runtime và hiệu quả chuyển sang test ẩn.
