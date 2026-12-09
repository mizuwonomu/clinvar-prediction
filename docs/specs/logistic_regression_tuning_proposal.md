# Quy tắc tinh chỉnh Logistic Regression đã được phê duyệt

> **Trạng thái: Leader đã phê duyệt.** Tài liệu này ghi lại cách áp dụng các điểm diễn giải của hợp đồng Model Selection cho Logistic Regression; không thay thế hoặc sửa nội dung hợp đồng chung.

## Phạm vi cố định

- Target là `CLASS = 1`; metric lựa chọn là Average Precision (AP).
- Bộ đầu vào là `af_log+af_zero+consequence_rare`, gồm đúng 27 feature được khóa trong `clinvar/feature_retained/selected.json`.
- Theo thống nhất mới nhất của nhóm, mô tả bộ đầu vào LR là **Feature Set của RF + các biến đổi AF `af_log` và `af_zero`**. Đối chiếu danh sách cột: ba AF thô trong bộ RF được thay bằng ba cột `log_AF` tương ứng, LR có thêm ba cột `zero_AF`; đây không phải phép cộng nguyên xi toàn bộ danh sách RF. Hai bộ không cần cùng số cột. Danh sách 27 feature LR đang khóa không đổi.
- Dùng `variant_fold` hiện có với `PredefinedSplit(variant_fold - 1)`. Không tạo fold mới.
- Solver chính thức là `liblinear`; solver không nằm trong grid tuning. Baseline gồm `C=1.0`, `penalty=l2`, `class_weight=None`, `max_iter=3000`, `random_state=42`.
- Preprocessing nằm trong cùng `Pipeline` với estimator và chỉ được fit trên phần train của từng fold.

## Ngân sách và cấu hình trùng

- Ngân sách tối đa là 60 cấu hình duy nhất cho toàn bộ họ mô hình, cộng dồn mọi vòng.
- Baseline tính một cấu hình. Hai cấu hình `lbfgs` và `liblinear` của solver diagnostic cũng được tính vào ngân sách.
- Cấu hình được nhận diện từ toàn bộ tham số hiệu lực, solver, bộ input, phiên bản preprocessing và fold scheme.
- Cấu hình trùng được dùng lại kết quả và chỉ tính ngân sách một lần. Baseline `liblinear` trùng với solver diagnostic `liblinear`.
- Thí nghiệm regularization cũ với input hoặc fold scheme khác không thuộc tập cấu hình model selection chính thức.

## Grid và thứ tự tinh chỉnh

Thứ tự tuning là `C` → `penalty` → `class_weight`; mỗi vòng chỉ thay đổi một nhóm tham số.

- Grid C ban đầu: `[0.0001, 0.001, 0.01, 0.1, 1, 10, 100]`. Nếu giá trị tốt nhất nằm ở mép, mở rộng thêm một bậc theo hệ số 10 về phía mép đó, tối đa hai lần. Mép dưới bắt đầu bằng `0.00001`; mép trên bắt đầu bằng `1000`.
- Grid `penalty` là danh mục đóng `[l2, l1]`.
- Grid `class_weight` là danh mục đóng `[None, balanced]`.
- Không tự động thêm giá trị penalty hoặc class weight mới.
- Trong từng vòng, lấy cấu hình đơn giản nhất trong dung sai theo `simplicity_order`: C nhỏ hơn trước, `l2` trước `l1`, `None` trước `balanced`.

## Tổng hợp AP, gain và điều kiện dừng

- Tính AP lớp dương riêng cho từng validation fold. Dùng trung bình số học của năm fold để lựa chọn, sample standard deviation (`ddof=1`) và `SE = std / sqrt(5)` để báo cáo.
- Dung sai lựa chọn là `tol = max(SE_best, 0.002)`. Cấu hình phải có AP hợp lệ và hội tụ trên cả năm fold mới đủ điều kiện lựa chọn.
- Gain của vòng là mean AP của cấu hình có điểm cao nhất trong vòng hiện tại trừ mean AP của cấu hình được mang sang từ vòng trước; vòng C so với baseline. So sánh trên cùng năm fold và dùng số chưa làm tròn.
- Khi cấu hình tốt nhất ở mép C, thực hiện mở rộng còn được phép trước khi xét dừng.
- Khi cấu hình tốt nhất nằm bên trong grid và gain của vòng gần nhất nhỏ hơn `0.002`, dừng các vòng tuning còn lại.
- Nếu đã dùng hết hai lần mở rộng mà cấu hình tốt nhất vẫn ở mép, không tự thêm giá trị nữa; chuyển sang nhóm tham số tiếp theo.

## Baseline improvement gate

Chỉ thay baseline nếu cấu hình cuối đạt đồng thời hai điều kiện:

- Mean AP tăng ít nhất `0.002` so với baseline.
- AP validation của cấu hình cuối lớn hơn baseline trên ít nhất 4/5 fold; fold hòa không được tính là thắng.

Nếu thiếu một trong hai điều kiện, giữ baseline làm cấu hình cuối.

## OOF và threshold

- Sau khi hyperparameter được chốt, tạo xác suất OOF cho toàn bộ dòng train bằng năm `variant_fold` hiện có.
- Chọn threshold tối đa hóa F1 trên OOF train. Nếu nhiều threshold có F1 cực đại bằng nhau, chọn threshold lớn nhất.
- Ghi cấu hình và threshold vào `final` trước khi đánh giá Test. Test chỉ được chấm một lần sau khi cấu hình và threshold đã được rà soát, đóng băng và commit.

## Log và nơi lưu

- Cấu hình nằm trong `configs/logistic_regression.yaml`; mã nguồn ở `src/logistic_regression.py`.
- Log CV chính thức nằm trong `results/logistic_regression/cv_folds.csv` và `cv_summary.csv`.
- Solver diagnostic giữ ở các file `solver_comparison*.csv`, tách khỏi log tuning chính thức.
- OOF predictions và thông tin cấu hình đóng băng được lưu riêng với log CV. Không ghi kết quả Test vào log CV.
