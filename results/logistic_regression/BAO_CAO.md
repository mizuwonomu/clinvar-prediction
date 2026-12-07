# Báo cáo tuning Logistic Regression

## Phạm vi chạy

- Dùng `CLASS = 1` làm lớp dương và Average Precision làm metric lựa chọn.
- Dùng bộ `af_log+af_zero+consequence_rare`, đúng 27 cột trong `selected.json` và `input_columns.json`.
- Nạp `clean_train.csv` qua `read_model_inputs`; nạp nhãn và fold train rồi căn chỉnh theo `source_row`.
- Dùng năm fold có sẵn trong `variant_fold` với `PredefinedSplit(variant_fold - 1)`. Không tạo fold mới.
- Preprocessing và Logistic Regression nằm trong cùng `Pipeline`, được khởi tạo và fit lại ở phần train của mỗi fold.
- Chỉ dùng dữ liệu train. Không mở, đọc hoặc chấm tập Test.

## Nguồn artifact và lịch sử lần chạy

Artifact chính thức là các file cùng tên ở thư mục này: `cv_folds.csv` có 45 dòng/9 cấu hình và chỉ chứa `baseline`, `C_search`, `C_search_edge_1`, `C_search_edge_2`; `model_selection.json` có ba round C và `stop_reason=C_search_edge_2:interior_gain_below_threshold`.

Các file trong `attempt_2026-12-08_stop_rule_bug/` là kết quả lần thử lỗi: `cv_folds.csv` có 50 dòng/10 cấu hình, gồm thêm `C=0.1, penalty=l1`; JSON ở đó ghi `penalty_search` và `stop_reason=penalty_search:gain_below_threshold`. Lần thử này được giữ nguyên để truy vết. Cấu hình L1 có trong budget ledger nhưng không nằm trong CV chính thức.

## Tuning và ngân sách

Solver cố định là `liblinear`; baseline là `C=1.0`, `penalty=l2`, `class_weight=null`, `max_iter=3000`, `random_state=42`.

Đã chạy baseline cùng grid C ban đầu, sau đó mở rộng C thêm `1000` và `10000` vì điểm tốt nhất ở mép phải. Sau vòng mở rộng thứ hai, điểm tốt nhất (`C=1000`) nằm bên trong grid; gain của vòng là `0.0014732`, thấp hơn ngưỡng `0.002`. Quy tắc dừng được áp dụng tại đây, nên không chạy các vòng penalty và class_weight trong kết quả chính thức.

Ngân sách ghi nhận là **11/60 cấu hình duy nhất**: hai cấu hình solver diagnostic, các cấu hình C và một cấu hình L1 bổ sung đã thực thi. Cấu hình baseline trùng với `liblinear` diagnostic được tính một lần. Cấu hình L1 được chạy ngoài ý muốn trong lần thử trước sau khi điều kiện dừng đã đạt; cấu hình này được tính vào ngân sách, nhưng không đưa vào kết quả CV chính thức đã chốt. Bốn artifact của lần thử đó được giữ trong `attempt_2026-12-08_stop_rule_bug/`.

## Kết quả CV chính thức

Điểm dưới đây là trung bình AP trên năm fold validation. Mỗi fold đều hội tụ.

| C | Penalty | Class weight | Mean AP | SE AP | Số fold thắng baseline |
|---:|---|---|---:|---:|---:|
| 1.0 (baseline) | l2 | None | 0.420779 | 0.002783 | 0 |
| 0.0001 | l2 | None | 0.332336 | 0.002816 | 0 |
| 0.001 | l2 | None | 0.387317 | 0.003281 | 0 |
| 0.01 | l2 | None | 0.409805 | 0.002571 | 0 |
| 0.1 | l2 | None | 0.419398 | 0.002699 | 0 |
| 10 | l2 | None | 0.420770 | 0.002766 | 3 |
| 100 | l2 | None | 0.420870 | 0.002794 | 3 |
| 1000 | l2 | None | 0.420871 | 0.002794 | 3 |
| 10000 | l2 | None | 0.420862 | 0.002796 | 3 |

Theo simplicity order và dung sai của hợp đồng, cấu hình ứng viên sau vòng C là `C=0.1`, `l2`, `class_weight=None`. So với baseline, cấu hình này giảm mean AP `0.0013806` và thắng `0/5` fold. Baseline improvement gate không đạt; cấu hình cuối được giữ là baseline `C=1.0`, `l2`, `class_weight=None`, `liblinear`.

## OOF và cấu hình đóng băng

- Tạo đúng 52.150 xác suất OOF trên train; mỗi `source_row` xuất hiện một lần và dự đoán được tạo từ mô hình không fit trên fold chứa dòng đó.
- Threshold chọn bằng F1 tối đa trên OOF; khi F1 hòa, chọn threshold cao hơn.
- Cấu hình đã ghi vào `configs/logistic_regression.yaml`: baseline `liblinear` nêu trên, threshold `0.2390815981`.
- F1 OOF tại threshold này là `0.5055717841`.
- `results/logistic_regression/model_selection.json` lưu cấu hình, baseline gate, ngân sách, lịch sử vòng, threshold và trạng thái không sử dụng Test.

## Kiểm tra và trạng thái

- `cv_folds.csv`: 45 dòng, 9 cấu hình × 5 fold; đủ AP, log loss, ROC AUC, số vòng lặp và trạng thái hội tụ.
- `cv_summary.csv`: 9 cấu hình; mean, sample standard deviation và standard error được tổng hợp trên năm fold.
- `oof_predictions.csv`: 52.150 dòng, đủ nhãn train, `source_row`, `variant_fold` và xác suất OOF.
- Kiểm thử: `py -3.13 -m unittest discover -s tests -v` — **15/15 đạt**.
- Các file `solver_comparison.csv` và `solver_comparison_summary.csv` được giữ nguyên.
- Trạng thái Git tại lúc chạy là commit `47ea603`; code và cấu hình hiện còn thay đổi chưa commit. Theo hợp đồng, artifact cần được rà soát và commit cùng code/cấu hình trước khi dùng Test. Trong nhiệm vụ này chưa có đánh giá Test.
