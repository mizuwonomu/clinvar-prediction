# Báo cáo tuning Logistic Regression

## Phạm vi chạy

- Dùng `CLASS = 1` làm lớp dương và Average Precision làm metric lựa chọn.
- Dùng bộ `af_log+af_zero+consequence_rare`, đúng 27 cột trong `selected.json` và `input_columns.json`.
- Theo thống nhất của nhóm, có thể mô tả LR là **Feature Set của RF + các biến đổi AF `af_log` và `af_zero`**. Đối chiếu danh sách cột: ba AF thô trong RF được thay bằng ba `log_AF` tương ứng, LR có thêm ba `zero_AF`; không phải cộng nguyên xi toàn bộ input columns RF. LR vẫn giữ nguyên 27 cột đã khóa.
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
- `results/logistic_regression/model_selection.json` lưu cấu hình, baseline gate, ngân sách, lịch sử vòng, threshold và xác nhận giai đoạn model selection chỉ dùng TRAIN. Đánh giá TEST cuối được ghi riêng dưới đây.

## Kiểm tra và trạng thái

- `cv_folds.csv`: 45 dòng, 9 cấu hình × 5 fold; đủ AP, log loss, ROC AUC, số vòng lặp và trạng thái hội tụ.
- `cv_summary.csv`: 9 cấu hình; mean, sample standard deviation và standard error được tổng hợp trên năm fold.
- `oof_predictions.csv`: 52.150 dòng, đủ nhãn train, `source_row`, `variant_fold` và xác suất OOF.
- Kiểm thử: `py -3.13 -m unittest discover -s tests -v` — **15/15 đạt**.
- Các file `solver_comparison.csv` và `solver_comparison_summary.csv` được giữ nguyên.
- CV/OOF chính thức được tạo trên nền commit `47ea603`; tuning implementation/config và kết quả model selection được đóng băng trong commit `ca37026`. Hàm tạo checkpoint hiện là thay đổi working tree chưa commit.
- Checkpoint Pipeline được fit riêng trên toàn bộ 52.150 dòng train và lưu ngoài Git tại `checkpoints/logistic_regression/`.
- Metadata checkpoint ghi runtime Python `3.13.7`; repository đang ghim `.python-version` là `3.13.5`. Cần dùng đúng runtime ghim khi tái tạo để tăng khả năng tái lập.

## Đánh giá cuối trên TEST

Đánh giá này dùng checkpoint `checkpoints/logistic_regression/model.joblib` đã lưu, không fit lại model hoặc preprocessing. `X_test` và `y_test` được căn chỉnh qua `source_row`; có 13.038 dòng và đúng thứ tự 27 feature đã khóa. Threshold `0.2390815980648915` được lấy từ OOF trên TRAIN, không được lựa chọn lại trên TEST.

| Chỉ số | Kết quả | Tính từ |
|---|---:|---|
| Average Precision | 0.422138 | Xác suất `CLASS=1` |
| ROC-AUC | 0.722451 | Xác suất `CLASS=1` |
| Precision | 0.395038 | Nhãn dự đoán tại threshold cố định |
| Recall | 0.702464 | Nhãn dự đoán tại threshold cố định |
| F1 | 0.505694 | Nhãn dự đoán tại threshold cố định |
| Accuracy | 0.653781 | Nhãn dự đoán tại threshold cố định |

TEST có 3.287 mẫu `CLASS=1` và 9.751 mẫu `CLASS=0`. Mô hình dự đoán 5.845 mẫu dương và 7.193 mẫu âm.

Confusion matrix (hàng là nhãn thật, cột là nhãn dự đoán):

|  | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| Thực tế 0 | TN = 6.215 | FP = 3.536 |
| Thực tế 1 | FN = 978 | TP = 2.309 |

| Lớp | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `CLASS 0` | 0.864034 | 0.637371 | 0.733593 | 9.751 |
| `CLASS 1` | 0.395038 | 0.702464 | 0.505694 | 3.287 |
| Macro average | 0.629536 | 0.669917 | 0.619644 | 13.038 |
| Weighted average | 0.745796 | 0.653781 | 0.676138 | 13.038 |

Artifact đánh giá được lưu riêng trong `results/logistic_regression/test_evaluation/`: `test_metrics.json`, `test_metrics.csv` và `test_predictions.csv`. Checkpoint SHA-256 trước và sau đánh giá không đổi. Feature Study đã có đánh giá holdout trước đó; kết quả LR này không được mô tả là lần sử dụng TEST duy nhất của toàn dự án.
