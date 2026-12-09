# Thiết kế Logistic Regression

## Phạm vi và đầu vào

- Nhãn dự đoán: `CLASS`; lớp dương: `1`.
- Bộ đầu vào khóa: `af_log+af_zero+consequence_rare`, 27 cột theo `clinvar/feature_retained/selected.json` và `clinvar/feature_retained/LogisticRegression/input_columns.json`.
- Theo thống nhất mới nhất của nhóm, mô tả quan hệ bộ đầu vào là **Feature Set của RF + các biến đổi AF `af_log` và `af_zero`**. Đối chiếu danh sách cột cho thấy ba AF thô trong bộ RF được thay bằng ba cột `log_AF` tương ứng; LR có thêm ba cột `zero_AF`. LR giữ đúng 27 cột đã khóa, không yêu cầu LR và RF có số lượng hoặc danh sách cột giống nhau.
- Dữ liệu train được nạp qua `read_model_inputs` trong `clinvar/study_retained.py`. Nhãn và phân fold được căn chỉnh theo `source_row`.
- Dùng `variant_fold` có sẵn với `PredefinedSplit(variant_fold - 1)`. Không tạo lại fold; `gene_fold` không tham gia lựa chọn.
- Solver: `liblinear`. Baseline: `C=1.0`, `penalty=l2`, `class_weight=None`, `max_iter=3000`, `random_state=42`.

## Pipeline và lựa chọn

Mỗi lần fit tạo một Pipeline mới từ cấu hình tiền xử lý đã khóa trong `study_retained.py` rồi nối estimator Logistic Regression. Imputation, mã hóa và scaling được fit bên trong phần train của từng fold. Ma trận encoded được fit trên toàn train không dùng trong CV.

Metric lựa chọn là Average Precision của `CLASS=1`, tính riêng từng validation fold. Tổng hợp dùng trung bình số học, sample standard deviation (`ddof=1`) và standard error `std / sqrt(5)`. C được tìm trước; nếu ứng viên tốt nhất nằm ở mép thì grid mở rộng từng bậc mười, tối đa hai lần. Sau mỗi vòng, áp dụng simplicity order trong dung sai; dừng các vòng sau nếu round gain nhỏ hơn `0.002` và ứng viên tốt nhất nằm bên trong grid. Tuning cuối được thay baseline chỉ khi mean AP tăng ít nhất `0.002` và thắng baseline nghiêm ngặt ở tối thiểu 4/5 fold.

Sau khi cấu hình được chọn, OOF probabilities được tạo trên toàn bộ train theo đúng năm fold. Threshold tối đa hóa F1; khi hòa chọn threshold cao hơn. Đánh giá cuối LR dùng checkpoint đã lưu và threshold OOF cố định; không fit lại trên Test. Xem kết quả cùng classification report trong `results/logistic_regression/BAO_CAO.md` và artifact chi tiết ở `results/logistic_regression/test_evaluation/`.

## Các phương án đã loại trừ

- Không dùng ma trận encoded đã fit trên toàn bộ train để chạy CV vì gây rò rỉ preprocessing.
- Không tạo `KFold`, `StratifiedGroupKFold` hoặc fold mới cho model selection; dùng duy nhất `variant_fold` đã khóa.
- Không đưa solver vào grid tuning; solver chính thức cố định là `liblinear`, còn so sánh `lbfgs`/`liblinear` được lưu tách biệt trong artifact solver diagnostic.
- Không dùng Log Loss để chọn cấu hình; Log Loss và ROC AUC chỉ là metric báo cáo.

## Cấu trúc và artifact

- Cấu hình: `configs/logistic_regression.yaml`.
- Mã nguồn: `src/logistic_regression.py`.
- Kiểm thử: `tests/test_logistic_regression.py`.
- Kết quả CV chính thức: `results/logistic_regression/cv_folds.csv`, `cv_summary.csv`.
- OOF và cấu hình lựa chọn: `results/logistic_regression/oof_predictions.csv`, `model_selection.json`.
- Checkpoint fit trên toàn bộ train: `checkpoints/logistic_regression/model.joblib`; metadata nguồn gốc: `checkpoints/logistic_regression/metadata.json`. Các artifact checkpoint bị `.gitignore` loại khỏi Git.
- Báo cáo: `results/logistic_regression/BAO_CAO.md`.
- Solver diagnostic cũ giữ tại `solver_comparison.csv` và `solver_comparison_summary.csv`.

## Trạng thái kết quả

- Tuning kết thúc sau vòng `C_search_edge_2`: điểm tốt nhất là `C=1000`, nằm trong grid; gain so với cấu hình được mang sang là `0.0014732`, thấp hơn `0.002`.
- Theo simplicity order, ứng viên vòng C là `C=0.1`, nhưng baseline improvement gate không đạt (mean AP giảm `0.0013806`, có `0/5` fold thắng). Cấu hình cuối giữ baseline `C=1.0`, `l2`, `class_weight=None`, `liblinear`.
- Threshold OOF đã đóng băng: `0.2390815981`; F1 OOF: `0.5055717841`.
- Ngân sách: `11/60` cấu hình duy nhất, gồm diagnostic và cấu hình L1 chạy sau điều kiện dừng trong lần thử bị lỗi. Lần thử được bảo toàn tại `results/logistic_regression/attempt_2026-12-08_stop_rule_bug/`; điểm cấu hình trùng được tái sử dụng, còn L1 được tính ngân sách nhưng loại khỏi kết quả CV chính thức theo điều kiện dừng.
- Kiểm thử: `py -3.13 -m unittest discover -s tests -v`, 15/15 đạt.
- CV và OOF chính thức được ghi nhận với commit nền `47ea603`; tuning implementation/config và artifact model selection được đóng băng trong commit `ca37026`.
- Hàm fit checkpoint được bổ sung trong working tree hiện tại. Checkpoint cuối được fit từ 52.150 dòng train bằng Pipeline đầy đủ; không dùng checkpoint để thay đổi cấu hình/threshold.
- Môi trường fit checkpoint dùng Python `3.13.7`, trong khi `.python-version` ghim `3.13.5`; khác biệt này được ghi trong metadata và cần giữ nguyên khi báo cáo/tái tạo.
- Đánh giá TEST cuối của LR dùng checkpoint đã lưu với threshold OOF cố định. Test được đọc một lần trong đánh giá này; dự án đã có Feature Study holdout trước đó nên đây không phải lần sử dụng Test duy nhất trên toàn dự án.
- Artifact metrics, classification report và dự đoán theo `source_row` nằm trong `results/logistic_regression/test_evaluation/`.
