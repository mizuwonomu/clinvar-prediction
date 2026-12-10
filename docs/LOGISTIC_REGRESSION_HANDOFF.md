# Bàn giao Logistic Regression

## 1. Trạng thái triển khai

- Nhánh hiện tại: `Thao_LogisticRegression`.
- Commit mới nhất: `ca37026 feat: finalize logistic regression model selection`; nhánh local khớp `origin/Thao_LogisticRegression`.
- Tại thời điểm rà soát, không có thay đổi tracked chưa commit. Sáu mục untracked đang được giữ nguyên, không stage hoặc xóa:
  - `==2.3.1`
  - `clinvar/logistic_regression_regularization.py`
  - `clinvar/logistic_regression_regularization/`
  - `clinvar/logistic_regression_regularization_recheck/`
  - `results/logistic_regression/attempt_2026-12-08_stop_rule_bug/`
  - `tic regression solver diagnostic`
- Tài liệu bàn giao này là file mới, nên sau khi tạo sẽ xuất hiện như một mục untracked bổ sung cho đến khi được xử lý riêng.
- Commit `ca37026` chứa mã LR, config, test, proposal, module note, báo cáo và artifact CV/OOF chính thức. Thư mục artifact lần chạy lỗi vẫn untracked và được giữ nguyên.

## 2. Kết quả chính thức và cấu hình cuối

- Target: `CLASS = 1`; metric lựa chọn: Average Precision (AP).
- Input đã khóa: `af_log+af_zero+consequence_rare`, 27 feature. Dữ liệu được căn chỉnh theo `source_row`; CV dùng `variant_fold` hiện có với `PredefinedSplit(variant_fold - 1)`. Pipeline tiền xử lý được fit riêng trong từng fold.
- Theo thống nhất mới nhất của nhóm, mô tả quan hệ feature set là **Feature Set của RF + các biến đổi AF `af_log` và `af_zero`**. Đối chiếu danh sách cột: ba AF thô trong RF được thay bằng ba `log_AF` tương ứng, LR thêm ba `zero_AF`; LR giữ đúng 27 cột đã khóa và không cần dùng chung toàn bộ input columns với RF.
- Solver chính thức: `liblinear`.
- Cấu hình cuối: `C=1.0`, `penalty=l2`, `class_weight=None`, `max_iter=3000`, `random_state=42`.
- Mean AP baseline: `0.4207789` (SE `0.0027831`). Ứng viên được simplicity order chọn sau vòng C là `C=0.1`; mean AP giảm `0.0013806` so với baseline và thắng `0/5` fold. Baseline improvement gate không đạt, nên giữ baseline.
- Tuning dừng sau `C_search_edge_2`. Cấu hình có AP cao nhất là `C=1000`, nằm bên trong grid cuối; gain của vòng so với cấu hình được mang sang là `0.0014732`, thấp hơn `0.002`. Không chạy penalty hoặc class_weight trong kết quả CV chính thức.
- OOF F1 threshold: `0.2390815981`; F1 tương ứng: `0.5055717841`.
- Log CV chính thức gồm 9 cấu hình, mỗi cấu hình 5 fold: 45 dòng trong `cv_folds.csv` và 9 dòng trong `cv_summary.csv`. Tất cả fold hội tụ.
- Budget ledger ghi `11/60` cấu hình duy nhất: hai solver diagnostic, các cấu hình C, và cấu hình L1 đã chạy sau điều kiện dừng trong lần thử lỗi. Baseline trùng với diagnostic `liblinear` chỉ tính một lần. L1 được tính vào ngân sách nhưng không thuộc kết quả CV chính thức.
- `model_selection.json` ghi `git_commit=47ea603`, là commit nền được ghi nhận tại thời điểm chạy CV; trường `working_tree_state` cũng nêu code/config khi đó chưa commit. Các file đã được đóng băng sau đó trong commit `ca37026`.

## 3. Quyết định đã được Leader phê duyệt

Các quy tắc chung nằm trong `docs/specs/model_selection_contract.md` và được ghi nhận ở `.knowledge/decisions.md`: chọn bằng AP cho `CLASS=1`, dùng `variant_fold`, tối đa 60 cấu hình, tolerance `max(SE_best, 0.002)`, baseline gate yêu cầu tăng mean AP ít nhất `0.002` và thắng tối thiểu 4/5 fold, chọn threshold F1 từ OOF trước khi dùng Test.

Các diễn giải riêng cho Logistic Regression được ghi trong `docs/specs/logistic_regression_tuning_proposal.md` với trạng thái Leader đã phê duyệt: tính baseline và hai solver diagnostic vào budget; tái sử dụng cấu hình trùng; mở rộng C theo bậc mười tối đa hai lần; giữ penalty/class_weight grids đóng; áp simplicity order trong từng vòng; dừng các vòng còn lại khi kết quả tốt nhất nằm trong grid và round gain dưới `0.002`; chọn threshold cao hơn khi F1 hòa. Solver chính thức cố định là `liblinear`.

## 4. Công việc đã hoàn thành

- Đã triển khai CV tuần tự, ghi log theo fold và summary AP, hội tụ, baseline gate, budget ledger, OOF predictions và cấu hình cuối.
- Đã kiểm thử các quy tắc cache/budget, mở rộng C, stopping, simplicity, tổng hợp fold, chống preprocessing leakage, OOF/threshold, schema và tái lập. Báo cáo hiện ghi lần chạy `py -3.13 -m unittest discover -s tests -v` đạt 15/15.
- Đã tạo và commit `cv_folds.csv`, `cv_summary.csv`, `oof_predictions.csv` và `model_selection.json` cùng config cuối.
- Solver diagnostic cũ tiếp tục được lưu riêng trong `solver_comparison.csv` và `solver_comparison_summary.csv`.
- Artifact của lần chạy lỗi được giữ trong `attempt_2026-12-08_stop_rule_bug/`; lần đó có thêm L1 và JSON ghi `penalty_search`. Artifact này không phải CV chính thức.
- Không đánh giá Test set trong quy trình LR được ghi ở các artifact này.

## 5. Việc còn tồn đọng

- Checkpoint `checkpoints/logistic_regression/model.joblib` và `metadata.json` đã được tạo sau commit `ca37026`, chỉ fit trên 52.150 dòng train và được xác minh load/predict trên mẫu train. Thư mục checkpoint được `.gitignore` loại khỏi Git.
- Runtime tạo checkpoint là Python `3.13.7`, khác pin `3.13.5` trong `.python-version`; metadata ghi cả hai phiên bản.
- Đã đánh giá cuối Logistic Regression trên 13.038 dòng Test bằng checkpoint đã lưu và threshold OOF cố định; artifact nằm tại `results/logistic_regression/test_evaluation/`.
- Hợp đồng ghi bước `holdout` của nghiên cứu đặc trưng đã chấm Test một lần cho cấu hình feature study. `.knowledge/decisions.md` chưa giải quyết câu hỏi liệu lần đánh giá cuối của các mô hình có được tính là lần dùng thứ hai và cách báo cáo việc đó.
- `.knowledge/architecture.md` vẫn ghi chủ sở hữu Logistic Regression chưa được xác định.
- Các mục untracked gồm thí nghiệm regularization cũ, artifact lần chạy lỗi và tài liệu bàn giao/kiểm toán; tất cả được bảo toàn và không stage/xóa trong lần hoàn thiện này.
- Tài liệu LR đã được cập nhật để phản ánh commit `ca37026`, checkpoint và mô tả feature set mới nhất của nhóm.

## 6. Lưu ý khi tiếp tục

- Không thay đổi 27 feature, dữ liệu train dùng cho selection, hoặc fold assignments.
- Không đưa L1 trong thư mục `attempt_2026-12-08_stop_rule_bug/` vào CV chính thức; cấu hình đó chỉ được giữ để truy vết và tính budget.
- Không chạy lại tuning chỉ để tái tạo kết quả đã commit; artifact chính thức và config cuối đã có trong `ca37026`.
- Feature Study đã sử dụng holdout Test trước đây. Kết quả LR là đánh giá Test của riêng LR, không được mô tả là lần sử dụng Test duy nhất của toàn dự án.
- Không stage, xóa hoặc sửa các mục untracked nếu chưa có yêu cầu riêng.
