# Dự đoán mâu thuẫn phân loại biến thể ClinVar

## 1. Giới thiệu dự án

Dự án chuyên đề Học máy trên bộ dữ liệu Kaggle ClinVar Conflicting (`clinvar_conflicting.csv`, lưu tại `clinvar/source/clinvar_conflicting.csv`, gồm 65,188 dòng × 46 cột).

- **Bài toán:** Phân loại nhị phân cột nhãn `CLASS`:
  - `CLASS = 1`: các phòng xét nghiệm đưa ra phân loại **mâu thuẫn** cho biến thể (ghi nhận qua trường `CLNSIGCONF`).
  - `CLASS = 0`: các phòng xét nghiệm đưa ra phân loại **nhất quán**.
- **Lưu ý quan trọng:** `CLASS` chỉ phản ánh sự bất đồng hay nhất quán giữa các phòng xét nghiệm, **không** mang nghĩa biến thể "gây bệnh" (pathogenic).
- **Mô hình so sánh:** Logistic Regression (`LogisticRegression`), Random Forest (`RandomForestClassifier`) và Gradient Boosting (`LGBMClassifier` từ LightGBM), cùng tuân thủ hợp đồng chọn mô hình tại [`docs/specs/model_selection_contract.md`](docs/specs/model_selection_contract.md).

## 2. Tổng hợp kết quả đánh giá

Bảng dưới đây đối chiếu cấu hình đã đóng băng của cả ba mô hình theo đúng các tệp kết quả đã commit trong `configs/` và `results/` (làm tròn 4 chữ số thập phân):

| Mô hình | Cấu hình đóng băng (tóm tắt) | CV AP trên `variant_fold` (mean ± SE) | AP trên `gene_fold` (mean ± SE) | Ngưỡng OOF | Test AP | Test ROC-AUC | Test Precision | Test Recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Baseline: `C=1.0`, `penalty="l2"`, `solver="liblinear"`, `class_weight=null` | 0.4208 ± 0.0028 | — | 0.2391 | 0.4221 | 0.7225 | 0.3950 | 0.7025 | 0.5057 |
| Random Forest | `n_estimators=100`, `max_depth=24`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced"` | 0.5014 ± 0.0030 | 0.4591 ± 0.0043 | 0.4563 | 0.4987 | 0.7771 | 0.4474 | 0.7213 | 0.5523 |
| Gradient Boosting (LightGBM) | Baseline: `preprocessing="A"`, `n_estimators=200`, `num_leaves=31`, `min_child_samples=20`, `learning_rate=0.05` | 0.5082 ± 0.0034 | 0.4628 ± 0.0046 | 0.2835 | 0.5176 | 0.7815 | 0.4546 | 0.6912 | 0.5485 |

**Nhận xét và lưu ý đọc bảng:**

- **(a) Thứ hạng xếp hạng xác suất:** LightGBM đứng đầu theo cả hai chỉ số không phụ thuộc ngưỡng (AP và ROC-AUC) trên CV `variant_fold`, chẩn đoán `gene_fold` và tập test. Tuy nhiên, khoảng cách so với Random Forest trên CV khá nhỏ: chênh lệch ghép cặp đạt trung bình +0.0068 CV AP (xấp xỉ +0.007, SE 0.0033) và LightGBM thắng ở 4/5 fold.
- **(b) Ảnh hưởng của ngưỡng phân lớp lên Precision, Recall và F1:** Các chỉ số Precision, Recall và F1 trên tập test phụ thuộc vào điểm ngưỡng F1-max chọn riêng trên dự đoán OOF của từng mô hình. Việc Random Forest có Recall (0.7213) và F1 (0.5523) nhỉnh hơn LightGBM (Recall 0.6912, F1 0.5485, nhưng Precision thấp hơn: 0.4474 so với 0.4546) phản ánh điểm cắt ngưỡng riêng của mô hình đó, không hàm ý năng lực phân biệt tổng thể tốt hơn.
- **(c) Tính độc lập của tập hold-out ở Random Forest:** Tập hold-out của Random Forest từng được chấm ở các phiên bản thử nghiệm trước khi đóng băng pipeline hiện hành, nên các con số trên tập test của Random Forest là kết quả tái đánh giá có kiểm soát chứ không phải phép đánh giá độc lập dùng một lần duy nhất (xem chi tiết trong [`docs/random_forest/random_forest_report.tex`](docs/random_forest/random_forest_report.tex)).
- **(d) Quy tắc giữ cấu hình baseline:** Cả Logistic Regression và LightGBM đều giữ nguyên cấu hình `baseline` sau quá trình tune vì ứng viên cuối chuỗi tìm kiếm không vượt qua cổng cải thiện bắt buộc so với baseline (tăng tối thiểu +0.002 AP trung bình và thắng ít nhất 4/5 fold trên `variant_fold`).

## 3. Biểu đồ đánh giá OOF và tập test

Phần này chỉ trình bày các biểu đồ kết quả dự đoán ngoài fold (OOF) và tập test tại cấu hình đã đóng băng.

### Gradient Boosting (LightGBM)

Đường cong Precision–Recall, ROC và ma trận nhầm lẫn trên dự đoán OOF (52,150 dòng train):

![Đường cong PR, ROC và ma trận nhầm lẫn OOF của LightGBM](docs/assets/gradient_boosting/oof_pr_roc_confusion.png)

Đường cong Precision–Recall, ROC và ma trận nhầm lẫn trên tập test (13,038 dòng):

![Đường cong PR, ROC và ma trận nhầm lẫn tập test của LightGBM](docs/assets/gradient_boosting/test_pr_roc_confusion.png)

Đối chiếu các chỉ số tại ngưỡng đóng băng (`0.2835`) giữa OOF và tập test:

![Đối chiếu chỉ số theo ngưỡng giữa OOF và tập test của LightGBM](docs/assets/gradient_boosting/threshold_metrics_oof_vs_test.png)

### Random Forest

Ba biểu đồ dưới đây đều là kết quả trên **tập test / hold-out** (13,038 dòng) tại ngưỡng đóng băng (`0.4563`), được sinh từ `results/random_forest/test_curves.npz` và `results/random_forest/test_metrics.csv` qua `docs/random_forest/build_assets.py`:

![Đường cong Precision-Recall trên tập hold-out của Random Forest](docs/random_forest/assets/precision_recall.png)

![Đường cong ROC trên tập hold-out của Random Forest](docs/random_forest/assets/roc.png)

![Ma trận nhầm lẫn trên tập hold-out của Random Forest](docs/random_forest/assets/confusion_matrix.png)

### Logistic Regression

Module Logistic Regression không có tệp biểu đồ kết quả trong kho mã; toàn bộ số liệu OOF, ma trận nhầm lẫn và kết quả tập test được trình bày dạng bảng trong báo cáo của module.

## 4. Tóm tắt hợp đồng dữ liệu

Mọi mô hình trong kho mã dùng chung quy ước dữ liệu:

- **Khóa ghép nối:** Tất cả bảng dữ liệu, nhãn và phân chia fold được căn chỉnh qua khóa `source_row` (số thứ tự dòng tính từ 1 sau dòng tiêu đề của CSV gốc).
- **Phân chia train / test:** Tập huấn luyện gồm 52,150 dòng (`clinvar/feature_retained/clean_train.csv`, `clinvar/feature_retained/y_train.csv`) và tập kiểm tra gồm 13,038 dòng (`clinvar/feature_retained/clean_test.csv`, `clinvar/feature_retained/y_test.csv`), chia phân tầng 80/20 theo `CLASS` (tỷ lệ lớp dương xấp xỉ 25.21%).
- **Chọn mô hình bằng 5-fold CV:** Mọi quyết định chọn đặc trưng, siêu tham số và ngưỡng phân lớp chỉ thực hiện bằng kiểm định chéo 5 fold trên tập train theo cột `variant_fold` trong [`clinvar/feature_retained/fold_assignments.csv`](clinvar/feature_retained/fold_assignments.csv) (10,430 dòng mỗi fold, không tự chia lại dữ liệu).
- **Chẩn đoán theo gene:** Cột `gene_fold` trong `clinvar/feature_retained/fold_assignments.csv` chỉ dùng để chẩn đoán độ bền khi chuyển sang gene chưa gặp, không dùng để chọn cấu hình.
- **Chống rò rỉ tiền xử lý:** Các bước điền giá trị thiếu, mã hóa biến phân loại và chuẩn hóa thang đo được đặt trong `Pipeline` và fit lại độc lập trên phần train của từng fold.
- **Đánh giá tập test một lần:** Cấu hình cuối và ngưỡng phân lớp (chọn theo F1 cực đại trên dự đoán ngoài fold — out-of-fold, OOF) phải được đóng băng vào file cấu hình và commit trước khi chấm tập test một lần duy nhất. Không ra bất kỳ quyết định nào dựa trên kết quả tập test.
- **Cảnh báo về Excel:** Không mở hoặc lưu các tệp CSV bằng Microsoft Excel vì Excel tự động biến đổi các chuỗi dạng phân số như `1/1` trong cột `EXON`/`INTRON` hoặc tên gene như `SEPT9` thành ngày tháng.

## 5. Đầu vào dùng chung giữa các mô hình

Ba mô hình dùng chung tập dòng (`source_row`), nhãn (`CLASS`), phép chia 52,150 / 13,038 và phân chia fold trong `clinvar/feature_retained/fold_assignments.csv`. Cấu hình đầu vào theo từng mô hình được khóa tại [`clinvar/feature_retained/selected.json`](clinvar/feature_retained/selected.json) và nạp từ bảng sạch qua hàm `read_model_inputs` trong `clinvar/study_retained.py`:

- **Random Forest và LightGBM (`consequence_rare`, 24 cột đầu vào → 53 cột sau mã hóa trên toàn bộ tập train):** Dùng chung bộ 24 cột đầu vào và cùng quy trình tiền xử lý gồm điền trung vị (median imputation) cho cột số, gán `__MISSING__` kèm one-hot cho cột phân loại, mã hóa multi-hot gộp mức hiếm (`RareConsequence`) cho `Consequence`, giữ nguyên thang đo gốc. Với LightGBM, phương án để thư viện tự xử lý `NaN` không qua điền trung vị đã được thử nghiệm dưới dạng biến thể tiền xử lý `B`, nhưng không vượt qua cổng so với mốc `A` (CV AP đạt `0.5035` so với `0.5082` của `A`, chỉ thắng 1/5 fold) nên giữ nguyên tiền xử lý điền trung vị `A`.
- **Logistic Regression (`af_log+af_zero+consequence_rare`, 27 cột đầu vào → 56 cột sau mã hóa trên toàn bộ tập train):** Chứa cùng nguồn thông tin với bộ 24 cột trên, nhưng thay ba cột tần số allele gốc (`AF_ESP`, `AF_EXAC`, `AF_TGP`) bằng biến đổi logarit (`log_AF_*`, nhóm `af_log`), bổ sung ba cờ chỉ báo bằng không (`zero_AF_*`, nhóm `af_zero`) và chuẩn hóa thang đo (`StandardScaler`) cho các cột số.

## 6. Báo cáo chi tiết và tài liệu tham khảo

- Báo cáo Gradient Boosting (LightGBM): [`docs/gradient_boosting_report.md`](docs/gradient_boosting_report.md)
- Báo cáo Random Forest (PDF): [`docs/random_forest/random_forest_report.pdf`](docs/random_forest/random_forest_report.pdf)
- Báo cáo Logistic Regression (PDF, `docs/[BAO CAO]_Logistic_Regression.pdf`): [Xem tệp PDF](docs/%5BBAO%20CAO%5D_Logistic_Regression.pdf)
- Báo cáo kết quả tuning và đánh giá test Logistic Regression (Markdown): [`results/logistic_regression/BAO_CAO.md`](results/logistic_regression/BAO_CAO.md)
- Hợp đồng chọn mô hình chung của dự án: [`docs/specs/model_selection_contract.md`](docs/specs/model_selection_contract.md)
- Hồ sơ kiến trúc, quyết định chung và ghi chú thiết kế module: [`.knowledge/`](.knowledge/)

## 7. Cấu trúc thư mục

| Đường dẫn | Vai trò |
|---|---|
| `clinvar/` | Dữ liệu gốc (`clinvar/source/clinvar_conflicting.csv`), pipeline làm sạch, nghiên cứu đặc trưng, bảng bàn giao (`clinvar/feature_retained/`) và bộ kiểm thử tiền xử lý |
| `configs/` | Cấu hình YAML cho từng họ mô hình (`logistic_regression.yaml`, `random_forest.yaml`, `gradient_boosting.yaml`), gồm lưới tìm kiếm, quy tắc chọn và khối `final` đã đóng băng |
| `src/` | Mã nguồn huấn luyện, chạy CV, chọn siêu tham số, đóng băng cấu hình và đánh giá cho ba mô hình (`src/paths.py`, `src/logistic_regression.py`, `src/random_forest.py`, `src/gradient_boosting/`) |
| `results/<model>/` | Log CV theo từng fold (`cv_folds.csv`), bảng tổng hợp CV (`cv_summary.csv`), dự đoán OOF và kết quả đánh giá tập test của `logistic_regression`, `random_forest`, `gradient_boosting` |
| `notebooks/` | Notebook điều phối các bước thực nghiệm (`gradient_boosting_run.ipynb`) và phân tích, tái tạo biểu đồ (`gradient_boosting.ipynb`) cho LightGBM |
| `tests/` | Bộ kiểm thử `unittest` cho mã nguồn mô hình và cấu hình ở thư mục gốc |
| `docs/` | Hợp đồng chọn mô hình (`docs/specs/model_selection_contract.md`), báo cáo chi tiết và hình ảnh kết quả của từng mô hình |
| `.knowledge/` | Hồ sơ kiến trúc (`architecture.md`), quyết định chung của nhóm (`decisions.md`) và ghi chú thiết kế theo từng module |
| `checkpoints/` | Nơi lưu mô hình đã fit trên toàn bộ tập train (`.joblib`); thư mục này nằm trong `.gitignore`, không commit lên Git |

## 8. Cài đặt môi trường và cách chạy

Môi trường Python được quản lý bằng `uv` với phiên bản Python ghim tại `.python-version` (`3.13.5`) và danh sách thư viện khóa trong `pyproject.toml` cùng `uv.lock` (đồng bộ với `clinvar/requirements.txt`).

### Cài đặt môi trường

Từ thư mục gốc của kho mã:

```sh
uv sync
```

### Chạy kiểm thử

Chạy hai bộ kiểm thử `unittest` cho phần mô hình và phần tiền xử lý dữ liệu từ thư mục gốc:

```sh
uv run python -m unittest discover -s tests
uv run python -m unittest discover -s clinvar
```

### Chạy từng module mô hình và tiền xử lý

Dữ liệu sạch, phân chia fold và kết quả chính thức đã được commit sẵn trong kho mã. Khi chạy kiểm tra hoặc tái lập, truyền thư mục đầu ra riêng để không ghi đè các artifact đã đóng băng:

- **Logistic Regression (`src/logistic_regression.py`):**
  - Chạy chẩn đoán so sánh solver (`lbfgs` và `liblinear`) trên 5 fold `variant_fold`:
    ```sh
    uv run python -m src.logistic_regression --mode diagnostic --output-dir <thu_muc_tam>
    ```
  - Chạy quy trình tune CV và chọn ngưỡng OOF (hàm từ chối chạy nếu mục `final` trong file cấu hình đã đóng băng; truyền bản sao cấu hình có `final: null` qua `--config` khi cần kiểm tra lại):
    ```sh
    uv run python -m src.logistic_regression --mode tune --config <ban_sao_config.yaml> --output-dir <thu_muc_tam>
    ```

- **Random Forest (`src/random_forest.py`, chi tiết tại [`docs/random_forest/README.md`](docs/random_forest/README.md)):**
  - Chạy CV trên `variant_fold` và `gene_fold`, chọn cấu hình và sinh manifest ra thư mục tạm:
    ```sh
    uv run python -m src.random_forest validate --output-dir <thu_muc_tam>
    ```
  - Fit lại cấu hình đã khóa trên toàn bộ tập train và chấm tập hold-out (kiểm tra khớp SHA-256 với `configs/random_forest.yaml` và `results/random_forest/freeze_manifest.json` tại commit đóng băng `9ffc150`, xem hướng dẫn worktree trong `docs/random_forest/README.md`):
    ```sh
    uv run python -m src.random_forest score --output-dir <thu_muc_tam> --checkpoint <duong_dan_model.joblib>
    ```
  - Tái tạo hình ảnh và bảng số liệu LaTeX từ các tệp kết quả đã commit:
    ```sh
    uv run python docs/random_forest/build_assets.py
    ```

- **Gradient Boosting / LightGBM (`src/gradient_boosting/`, `notebooks/`):**
  - Gói `src.gradient_boosting` được thực thi theo từng giai đoạn qua notebook [`notebooks/gradient_boosting_run.ipynb`](notebooks/gradient_boosting_run.ipynb) (`run_cv` → `freeze_selected` → `run_report_only` → `final_fit_and_test`; bước `final_fit_and_test` khóa cứng và từ chối chạy lại khi `results/gradient_boosting/test_metrics.csv` đã tồn tại).
  - Bảng tổng hợp và biểu đồ chẩn đoán được tái tạo trực tiếp từ log CSV qua [`notebooks/gradient_boosting.ipynb`](notebooks/gradient_boosting.ipynb).

- **Tiền xử lý dữ liệu (`clinvar/`, chi tiết tại [`clinvar/README.md`](clinvar/README.md)):**
  - Tái tạo các bảng trung gian và bảng bàn giao sang thư mục riêng (chạy từ bên trong `clinvar/`):
    ```sh
    cd clinvar
    uv run python preprocess.py --input source/clinvar_conflicting.csv --output data_rerun
    uv run python preprocess.py --input source/clinvar_conflicting.csv --output data_multihot_rerun --consequence-encoding multihot
    uv run python study_retained.py --out feature_retained_rerun
    ```
