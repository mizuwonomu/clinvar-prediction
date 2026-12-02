# Dữ liệu và tiền xử lý ClinVar

Bộ dữ liệu dùng để dự đoán **mâu thuẫn trong đánh giá biến thể**. Nhãn `CLASS = 1` cho biết bộ dữ liệu ghi nhận mâu thuẫn qua trường `CLNSIGCONF`. Mỗi hàng có mã `source_row` để đối chiếu dữ liệu, nhãn và khóa biến thể với [CSV nguồn](source/clinvar_conflicting.csv).

## Chọn dữ liệu cho mô hình

| Mô hình | Bộ dữ liệu | Cách dùng |
|---|---|---|
| Logistic Regression | [LogisticRegression](feature_retained/LogisticRegression/) | 56 đặc trưng sau biến đổi, chuẩn hóa các cột số. Dùng 52.150 dòng train và 13.038 dòng test. |
| Random Forest | [RandomForest](feature_retained/RandomForest/) | 53 đặc trưng sau biến đổi, giữ thang đo của các cột số. Dùng cùng hàng và nhãn với Logistic Regression. |
| K-means | [clinvar_kmeans.zip](clinvar_kmeans.zip) | Giải nén để lấy ba ma trận thưa 42 cột. Tập train có 41.720 dòng, dev có 10.430 dòng và test có 13.038 dòng. Bộ tiền xử lý được fit trên train. |

Với hai mô hình phân loại, [feature_retained](feature_retained/) chứa bảng sạch `clean_{train,test}.csv`, nhãn `y_{train,test}.csv` và khóa biến thể `ids_{train,test}.csv`. Xem [cấu hình đã chọn](feature_retained/selected.json), [từ điển cột](feature_retained/column_dictionary.csv) và [quyết định cho 46 trường gốc](feature_retained/QUYET_DINH_46_COT.md).

Trong mỗi thư mục mô hình phân loại, `input_columns.json` lưu thứ tự cột đầu vào. `preprocessor.joblib` chứa bộ biến đổi đã fit trên train và `feature_names.json` lưu tên các cột sau biến đổi. Ví dụ sau nạp bảng đầu vào cùng nhãn theo mã dòng. Chạy từ thư mục `clinvar`.

```python
from pathlib import Path

import joblib
import pandas as pd
from study_retained import read_model_inputs

root = Path("feature_retained")
model = "LogisticRegression"  # Hoặc "RandomForest"
X = read_model_inputs(root, model, "train")
y = pd.read_csv(root / "y_train.csv", index_col="source_row")["CLASS"]
pd.testing.assert_index_equal(X.index, y.index)
matrix = joblib.load(root / model / "preprocessor.joblib").transform(X)
```

Khi chọn siêu tham số, dùng [các fold đã chia trên train](feature_retained/fold_assignments.csv) và fit lại bộ tiền xử lý trên phần huấn luyện của từng fold. Với K-means, đọc `X_train.npz`, `X_dev.npz`, `X_test.npz` bằng `scipy.sparse.load_npz`. Tập dev là fold biến thể số 1 của tập train phân loại. Các tệp `source_rows_*.npy` trong gói giữ đúng thứ tự hàng để truy vết cụm sau khi huấn luyện.

## Kiểm tra ngưỡng chọn đặc trưng cho báo cáo cuối kỳ

Ở bước chọn bộ đặc trưng cuối, ngưỡng 0,002 yêu cầu AP trung bình tăng ít nhất 0,2 điểm phần trăm so với bộ mốc 24 cột. Nhóm dùng mức này để giới hạn việc thêm đặc trưng khi lợi ích nhỏ. Để kiểm tra quyết định đó, nhóm tính lại trên năm fold của tập train, thử mười ngưỡng từ 0,001 đến 0,010 với bước 0,001. Tại mỗi ngưỡng, cấu hình cần tăng AP ở ít nhất bốn fold khi chia theo biến thể. Giới hạn suy giảm AP trung bình vẫn là 0,002 cho từng tổ hợp cách chia (biến thể, gene) và nhóm đánh giá (toàn bộ, missense).

| Mô hình | Cấu hình đứng đầu ở cả 10 ngưỡng | ΔAP so với bộ mốc | Fold tăng | Khoảng tin cậy 95% cho ΔAP | p sau hiệu chỉnh Holm |
|---|---|---:|---:|---|---:|
| Logistic Regression | `af_log+af_zero+consequence_rare` | +0,07869 | 5/5 | [0,06669; 0,09069] | 0,00102 |
| Random Forest | `consequence_rare` | +0,01106 | 5/5 | [0,00613; 0,01600] | 0,05425 |

Từ 0,001 đến 0,009, có ba cấu hình Logistic Regression và hai cấu hình Random Forest đạt tiêu chí. Ở 0,010, Random Forest còn một cấu hình đạt. Bộ đứng đầu của cả hai mô hình vẫn giữ nguyên. Vì vậy nhóm giữ 0,002 để nhất quán với quy trình ban đầu. Các kết quả cũng tương thích với những ngưỡng khác trong khoảng đã khảo sát.

Kiểm định t ghép cặp hai phía so sánh ΔAP với 0 trên năm fold theo biến thể, có điều chỉnh sai số chuẩn do các tập huấn luyện chồng lấp. Khoảng tin cậy trong bảng tính riêng cho từng so sánh. Giá trị p được điều chỉnh theo Holm trên 20 so sánh cấu hình–mô hình. Ở mức 5%, bằng chứng cải thiện rõ hơn với Logistic Regression. Với Random Forest, AP tăng ở cả năm fold nhưng p sau hiệu chỉnh là 0,05425. Đây là phân tích thăm dò trên cùng một lần chia train dùng để chọn đặc trưng. [Phương pháp hiệu chỉnh](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

Hai điều kiện còn lại kiểm soát hai rủi ro khác nhau. Yêu cầu 4/5 fold tăng giúp tránh chọn một cấu hình nhờ một fold đặc biệt thuận lợi. Giới hạn giảm AP 0,002 bảo vệ kết quả khi chuyển sang gene chưa gặp và ở nhóm missense. Ví dụ, thêm `CHROM` cho Logistic Regression làm AP toàn tập tăng 0,01015 khi chia theo biến thể, nhưng giảm 0,01070 khi chia theo gene. Ngược lại, nhóm đặc trưng tọa độ tăng ở 4/5 fold nhưng chỉ tăng trung bình 0,00077, dưới cả mức 0,001.

Giữ mức tăng tối thiểu ở 0,002, nhóm thử lần lượt giới hạn suy giảm 0,001, 0,002, 0,005 và 0,010. Trong một phép thử riêng, nhóm giữ giới hạn suy giảm ở 0,002 và yêu cầu 3/5, 4/5 hoặc 5/5 fold tăng. Hai mô hình giữ cùng cấu hình ở cả sáu trường hợp phân biệt. Các phép thử này cho biết mức độ phụ thuộc của quyết định vào từng điều kiện khi các điều kiện khác được giữ cố định.

Chạy `python feature_thresholds.py` trong thư mục `clinvar` để xem từng phép so sánh. Chạy `python retained_publication.py` để sinh bản báo cáo đầy đủ vào `feature_retained/BAO_CAO.md`. Số liệu đầu vào nằm trong [bảng kết quả từng fold](feature_retained/cv_folds.csv).

## Tái tạo và kiểm tra

Dùng Python 3.13.3. Từ thư mục `clinvar`, chạy các lệnh sau để cài môi trường, kiểm tra pipeline và tái tạo hai bộ dữ liệu mốc vào thư mục mới.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -q
.\.venv\Scripts\python.exe preprocess.py --input source/clinvar_conflicting.csv --output data_rerun
.\.venv\Scripts\python.exe preprocess.py --input source/clinvar_conflicting.csv --output data_multihot_rerun --consequence-encoding multihot
```

[study_retained.py](study_retained.py) dùng các bộ mốc trong `data/`, `data_multihot/`, `feature_study/pipeline/`, [cấu hình mốc](feature_study/locked.json) và các bảng kết quả theo fold để tái tạo bảng sạch và bộ đầu vào cho hai mô hình phân loại. Chạy `.\.venv\Scripts\python.exe study_retained.py --out feature_retained_rerun` để xuất sang thư mục riêng. Hai bảng [holdout_metrics.csv](feature_study/holdout_metrics.csv) và [holdout_threshold_metrics.csv](feature_study/holdout_threshold_metrics.csv) ghi nhận lần đánh giá trước trên test.

Chạy `.\.venv\Scripts\python.exe prepare_kmeans.py` để tạo lại `clinvar_kmeans.zip` từ `data_multihot/` và `feature_retained/fold_assignments.csv`. Lệnh thay thế tệp ZIP hiện có.
