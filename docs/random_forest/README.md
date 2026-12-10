# Tái lập Random Forest

Báo cáo tiếng Việt của Phạm Trọng Toàn gồm [PDF](random_forest_report.pdf), [LaTeX](random_forest_report.tex), [hình](assets/) và [mã sinh hình, bảng](build_assets.py). Dữ liệu tổng hợp đi kèm trong [results/random_forest](../../results/random_forest/). Các bước chạy từ thư mục gốc repo.

## Môi trường và dữ liệu

```sh
uv sync --locked
uv run --no-sync python -c 'import scipy, sklearn; print(scipy.__version__, sklearn.__version__)'
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync python -m unittest discover -s clinvar
```

Repo ghim Python 3.13.5. Trên Mac Apple Silicon chạy macOS 27.0.1, nếu import SciPy 1.15.3 báo `__thread_bss ... offset field is not zero`, dùng wheel macOS 12 trong cùng lock. Lệnh dưới xác minh checksum khi cài lại và giữ phiên bản. Sau đó dùng `uv run --no-sync` trong môi trường vừa sửa.

```sh
rf_wheel_list=$(mktemp)
uv run --no-sync python - <<'PY' > "$rf_wheel_list"
import tomllib
with open("uv.lock", "rb") as stream:
    lock = tomllib.load(stream)
package = next(item for item in lock["package"] if item["name"] == "scipy")
wheel = next(item for item in package["wheels"]
             if item["url"].endswith("cp313-cp313-macosx_12_0_arm64.whl"))
print(wheel["url"], "--hash=" + wheel["hash"])
PY
uv pip install --reinstall --no-deps --require-hashes -r "$rf_wheel_list"
rm "$rf_wheel_list"
uv run --no-sync python -c 'import scipy, sklearn; print(scipy.__version__, sklearn.__version__)'
```

Dùng bảng sạch và fold đã track. Muốn tái tạo handoff, theo [clinvar/README.md](../../clinvar/README.md). Ví dụ kiểm tra các bộ mốc và xuất ra thư mục mới, không ghi đè dữ liệu nhóm đang dùng:

```sh
rf_data=$(mktemp -d)
(
  cd clinvar
  uv run --no-sync python preprocess.py --input source/clinvar_conflicting.csv --output "$rf_data/base"
  uv run --no-sync python preprocess.py --input source/clinvar_conflicting.csv --output "$rf_data/multihot" --consequence-encoding multihot
  uv run --no-sync python study_retained.py --out "$rf_data/retained"
)
```

Lệnh cuối đọc các bộ trung gian chính thức được track ở `clinvar/`. Hai lệnh đầu tái dựng bộ mốc để kiểm tra độc lập. Đối chiếu `input_columns.json`, `feature_names.json`, `fold_assignments.csv` và checksum trong manifest trước khi sử dụng handoff khác.

## Chạy validation và chấm cấu hình đã khóa

```sh
rf_run=$(mktemp -d)
uv run --no-sync python -m src.random_forest validate --output-dir "$rf_run"
diff configs/random_forest.yaml "$rf_run/candidate.yaml"
```

`validate` chỉ phân tích nhãn train và tạo ứng viên, log CV, manifest. Các file hold-out chỉ được băm byte để định danh. Manifest mới có commit validation và không cần giống từng byte với bản phát hành, nhất là thời gian fit và provenance. Có thể so AP, lựa chọn tham số, ngưỡng và schema. Bản freeze đã phát hành ghi checksum của mã tại `9ffc150`. `validate` áp dụng quy tắc chọn ở §8 cho toàn bộ cấu hình có đủ năm fold variant. Áp lại §8 trên log đã phát hành cho cùng cấu hình. Ngưỡng vẫn lấy từ OOF của cấu hình đó.

Để tái lập riêng lần chấm đã phát hành, chạy đúng mã ở commit freeze trong worktree mới. `score` kiểm tra checksum, fit toàn bộ train, lưu và nạp model trên mẫu train trước khi chấm hold-out.

```sh
rf_replay=$(mktemp -d)
git worktree add --detach "$rf_replay/freeze" 9ffc150
(
  cd "$rf_replay/freeze"
  uv sync --locked
  # Nếu gặp lỗi import SciPy, áp dụng hướng dẫn môi trường ở trên.
  uv run --no-sync python -m src.random_forest score \
    --output-dir "$rf_replay/results" --checkpoint "$rf_replay/rf_model.joblib"
)
cat "$rf_replay/results/test_metrics.csv"
```

Checkpoint mặc định là `checkpoints/random_forest/rf_model.joblib`. Quy tắc dự đoán nằm ở YAML. Đọc [lịch sử RF](../../.knowledge/random_forest.md) về việc dùng lại hold-out.

Nếu thực sự cần ghi nhận một freeze mới, duyệt log trước, sau đó copy `candidate.yaml` vào `configs/random_forest.yaml`, copy manifest và log CV vào `results/random_forest/` rồi commit các file có chủ đích. Chỉ chạy `score` sau khi commit freeze. Khi chạy ở thư mục tạm, bản cũ trong Git vẫn là nguồn dùng để tạo báo cáo phát hành.

## Sinh hình và build LaTeX

```sh
uv run --no-sync python docs/random_forest/build_assets.py
cd docs/random_forest
tectonic random_forest_report.tex
```

Tectonic dùng XeTeX và tải gói TeX khi build lần đầu. Font nội dung là Times New Roman hoặc DejaVu Serif. Có thể dùng `latexmk -xelatex random_forest_report.tex` nếu máy có TeX Live, XeLaTeX và font. Script tạo hình chỉ đọc bảng CSV, JSON và tọa độ PR/ROC trong NPZ, không cần checkpoint hoặc dữ liệu thô.
