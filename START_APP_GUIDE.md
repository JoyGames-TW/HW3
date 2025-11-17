# 🚀 Streamlit 應用程式啟動指南

## ✅ 更新完成

已修復文件路徑問題!所有圖表現在應該能正常顯示了。

---

## 🎯 啟動應用程式

### 方法 1: 使用批次檔 (推薦)
```cmd
start_app.bat
```

### 方法 2: Python 命令
```cmd
python -m streamlit run src\ui\streamlit_app.py
```

### 方法 3: 使用 launcher
```cmd
python run_streamlit.py
```

---

## 📊 查看視覺化

1. 啟動後會自動開啟瀏覽器 (或手動前往 `http://localhost:8501`)

2. 點擊頂部的 **📊 Visualizations** 標籤

3. 您應該能看到:
   - ✅ 4 個性能指標卡片 (Accuracy, Precision, Recall, F1-Score)
   - ✅ 性能雷達圖 (左側)
   - ✅ 混淆矩陣熱力圖 (右側)
   - ✅ 模型比較柱狀圖 (顯示 3 個訓練結果)
   - ✅ 數據集資訊 (測試樣本數、分割比例、模型類型)

---

## 🔧 修復的問題

### 之前的問題
- ❌ "No metrics data available"
- ❌ 圖表無法顯示

### 解決方案
- ✅ 使用絕對路徑而非相對路徑
- ✅ 從 `__file__` 計算 project root
- ✅ 所有路徑使用 `Path` 物件

### 修改的函數
1. `load_metrics()` - 使用 `project_root / "results" / "metrics.json"`
2. `load_confusion_matrix_image()` - 使用 `project_root / "results" / "confusion_matrix.png"`
3. `load_artifacts()` - 使用 `project_root / "models" / "*.pkl"`
4. `create_metrics_comparison_chart()` - 使用絕對路徑

---

## 📂 確認文件存在

您的專案應該有以下文件:

```
HW3/
├── results/
│   ├── metrics.json ✅ (3 個模型訓練記錄)
│   ├── confusion_matrix.png ✅
│   └── classification_report.txt ✅
├── models/
│   ├── logistic_regression_model.pkl ✅
│   ├── naive_bayes_model.pkl ✅
│   └── tfidf_vectorizer.pkl ✅
└── src/
    └── ui/
        └── streamlit_app.py ✅ (已更新路徑)
```

---

## 🎨 預期的視覺效果

### Visualizations 標籤會顯示:

1. **性能摘要** (頂部)
   ```
   ┌─────────┬───────────┬─────────┬──────────┐
   │Accuracy │ Precision │ Recall  │ F1-Score │
   │ 97.85%  │  100.00%  │ 83.89%  │  91.24%  │
   └─────────┴───────────┴─────────┴──────────┘
   ```

2. **性能雷達圖** (左下)
   - 四邊形極坐標圖
   - 藍色填充區域
   - 顯示模型在 4 個指標的平衡度

3. **混淆矩陣** (右下)
   - 2x2 熱力圖
   - Ham/Spam 分類結果
   - 數值標註

4. **模型比較圖** (底部)
   - 3 組柱狀圖 (2 個 Naive Bayes + 1 個 Logistic Regression)
   - 4 種顏色代表不同指標
   - 每個柱上顯示精確數值

5. **數據集資訊** (最底部)
   ```
   Test Samples: 1115  |  Test Split: 20%  |  Model: Logistic Regression
   ```

---

## ⚠️ 故障排除

### 如果還是顯示 "No metrics data available"

1. **檢查工作目錄**
   ```python
   # 在 Python console 執行:
   from pathlib import Path
   print(Path.cwd())  # 應該是 e:\Projects\AIOT\HW3
   ```

2. **檢查文件是否存在**
   ```python
   from pathlib import Path
   print(Path("results/metrics.json").exists())
   print(Path("results/confusion_matrix.png").exists())
   ```

3. **清除 Streamlit 快取**
   - 在應用程式中按 `C` 鍵
   - 選擇 "Clear cache"
   - 重新整理頁面

4. **重新訓練模型** (如果文件遺失)
   ```cmd
   python train_pipeline.py --model logistic_regression
   ```

---

## 🎉 成功指標

當您看到以下內容時,表示一切正常:

- ✅ 側邊欄顯示 "Model Performance" 和指標
- ✅ Visualizations 標籤有 4 個指標卡片
- ✅ 雷達圖是藍色四邊形
- ✅ 混淆矩陣是藍色漸層熱力圖
- ✅ 模型比較圖有多種顏色的柱狀圖
- ✅ 數據集資訊顯示正確數字

---

## 📸 參考截圖

您的應用程式現在應該看起來像專業的 ML demo:

- 現代化的 UI 設計
- 豐富的視覺化圖表
- 清晰的性能指標
- 專業的配色方案

---

**更新日期**: 2025-11-17  
**版本**: 2.1 (路徑修復)  
**狀態**: ✅ 準備就緒
