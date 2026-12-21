# ML-03-classification

การจำแนกอารมณ์และความเครียดจากคลื่นไฟฟ้าสมอง (EEG Emotion and Stress Classification) เป็นโปรเจกต์ภาษา Python ที่ใช้โมเดล **Decision Tree** เพื่อจำแนกข้อมูลคลื่นไฟฟ้าสมอง (EEG) ออกเป็นสภาวะทางอารมณ์ ความเครียด หรือพฤติกรรม ครอบคลุมตั้งแต่การโหลดข้อมูล การสร้างกราฟสำรวจข้อมูล (EDA) การเตรียมข้อมูล การฝึกโมเดล การปรับจูนพารามิเตอร์ และการทดสอบ ผลลัพธ์ทั้งหมดจะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ `.png`

### Dataset and Experiment Setup (ชุดข้อมูลและการตั้งค่าการทดลอง)

| รายการ (Setting) | รายละเอียด (Value) |
| --- | --- |
| ชุดข้อมูล (Kaggle Links) | [EEG Dataset (quands)](https://www.kaggle.com/datasets/quands/eeg-dataset) · [EEG Dataset (samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) · [EEG Emotion and Stress Recognition Dataset (freshersstaff)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) |
| ข้อมูลดิบ (Raw data) | `data_/eeg_dataset.csv` (`[จำนวนแถวและคอลัมน์จริง]`) |
| ค่าสูญหาย (Missing values) | `[จำนวนแถว/ค่าที่หายไป]` → ลบแถวที่ไม่มีคลาสเป้าหมาย และเติมค่ามัธยฐาน (median) สำหรับฟีเจอร์ตัวเลข |
| การเตรียมข้อมูล (Preprocessing) | ตรวจหาคอลัมน์เป้าหมายอัตโนมัติ (หรือกำหนดผ่าน `EEG_TARGET_COL`), แปลงตัวแปรหมวดหมู่ และใช้ `LabelEncoder` สำหรับป้ายกำกับคลาส |
| ฟีเจอร์ (Features) | `[จำนวนฟีเจอร์จริง]` ฟีเจอร์เชิงตัวเลขและฟีเจอร์บริบทของข้อมูล EEG |
| คลาสเป้าหมาย (Class label) | `[รายชื่อคลาสจริงจาก result_csv/03_meta.csv เช่น Low / Medium / High หรือ Negative / Neutral / Positive]` |
| ชุดฝึก / ชุดทดสอบ (Train / Test) | 80 / 20 แบบ Stratified, `random_state=42` (`[จำนวนแถว train / test]`) |
| อัลกอริทึม (Algorithm) | `DecisionTreeClassifier`, `random_state=42` |
| โมเดลที่เปรียบเทียบ (Models) | Baseline (พารามิเตอร์เริ่มต้น) และ Tuned (`GridSearchCV`) |
| การปรับจูนพารามิเตอร์ (Tuning) | `GridSearchCV`, 5-fold stratified CV, 256 ชุดพารามิเตอร์, `scoring = accuracy` |
| ตัวชี้วัด (Metrics) | Accuracy, Precision, Recall, F1-score (macro), Confusion matrix |

## Project Structure (โครงสร้างโปรเจกต์)

```text
ML-03/
├── run_proj.py           # รันครบทุกขั้นตอนตั้งแต่ต้นจนจบ
├── load_data.py          # ขั้นตอนที่ 1: โหลดไฟล์จาก data_/ -> result_csv/01_data_summary.csv
├── plot_data.py          # ขั้นตอนที่ 2: กราฟ EDA -> result_plot/02_*.png
├── preprocess.py         # ขั้นตอนที่ 3: ทำความสะอาด + เข้ารหัส + แบ่งข้อมูล -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py      # ขั้นตอนที่ 4: เทรน Baseline Decision Tree -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py          # ขั้นตอนที่ 5: จูนพารามิเตอร์ด้วย GridSearchCV -> result_csv/05_*.csv, model/dt_best.pkl
├── dt_test.py            # ขั้นตอนที่ 6: ทดสอบและเปรียบเทียบโมเดล -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # แพ็กเกจ Python ที่ต้องใช้
├── .gitignore            # กันไฟล์ข้อมูลดิบและแคชไม่ให้ขึ้น GitHub
├── README.md             # เอกสารสรุปโปรเจกต์
├── data_/                # ไฟล์ข้อมูลดิบ: eeg_dataset.csv (ไม่นำขึ้น GitHub)
├── result_csv/           # ไฟล์ผลลัพธ์ .csv ทั้งหมด
├── result_plot/          # ไฟล์รูปกราฟ .png ทั้งหมด
└── model/                # โมเดลที่บันทึกไว้ (.pkl)
```

แต่ละไฟล์สามารถรันแยกเดี่ยวได้ หากไฟล์ใดต้องใช้ผลลัพธ์จากขั้นตอนก่อนหน้า (เช่น ไฟล์ train/test หรือไฟล์โมเดล) ระบบจะสั่งรันขั้นตอนนั้นให้อัตโนมัติ

### Classification Performance (ประสิทธิภาพการจำแนก)

| โมเดล (Model) | Accuracy | Precision | Recall | F1 (macro) | ความลึก (Depth) | จำนวนใบ (Leaves) |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree (Baseline) | `[value]` | `[value]` | `[value]` | `[value]` | `[value]` | `[value]` |
| Decision Tree (Tuned) | **`[value]`** | **`[value]`** | **`[value]`** | **`[value]`** | **`[value]`** | **`[value]`** |

| คลาส (Tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| `[Class 0]` | `[value]` | `[value]` | `[value]` |
| `[Class 1]` | `[value]` | `[value]` | `[value]` |
| `[Class 2]` | `[value]` | `[value]` | `[value]` |

**สรุปผลเปรียบเทียบ:** `[สรุปผลเทียบ Baseline กับ Tuned จาก result_csv/06_compare_models.csv เช่น ความแม่นยำเพิ่มขึ้นกี่ % และขนาดต้นไม้ลดลงกี่เท่าเพื่อช่วยลด overfitting]`

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion matrix of the tuned model"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Feature importance of the tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (Tuned)</b><br/>`[สรุปคลาสที่ทำนายแม่นยำที่สุดและคู่คลาสที่สับสนกัน]`</td>
    <td align="center"><b>Feature importance (Tuned)</b><br/>`[ระบุฟีเจอร์สำคัญอันดับ 1 และ 2 จาก result_csv/05_best_feature_importance.csv]`</td>
  </tr>
</table>

---

### Fine-Tuning Decision Tree Parameters (การปรับจูนพารามิเตอร์)

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลต่อประสิทธิภาพ |
|---|---|---|
| `max_depth` | 4, 6, 8, 10, 12, 15, 20, None | `[สรุปผลความลึกจาก result_csv/05_depth_curve.csv]` |
| `min_samples_leaf` | 1, 5, 10, 20 | `[สรุปผลต่อการลด overfitting]` |
| `min_samples_split` | 2, 10, 20, 50 | `[สรุปผล]` |
| `criterion` | gini, entropy | `[เปรียบเทียบค่า CV accuracy]` |

**พารามิเตอร์ที่ดีที่สุด (Best parameters):** `[คัดลอกจาก result_csv/05_best_params.csv เช่น criterion=..., max_depth=..., min_samples_leaf=..., min_samples_split=... (CV accuracy = ...)]`

**ข้อสรุป (Conclusion):** การจำกัดขนาดของต้นไม้ (`max_depth`) และจำนวนตัวอย่างขั้นต่ำต่อใบ (`min_samples_leaf`) เป็นส่วนสำคัญที่สุดในการปรับจูน เพื่อป้องกันปัญหา overfitting บนข้อมูล EEG และรักษาความสามารถในการจำแนกข้อมูลทดสอบที่ไม่เคยเห็น

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Baseline vs tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy vs max_depth</b><br/>`[ระบุจุดความลึกที่ validation accuracy เริ่มนิ่งหรือลดลง]`</td>
    <td align="center"><b>Baseline vs Tuned</b><br/>การปรับจูนช่วยปรับปรุงตัวชี้วัดบนชุดทดสอบ</td>
  </tr>
</table>

---

## Tech Stack (เครื่องมือที่ใช้)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows (การติดตั้งและใช้งานบน Windows)

รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์หลักของโปรเจกต์

### 1. ตั้งค่าสภาพแวดล้อม (Set Up)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี (Install)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ชุดข้อมูล (Dataset)

ดาวน์โหลดชุดข้อมูล EEG จาก Kaggle ตามลิงก์ด้านล่าง แล้ววางไฟล์ CSV ไว้ในโฟลเดอร์ `data_/`:

* [https://www.kaggle.com/datasets/quands/eeg-dataset](https://www.kaggle.com/datasets/quands/eeg-dataset)
* [https://www.kaggle.com/datasets/samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
* [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

```text
data_/eeg_dataset.csv
```

ไฟล์ข้อมูลดิบไม่ได้ถูกอัปโหลดขึ้นบน GitHub นี้ (ถูกยกเว้นไว้ใน `.gitignore`)

### 4. การรันโปรแกรม (Run)

```powershell
$env:EEG_TARGET_COL="label"
.\.venv\Scripts\python.exe run_proj.py
```

หรือรันแยกทีละขั้นตอน เช่น:

```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe dt_test.py
```

## Summary (สรุปผล)

โมเดล Decision Tree สามารถจำแนกข้อมูลคลื่นไฟฟ้าสมอง (EEG) ออกเป็นสภาวะทางอารมณ์ ความเครียด หรือพฤติกรรมได้ด้วยความแม่นยำ `[value]%` หลังการปรับจูนพารามิเตอร์ `[สรุปคลาสที่จำแนกง่ายและยากที่สุด, ฟีเจอร์ที่สำคัญที่สุด, ข้อจำกัด เช่น สัญญาณรบกวนหรือความแปรปรวนระหว่างบุคคล และแนวทางการพัฒนาต่อยอด เช่น Random Forest หรือ Deep Learning]`

## References (เอกสารอ้างอิง)

[1] Kaggle Dataset: [EEG Dataset (quands)](https://www.kaggle.com/datasets/quands/eeg-dataset)

[2] Kaggle Dataset: [EEG Dataset (samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)

[3] Kaggle Dataset: [EEG Emotion and Stress Recognition Dataset (freshersstaff)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

---

⭐ Research • Teaching • Innovation