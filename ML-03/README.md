# ML-03-Classification (การจำแนกสัญญาณคลื่นไฟฟ้าสมอง EEG)

โปรเจกต์ Python สำหรับจำแนกข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG) เพื่อวิเคราะห์พฤติกรรมและสภาวะทางอารมณ์/ความเครียดด้วยโมเดล **Decision Tree** ครอบคลุมตั้งแต่การโหลดข้อมูล สำรวจข้อมูล (EDA) เตรียมข้อมูล เทรนโมเดลพื้นฐาน (Baseline) ปรับจูนพารามิเตอร์ด้วย `GridSearchCV` ทดสอบบนชุดทดสอบ และบันทึกผลเป็นไฟล์ `.csv` พร้อมกราฟ `.png`

## ชุดข้อมูลและการตั้งค่าการทดลอง

| รายการ | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูลอ้างอิง | [quands/eeg-dataset](https://www.kaggle.com/datasets/quands/eeg-dataset) · [samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) · [freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) |
| ชุดข้อมูลที่เลือกใช้ | `[ระบุไฟล์ใน data_/ เช่น eeg_dataset.csv]` |
| ข้อมูลดิบ | `[จำนวนแถว / เซกเมนต์ / จำนวนคอลัมน์]` |
| ค่าสูญหาย | `[จำนวน/สัดส่วนค่าว่าง และวิธีจัดการ เช่น drop/median impute]` |
| การเตรียมข้อมูล | ตรวจคอลัมน์เป้าหมายอัตโนมัติ (หรือผ่าน `EEG_TARGET_COL`), แปลงฟีเจอร์/หมวดหมู่, `LabelEncoder` |
| ฟีเจอร์ที่ใช้ | `[จำนวนฟีเจอร์หลังคัดเลือก]` |
| การแบ่งข้อมูล | 80 / 20 แบบ Stratified (`random_state=42`) |
| อัลกอริทึม | `DecisionTreeClassifier`, `random_state=42` |
| โมเดลที่เทียบ | Baseline (ค่าเริ่มต้น) และ Tuned (`GridSearchCV`, 5-fold stratified CV) |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1-score (macro), Confusion Matrix |

## โครงสร้างโปรเจกต์

```text
ML-03/
├── run_proj.py           # รันครบทุกขั้นตอนตั้งแต่ต้นจนจบ
├── load_data.py          # ขั้นตอนที่ 1: โหลดข้อมูลจาก data_/ -> result_csv/01_data_summary.csv
├── plot_data.py          # ขั้นตอนที่ 2: กราฟ EDA -> result_plot/02_*.png
├── preprocess.py         # ขั้นตอนที่ 3: ทำความสะอาด + แบ่ง train/test -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py      # ขั้นตอนที่ 4: เทรน Baseline Decision Tree -> model/dt_base.pkl, result_csv/04_*.csv
├── fine_tune.py          # ขั้นตอนที่ 5: จูนพารามิเตอร์ GridSearchCV -> model/dt_best.pkl, result_csv/05_*.csv
├── dt_test.py            # ขั้นตอนที่ 6: ทดสอบและเทียบโมเดล -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # รายการไลบรารี Python
├── .gitignore            # กันไฟล์ข้อมูลดิบ/แคชไม่ให้ขึ้น GitHub
├── README.md             # เอกสารสรุปโปรเจกต์
├── data_/                # วางไฟล์ชุดข้อมูล EEG (ไม่นำขึ้น GitHub)
├── result_csv/           # ไฟล์ผลลัพธ์ .csv
├── result_plot/          # รูปกราฟ .png
└── model/                # โมเดลที่บันทึกไว้ (.pkl)
