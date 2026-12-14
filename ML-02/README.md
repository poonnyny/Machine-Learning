# ML-02-Clustering

โปรเจกต์จัดกลุ่มข้อมูลสัญญาณคลื่นสมอง (EEG Clustering) ด้วยอัลกอริทึม **K-Means** เพื่อแบ่งกลุ่มข้อมูลสัญญาณ EEG ตามลักษณะทางสถิติและสภาวะทางสมอง ครอบคลุมตั้งแต่การโหลดข้อมูล การเตรียมข้อมูลและสร้างฟีเจอร์ การจัดกลุ่มด้วย K-Means การลดมิติด้วย PCA การประเมินผลเทียบกับป้ายกำกับ และการจัดทำกราฟแสดงผล โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv` และรูปภาพ `.png`

## การตั้งค่าข้อมูลและการทดลอง (Dataset and Experiment Setup)

| หัวข้อ | รายละเอียด |
| --- | --- |
| ชุดข้อมูล (Dataset) | `EEG-Dataset/eeg_dataset.csv` |
| ขนาดข้อมูล | 2,000 แถว × 12 คอลัมน์ |
| คอลัมน์ข้อมูล | ข้อมูลบริบท (`subject_id`, `session_id`, `age`, `gender`, `time_of_day`), สถิติสัญญาณ EEG (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) และป้ายกำกับระดับ `0, 1, 2` (`stress`, `valence`, `arousal`) |
| การกระจายป้ายกำกับ | `stress`: 0 (645), 1 (656), 2 (699) · `valence`: 0 (648), 1 (664), 2 (688) · `arousal`: 0 (664), 1 (654), 2 (682) |
| ฟีเจอร์ที่ใช้ | 6 ฟีเจอร์: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`, `eeg_ptp` (`eeg_max - eeg_min`) และ `eeg_abs_skew_proxy` (`(eeg_max + eeg_min) / (abs(eeg_min) + 1e-9)`) |
| การปรับมาตราส่วน | `StandardScaler` (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1) |
| อัลกอริทึม | K-Means (`n_init=10`, `random_state=42`) |
| โมเดลที่ทดสอบ | `k = 4` และ `k = 2` |
| การเลือกจำนวนกลุ่ม (`k`) | Elbow method (Inertia) ร่วมกับ Silhouette score ที่ช่วง `k = 2–10` |
| การแสดงผลภาพ | ลดมิติด้วย PCA เป็น 2 มิติ (`PC1` + `PC2` อธิบายความแปรปรวนรวมกันได้ **68.26%**) |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02/
├── README.md               # เอกสารสรุปภาพรวม วิธีรัน และผลการทดลอง
├── figures/                # โฟลเดอร์เก็บกราฟผลลัพธ์ (.png)
│   ├── elbow_silhouette.png
│   ├── pca_k2.png
│   ├── pca_k4.png
│   └── pca_k5.png
└── results/                # โฟลเดอร์เก็บสคริปต์และไฟล์ผลลัพธ์ (.csv)
    ├── load_data.py        # ขั้นตอนที่ 1: โหลด eeg_dataset.csv -> บันทึกข้อมูลดิบ
    ├── preprocess.py       # ขั้นตอนที่ 2: ตรวจสอบ/เติมค่าว่าง และสร้าง 6 ฟีเจอร์
    ├── k_mean.py           # ขั้นตอนที่ 3: ปรับสเกล + Elbow/Silhouette (k=2..10) + K-Means + PCA
    ├── evaluation.py       # ขั้นตอนที่ 4: คำนวณ ARI, NMI, Mapped Accuracy, Precision, Recall, F1
    ├── plot_result.py      # ขั้นตอนที่ 5: สร้างกราฟลงโฟลเดอร์ figures/
    └── run_all.py          # รันทุกขั้นตอนเรียงตามลำดับตั้งแต่ต้นจนจบ
```

## ผลการทดลองการจัดกลุ่ม (Clustering Performance)

### ผลทดสอบ Elbow และ Silhouette (`k = 2` ถึง `10`)

| จำนวนกลุ่ม (`k`) | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 9312.73 | 0.2393 |
| 3 | 7389.82 | 0.2299 |
| 4 | 6610.68 | 0.1807 |
| 5 | 6012.28 | 0.1779 |
| 6 | 5523.25 | 0.1806 |
| 7 | 5151.45 | 0.1777 |
| 8 | 4857.82 | 0.1799 |
| 9 | 4571.46 | 0.1832 |
| 10 | 4341.95 | 0.1846 |

### ขนาดของคลัสเตอร์และจุดศูนย์กลาง (`k = 4`)
* **จำนวนสมาชิกต่อกลุ่ม (`k = 4`):** กลุ่ม 0 (`599`), กลุ่ม 1 (`557`), กลุ่ม 2 (`402`), กลุ่ม 3 (`442`)
* **จำนวนสมาชิกต่อกลุ่ม (`k = 2`):** กลุ่ม 0 (`1,289`), กลุ่ม 1 (`711`)

| กลุ่ม (`k = 4`) | `eeg_mean` | `eeg_std` | `eeg_max` | `eeg_min` | `eeg_ptp` | `eeg_abs_skew_proxy` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.2466 | 19.9275 | 69.5025 | -67.6853 | 137.1878 | 0.0302 |
| 1 | -0.2810 | 19.9487 | 67.8438 | -70.5901 | 138.4339 | -0.0359 |
| 2 | 0.0069 | 20.0489 | 81.7881 | -69.8789 | 151.6670 | 0.1750 |
| 3 | -0.0220 | 20.0724 | 71.6484 | -80.6985 | 152.3469 | -0.1092 |

### ผลการประเมินเทียบกับป้ายกำกับ (`stress`, `valence`, `arousal`)

| คลัสเตอร์ | ป้ายกำกับ | ARI | NMI | Mapped Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cluster_k4` | `stress` | 0.0006 | 0.0018 | 0.3620 | 0.2413 | 0.3562 | 0.2877 |
| `cluster_k4` | `valence` | -0.0007 | 0.0005 | 0.3505 | 0.2328 | 0.3430 | 0.2643 |
| `cluster_k4` | `arousal` | 0.0006 | 0.0017 | 0.3610 | 0.3620 | 0.3614 | 0.3585 |
| `cluster_k2` | `stress` | 0.0004 | 0.0011 | 0.3495 | 0.1165 | 0.3333 | 0.1727 |
| `cluster_k2` | `valence` | 0.0000 | 0.0006 | 0.3475 | 0.2327 | 0.3445 | 0.2713 |
| `cluster_k2` | `arousal` | 0.0014 | 0.0021 | 0.3525 | 0.2368 | 0.3573 | 0.2786 |

**สรุปผลการจัดกลุ่ม:** ค่า Silhouette สูงสุดอยู่ที่ `k = 2` (`0.2393`) ขณะที่ค่า `ARI` และ `NMI` อยู่ใกล้ `0.0` แสดงว่าการจัดกลุ่มแบบ Unsupervised ด้วยฟีเจอร์สถิติพื้นฐาน 6 ตัวของสัญญาณ EEG ยังมีการกระจายตัวปะปนกันในหลายระดับของ `stress`, `valence` และ `arousal` จึงยังไม่แยกคลาสเป้าหมายออกจากกันได้ชัดเจน การเพิ่มฟีเจอร์เชิงความถี่หรือโดเมนเวลาที่ละเอียดขึ้นอาจช่วยให้แยกกลุ่มได้ชัดเจนยิ่งขึ้น

## กราฟการกระจายตัวด้วย PCA (PCA Visualization)

* `figures/elbow_silhouette.png` — แสดงการเปลี่ยนแปลงของค่า Inertia และ Silhouette Score ตามจำนวนกลุ่ม `k = 2..10`
* `figures/pca_k2.png` และ `figures/pca_k4.png` — แสดงการกระจายตัวของคลัสเตอร์บนแกน `PC1` และ `PC2` (อธิบายความแปรปรวนรวมกัน `68.26%`) ซึ่งคลัสเตอร์มีความต่อเนื่องและคาบเกี่ยวกันบางส่วน

## เครื่องมือและไลบรารีที่ใช้ (Tech Stack)

Python · NumPy · pandas · scikit-learn · Matplotlib

## วิธีติดตั้งและรันบน Windows

เปิด PowerShell ในโฟลเดอร์โปรเจกต์แล้วรันคำสั่งตามลำดับ:

1. **ตรวจสอบ Python และสร้าง Virtual Environment**
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **ติดตั้งไลบรารีที่จำเป็น**
```powershell
pip install numpy pandas scikit-learn matplotlib
```

3. **เตรียมชุดข้อมูล**
วางไฟล์ข้อมูล `eeg_dataset.csv` ไว้ในโฟลเดอร์ `EEG-Dataset/eeg_dataset.csv`

4. **รัน Pipeline ทั้งหมด**
```powershell
python run_all.py
```

## สรุปภาพรวม (Summary)

K-Means สามารถแบ่งข้อมูลสัญญาณ EEG ทั้ง 2,000 แถวออกเป็นกลุ่มตามความคล้ายคลึงของค่าสถิติและช่วงสัญญาณได้ โดยให้ค่า Silhouette สูงสุดที่ `k = 2` (`0.2393`) และอธิบายความแปรปรวนบนระนาบ PCA 2 มิติได้ `68.26%` อย่างไรก็ตาม เมื่อเทียบกับป้ายกำกับ `stress`, `valence` และ `arousal` ค่า `ARI` และ `NMI` ยังต่ำมาก แสดงให้เห็นว่าการใช้ฟีเจอร์สรุปพื้นฐานเพียงอย่างเดียวยังไม่เพียงพอต่อการแยกสภาวะอารมณ์หรือความเครียดแบบ Unsupervised ได้อย่างชัดเจน จึงควรพัฒนาฟีเจอร์เพิ่มเติมในขั้นถัดไป

## เอกสารอ้างอิง (References)

[1] Kamakshi, K., & Rengaraj, A. (2024). Early detection of stress and anxiety based seizures in position data augmented EEG signal using hybrid deep learning algorithms. *IEEE Access*, 12, pp. 35351–35365.

[2] Priya Dharsini, T., Yengkhom, E., Maitra, T., Majumdar, S., & Mythili, A. (2026). A multi-stage comparative evaluation of classical machine learning, boosting models and unsupervised clustering for EEG-based seizure analysis. In *2026 Twelfth International Conference on Bio Signals, Images, and Instrumentation (ICBSII)*, pp. 1–6.

[3] Mesforoosh-M., A., Binafar, Y., & Akbarzadeh-T., M.-R. (2026). Interpretable K-means-based TSK fuzzy classification of EEG signals for seizure detection. In *2026 34th International Conference on Electrical Engineering (ICEE)*, pp. 1374–1378.
