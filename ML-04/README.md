# ML-04-KNN

Food Delivery Classification เป็นโปรเจกต์ภาษา Python ที่ใช้ **K-Nearest Neighbors (KNN)** สำหรับจำแนกระดับเวลาและระยะทางการจัดส่งอาหาร โดยเปรียบเทียบ 4 การทดลอง ได้แก่ เวลาจัดส่ง 2 กลุ่ม (Median), เวลาจัดส่ง 3 กลุ่ม (Quantiles), เวลาจัดส่ง 3 กลุ่ม (Fixed Cuts ที่ 20 และ 35 นาที) และระยะทางจัดส่ง 3 กลุ่ม (Quantiles) ครอบคลุมการโหลดข้อมูล การแสดงกราฟ การคำนวณระยะทาง Haversine การเตรียมข้อมูล การฝึกโมเดล การจูนพารามิเตอร์ และการทดสอบ โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ

### ภาพรวมชุดข้อมูลและการตั้งค่าการทดลอง

| การตั้งค่า | รายละเอียด |
| --- | --- |
| ดาวน์โหลดชุดข้อมูล | [Food Delivery Dataset บน Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) |
| ไฟล์นำเข้า | `_data/train.csv` คั่นด้วยจุลภาค มีพิกัดต้นทาง–ปลายทางและข้อมูลบริบทการจัดส่ง |
| ค่าสูญหาย | อ่าน `NaN`, `nan`, ช่องว่าง, `?` และ `None` เป็นค่าสูญหาย พร้อมตัดแถวที่ขาดค่าเป้าหมายหรือพิกัดไม่ถูกต้อง |
| การเตรียมข้อมูล | ทำความสะอาดข้อความหมวดหมู่ ลบแถวซ้ำ และคำนวณ `distance_km` ด้วยสูตร Haversine |
| การจัดการค่าสูญหายในฟีเจอร์ | ฟีเจอร์ตัวเลขใช้ค่ามัธยฐานจากชุดฝึก ส่วนฟีเจอร์หมวดหมู่ใช้ค่าที่พบบ่อยที่สุดจากชุดฝึก |
| คุณลักษณะ | 12 ตัวแปร: `distance_km`, `Restaurant_latitude`, `Restaurant_longitude`, `Delivery_location_latitude`, `Delivery_location_longitude`, `Vehicle_condition`, `multiple_deliveries`, `Weatherconditions`, `Road_traffic_density`, `Type_of_vehicle`, `Festival`, `City` |
| ป้ายกำกับ | เวลาจัดส่งแบบมัธยฐาน 2 กลุ่ม, ควอนไทล์ 3 กลุ่ม, เกณฑ์คงที่ 3 กลุ่ม (20 / 35 นาที) และระยะทางควอนไทล์ 3 กลุ่ม |
| แบ่งข้อมูล Train / Validation / Test | แบ่งตามลำดับเวลา 60 / 20 / 20 (เรียงตาม `Order_Date` หากมี) ไม่มีการสับข้อมูล |
| การปรับมาตราส่วนและเข้ารหัส | `StandardScaler` สำหรับฟีเจอร์ตัวเลข และ `OneHotEncoder(handle_unknown="ignore")` สำหรับฟีเจอร์หมวดหมู่ โดย fit เฉพาะชุดฝึก |
| อัลกอริทึม | `KNeighborsClassifier`, ระยะทาง Euclidean, โหวตแบบถ่วงน้ำหนักเท่ากัน (`uniform`) |
| โมเดลฐาน (Baseline) | `DummyClassifier` ทำนายคลาสที่พบบ่อยที่สุดในชุดฝึก |
| การจูนพารามิเตอร์ | `K = 3, 5, 7, 11, 15, 21` รวม 24 รูปแบบใน 4 การทดลอง คัดเลือกจาก validation macro F1 |
| ตัวชี้วัดประเมินผล | Accuracy, macro precision, macro recall, macro F1, weighted F1, รายงานรายคลาส และ confusion matrix |

ชุดข้อมูลนี้สร้างป้ายกำกับระดับเวลาและระยะทางเพื่อศึกษาแพทเทิร์นการจำแนกบนข้อมูลที่สังเกตได้ ไม่ใช่การวางเส้นทางแบบเรียลไทม์

## โครงสร้างโปรเจกต์

```text
ML-04/
|-- _code/
|   |-- main.py                ## ประสานงานทุกขั้นตอนการทดลอง
|   |-- prepare_data.py        ## อ่าน ทำความสะอาด คำนวณระยะทาง Haversine และแบ่งข้อมูล
|   |-- train_knn.py           ## สร้างป้ายกำกับ เลือก K และประเมินผล
|   `-- plot_results.py        ## สร้างกราฟผลลัพธ์และแผนภาพขั้นตอนการทำงาน
|-- _data/
|   `-- train.csv              ## ข้อมูลดิบในเครื่อง ถูกละเว้นโดย Git
|-- _evaluation/               ## ตารางเมตริก ผลจูน K เกณฑ์แบ่งคลาส และรายงานตรวจสอบ
|-- _plot_result/              ## ไฟล์รูปภาพ PNG ที่สร้างขึ้น
|-- _result/                   ## ข้อมูลที่เตรียมแล้วและผลการทำนายชุดทดสอบ
|-- requirements.txt           ## รายการแพ็กเกจ Python
|-- .gitignore                 ## ละเว้นข้อมูลดิบ __pycache__ และสภาพแวดล้อมโลคัล
`-- README.md
```

รัน `py _code\main.py` เพื่อทำงานครบทุกขั้นตอน ไฟล์ใน `_code` เป็นฟังก์ชันที่ถูกเรียกจากโปรแกรมหลัก ไม่ใช่คำสั่งแยกขั้น คอมเมนต์ภาษาอังกฤษในโค้ดขึ้นต้นด้วย `##` และโปรเจกต์ไม่ได้บันทึกไฟล์โมเดลที่ฝึกเสร็จแล้ว

### ประสิทธิภาพการจำแนกประเภท

คะแนนทั้งหมดประเมินบนชุดทดสอบ 9,119 รายการ ตารางและไฟล์ CSV ใช้ช่วง `0–1` ส่วนกราฟแสดงเป็นร้อยละ `0–100%`

| การทดลอง KNN | K ที่เลือก | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `time_binary_median` | 15 | 0.7315 | — | — | 0.7315 | 0.4991 | 0.3329 |
| `time_three_quantiles` | 21 | 0.5955 | 0.5920 | 0.5945 | 0.5923 | 0.3648 | 0.1782 |
| `time_fixed_cuts` | 5 | 0.6446 | — | — | 0.6214 | 0.5289 | 0.2306 |
| `distance_three_quantiles` | 3 | 0.5812 | — | — | 0.5825 | 0.3650 | 0.1782 |

ทุกโมเดล KNN ทำได้ดีกว่า baseline ของตัวเอง แต่ละการทดลองนิยามโจทย์ต่างกัน จึงไม่ได้ใช้เปรียบเทียบว่าจำนวนคลาสใดดีที่สุดในทุกกรณี

| รายคลาส: `time_three_quantiles` KNN | Precision | Recall | F1 | จำนวนทดสอบ |
| --- | ---: | ---: | ---: | ---: |
| Fast | 0.5953 | 0.6637 | 0.6276 | 2,819 |
| Moderate | 0.4931 | 0.4692 | 0.4809 | 2,973 |
| Slow | 0.6876 | 0.6504 | 0.6685 | 3,327 |

โมเดล 3 กลุ่มควอนไทล์ได้ความแม่นยำ 59.55% ที่ `K = 21` (macro F1 = 0.5923, weighted F1 = 0.5947) โดยคลาส `Moderate` ยากที่สุด (`F1 = 0.4809`) ส่วน `Slow` ได้คะแนนสูงสุด (`F1 = 0.6685`)

<table>
  <tr>
    <td align="center">
      <img src="_plot_result/confusion_matrices.png" alt="Test confusion matrices for all four KNN experiments">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Test Confusion Matrices (%)</b><br/>
      ปรับสัดส่วนแต่ละแถวของคลาสจริงเป็น 100% ด้วยสเกลสี 0–100%
    </td>
  </tr>
</table>

### การจูนพารามิเตอร์ KNN

KNN เก็บตัวอย่างในชุดฝึกและทำนายจากเสียงข้างมากของเพื่อนบ้านใกล้สุด `K` จุด การคำนวณระยะทางตัวเลขทำหลังปรับมาตราส่วนเพื่อไม่ให้ฟีเจอร์ที่มีหน่วยใหญ่ครอบงำ `K` น้อยตามความแปรผันเฉพาะพื้นที่ ส่วน `K` มากให้ขอบเขตการตัดสินใจเรียบขึ้น

| พารามิเตอร์ | ค่าที่ทดสอบหรือใช้ | หน้าที่ |
| --- | --- | --- |
| `n_neighbors` | 3, 5, 7, 11, 15, 21 | จูนแยกตามแต่ละชุดป้ายกำกับ |
| `weights` | `uniform` (คงที่) | เพื่อนบ้านแต่ละจุดมี 1 คะแนนเสียงเท่ากัน |
| `metric` | `euclidean` (คงที่) | ระยะทางระหว่างเวกเตอร์คุณลักษณะที่ปรับแล้ว |
| Imputation | ค่ามัธยฐาน / ค่าที่พบบ่อยสุดของชุดฝึก | เติมค่าสูญหายที่เหลือของตัวเลขและหมวดหมู่ |
| Scaling | `StandardScaler` (คงที่) | ใช้ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานจากชุดฝึก |
| Encoding | `OneHotEncoder` (คงที่) | จัดการฟีเจอร์หมวดหมู่ด้วย `handle_unknown="ignore"` |
| เกณฑ์คัดเลือก | Validation macro F1 | ถ่วงน้ำหนักทุกคลาสเท่ากัน |

| K | `time_binary_median` | `time_three_quantiles` | `time_fixed_cuts` | `distance_three_quantiles` |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.6991 | 0.5466 | 0.6165 | **0.5727** |
| 5 | 0.7111 | 0.5702 | **0.6277** | 0.5373 |
| 7 | 0.7197 | 0.5793 | 0.6265 | 0.5193 |
| 11 | 0.7283 | 0.5830 | 0.6241 | 0.5051 |
| 15 | **0.7346** | 0.5867 | 0.6175 | 0.4969 |
| 21 | 0.7329 | **0.5921** | 0.6168 | 0.5055 |

ตารางรายงาน validation macro F1 บนสเกล `0–1` ส่วนกราฟเปรียบเทียบค่า K แสดงคะแนนเดียวกันเป็นร้อยละบนแกน `0–100%` โดยเลือก `K = 15` สำหรับเวลา 2 กลุ่ม `K = 21` สำหรับเวลา 3 กลุ่มควอนไทล์ `K = 5` สำหรับเกณฑ์คงที่ และ `K = 3` สำหรับระยะทาง 3 กลุ่มควอนไทล์

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/k_comparison.png" alt="Validation macro F1 versus K"></td>
    <td align="center" width="50%"><img src="_plot_result/experiment_comparison.png" alt="Test macro F1 of KNN and its baseline"></td>
  </tr>
  <tr>
    <td align="center"><b>K selection</b><br/>เลือก K จากข้อมูล validation ของแต่ละการทดลอง</td>
    <td align="center"><b>KNN and baseline</b><br/>KNN ยกระดับ test macro F1 เหนือ majority baseline ในทุกการทดลอง</td>
  </tr>
</table>

## เทคโนโลยีที่ใช้

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งและการใช้งานบน Windows

### 1. เตรียมสภาพแวดล้อม

```powershell
py --version
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ชุดข้อมูล

ดาวน์โหลด [Food Delivery Dataset จาก Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) แตกไฟล์แล้ววางไฟล์ CSV ไว้ที่:

```text
_data/train.csv
```

### 4. รันโปรแกรม

```powershell
.\.venv\Scripts\python.exe _code\main.py
```

หากสภาพแวดล้อมปัจจุบันมีแพ็กเกจครบแล้ว:

```powershell
py _code\main.py
```

จุดเริ่มต้นจะเตรียมข้อมูล รันครบทั้ง 4 การทดลอง และเขียนผลลัพธ์ทั้งหมด โฟลเดอร์ผลลัพธ์ถูกสร้างอัตโนมัติ การรันซ้ำจะเขียนทับไฟล์เดิม และกราฟถูกบันทึกโดยไม่เปิดหน้าต่างโต้ตอบ

## สรุปผลการทดลอง

KNN จำแนกเวลาจัดส่งอาหารแบบ 2 กลุ่มตามค่ามัธยฐาน (`time_binary_median`) ได้ความแม่นยำ 73.15% และ macro F1 = 0.7315 ที่ `K = 15` การแบ่งด้วยเกณฑ์คงที่ (`time_fixed_cuts`) ได้ 64.46% (macro F1 = 0.6214) ที่ `K = 5` เวลา 3 กลุ่มควอนไทล์ (`time_three_quantiles`) ได้ 59.55% (macro F1 = 0.5923) ที่ `K = 21` และระยะทาง 3 กลุ่มควอนไทล์ (`distance_three_quantiles`) ได้ 58.12% (macro F1 = 0.5825) ที่ `K = 3` ทุกโมเดลที่เลือกชนะ majority baseline ของตัวเอง แสดงให้เห็นว่าขอบเขตคลาส การปรับมาตราส่วนฟีเจอร์ และขนาดเพื่อนบ้าน `K` ส่งผลโดยตรงต่อประสิทธิภาพการจำแนก

## เอกสารอ้างอิง

[1] Gaurav Malik. [Food Delivery Dataset](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset). หน้าดาวน์โหลดชุดข้อมูลบน Kaggle ที่ใช้ในโปรเจกต์นี้

[2] [สรุปการทดลอง](_evaluation/experiment_summary.csv), [ผลการเลือก K](_evaluation/k_comparison.csv) และ [รายงาน 3 กลุ่มควอนไทล์](_evaluation/time_three_quantiles_report.csv). ผลลัพธ์ในเครื่องที่สร้างจาก `py _code\main.py`

---

Research | Teaching | Innovation
