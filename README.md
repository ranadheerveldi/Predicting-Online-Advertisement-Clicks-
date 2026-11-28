# INT315 - Cluster Computing | Predicting Online Advertisement Clicks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-4.2.0-orange.svg)](https://spark.apache.org/)
[![PySpark](https://img.shields.io/badge/PySpark-MLlib-red.svg)](https://spark.apache.org/mllib/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42+-brightgreen.svg)](https://streamlit.io/)

An end-to-end, enterprise-grade Big Data Machine Learning classification project built from scratch using **Apache Spark (PySpark MLlib)** and **Streamlit** to predict user click-through behavior on digital advertisements.

---

## 📌 1. Project Overview & Problem Statement

In contemporary digital advertising, millions of advertisement impressions are served every second across web, mobile, and tablet platforms. Predicting whether a user will click on an ad (**Click-Through Rate - CTR Prediction**) is critical for:
- Maximizing Return on Ad Spend (ROAS) for advertisers.
- Optimizing revenue yield for digital publishers.
- Delivering relevant, high-affinity content to users.

Because advertising log datasets exhibit high velocity and massive volume, traditional single-machine tools (such as native Pandas or standalone Scikit-Learn) become bottlenecked by memory constraints and single-threaded execution. This project implements a distributed machine learning pipeline using **Apache Spark (PySpark SQL & MLlib)** running on a cluster environment (`local[*]`) to ingest, clean, feature-engineer, train, and evaluate classification models on ad impressions.

---

## 🎯 2. Objectives

1. **Distributed Data Ingestion:** Ingest raw advertisement impression logs into PySpark DataFrames with automated schema inference.
2. **Data Quality & Preprocessing:** Audit the dataset for missing/null values, quantify duplicate impressions, deduplicate records, and handle categorical nulls.
3. **Feature Engineering Pipeline:** Implement median numeric imputation (`Imputer`), domain segmentation (`age_group`), categorical string indexing (`StringIndexer`), binary one-hot encoding (`OneHotEncoder`), and unified feature vector assembly (`VectorAssembler`).
4. **Distributed ML Modeling:** Train and contrast two foundational classification algorithms:
   - **Logistic Regression** (Linear baseline with L2 regularization)
   - **Random Forest Classifier** (Non-linear ensemble with 50 decision trees)
5. **Comprehensive Model Evaluation:** Evaluate models on an independent 20% test split using Accuracy, Weighted Precision, Weighted Recall, F1-Score, ROC-AUC, and Confusion Matrix.
6. **Model Selection:** Empirically identify the best-performing model based on statistical metrics.
7. **Interactive Dashboard:** Build a high-performance Streamlit application featuring live KPI cards, engagement analytics, confusion matrix heatmaps, test prediction browser, and real-time click inference.

---

## 🗂️ 3. Project Directory Structure

```
Advertisement_Click_Prediction/
│
├── config/
│   ├── __init__.py
│   └── config.py                     # Centralized paths, schemas, and model hyperparameters
│
├── data/
│   └── ad_click_dataset.csv          # Primary 10,000-row advertisement dataset
│
├── models/
│   ├── logistic_regression_pipeline/ # Persisted PySpark Logistic Regression PipelineModel
│   ├── random_forest_pipeline/       # Persisted PySpark Random Forest PipelineModel
│   └── rf_predictor.joblib           # Optimized high-speed inference pipeline
│
├── outputs/
│   ├── actual_vs_predicted.csv       # Actual vs predicted contingency breakdown
│   ├── click_distribution.csv        # Class balance summary
│   ├── click_distribution.png        # Bar chart of impression outcomes
│   ├── clicks_by_category.csv        # CTR aggregated by browsing category
│   ├── clicks_by_category.png        # CTR bar chart by browsing history
│   ├── clicks_by_device.csv          # Interactions by device type
│   ├── clicks_by_device.png          # Grouped bar chart by device
│   ├── clicks_by_position.csv        # Interactions by ad placement position
│   ├── clicks_by_position.png        # Grouped bar chart by placement
│   ├── confusion_matrix.csv          # Confusion matrix counts
│   ├── confusion_matrix_lr.png       # Logistic Regression confusion matrix heatmap
│   ├── confusion_matrix_rf.png       # Random Forest confusion matrix heatmap
│   ├── metrics_comparison.csv        # Comparative evaluation metrics table
│   ├── metrics_comparison.png        # Grouped performance metrics chart
│   ├── model_metadata.json           # Serialized metrics and execution metadata
│   └── test_predictions.csv          # Detailed customer-level test predictions
│
├── src/
│   ├── __init__.py
│   ├── spark_session.py              # PySpark session builder with Windows/Java configuration
│   ├── data_preprocessing.py         # Ingestion, data auditing, deduplication, and cleaning
│   ├── feature_engineering.py        # Imputer, StringIndexer, OneHotEncoder, VectorAssembler
│   ├── model_training.py             # Pipeline assembly and model training routines
│   ├── evaluation.py                 # Evaluators, confusion matrix math, and model comparison
│   └── export_utils.py               # CSV exports, probability extraction, and chart rendering
│
├── dashboard/
│   └── app.py                        # Interactive Streamlit Web Application
│
├── main.py                           # Master pipeline orchestrator (runs end-to-end)
├── requirements.txt                  # Complete Python package dependencies
├── README.md                         # Project documentation and execution instructions
├── PROJECT_REPORT.docx               # Academic project report (Word format)
├── PROJECT_REPORT.pdf                # Academic project report (PDF format)
└── Advertisement_Click_Prediction.zip # Packaged project distribution archive
```

---

## 📊 4. Dataset Description & Profiling

The dataset (`data/ad_click_dataset.csv`) contains digital advertising interaction logs:

| Attribute | Data Type | Description | Handling Strategy |
| :--- | :--- | :--- | :--- |
| **`id`** | Integer | Unique identifier for each impression | Retained for traceability; excluded from features |
| **`full_name`** | String | User display name | Retained for identification; excluded from features |
| **`age`** | Double | Visitor age (Range: 18 - 64, Mean: 40.2) | 47.66% nulls imputed via column median |
| **`gender`** | String | Female, Male, Non-Binary | 46.93% nulls filled with `"Missing"` |
| **`device_type`** | String | Desktop, Mobile, Tablet | 20.00% nulls filled with `"Missing"` |
| **`ad_position`**| String | Top, Bottom, Side | 20.00% nulls filled with `"Missing"` |
| **`browsing_history`** | String | Entertainment, Social Media, Education, Shopping, News | 47.82% nulls filled with `"Missing"` |
| **`time_of_day`** | String | Morning, Afternoon, Evening, Night | 20.00% nulls filled with `"Missing"` |
| **`click`** | Integer (0/1) | **Target Variable:** 1 = Clicked, 0 = Did Not Click | Cast to Double; filtered to `{0.0, 1.0}` |

### Data Quality Findings
- **Raw Impressions:** 10,000 records.
- **Duplicate Impressions:** 2,853 duplicate rows detected and purged using `dropDuplicates()`.
- **Cleaned Dataset:** 7,147 unique impression records.
- **Class Balance (Cleaned):**
  - **Clicked (`click = 1`):** 3,647 records (51.03%)
  - **Non-Clicked (`click = 0`):** 3,500 records (48.97%)
  - **Overall CTR:** **51.03%**

---

## ⚙️ 5. Prerequisites & Environment Setup

### System Requirements
- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** Python 3.10 or higher
- **Java:** Java JDK 8, 11, 17, or 21 (Required for Apache Spark execution)

### Installation
Clone or navigate to the project directory:
```bash
cd Advertisement_Click_Prediction
```

Install all required Python dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 6. Execution Instructions

### A. Run the Complete Machine Learning Pipeline
To execute data ingestion, cleaning, feature engineering, distributed model training, evaluation, chart plotting, and model saving:

```bash
python main.py
```

#### Execution Output Summary
```
============================================================================
  INT315: CLUSTER COMPUTING | PREDICTING ONLINE AD CLICKS
============================================================================

>>> Step 1: Initializing Apache Spark Session in local cluster mode...
    [Spark] Spark Version: 4.2.0 | Master: local[*]
>>> Step 2: Ingesting Advertisement Dataset (10,000 records)...
>>> Step 3: Data Quality Audit (2,853 duplicates removed)...
>>> Step 4: Preprocessing & Null Imputation (7,147 clean rows)...
>>> Step 5: Feature Engineering (Added 'age_group', 9 pipeline stages)...
>>> Step 6: Train/Test Split (5,780 Train / 1,367 Test)...
>>> Step 7: Training Logistic Regression & Random Forest Pipelines...
>>> Step 8: Generating Test Split Predictions...
>>> Step 9: Model Evaluation & Confusion Matrix Computation...
>>> Step 10: Model Comparison & Selection...
    >>> BEST MODEL SELECTED: RANDOM FOREST <<<
>>> Step 11: Exporting Test Predictions, Metrics, and Charts...
>>> Step 12: Saving Trained Models to Disk...
============================================================================
  EXECUTION COMPLETED SUCCESSFULLY!
============================================================================
```

### B. Launch the Interactive Streamlit Dashboard
To start the interactive web application:

```bash
streamlit run dashboard/app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 📈 7. Model Evaluation & Comparison Results

Both classifiers were evaluated on the held-out test split (1,367 records):

| Metric | Logistic Regression | Random Forest Classifier | Performance Winner |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 58.23% (0.5823) | **60.64% (0.6064)** | 🏆 **Random Forest (+2.41%)** |
| **Weighted Precision** | 58.18% (0.5818) | **60.59% (0.6059)** | 🏆 **Random Forest (+2.41%)** |
| **Weighted Recall** | 58.23% (0.5823) | **60.64% (0.6064)** | 🏆 **Random Forest (+2.41%)** |
| **Weighted F1-Score** | 58.19% (0.5819) | **60.55% (0.6055)** | 🏆 **Random Forest (+2.36%)** |
| **ROC-AUC** | 59.88% (0.5988) | **62.62% (0.6262)** | 🏆 **Random Forest (+2.74%)** |

### Confusion Matrix Breakdown (Test Split: 1,367 records)
- **Random Forest (Best Model):**
  - True Positives (TP - Clicked correctly predicted): **464**
  - False Positives (FP - Non-clicked predicted as click): **292**
  - False Negatives (FN - Clicked predicted as non-click): **246**
  - True Negatives (TN - Non-clicked correctly predicted): **365**

---

## 🖥️ 8. Interactive Dashboard Features

The Streamlit dashboard (`dashboard/app.py`) provides:
1. **Executive KPI Header:** Displays total raw impressions, unique deduplicated logs, total clicks, total non-clicks, and baseline CTR.
2. **Engagement Breakdown:** Interactive Plotly charts analyzing ad clicks across Device Types (Desktop, Mobile, Tablet) and Ad Placements (Top, Bottom, Side).
3. **Browsing Category Analysis:** CTR variations across categories (Entertainment, Social Media, Education, Shopping, News).
4. **Model Performance & Confusion Matrix:** Side-by-side metric tables, comparison bar charts, and high-resolution heatmaps.
5. **Customer-Level Prediction Explorer:** Searchable, filterable table of test predictions with probability scores and CSV export.
6. **Live Real-Time Prediction Engine:** Allows advertisers to input user demographics and placement parameters to calculate instant click probability with an interactive gauge meter and placement recommendations.

---

## 🎓 9. Academic Project Reference

- **Course:** INT315 - Cluster Computing
- **Assignment:** Academic Task-1
- **Institution:** Lovely Professional University (LPU), Punjab, India
- **Department:** Department of Computer Science and Engineering
- **Faculty Guide:** Mrs. Priyanka
- **Student Details:**    Ranadheer Veldi | Reg No: 12312214 | Roll No: 52 | Section: K2P23EZ
