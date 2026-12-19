# 🏭 AdaBoost Tile Defect Classifier

### Machine Learning-Based Ceramic Tile Quality Inspection System

## 📌 Project Overview

The **AdaBoost Tile Defect Classifier** is a Machine Learning project developed to identify defective ceramic tiles during the manufacturing process.

In ceramic factories, quality inspection is important because defective tiles can lead to product wastage, financial losses, and customer dissatisfaction.

This project uses the **AdaBoost (Adaptive Boosting) Classification Algorithm** to classify ceramic tiles into two categories:

- **PASS (0):** Tile meets the required quality standards.
- **DEFECT (1):** Tile contains one or more quality issues.

The model analyzes different tile properties and predicts whether a tile is acceptable or defective.

## 🎯 Project Objectives

- Automate ceramic tile quality inspection.
- Detect defective tiles using Machine Learning.
- Reduce manual inspection efforts.
- Improve manufacturing quality control.
- Build an interactive application for defect prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data Visualization |
| Seaborn | Exploratory Data Analysis |
| Streamlit | Web Application |
| Jupyter Notebook | Model Development |

## 🤖 Machine Learning Algorithm

**AdaBoost (Adaptive Boosting)**

AdaBoost is an Ensemble Machine Learning algorithm that combines multiple weak learners to create a stronger predictive model.

It works by training models sequentially, giving more attention to incorrectly classified samples in subsequent iterations.

### Why AdaBoost?

- Improves classification performance.
- Combines multiple weak learners.
- Focuses on previously misclassified samples.
- Suitable for binary classification problems.

## 📊 Dataset Information

The project uses a synthetic ceramic tile dataset.

- **Total Records:** 830
- **Production Records:** 800
- **Calibration Records:** 30
- **PASS Samples:** 520
- **DEFECT Samples:** 280

### Input Features

The model uses four important features:

| Feature | Description |
|---|---|
| Surface Roughness | Measures the roughness of the tile surface. |
| Colour Deviation | Measures colour differences from the standard tile colour. |
| Edge Chip Count | Number of chipped or damaged edges. |
| Kiln Temperature | Temperature recorded during the tile firing process. |

### Target Variable

- `0` – PASS
- `1` – DEFECT

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset and identify patterns before model training.

The analysis includes:

- Dataset inspection.
- Missing value analysis.
- Statistical summary.
- Feature distribution analysis.
- Correlation analysis.
- PASS vs DEFECT class distribution.

## ⚙️ Project Workflow

1. Dataset Collection and Preparation.
2. Data Cleaning and Preprocessing.
3. Exploratory Data Analysis.
4. Feature Selection.
5. Train-Test Split.
6. AdaBoost Model Training.
7. Model Evaluation.
8. Streamlit Application Development.
9. Defect Prediction.

## 🧠 Model Evaluation

The trained model can be evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

These metrics help evaluate how effectively the model identifies defective and acceptable tiles.

## 📁 Project Structure

```text
AdaBoost-Tile-Defect-Classifier/
│
├── app.py
├── ceramic_tiles.csv
├── model_training.ipynb
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── dashboard.png
    ├── eda.png
    └── prediction.png
```

*Update filenames according to your actual repository.*

## 🚀 Installation and Execution

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project

```bash
cd AdaBoost-Tile-Defect-Classifier
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💻 Application Features

- Interactive Streamlit dashboard.
- Input ceramic tile parameters.
- AI-based quality prediction.
- PASS or DEFECT classification.
- Easy-to-understand prediction interface.

## 🔮 Future Scope

- Integration with real-time factory sensors.
- Use of real-world ceramic manufacturing datasets.
- Integration with automated inspection cameras.
- Comparison with Random Forest and XGBoost.
- Deployment on cloud platforms.
- Real-time factory quality monitoring.

## 👨‍💻 Developer

**Ashutosh Mishra**

B.Tech – Computer Science and Engineering  
ITM Skills University

## 📄 Disclaimer

This project is developed for educational and academic purposes. The dataset is synthetic and model predictions should not be treated as a replacement for industrial quality-control validation.

---

⭐ If you find this project useful, don't forget to star the repository!
