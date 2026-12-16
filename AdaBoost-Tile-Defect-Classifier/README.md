# AdaBoost Tile Defect Classifier for a Ceramic Factory

**Case Study No.:** 171  
**Subject:** Machine Learning Fundamentals  
**Module:** VIII – Dimensionality Reduction & Ensembles (CO5)  
**Institution:** ITM Skills University  

## Overview
This project detects defective ceramic tiles on a production line using four sensor readings before packing:
1. `surface_roughness` (Ra, µm)
2. `colour_deviation` (ΔE)
3. `edge_chip_count` (count)
4. `kiln_temperature` (°C)

The classifier uses **AdaBoost (`AdaBoostClassifier`)** with decision stumps (`max_depth=1`) to classify each tile as **PASS** (`0`) or **DEFECT** (`1`).

## Project Structure
```text
AdaBoost-Tile-Defect-Classifier/
├── data/
│   └── ceramic_tiles.csv
├── models/
│   └── adaboost_model.pkl
├── notebooks/
│   └── tile_defect_classifier.ipynb
├── screenshots/
│   ├── pass_prediction.png
│   ├── defect_prediction.png
│   └── error_curve.png
├── app.py
├── requirements.txt
└── README.md
```

## How to Run on macOS Terminal

1. **Navigate to the project directory:**
   ```bash
   cd "/Users/ashutoshmishra/Desktop/Machine learning  main project/AdaBoost-Tile-Defect-Classifier"
   ```

2. **Install dependencies:**
   ```bash
   python3 -m pip install -r requirements.txt
   ```

3. **Run the Jupyter Notebook (optional, to regenerate the model):**
   ```bash
   python3 -m jupyter nbconvert --to notebook --execute --inplace notebooks/tile_defect_classifier.ipynb
   ```

4. **Launch the Streamlit App:**
   ```bash
   python3 -m streamlit run app.py
   ```
   Then open `http://localhost:8501` in your browser.
