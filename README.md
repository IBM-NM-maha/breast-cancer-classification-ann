# Breast Cancer Classification Using Artificial Neural Network (ANN)

## Project Overview
This project uses an Artificial Neural Network (ANN) to classify breast cancer observations into two categories: Malignant and Benign.

The project uses the Breast Cancer Wisconsin Diagnostic dataset available in Scikit-learn.

## Dataset Information
- Total observations: 569
- Input features: 30
- Classification: Binary
- 0: Malignant
- 1: Benign

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Model Architecture
- Input layer: 30 features
- Hidden layer 1: 16 neurons (ReLU)
- Hidden layer 2: 8 neurons (ReLU)
- Output layer: 1 neuron (Sigmoid)

## Data Preprocessing
- Train-test split: 80:20
- Feature scaling: StandardScaler
- Random state: 42

## Model Training
- Optimizer: Adam
- Loss function: Binary Crossentropy
- Epochs: 50
- Batch size: 16

## Results

| Metric | Result |
|---|---:|
| Training Accuracy | 99.45% |
| Validation Accuracy | 97.80% |
| Testing Accuracy | 97.37% |

## Confusion Matrix
```text
[[41  1]
 [ 2 70]]
```

## How to Run

```bash
pip install -r requirements.txt
python breast_cancer_ann.py
```

## Project Files
- `breast_cancer_ann.py` – ANN implementation
- `breast_cancer_ann.ipynb` – Jupyter Notebook
- `requirements.txt` – Required libraries


## Disclaimer
This project is developed for educational and academic purposes only. It is not intended for clinical diagnosis or medical decision-making.