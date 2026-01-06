# 🚢 Titanic Survival Prediction using Artificial Neural Networks (ANN)

This project applies Deep Learning techniques to one of the most famous datasets in data science: **The Titanic**. Using an **Artificial Neural Network (ANN)**, the model learns complex patterns from passenger data to predict who survived the shipwreck and who did not.

## 📌 Project Overview
The sinking of the Titanic is a classic binary classification problem.
* **Goal:** Predict whether a passenger survived (1) or died (0).
* **Input Data:** Passenger demographics and travel details (Class, Sex, Age, Fare, etc.).
* **Model:** A Feed-Forward Neural Network built with Keras/TensorFlow.

## 📂 Dataset
The data is based on the standard [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic).

**Key Features Used:**
* `Pclass`: Ticket class (1st, 2nd, 3rd) - Proxy for socio-economic status.
* `Sex`: Gender of the passenger.
* `Age`: Age in years.
* `SibSp` / `Parch`: Number of siblings/spouses or parents/children aboard.
* `Fare`: Amount paid for the ticket.
* `Embarked`: Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton).

**Preprocessing Steps:**
1.  **Handling Missing Data:** Filling gaps in `Age` (often using mean/median) and `Embarked`.
2.  **Categorical Encoding:** Converting `Sex` (Male/Female) and `Embarked` into numerical values using Label Encoding or One-Hot Encoding.
3.  **Feature Scaling:** Applying `StandardScaler` to normalize numerical ranges (like `Age` and `Fare`) for faster neural network convergence.

## 🧠 Model Architecture
The Neural Network is constructed using **TensorFlow/Keras**:

1.  **Input Layer:** Receives the processed feature vector.
2.  **Hidden Layers:**
    * **Dense Layer 1:** Activated by `ReLU` to capture non-linear relationships.
    * **Dense Layer 2:** Additional `ReLU` layer for deeper pattern recognition.
3.  **Output Layer:**
    * **1 Neuron** with `Sigmoid` activation.
    * **Output:** A probability score between 0 and 1 (e.g., > 0.5 = Survived).

**Training Configuration:**
* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy
* **Metrics:** Accuracy

## 📊 Results
* **Training Accuracy:** The model learns from the training set over multiple epochs.
* **Test/Validation Accuracy:** Evaluation on unseen data to ensure the model generalizes well and doesn't just memorize the passenger list (overfitting).

## 🚀 How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/Titanic-ANN-Prediction.git](https://github.com/YourUsername/Titanic-ANN-Prediction.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
    ```
3.  **Run the Notebook:**
    ```bash
    jupyter notebook "Artificial Neural Networks.ipynb"
    ```

