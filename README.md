# 🏦 Customer Churn Prediction using Artificial Neural Networks (ANN)

This project demonstrates how to build, train, and evaluate a deep learning model to predict customer churn. Using a standard **Artificial Neural Network (ANN)**, the system analyzes customer demographic and financial data to classify whether a customer will leave the bank (Exit) or stay.

## 📌 Project Overview
Customer churn is a critical metric for businesses. This project solves a **binary classification problem**:
* **Input:** Customer data (Credit Score, Geography, Age, Balance, etc.).
* **Output:** Probability of the customer exiting (1 = Churn, 0 = Stay).
* **Model:** A multi-layer Feed-Forward Neural Network (Deep Learning).

## 📂 Dataset
The project uses a **Churn Modelling Dataset** (`Churn_Modelling.csv`).
* **Features:** Credit Score, Geography, Gender, Age, Tenure, Balance, Number of Products, Has Credit Card, Is Active Member, Estimated Salary.
* **Target:** `Exited` (Binary: 0 or 1).
* **Preprocessing:**
    * **Label Encoding:** Converts categorical gender data (Male/Female) to numbers.
    * **One-Hot Encoding:** Converts categorical geography data (France, Spain, Germany) into binary columns.
    * **Feature Scaling:** Uses `StandardScaler` to normalize all numerical inputs for efficient network training.

## 🧠 Model Architecture
The Neural Network is built using **TensorFlow/Keras** with the following structure:
1.  **Input Layer:** Accepts the preprocessed feature vector.
2.  **Hidden Layer 1:** 6 Neurons, `ReLU` activation function (Dense layer).
3.  **Hidden Layer 2:** 6 Neurons, `ReLU` activation function (Deep layer for complex pattern learning).
4.  **Output Layer:** 1 Neuron, `Sigmoid` activation function (Outputs a probability between 0 and 1).

**Compilation:**
* **Optimizer:** Adam (Adaptive Moment Estimation).
* **Loss Function:** Binary Crossentropy.
* **Metrics:** Accuracy.

## 📊 Performance
The model was trained over **100 epochs** with a batch size of 32.
* **Test Set Accuracy:** ~86% (0.8605)
* **Confusion Matrix:** Shows the breakdown of True Positives, False Positives, True Negatives, and False Negatives.
* **Single Prediction Test:** Includes a manual test case (e.g., predicting for a 40-year-old French male with a 600 credit score).

## 🚀 How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/ANN-Churn-Prediction.git](https://github.com/YourUsername/ANN-Churn-Prediction.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install tensorflow pandas numpy scikit-learn
    ```
3.  **Run the Notebook:**
    ```bash
    jupyter notebook "Artificial Neural Networks.ipynb"
    ```

