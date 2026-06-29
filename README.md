# 🛵 Food Delivery Time Prediction

## 📌 Project Overview
Late or unpredictable food deliveries cause customer dissatisfaction and hurt restaurant retention rates. This project leverages **Machine Learning** to accurately estimate total food delivery times based on trip distances, food preparation constraints, and environmental variables. 

The underlying pipeline features robust handling for right-skewed data, missing data imputation, and structural scaling. The model is deployed locally using **Streamlit** to provide an intuitive, interactive dashboard interface for end-users or dispatch teams.

---

## 🎯 Problem Statement
Food delivery durations are highly volatile and heavily influenced by dynamic parameters like real-time traffic levels, cooking times, courier familiarity, and sudden weather shifts. Standard estimation metrics often fail to capture extreme delays (outliers), causing missed windows. 

This project trains a **Machine Learning Regression model** that interprets these environmental and logistical conditions to provide accurate, real-time minute-by-minute arrival predictions.

---

## 📁 Dataset
* **Dataset**: Food Delivery Times Dataset (`Food_Delivery_Times.csv`)
* **Target Variable**: `Delivery_Time_min` *(Right-skewed target log-transformed for variance optimization)*

---

## 🛠️ Technologies Used
* **Python** — Core program development
* **Pandas & NumPy** — Data manipulation and feature extraction
* **Matplotlib & Seaborn** — Exploratory Data Analysis (EDA) and visualizations
* **Scikit-Learn** — Machine Learning pipeline architectures, modeling, and evaluation
* **Pickle** — Model serialization and object persistence
* **Streamlit** — Web application UI generation

---

## 📊 Features Used
The prediction framework analyzes 7 distinct operational and environmental features:

* **Distance_km** — Total geometric transit length of the delivery trip.
* **Preparation_Time_min** — Time spent by the kitchen preparing the food order.
* **Courier_Experience_yrs** — Operational tenure of the assigned courier.
* **Traffic_Level** — Density constraints grouped ordinally into *Low*, *Medium*, or *High*.
* **Weather** — Ambient atmospheric status (*Clear*, *Rainy*, *Windy*, *Foggy*, *Snowy*).
* **Time_of_Day** — General timing interval shift (*Morning*, *Afternoon*, *Evening*, *Night*).
* **Vehicle_Type** — Courier transit mode choice (*Bike*, *Scooter*, *Car*).

---

## 🤖 Machine Learning Model
### Algorithm Used:
* **K-Neighbors Regressor** (`KNeighborsRegressor`)
  * **Tuned Hyperparameters**: `n_neighbors=16`, `p=2` (Euclidean Distance), `weights='distance'`

### Target Normalization Integration:
Because delivery target times exhibit a natural right-skewed tail distribution, standard models suffer from variance biases. To fix this, the model is wrapped within a **`TransformedTargetRegressor`**:
* **Training Function**: `np.log1p` (Normalizes tail distribution skewness)
* **Prediction Function**: `np.expm1` (Automatically maps abstract log-scores back to real-world minutes)

---

## ⚙️ Project Workflow

1. **Exploratory Data Analysis (EDA)**: Statistically and visually verified target distribution skewness and uniform spreads using Seaborn dashboards.
2. **Feature Segmentation**: Separated continuous metrics from categorical components.
3. **Imputation Pipelines**: Handled missing values using structural fallback rules (`median` for numbers, `most_frequent` for categories).
4. **Encoding & Scaling**: Configured strict ordinal mappings for traffic levels and one-hot layouts for raw categories, paired alongside robust feature scaling via `StandardScaler`.
5. **Preprocessing ColumnTransformer**: Aggregated multi-type transformation channels into a singular production-safe preprocessing block.
6. **Hyperparameter Tuning**: Utilized k-fold cross-validation grid optimization strategies to isolate highest-performing configuration parameters.
7. **Target Log Transformation**: Wrapped estimators to automatically stabilize prediction losses against extreme delivery delays.
8. **Model Serialization**: Dumped the fully-fitted `preprocessor.pkl` and `delivery_model.pkl` assets using `pickle`.
9. **Streamlit Deployment**: Constructed a production-ready client interface (`app.py`) allowing instant, on-demand field parsing and prediction rendering.
## ▶️ Run Locally

### Clone the repository
```bash
git clone https://github.com
```

### Navigate to the project
```bash
cd Food-Delivery-Time-Prediction
```

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the application
```bash
streamlit run app.py
```

---

## 📸 Application Preview

Add screenshots of your functional Streamlit application here to showcase your user interface.

Example:
* **Home Page Interface**
* **Prediction Result Display**

---

## 🚀 Future Enhancements

* **Integrate Ensemble Methods**: Implement advanced ensemble architectures like `RandomForestRegressor` or `GradientBoostingRegressor` to outpace the performance of baseline linear/neighbor approximations.
* **Geospatial API Mapping**: Embed live OpenStreetMap or Google Maps API connections to extract high-accuracy distance and terrain routing values instead of raw kilometer inputs.
* **Real-Time Traffic Feeds**: Substitute static categorical traffic assignments with programmatic live telemetry feeds.
* **Containerization**: Package the app configuration inside a production Docker wrapper for instant cloud deployment.

---

## 🤝 Acknowledgements

* **Innomatics Research Labs** — For foundational capstone program architecture guidance.
* **Upender Muthyala** — For structural machine learning mentoring support.
* **Sonam Pawar** — For project optimization review and support.
* **Food Delivery Dataset Contributors** — For providing the raw training profiles.

---

## 👤 Author

### Ch Sai Viswanath Sarma

If you found this project useful, consider giving it a ⭐ on GitHub!

