import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# =====================================================================
# STEP 1: LOAD AND EXPLORE THE DATASET
# =====================================================================
print("--- Step 1: Loading Dataset ---")
# Replace 'customer_booking.csv' with your dataset filename if it differs
df = pd.read_csv("customer_booking.csv", encoding="ISO-8859-1")

print(f"Dataset Shape: {df.shape}")
print("\nFirst 3 rows of data:")
print(df.head(3))

# =====================================================================
# STEP 2: DATA PREPROCESSING & FEATURE ENGINEERING
# =====================================================================
print("\n--- Step 2: Preprocessing and One-Hot Encoding ---")

# Mapping flight days from strings to numbers if they aren't already numbers
mapping = {
    "Mon": 1, "Tue": 2, "Wed": 3, "Thu": 4, "Fri": 5, "Sat": 6, "Sun": 7
}
df["flight_day"] = df["flight_day"].map(mapping)

# Separating target variable ('booking_complete') from the predictors
X = df.drop(["booking_complete"], axis=1)
y = df["booking_complete"]

# One-hot encode all categorical variables (booking_origin, sales_channel, trip_type)
X = pd.get_dummies(X, drop_first=True)

print(f"Feature space shape after one-hot encoding: {X.shape}")

# =====================================================================
# STEP 3: TRAIN-TEST SPLIT
# =====================================================================
# Split data into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_split=0.2, random_state=42, stratify=y)

# =====================================================================
# STEP 4: MODEL TRAINING (RANDOM FOREST)
# =====================================================================
print("\n--- Step 4: Training Random Forest Classifier ---")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)
print("Model training complete!")

# =====================================================================
# STEP 5: EVALUATION METRICS
# =====================================================================
print("\n--- Step 5: Model Evaluation Metrics ---")
y_pred = model.predict(X_test)

# Calculate structural performance metrics matching the BA model evaluation criteria
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# =====================================================================
# STEP 6: FEATURE IMPORTANCE EXTRACTION & VISUALIZATION
# =====================================================================
print("\n--- Step 6: Extracting Feature Importances ---")

# Get feature importance values from the trained model
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

# Create a clean DataFrame for the top 11 features matching the example output layout
feature_ranking = pd.DataFrame({
    'Feature': X.columns[indices],
    'Importance': importances[indices]
}).head(11)

print("\nTop 11 Features by Relative Importance:")
print(feature_ranking)

# Plotting the horizontal bar chart
plt.figure(figsize=(10, 6))
sns.barplot(
    x='Importance', 
    y='Feature', 
    data=feature_ranking, 
    palette='Reds_r' # Uses a professional corporate red color gradient
)

plt.title('British Airways Model - Feature Importances', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Relative Importance', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.xlim(0.00, 0.25) # Sets scale to fit the exact metric output standard
plt.tight_layout()

# Save the plot image automatically to upload to your GitHub repository documentation
plt.savefig("feature_importances_chart.png", dpi=300)
print("\n[SUCCESS] Feature importance chart saved as 'feature_importances_chart.png'")
plt.show()
