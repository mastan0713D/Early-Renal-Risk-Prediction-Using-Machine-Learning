import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("🧠 Starting Enhanced Kidney Disease Model Training...")
print("=" * 60)

# Load the dataset
df = pd.read_csv('data/kidney_disease.csv')

print(f"Dataset loaded: {df.shape}")

# Data preprocessing with enhanced cleaning
print("🔧 Enhanced Data Preprocessing...")

# 1. Check for missing values and handle them
print("Checking for missing values...")
missing_values = df.isnull().sum()
if missing_values.sum() > 0:
    print(f"Missing values found: {missing_values[missing_values > 0]}")
    # Fill missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)

# 2. Enhanced feature engineering
print("Creating new features...")
# Create BMI categories
df['BMI_Category'] = pd.cut(df['Body Mass Index (BMI)'], 
                           bins=[0, 18.5, 25, 30, 100], 
                           labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

# Create age groups
df['Age_Group'] = pd.cut(df['Age of the patient'], 
                        bins=[0, 30, 45, 60, 100], 
                        labels=['Young', 'Adult', 'Middle', 'Senior'])

# Create blood pressure categories
df['BP_Category'] = pd.cut(df['Blood pressure (mm/Hg)'], 
                          bins=[0, 90, 120, 140, 200], 
                          labels=['Low', 'Normal', 'High', 'Very High'])

# Create kidney risk score (composite feature)
df['Kidney_Risk_Score'] = (
    df['Serum creatinine (mg/dl)'] * 0.3 +
    df['Blood urea (mg/dl)'] * 0.2 +
    df['Albumin in urine'] * 0.2 +
    df['Age of the patient'] * 0.1 +
    df['Blood pressure (mm/Hg)'] * 0.1 +
    df['Random blood glucose level (mg/dl)'] * 0.1
)

# 3. Handle categorical variables
categorical_cols = [
    'Red blood cells in urine', 'Pus cells in urine', 'Pus cell clumps in urine', 
    'Bacteria in urine', 'Hypertension (yes/no)', 'Diabetes mellitus (yes/no)',
    'Coronary artery disease (yes/no)', 'Appetite (good/poor)', 'Pedal edema (yes/no)',
    'Anemia (yes/no)', 'Family history of chronic kidney disease', 'Smoking status',
    'Physical activity level', 'Urinary sediment microscopy results',
    'BMI_Category', 'Age_Group', 'BP_Category'  # New categorical features
]

label_encoders = {}
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"Encoded: {col}")

# Encode target variable
le_target = LabelEncoder()
df['Target'] = le_target.fit_transform(df['Target'])
label_encoders['Target'] = le_target
print(f"Target classes: {le_target.classes_}")

# 4. Remove highly correlated features to reduce multicollinearity
print("Removing highly correlated features...")
correlation_matrix = df.corr().abs()
upper_triangle = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
high_corr_features = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.95)]

if high_corr_features:
    print(f"Removing highly correlated features: {high_corr_features}")
    df = df.drop(high_corr_features, axis=1)

# Prepare features and target
X = df.drop('Target', axis=1)
y = df['Target']

print(f"Final features: {X.shape[1]}, Target classes: {y.nunique()}")

# 5. Split data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# 6. Enhanced scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n🚀 Training Multiple Models with Cross-Validation...")

# Define multiple models with better parameters
models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    ),
    'SVM': SVC(
        C=1.0,
        kernel='rbf',
        probability=True,
        random_state=42,
        class_weight='balanced'
    ),
    'Logistic Regression': LogisticRegression(
        C=0.1,
        max_iter=1000,
        random_state=42,
        class_weight='balanced'
    )
}

# Train and evaluate models with cross-validation
best_accuracy = 0
best_model = None
best_model_name = None

for name, model in models.items():
    print(f"\n📊 Training {name}...")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Train on full training set
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le_target.classes_))
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

print(f"\n🎯 BEST MODEL: {best_model_name}")
print(f"🏆 Best Accuracy: {best_accuracy:.4f}")

# 7. Hyperparameter tuning for the best model
if best_accuracy < 0.90:
    print("\n🔧 Performing Hyperparameter Tuning...")
    
    if best_model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    elif best_model_name == 'Gradient Boosting':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.05, 0.1, 0.15],
            'max_depth': [4, 6, 8]
        }
    else:
        param_grid = {}
    
    if param_grid:
        grid_search = GridSearchCV(
            best_model, param_grid, cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train_scaled, y_train)
        
        best_model = grid_search.best_estimator_
        best_accuracy = grid_search.best_score_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation accuracy: {best_accuracy:.4f}")
        
        # Final evaluation
        y_pred = best_model.predict(X_test_scaled)
        final_accuracy = accuracy_score(y_test, y_pred)
        print(f"Final Test Accuracy: {final_accuracy:.4f}")

# 8. Feature importance analysis
if hasattr(best_model, 'feature_importances_'):
    print("\n📈 Feature Importance (Top 15):")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importance.head(15))

# 9. Save the best model and preprocessing objects
joblib.dump(best_model, 'model/final_model.pkl')
joblib.dump(scaler, 'model/final_scaler.pkl')
joblib.dump(label_encoders, 'model/final_encoder.pkl')
joblib.dump(X.columns.tolist(), 'model/final_features.pkl')

print("\n✅ Enhanced Model Saved Successfully!")
print(f"📊 Total features: {len(X.columns)}")
print(f"🎯 Target classes: {le_target.classes_}")
print(f"🏆 Final Accuracy: {best_accuracy:.4f}")

# 10. Confusion Matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

y_pred = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le_target.classes_, 
            yticklabels=le_target.classes_)
plt.title('Confusion Matrix - Enhanced Model')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('static/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n📋 FINAL FEATURE NAMES:")
for i, feature in enumerate(X.columns, 1):
    print(f"{i:2d}. {feature}")