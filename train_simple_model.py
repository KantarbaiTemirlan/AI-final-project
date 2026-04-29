import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# Load data
df = pd.read_csv('data.csv', sep=';')

# Map target to student-friendly labels
df['Target'] = df['Target'].map({'Dropout': 0, 'Enrolled': 1, 'Graduate': 2})

# Use ONLY features an everyday student would know
STUDENT_FRIENDLY_FEATURES = [
    'Age at enrollment',
    'Gender',  # 1=male, 0=female
    'Scholarship holder',  # 1=yes, 0=no
    'Debtor',  # 1=has debts, 0=no debts
    'Tuition fees up to date',  # 1=paid, 0=not paid
    'Curricular units 1st sem (grade)',  # Average grade (0-20 scale)
    'Curricular units 2nd sem (grade)',
    'Displaced',  # 1=moved from another region, 0=local
]

# Create simplified dataset
X = df[STUDENT_FRIENDLY_FEATURES].copy()
y = df['Target']

# Handle missing values with median
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train_scaled, y_train)

# Save everything
joblib.dump(model, 'student_model_simple.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(STUDENT_FRIENDLY_FEATURES, 'features_simple.pkl')

print(f"Model accuracy: {model.score(X_test_scaled, y_test):.2%}")
print("\nFeature importance:")
for feat, imp in zip(STUDENT_FRIENDLY_FEATURES, model.feature_importances_):
    print(f"  {feat}: {imp:.2%}")
