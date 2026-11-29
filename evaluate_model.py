from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# 1. Load data ('?' means missing in this dataset)
base = Path(__file__).parent
matches = list(base.rglob('processed_hungarian*.csv'))
if not matches:
    raise SystemExit('Could not find processed_hungarian.csv anywhere under ' + str(base)
                     + '. Copy the CSV next to this script and run again.')
csv_path = matches[0]
print('Using data file:', csv_path)
df = pd.read_csv(csv_path, na_values='?')

features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
            'restecg', 'thalach', 'exang', 'oldpeak']
X = df[features]
y = df['target']

# 2. Pipeline: fill missing values -> scale -> model
#    Everything is fitted on training data only, so there is no leakage.
pipe = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, random_state=42),
)

# 3. Hold-out test: train on 80%, test on 20% the model has never seen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

print('Train accuracy :', round(accuracy_score(y_train, pipe.predict(X_train)), 3))
print('Test accuracy  :', round(accuracy_score(y_test, pred), 3))
print('\nConfusion matrix (rows = actual, columns = predicted):')
print(confusion_matrix(y_test, pred))
print('\n', classification_report(y_test, pred,
      target_names=['No disease', 'Disease']))

# 4. 5-fold cross-validation: a more stable estimate than one split
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')
print('CV accuracy per fold:', scores.round(3))
print(f'CV mean accuracy    : {scores.mean():.3f} (+/- {scores.std():.3f})')
