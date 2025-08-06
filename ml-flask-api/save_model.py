# save_model.py
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load digits dataset (images are 8x8)
digits = datasets.load_digits()
X = digits.images
y = digits.target

# Flatten images to 1D vector (8x8 → 64)
n_samples = len(X)
X = X.reshape((n_samples, -1))

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
clf = LogisticRegression(max_iter=10000)
clf.fit(X_train, y_train)

# Save model
joblib.dump(clf, "model.pkl")

print("Model trained and saved as model.pkl")
