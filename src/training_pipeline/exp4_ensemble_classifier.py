import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, precision_score, recall_score
import sys

warnings.filterwarnings('ignore')

try:
    from data_loader import load_dataset
except ImportError:
    print("Error: Could not find data_loader.py. Ensure this is run from the scripts directory.")
    sys.exit(1)

# def main():
#     print("============================================================")
#     print(" EXPERIMENT 4: Advanced Heterogeneous Ensemble Architecture")
#     print("============================================================")

#     # 1. Load and Scrub Data
#     print("[1/3] Loading and Preprocessing Static FC Data...")
#     cn_dir = "../augmented_data/CN"
#     mci_dir = "../augmented_data/MCI"
#     X, y, _ = load_dataset(cn_dir, mci_dir, verbose=False)
#     X = np.nan_to_num(X, nan=0.0)

#     # 2. Define the "Council of AIs" (The Ensemble)
#     print("[2/3] Initializing Soft-Voting Ensemble (SVM + Random Forest + Gradient Boosting)...")
    
#     # Model A: SVM (Must have probability=True for soft voting)
#     # Using linear kernel to match our previous successful baseline
#     svm_clf = SVC(kernel='linear', probability=True, random_state=42)
    
#     # Model B: Random Forest (100 independent decision trees)
#     rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    
#     # Model C: Gradient Boosting (Sequential error-correcting trees)
#     gb_clf = HistGradientBoostingClassifier(random_state=42)

#     # The Master Council
#     ensemble = VotingClassifier(
#         estimators=[('svm', svm_clf), ('rf', rf_clf), ('gb', gb_clf)],
#         voting='soft' # Soft voting averages the exact probability % from each model
#     )

#     # 3. LOOCV Evaluation with PCA
#     print("[3/3] Running LOOCV Pipeline (StandardScaler -> PCA(n=26) -> Ensemble)...")
#     loo = LeaveOneOut()
#     y_true, y_pred = [], []

#     # Using the exact optimal PCA count we derived in Experiment 2
#     pca = PCA(n_components=26, random_state=42)

#     for train_idx, test_idx in loo.split(X):
#         X_train, X_test = X[train_idx], X[test_idx]
#         y_train, y_test = y[train_idx], y[test_idx]

#         # Prevent Data Leakage
#         scaler = StandardScaler()
#         X_train_scaled = scaler.fit_transform(X_train)
#         X_test_scaled = scaler.transform(X_test)

#         # Compress features using the optimal variance threshold
#         X_train_pca = pca.fit_transform(X_train_scaled)
#         X_test_pca = pca.transform(X_test_scaled)

#         # Train Master Ensemble and Predict
#         ensemble.fit(X_train_pca, y_train)
#         y_pred.append(ensemble.predict(X_test_pca)[0])
#         y_true.append(y_test[0])

#     # 4. Results
#     acc = accuracy_score(y_true, y_pred) * 100
#     prec = precision_score(y_true, y_pred) * 100
#     rec = recall_score(y_true, y_pred) * 100

#     print("\n============================================================")
#     print(" ENSEMBLE MODEL PERFORMANCE REPORT")
#     print("============================================================")
#     print(f" Accuracy:  {acc:.1f}%")
#     print(f" Precision: {prec:.1f}%")
#     print(f" Recall:    {rec:.1f}%")
#     print("============================================================\n")
#     print("Conclusion: The Council of Models has spoken.")

# if __name__ == "__main__":
#     main()

# def main():
#     print("============================================================")
#     print(" EXPERIMENT 4: Patient-Isolated Heterogeneous Ensemble")
#     print("============================================================")

#     # 1. Load and Scrub Data
#     print("[1/3] Loading and Preprocessing Augmented Data...")
#     cn_dir = "../augmented_data/CN"
#     mci_dir = "../augmented_data/MCI"
#     X, y, _ = load_dataset(cn_dir, mci_dir, verbose=False)
#     X = np.nan_to_num(X, nan=0.0)

#     # 2. Patient Group Mapping (Crucial for preventing leakage)
#     # 80 CN samples = 20 patients * 4 slices (Assigning IDs 0 to 19)
#     # 80 MCI samples = 20 patients * 4 slices (Assigning IDs 20 to 39)
#     groups = np.concatenate([
#         np.repeat(np.arange(0, 20), 4),
#         np.repeat(np.arange(20, 40), 4)
#     ])

#     # 3. Strict PATIENT-LEVEL Split (36 Patients Train, 4 Patients Test)
#     print("[2/3] Executing strict 36:4 Patient Isolation Split...")
#     from sklearn.model_selection import GroupShuffleSplit
    
#     gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=42) # 10% of 40 = 4 patients
#     train_idx, test_idx = next(gss.split(X, y, groups))

#     X_train, X_test = X[train_idx], X[test_idx]
#     y_train, y_test = y[train_idx], y[test_idx]

#     print(f"      -> {len(np.unique(groups[train_idx]))} patients in Training Set (144 slices)")
#     print(f"      -> {len(np.unique(groups[test_idx]))} patients in Testing Set (16 slices)")

#     # 4. Initialize Ensemble
#     print("[3/3] Training the Council of Models on strictly isolated data...")
#     svm_clf = SVC(kernel='linear', probability=True, random_state=42)
#     rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
#     gb_clf = HistGradientBoostingClassifier(random_state=42)

#     ensemble = VotingClassifier(
#         estimators=[('svm', svm_clf), ('rf', rf_clf), ('gb', gb_clf)],
#         voting='soft'
#     )

#     # Prevent Data Leakage during scaling
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # Compress features
#     pca = PCA(n_components=26, random_state=42)
#     X_train_pca = pca.fit_transform(X_train_scaled)
#     X_test_pca = pca.transform(X_test_scaled)

#     # Train Master Ensemble and Predict
#     ensemble.fit(X_train_pca, y_train)
#     y_pred = ensemble.predict(X_test_pca)

#     # 5. Results
#     acc = accuracy_score(y_test, y_pred) * 100
#     prec = precision_score(y_test, y_pred, zero_division=0) * 100
#     rec = recall_score(y_test, y_pred, zero_division=0) * 100

#     print("\n============================================================")
#     print(" TRUE REAL-WORLD PERFORMANCE REPORT (Patient Isolated)")
#     print("============================================================")
#     print(f" Accuracy:  {acc:.1f}%")
#     print(f" Precision: {prec:.1f}%")
#     print(f" Recall:    {rec:.1f}%")
#     print("============================================================\n")

# if __name__ == "__main__":
#     main()

# def main():
#     print("============================================================")
#     print(" EXPERIMENT 4: Patient-Isolated Heterogeneous Ensemble (80/20)")
#     print("============================================================")

#     # 1. Load and Scrub Data
#     print("[1/3] Loading and Preprocessing Augmented Data...")
#     cn_dir = "../augmented_data/CN"
#     mci_dir = "../augmented_data/MCI"
#     X, y, _ = load_dataset(cn_dir, mci_dir, verbose=False)
#     X = np.nan_to_num(X, nan=0.0)

#     # 2. Patient Group Mapping (Crucial for preventing leakage)
#     # 80 CN samples = 20 patients * 4 slices (Assigning IDs 0 to 19)
#     # 80 MCI samples = 20 patients * 4 slices (Assigning IDs 20 to 39)
#     groups = np.concatenate([
#         np.repeat(np.arange(0, 20), 4),
#         np.repeat(np.arange(20, 40), 4)
#     ])

#     # 3. Strict PATIENT-LEVEL Split (80% Train, 20% Test)
#     print("[2/3] Executing strict 80/20 Patient Isolation Split...")
#     from sklearn.model_selection import GroupShuffleSplit
    
#     gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42) # 20% of 40 = 8 patients
#     train_idx, test_idx = next(gss.split(X, y, groups))

#     X_train, X_test = X[train_idx], X[test_idx]
#     y_train, y_test = y[train_idx], y[test_idx]

#     print(f"      -> {len(np.unique(groups[train_idx]))} patients in Training Set ({len(X_train)} slices)")
#     print(f"      -> {len(np.unique(groups[test_idx]))} patients in Testing Set ({len(X_test)} slices)")

#     # 4. Initialize Ensemble
#     print("[3/3] Training the Council of Models on strictly isolated data...")
#     svm_clf = SVC(kernel='linear', probability=True, random_state=42)
#     rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
#     gb_clf = HistGradientBoostingClassifier(random_state=42)

#     ensemble = VotingClassifier(
#         estimators=[('svm', svm_clf), ('rf', rf_clf), ('gb', gb_clf)],
#         voting='soft'
#     )

#     # Prevent Data Leakage during scaling
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # Compress features
#     pca = PCA(n_components=26, random_state=42)
#     X_train_pca = pca.fit_transform(X_train_scaled)
#     X_test_pca = pca.transform(X_test_scaled)

#     # Train Master Ensemble and Predict
#     ensemble.fit(X_train_pca, y_train)
#     y_pred = ensemble.predict(X_test_pca)

#     # 5. Results
#     acc = accuracy_score(y_test, y_pred) * 100
#     prec = precision_score(y_test, y_pred, zero_division=0) * 100
#     rec = recall_score(y_test, y_pred, zero_division=0) * 100

#     print("\n============================================================")
#     print(" TRUE REAL-WORLD PERFORMANCE REPORT (80/20 Patient Isolated)")
#     print("============================================================")
#     print(f" Accuracy:  {acc:.1f}%")
#     print(f" Precision: {prec:.1f}%")
#     print(f" Recall:    {rec:.1f}%")
#     print("============================================================\n")

# if __name__ == "__main__":
#     main()

def main():
    print("============================================================")
    print(" EXPERIMENT 4: Ensemble Classifier on ADVANCED Dataset (80/20)")
    print("============================================================")

    # 1. Load the Advanced Dataset
    print("[1/3] Loading Mixup + Noisy Augmented Data...")
    cn_dir = "../advanced_augmented_data/CN"
    mci_dir = "../advanced_augmented_data/MCI"
    X, y, _ = load_dataset(cn_dir, mci_dir, verbose=False)
    X = np.nan_to_num(X, nan=0.0)

    # 2. Standard 80/20 Train-Test Split for the 320 samples
    print("[2/3] Executing 80/20 randomized split...")
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print(f"      -> Training Set: {len(X_train)} matrices")
    print(f"      -> Testing Set:  {len(X_test)} matrices")

    # 3. Initialize Ensemble
    print("[3/3] Training the Council of Models on the advanced dataset...")
    svm_clf = SVC(kernel='linear', probability=True, random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    gb_clf = HistGradientBoostingClassifier(random_state=42)

    ensemble = VotingClassifier(
        estimators=[('svm', svm_clf), ('rf', rf_clf), ('gb', gb_clf)],
        voting='soft'
    )

    # Prevent Data Leakage during scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Compress features
    pca = PCA(n_components=26, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Train Master Ensemble and Predict
    ensemble.fit(X_train_pca, y_train)
    y_pred = ensemble.predict(X_test_pca)

    # 4. Results
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, zero_division=0) * 100
    rec = recall_score(y_test, y_pred, zero_division=0) * 100

    print("\n============================================================")
    print(" ADVANCED DATASET PERFORMANCE REPORT")
    print("============================================================")
    print(f" Accuracy:  {acc:.1f}%")
    print(f" Precision: {prec:.1f}%")
    print(f" Recall:    {rec:.1f}%")
    print("============================================================\n")

if __name__ == "__main__":
    main()