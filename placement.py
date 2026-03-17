# Removed non-existent module 'Libraries'
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

# Suppress warnings
warnings.filterwarnings('ignore')

# Set style for matplotlib
plt.style.use('default')

# ============================================
# LOAD DATA WITH ERROR HANDLING
# ============================================
def load_data():
    """Load data with multiple path attempts"""
    
    # List of possible paths
    # use raw strings or forward slashes to avoid unicode escape issues
    possible_paths = [
        r"C:\Users\rishi\OneDrive\Desktop\placement\Student_Placement_Career_Prediction_Dataset.csv",
        "Student_Placement_Career_Prediction_Dataset.csv",
        "../Student_Placement_Career_Prediction_Dataset.csv",
    ]
    
    for path in possible_paths:
        try:
            print(f"Trying path: {path}")
            data = pd.read_csv(path)
            print(f"✅ Successfully loaded data from: {path}")
            return data
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Error with path {path}: {str(e)}")
            continue
    
    # If all paths fail, create synthetic data
    print("\n⚠️ Could not find dataset. Creating synthetic data...")
    return create_synthetic_data()

# ============================================
# CREATE SYNTHETIC DATA
# ============================================
def create_synthetic_data():
    """Create synthetic student placement data"""
    
    np.random.seed(42)
    n_samples = 200
    
    data = pd.DataFrame({
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'age': np.random.randint(20, 26, n_samples),
        'high_school_percentage': np.random.uniform(60, 100, n_samples).round(1),
        'graduation_percentage': np.random.uniform(60, 100, n_samples).round(1),
        'graduation_stream': np.random.choice(['Engineering', 'Commerce', 'Science', 'Arts'], n_samples),
        'technical_skills': np.random.randint(0, 11, n_samples),
        'internship': np.random.choice(['Yes', 'No'], n_samples),
        'projects': np.random.randint(0, 7, n_samples),
        'backlogs': np.random.randint(0, 4, n_samples),
        'aptitude_score': np.random.randint(40, 101, n_samples),
    })
    
    # Create target based on features
    placement_score = (
        data['graduation_percentage'] * 0.3 +
        data['aptitude_score'] * 0.2 +
        data['technical_skills'] * 2 +
        data['projects'] * 1.5 +
        (data['internship'] == 'Yes') * 10 -
        data['backlogs'] * 5
    )
    
    data['placement_status'] = np.where(placement_score > placement_score.median(), 'Placed', 'Not Placed')
    
    print(f"✅ Created synthetic dataset with {n_samples} samples")
    return data

# ============================================
# MAIN CODE
# ============================================
try:
    # Load data
    data = load_data()
    
    print("\n" + "="*60)
    print("DATASET INFORMATION")
    print("="*60)
    print(f"Shape: {data.shape}")
    print(f"\nFirst 5 rows:")
    print(data.head())
    print(f"\nColumn names: {data.columns.tolist()}")
    
    # Data preprocessing
    label_encoders = {}
    
    print("\n" + "="*60)
    print("ENCODING CATEGORICAL VARIABLES")
    print("="*60)
    
    for column in data.columns:
        if data[column].dtype == 'object':
            le = LabelEncoder()
            data[column] = data[column].astype(str)
            data[column] = le.fit_transform(data[column])
            label_encoders[column] = le
            print(f"{column}: {le.classes_.tolist()} -> {sorted(data[column].unique())}")
    
    # Split features and target
    X = data.drop("placement_status", axis=1)
    y = data["placement_status"]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    # Train decision tree
    dt_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        random_state=42,
        min_samples_split=5
    )
    
    dt_model.fit(X_train, y_train)
    print("✅ Model trained successfully")
    
    # Make predictions
    y_pred = dt_model.predict(X_test)
    
    # ============================================
    # ACCURACY METRICS
    # ============================================
    print("\n" + "="*60)
    print("ACCURACY METRICS")
    print("="*60)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Cross-validation
    cv_scores = cross_val_score(dt_model, X_train, y_train, cv=5)
    print(f"\nCross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    print("\nClassification Report:")
    target_names = label_encoders['placement_status'].classes_
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    
    # ============================================
    # CONFUSION MATRIX (without seaborn)
    # ============================================
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    print("Actual → Predicted")
    print("-" * 30)
    
    # Print confusion matrix header
    print("     ", end="")
    for i in range(cm.shape[1]):
        print(f"  Pred{i}  ", end="")
    print()
    
    # Print confusion matrix rows
    for i in range(cm.shape[0]):
        print(f"Actual{i} ", end="")
        for j in range(cm.shape[1]):
            print(f"  {cm[i,j]:3d}   ", end="")
        print()
    
    # Plot confusion matrix using matplotlib only
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create a custom heatmap without seaborn
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # Set labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=target_names,
           yticklabels=target_names,
           title='Confusion Matrix',
           ylabel='Actual',
           xlabel='Predicted')
    
    # Rotate labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("\n✅ Confusion matrix saved as 'confusion_matrix.png'")
    
    # ============================================
    # FEATURE IMPORTANCE
    # ============================================
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': dt_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE")
    print("="*60)
    print(feature_importance.to_string(index=False))
    
    # Plot feature importance
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort for better visualization
    plot_data = feature_importance.sort_values('Importance', ascending=True).tail(10)
    
    # Create horizontal bar chart
    y_pos = np.arange(len(plot_data))
    ax.barh(y_pos, plot_data['Importance'], color='skyblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_data['Feature'])
    ax.set_xlabel('Importance')
    ax.set_title('Top 10 Feature Importance')
    
    # Add value labels
    for i, v in enumerate(plot_data['Importance']):
        ax.text(v + 0.01, i, f'{v:.3f}', va='center')
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✅ Feature importance graph saved as 'feature_importance.png'")
    
    # ============================================
    # ACCURACY COMPARISON BAR CHART
    # ============================================
    fig, ax = plt.subplots(figsize=(8, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [accuracy, precision, recall, f1]
    colors = ['#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    bars = ax.bar(metrics, values, color=colors)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Metrics')
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Baseline (0.5)')
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{val:.3f}', ha='center', va='bottom')
    
    ax.legend()
    plt.tight_layout()
    plt.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✅ Performance metrics graph saved as 'performance_metrics.png'")
    
    # ============================================
    # SUMMARY
    # ============================================
    print("\n" + "="*60)
    print("PROJECT SUMMARY")
    print("="*60)
    print(f"Total samples: {len(data)}")
    print(f"Features used: {len(X.columns)}")
    print(f"Target classes: {target_names.tolist()}")
    print(f"\nBest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Most important feature: {feature_importance.iloc[0]['Feature']} ({feature_importance.iloc[0]['Importance']:.3f})")
    
    print("\n📊 Graphs saved:")
    print("  - confusion_matrix.png")
    print("  - feature_importance.png")
    print("  - performance_metrics.png")

except Exception as e:
    print(f"\n❌ Error: {str(e)}")
    print("\nTroubleshooting tips:")
    print("1. Install required libraries: pip install pandas numpy matplotlib scikit-learn")
    print("2. Check if your CSV file exists at the specified path")
    print("3. Make sure the CSV has a 'placement_status' column")