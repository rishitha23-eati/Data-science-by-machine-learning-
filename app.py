from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Create app
app = Flask(__name__)
# secret key for sessions (in production use environment variable)
app.secret_key = 'replace_this_with_random_key'

# --------------------------------------------
# Synthetic data generation & model training
# --------------------------------------------
def create_synthetic_data(n_samples: int = 200) -> pd.DataFrame:
    """Generate a synthetic dataset matching the feature list used in the
    original script. This allows the web form to supply the same fields when
    making predictions.

    The function is basically a copy of the version in the earlier
    `placement.py` file, but kept here so the Flask application is self-
    contained.
    """
    np.random.seed(42)

    data = pd.DataFrame({
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'age': np.random.randint(20, 26, n_samples),
        'high_school_percentage': np.random.uniform(60, 100, n_samples).round(1),
        'graduation_percentage': np.random.uniform(60, 100, n_samples).round(1),
        'graduation_stream': np.random.choice(
            ['Engineering', 'Commerce', 'Science', 'Arts'], n_samples
        ),
        'technical_skills': np.random.randint(0, 11, n_samples),
        'internship': np.random.choice(['Yes', 'No'], n_samples),
        'projects': np.random.randint(0, 7, n_samples),
        'backlogs': np.random.randint(0, 4, n_samples),
        'aptitude_score': np.random.randint(40, 101, n_samples),
    })

    placement_score = (
        data['graduation_percentage'] * 0.3
        + data['aptitude_score'] * 0.2
        + data['technical_skills'] * 2
        + data['projects'] * 1.5
        + (data['internship'] == 'Yes') * 10
        - data['backlogs'] * 5
    )

    data['placement_status'] = np.where(
        placement_score > placement_score.median(), 'Placed', 'Not Placed'
    )

    return data


def train_model():
    """Train a decision tree on synthetic data and return the fitted model and
    encoders used for categorical columns. The encoders are kept so that the
    web form input can be transformed in the same way when making predictions.
    """
    df = create_synthetic_data()
    label_encoders: dict[str, LabelEncoder] = {}

    for col in df.columns:
        if df[col].dtype == object:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    X = df.drop('placement_status', axis=1)
    y = df['placement_status']

    model = DecisionTreeClassifier(
        criterion='gini', max_depth=5, random_state=42, min_samples_split=5
    )
    model.fit(X, y)

    return model, label_encoders


# train on startup
model, encoders = train_model()


def login_required(func):
    """Simple decorator to require login for a view."""
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return func(*args, **kwargs)
    return wrapper


@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        form = request.form
        input_data = {
            'gender': form.get('gender', ''),
            'age': float(form.get('age', 0)),
            'high_school_percentage': float(
                form.get('high_school_percentage', 0)
            ),
            'graduation_percentage': float(form.get('graduation_percentage', 0)),
            'graduation_stream': form.get('graduation_stream', ''),
            'technical_skills': float(form.get('technical_skills', 0)),
            'internship': form.get('internship', ''),
            'projects': float(form.get('projects', 0)),
            'backlogs': float(form.get('backlogs', 0)),
            'aptitude_score': float(form.get('aptitude_score', 0)),
        }

        df = pd.DataFrame([input_data])
        for col, le in encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        pred = model.predict(df)[0]
        status = encoders['placement_status'].inverse_transform([pred])[0]
        return render_template('result.html', status=status)

    return render_template(
        'index.html',
        genders=['Male', 'Female'],
        streams=['Engineering', 'Commerce', 'Science', 'Arts'],
        internships=['Yes', 'No'],
    )


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        # simple hardcoded credentials
        if username == 'admin' and password == 'password':
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            flash('Invalid credentials', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)
