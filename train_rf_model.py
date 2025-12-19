"""
FlyWise - Model Training Script
Trains a Random Forest model to predict flight fares
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def load_and_prepare_data(csv_path='flywise/Clean_Dataset.csv'):
    """Load and encode dataset"""
    print("📂 Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df):,} flight records\n")
    
    # Encode categorical variables
    encoders = {}
    for col in ['source_city', 'destination_city', 'airline', 'flight', 'class']:
        encoders[col] = LabelEncoder()
        df[f'{col}_enc'] = encoders[col].fit_transform(df[col])
    
    # Prepare features and target
    X = df[['source_city_enc', 'destination_city_enc', 'days_left', 
            'airline_enc', 'flight_enc', 'class_enc']]
    y = df['price']
    
    return X, y, encoders


def train_model(X, y):
    """Train Random Forest model"""
    print("🤖 Training Random Forest model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f'\n📊 Model Performance:')
    print(f'   RMSE: ₹{rmse:.2f}')
    print(f'   MAE:  ₹{mae:.2f}')
    print(f'   R²:   {r2:.4f}\n')
    
    return model


def save_artifacts(model, encoders):
    """Save model and encoders"""
    print("💾 Saving model and encoders...")
    joblib.dump(model, 'model.joblib')
    joblib.dump(encoders['source_city'], 'le_source.joblib')
    joblib.dump(encoders['destination_city'], 'le_dest.joblib')
    joblib.dump(encoders['airline'], 'le_airline.joblib')
    joblib.dump(encoders['flight'], 'le_flight.joblib')
    joblib.dump(encoders['class'], 'le_class.joblib')
    print("✓ All artifacts saved!\n")


if __name__ == '__main__':
    print("\n" + "="*50)
    print("FlyWise - Model Training")
    print("="*50 + "\n")
    
    X, y, encoders = load_and_prepare_data()
    model = train_model(X, y)
    save_artifacts(model, encoders)
    
    print("✅ Training complete! Run: streamlit run streamlit_app.py")
    print("="*50 + "\n")

