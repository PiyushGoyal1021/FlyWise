"""
FlyWise - Flight Fare Prediction App
Predicts flight prices using Random Forest machine learning
"""
import streamlit as st
import pandas as pd
import joblib
from datetime import date, timedelta

# Page config
st.set_page_config(page_title="FlyWise", page_icon="✈️", layout="wide")
st.title("✈️ FlyWise - Flight Fare Predictor")
st.caption("Predict flight prices using AI")


@st.cache_resource
def load_model():
    """Load trained model and encoders"""
    try:
        return (
            joblib.load('model.joblib'),
            joblib.load('le_source.joblib'),
            joblib.load('le_dest.joblib'),
            joblib.load('le_airline.joblib'),
            joblib.load('le_flight.joblib'),
            joblib.load('le_class.joblib')
        )
    except FileNotFoundError:
        st.error("⚠️ Model not found. Run `python train_rf_model.py` first.")
        st.stop()


@st.cache_data
def load_data():
    """Load flight dataset"""
    return pd.read_csv('flywise/Clean_Dataset.csv')

# Load model and data
model, enc_src, enc_dst, enc_air, enc_flt, enc_cls = load_model()
df = load_data()

# Sidebar
with st.sidebar:
    st.header("📊 About")
    st.metric("Total Flights", f"{len(df):,}")
    st.metric("Airlines", len(df['airline'].unique()))
    st.info("Predicts fares based on route, airline, travel class, and booking date")


# Input section
st.subheader("Enter Flight Details")
col1, col2, col3 = st.columns(3)

with col1:
    source = st.selectbox("From", sorted(df['source_city'].unique()), index=None)
with col2:
    destination = st.selectbox("To", sorted(df['destination_city'].unique()), index=None)
with col3:
    travel_class = st.selectbox("Class", sorted(df['class'].unique()), index=None)

col4, col5 = st.columns([3, 1])
with col4:
    departure_date = st.date_input(
        "Departure Date", 
        min_value=date.today(), 
        value=date.today() + timedelta(days=7)
    )
with col5:
    st.write("")
    predict_btn = st.button("🔍 Predict", type="primary", use_container_width=True)


# Prediction
def predict_fare():
    """Predict fares for matching flights"""
    days_left = (departure_date - date.today()).days
    
    # Filter flights
    flights = df[
        (df['source_city'] == source) & 
        (df['destination_city'] == destination) & 
        (df['class'] == travel_class)
    ].copy()
    
    if flights.empty:
        raise ValueError("No flights found for this route")
    
    # Select similar booking windows
    flights['days_diff'] = abs(flights['days_left'] - days_left)
    flights = flights.nsmallest(50, 'days_diff')
    
    # Encode and predict
    X = pd.DataFrame({
        'source_city_enc': enc_src.transform(flights['source_city']),
        'destination_city_enc': enc_dst.transform(flights['destination_city']),
        'days_left': flights['days_left'],
        'airline_enc': enc_air.transform(flights['airline']),
        'flight_enc': enc_flt.transform(flights['flight']),
        'class_enc': enc_cls.transform(flights['class'])
    })
    
    flights['predicted_fare'] = model.predict(X)
    return flights.sort_values('predicted_fare')


# Handle button click
if predict_btn:
    if not all([source, destination, travel_class]):
        st.warning("⚠️ Please fill all fields")
    elif source == destination:
        st.warning("⚠️ Source and destination must be different")
    else:
        try:
            with st.spinner("Analyzing flights..."):
                results = predict_fare()
            
            st.success("✓ Prediction complete!")
            
            # Show metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("💰 Best Price", f"₹{results['predicted_fare'].min():,.0f}")
            col2.metric("📊 Avg Price", f"₹{results['predicted_fare'].mean():,.0f}")
            col3.metric("✈️ Flights", len(results))
            
            # Show top flights
            st.subheader("Top 10 Flight Options")
            display = results[[
                'airline', 'flight', 'departure_time', 'arrival_time',
                'duration', 'stops', 'predicted_fare'
            ]].head(10).rename(columns={
                'airline': 'Airline', 'flight': 'Flight', 
                'departure_time': 'Depart', 'arrival_time': 'Arrive',
                'duration': 'Duration', 'stops': 'Stops', 
                'predicted_fare': 'Price (₹)'
            })
            
            st.dataframe(display, use_container_width=True, hide_index=True)
            st.info("💡 Predictions are based on historical data")
            
        except Exception as e:
            st.error(f"❌ {str(e)}")

# Footer
st.divider()
st.caption("Built with ❤️ using Streamlit & Random Forest")


