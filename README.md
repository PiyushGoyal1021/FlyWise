# ✈️ FlyWise - Flight Fare Predictor

An AI-powered web application that predicts flight ticket prices using Random Forest machine learning algorithm.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange.svg)
![Streamlit](https://img.shields.io/badge/Web-Streamlit-red.svg)

## 🎯 Project Overview

FlyWise predicts flight fares based on historical data, helping users find the best deals. The model considers:
- **Source & Destination** cities
- **Days until departure** (booking window)
- **Airline & Flight** information
- **Travel class** (Economy/Business)

## 🚀 Features

- 🤖 **Random Forest ML Model** - Accurate price predictions
- 💻 **Interactive Web UI** - Built with Streamlit
- 📊 **Real-time Analysis** - Instant fare predictions
- 🎯 **Smart Filtering** - Shows best options first
- 📈 **Data-driven** - Trained on real flight data

## 🛠️ Tech Stack

- **Python 3.8+**
- **Scikit-learn** - Machine Learning
- **Pandas & NumPy** - Data Processing
- **Streamlit** - Web Framework
- **Joblib** - Model Serialization

## 📦 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/flywise.git
cd flywise
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train Model
```bash
python train_rf_model.py
```
This generates:
- `model.joblib` - Trained ML model
- `le_*.joblib` - Label encoders

### 4. Run Application
```bash
streamlit run streamlit_app.py
```

### 5. Open Browser
Navigate to `http://localhost:8501`

## 📁 Project Structure

```
flywise/
├── streamlit_app.py       # Web application
├── train_rf_model.py      # Model training script
├── requirements.txt       # Dependencies
├── README.md             # Documentation
├── model.joblib          # Trained model (generated)
├── le_*.joblib           # Label encoders (generated)
└── flywise/
    └── Clean_Dataset.csv # Flight dataset
```

## 🔍 How It Works

1. **Data Collection**: Uses historical flight booking data
2. **Feature Engineering**: Encodes categorical variables (cities, airlines, class)
3. **Model Training**: Random Forest with 200 trees, optimized hyperparameters
4. **Prediction**: Filters similar flights and predicts fares
5. **Display**: Shows top 10 options sorted by price

## 📊 Model Performance

- **Algorithm**: Random Forest Regressor
- **Features**: 6 (encoded source, dest, days_left, airline, flight, class)
- **Train/Test Split**: 80/20
- **Metrics**: RMSE, MAE, R² Score

## 🎓 Key Learnings

- End-to-end ML pipeline development
- Web application deployment with Streamlit
- Data preprocessing and encoding
- Model evaluation and optimization
- Clean code practices and documentation

## 🔮 Future Enhancements

- [ ] Add date range predictions
- [ ] Include stops and duration features
- [ ] Implement price trends visualization
- [ ] Deploy on cloud (Streamlit Cloud/Heroku)
- [ ] Add more airlines and routes

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Dataset: Flight price dataset
- Framework: Streamlit for rapid prototyping
- Community: Scikit-learn documentation and tutorials

---

⭐ **Star this repo** if you found it helpful!

💼 **Hire me** if you need a passionate ML/AI developer!
- Model training and evaluation
- Web application development
- Model deployment with Streamlit

## 📝 Usage

1. Select departure and destination cities
2. Choose travel class (Economy/Business)
3. Pick your departure date
4. Click "Predict Fare" to see results
5. View minimum fare, average fare, and available flights

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)

## 🙏 Acknowledgments

- Dataset source: [Mention if applicable]
- Inspired by real-world flight booking challenges

---

⭐ Star this repository if you found it helpful!

3. **Use the application**:
   - Select departure city
   - Select destination city
   - Choose departure date
   - Select flight class (Economy/Business)
   - Click "Predict Minimum Fare"
   - View predicted fares and flight options

## Project Structure

```
.
├── app.py                  # Flask backend API
├── train_rf_model.py       # Model training script
├── index.html              # Frontend HTML
├── style.css               # Styling
├── script.js               # Frontend JavaScript
├── requirements.txt        # Python dependencies
├── rf_fare_model.joblib   # Trained model (generated)
├── le_*.joblib            # Label encoders (generated)
└── flywise/
    └── Clean_Dataset.csv  # Flight dataset
```

## API Endpoints

### GET `/api/cities`
Returns list of available source and destination cities.

### GET `/api/classes`
Returns list of available flight classes.

### POST `/api/predict`
Predicts flight fares based on user input.

**Request Body**:
```json
{
  "source_city": "Delhi",
  "destination_city": "Mumbai",
  "departure_date": "2024-12-25",
  "class": "Economy"
}
```

**Response**:
```json
{
  "success": true,
  "source_city": "Delhi",
  "destination_city": "Mumbai",
  "departure_date": "2024-12-25",
  "class": "Economy",
  "days_left": 30,
  "min_price": 5953.0,
  "avg_price": 6500.0,
  "flights": [...],
  "total_flights": 10
}
```

## Model Details

- **Algorithm**: Random Forest Regressor
- **Features**: 
  - Source city (encoded)
  - Destination city (encoded)
  - Days until departure
  - Airline (encoded)
  - Flight number (encoded)
  - Class (encoded)
- **Hyperparameters**:
  - n_estimators: 200
  - max_depth: 20
  - min_samples_split: 5
  - min_samples_leaf: 2

## Technologies Used

- **Backend**: Flask, Flask-CORS
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Machine Learning**: scikit-learn, Random Forest
- **Data Processing**: pandas, numpy
- **Model Persistence**: joblib

## Browser Support

- Chrome (recommended)
- Firefox
- Safari
- Edge

## Troubleshooting

### Model not found error
- Run `python train_rf_model.py` to train the model first
- Ensure all `.joblib` files are in the project root directory

### Port already in use
- Change the port in `app.py` (default: 5000)
- Or set the `PORT` environment variable

### CORS errors
- Ensure `flask-cors` is installed
- Check that the Flask server is running

## License

This project is open source and available for educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

