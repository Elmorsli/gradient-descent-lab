# 📉 Optimization Lab

An interactive Streamlit app that shows how a linear regression model learns, using gradient descent and Newton's method.

## Features

* Animated view of the fitted line, the descent path and the error
* Gradient descent dashboard with adjustable learning rate and iterations
* Newton's method dashboard with adjustable step size (α)
* Newton vs gradient descent cost comparison
* Synthetic house-price data or your own CSV
* Optional standardization and price prediction

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── app.py                  # Main app (gradient descent)
├── pages/
│   └── Methode_Newton.py   # Newton's method dashboard
├── src/
│   ├── data.py             # Synthetic dataset
│   ├── gradient_descent.py # Gradient descent (commented in French)
│   ├── newton.py           # Newton's method
│   ├── training.py         # Cached training and divergence check
│   └── visualization.py    # Plotly figures
└── requirements.txt
```

## Demo

👉 https://optimization-labo.streamlit.app/

## Authors

Mohammed El Morsli, in collaboration with Omar Amine Mansouri.
