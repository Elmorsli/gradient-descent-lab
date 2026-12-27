# ⛰️ Gradient Descent Lab

An interactive Streamlit app that shows how a linear regression model learns with gradient descent.

## Features

- Animated view of the fitted line, the descent path and the error
- Learning rate comparison
- Synthetic house-price data or your own CSV
- Optional standardization, prediction and training history export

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
├── app.py                  # Streamlit interface
├── src/
│   ├── data.py             # Synthetic dataset
│   ├── gradient_descent.py # Algorithm (commented in French)
│   ├── training.py         # Cached training and divergence check
│   └── visualization.py    # Plotly figures
└── requirements.txt
```

## Demo

https://elmorsli-gradient-lab.streamlit.app
