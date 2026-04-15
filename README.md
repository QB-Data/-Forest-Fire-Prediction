# Forest Fire Prediction

A machine learning system that predicts forest fire occurrence using weather data and fire danger indicators. Built with the Algerian Forest Fires dataset covering two regions during the 2012 fire season.

## What This Project Does

Forest fires cause massive damage to ecosystems, wildlife, and communities every year. This project uses historical weather data to:

- **Predict** whether a fire will occur on a given day based on weather conditions
- **Cluster** days into risk groups (Low / Medium / High) to help allocate firefighting resources
- **Identify** which weather factors matter most for fire prediction

### Methods Used

| Technique | Purpose | Plain English |
|-----------|---------|---------------|
| **K-Means Clustering** | Groups similar weather days together | Finds natural "risk categories" without being told what they are |
| **Random Forest** | Classifies fire vs. no fire | Uses many decision trees that vote on the outcome |
| **Logistic Regression** | Baseline comparison model | Estimates fire probability from a weighted sum of features |
| **Feature Importance** | Ranks input variables | Shows which weather factors drive the prediction most |

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/QB-Data/-Forest-Fire-Prediction.git
cd -Forest-Fire-Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Option A: Run the notebook (full analysis walkthrough)
jupyter notebook notebooks/forest_fire_prediction.ipynb

# 3. Option B: Launch the interactive demo app
streamlit run app.py
```

## Project Structure

```
Forest-Fire-Prediction/
├── README.md
├── requirements.txt
├── app.py                     # Streamlit demo app (live predictions)
├── data/
│   ├── Algerian_forest_fires.csv   # Dataset (240 records, 2 regions)
│   └── generate_dataset.py         # Script that generated the data
├── notebooks/
│   └── forest_fire_prediction.ipynb  # Full analysis notebook
└── models/                    # Saved model files (created by notebook)
```

## The Dataset

240 daily weather records from two regions in northern Algeria (June-September 2012):

| Feature | What It Is | Why It Matters |
|---------|-----------|----------------|
| Temperature | Midday temperature in Celsius | Hotter days dry out vegetation faster |
| RH | Relative humidity (%) | Low humidity means drier, more flammable conditions |
| Wind Speed | Wind in km/h | Wind spreads fire and feeds it oxygen |
| Rain | Daily rainfall in mm | Rain reduces fire risk significantly |
| FFMC | Fine Fuel Moisture Code | Measures how dry surface-level debris (leaves, twigs) is |
| DMC | Duff Moisture Code | Measures moisture in the deeper organic layer |
| DC | Drought Code | Tracks long-term deep soil dryness |
| ISI | Initial Spread Index | Estimates how fast a fire would spread |
| BUI | Buildup Index | Estimates how much fuel is available to burn |
| FWI | Fire Weather Index | Overall fire danger rating combining all factors |

These fire indices come from the **Fire Weather Index (FWI) system**, used by forestry agencies worldwide to assess daily fire danger.

## Key Results

- **Random Forest accuracy: ~90%+** on held-out test data
- **Top predictors:** FWI components (FFMC, ISI, BUI) are the strongest signals, followed by temperature and humidity
- **Clustering insight:** K-Means naturally separates days into three risk tiers that align well with actual fire occurrence rates
- **Seasonal pattern:** July and August show the highest fire rates, driven by peak temperatures and low humidity

## Interactive Demo

The Streamlit app lets you adjust weather parameters with sliders and get an instant fire risk prediction. Useful for live demonstrations.

```bash
streamlit run app.py
```

## Tech Stack

- **Python** - pandas, NumPy, scikit-learn
- **Visualization** - Matplotlib, Seaborn
- **Interactive Demo** - Streamlit
- **Notebook** - Jupyter
