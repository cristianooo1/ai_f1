# 🏎️ ai_f1: Predictive Modeling of High-Frequency F1 Telemetry

This repository contains a Machine Learning project developed for our **Artificial Intelligence Techniques** class. We are using the `fastf1` API to extract and analyze high-frequency Formula 1 telemetry data. 

My project partner and I have split our work into two distinct objectives across different branches:

### 🎯 Objectives
1. **Predicting the Tyre Compound** (Current Branch)
2. **Classifying the Circuit and Driver** ([circuit_driver branch](https://github.com/cristianooo1/ai_f1/tree/circuit_driver))

## Setup

### Step 1: Install `uv` 

Follow the tutorial from:

https://docs.astral.sh/uv/getting-started/installation/

### Step 2: setup the project 
Choose where you want to clone the project:
```
git clone git@github.com:cristianooo1/ai_f1.git
cd ai_f1
uv sync
```

### Step 3: get the data
From the root of the folder `/path_to/ai_f1` run:
```
uv run src/get_data.py
```

> [!WARNING]  
> Servers only allow **500 requests/hour**! the script will **intetionally pause/fail** around Round 10. If you see `"API Rate Limit Reached"` message, wait approx 60 minutes and run the above command again. You might need to run the script in 2-3 batches. Make sure you have 4-5 GB of free disk space!


### Step 4: test notebooks
1. Open `notebooks/info_tables_available.ipynb`
2. In the top right corner click **Select Kernel -> Python Environments** and selected the one named `ai-f1` from `.venv/bin/python`
3. Run all the cells; you should see all the available tables there

### Step 5 optional: visualize data in a better way
1. If you are using VSCODE, install **Data Wrangler** extension (the one from microsoft)
2. After running all the cells, at the top of the file click on  **View data** and open one of the existing workspace tables to visualize the data 

## Available Tables:
- **Laps**: 'Time', 'Driver', 'DriverNumber', 'LapTime', 'LapNumber', 'Stint', 'PitOutTime', 'PitInTime', 'Sector1Time', 'Sector2Time', 'Sector3Time', 'Sector1SessionTime', 'Sector2SessionTime', 'Sector3SessionTime', 'SpeedI1', 'SpeedI2', 'SpeedFL', 'SpeedST', 'IsPersonalBest', 'Compound', 'TyreLife', 'FreshTyre', 'Team', 'LapStartTime', 'LapStartDate', 'TrackStatus', 'Position', 'Deleted', 'DeletedReason', 'FastF1Generated', 'IsAccurate'
- **Car Telemetry**: 'Date', 'RPM', 'Speed', 'nGear', 'Throttle', 'Brake', 'DRS', 'Source', 'Time', 'SessionTime', 'Distance'
- **GPS Position**: 'Date', 'Status', 'X', 'Y', 'Z', 'Source', 'Time', 'SessionTime'
- **Weather**: 'Time', 'AirTemp', 'Humidity', 'Pressure', 'Rainfall', 'TrackTemp', 'WindDirection', 'WindSpeed'
- **Track Status**: 'Time', 'Status', 'Message'
- **Race Control Messages**: 'Time', 'Category', 'Message', 'Status', 'Flag', 'Scope', 'Sector', 'RacingNumber', 'Lap'


## OBJECTIVE 1: Tyre Compound Prediction

This branch focuses on predicting the tyre compound **(Soft, Medium, or Hard)** of an F1 car using race telemetry and lap-level performance data.

### Methodology

#### Feature Engineering
Raw telemetry and lap data are transformed into predictive features through:

**Data Filtering**: Removes wet/intermediate tyre sessions, safety car periods, and pit in/out laps.

**Vehicle State Estimation**: Estimates dynamic fuel mass to approximate real-time car weight and cornering energy.

**Pace Normalization**: Computes Delta_to_Field_Best using an EMA of the three fastest cars on track to reduce race-specific pace effects.

**Telemetry Aggregation**: Converts high-frequency signals (speed, RPM, throttle, brake) into lap-level metrics such as:
- Full-throttle percentage
- Brake event count
- Maximum deceleration

**Tyre Degradation Features**: Rolling stint-based statistics that capture gradual performance loss and tyre wear.

#### Model
**Algorithm**: XGBoost Multi-Class Classifier

**Classes**: Hard (0), Medium (1), Soft (2)

**Validation**: Leave-One-Race-Out Cross-Validation (LORO)

**Hyperparameter Tuning**: Optuna optimization

**Class Imbalance Handling**: Balanced sample weighting with additional emphasis on the minority Soft tyre class

#### Evaluation

Model performance is assessed using:
- Macro F1-Score
- Per-class precision, recall, and F1-score
- Aggregated confusion matrices across all races

#### Explainability

**SHAP** (SHapley Additive Explanations) is used to identify the telemetry and performance features that most strongly influence tyre compound predictions.