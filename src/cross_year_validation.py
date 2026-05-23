"""
Cross-year validation for circuit classification.

Train an SVM circuit classifier on year A and evaluate it on year B.
A high accuracy on year B means the model learned genuine circuit geometry
(which is stable across seasons) rather than something year-specific.

Workflow:
    1. Make sure both years are downloaded into data/raw via get_data.py:
           uv run python -c "from src.get_data import download_entire_season; download_entire_season(2024)"
       (this can take ~1-2 hours because FastF1 rate-limits to 500 calls/hour)

    2. Run this script:
           uv run python src/cross_year_validation.py --train-year 2025 --test-year 2024

The first run extracts telemetry from the FastF1 cache and saves it to
data/processed/objective1_<year>_24rounds_250pts.npz. Subsequent runs reuse it.
"""

import argparse
from pathlib import Path

import fastf1
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR  = BASE_DIR / 'data' / 'raw'
PROC_DIR = BASE_DIR / 'data' / 'processed'
PROC_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(RAW_DIR))

TELEMETRY_PTS = 250
FEATURE_COLS  = ['Speed', 'RPM', 'nGear', 'Throttle', 'Brake', 'DRS']
RANDOM_STATE  = 42


def is_neutralized_lap(lap, track_status):
    """True if a SC/VSC/red-flag event happened DURING this lap.

    The event time must fall between lap_start and lap_end. An earlier version
    used `event_time <= lap_end` which flagged every lap whose end happened
    after the first neutralisation event of the race — effectively throwing
    away entire races as soon as a single early Safety Car appeared.
    """
    if track_status is None or track_status.empty:
        return False
    lap_start = lap['LapStartTime']
    lap_end = lap['LapStartTime'] + lap['LapTime']
    neutral = track_status[track_status['Status'].isin(['3', '4', '5', '6', '7'])]
    return any(lap_start <= row['Time'] <= lap_end for _, row in neutral.iterrows())


def interpolate_lap(lap, n_pts=TELEMETRY_PTS):
    try:
        tel = lap.get_car_data().add_distance()
    except Exception:
        return None
    if tel.empty or tel['Distance'].max() <= 0:
        return None
    grid = np.linspace(0, tel['Distance'].max(), n_pts)
    vectors = []
    for col in FEATURE_COLS:
        sub = tel[['Distance', col]].dropna()
        if len(sub) < 2:
            return None
        vectors.append(np.interp(grid, sub['Distance'].values, sub[col].values))
    return np.concatenate(vectors)


def build_dataset_for_year(year, rounds):
    """Apply the same cleaning + interpolation pipeline as the notebook."""
    rows_X, rows_c, rows_d = [], [], []
    for r in rounds:
        try:
            session = fastf1.get_session(year, r, 'R')
            session.load()
        except Exception as e:
            print(f'  Round {r:>2}: skipped ({str(e)[:50]})')
            continue

        ts = session.track_status if hasattr(session, 'track_status') else None
        laps = session.laps.copy()
        laps = laps[laps['IsAccurate'] == True]
        laps = laps[laps['Deleted']    == False]
        laps = laps[laps['PitOutTime'].isna() & laps['PitInTime'].isna()]
        laps = laps.dropna(subset=['Driver', 'LapTime'])
        # discard laps that took anomalously LONG (incomplete, retirement, red-flag
        # restart, formation lap) or anomalously SHORT (red flag mid-lap, broken
        # telemetry, mis-counted lap). Bounds are relative to the race median.
        median_s = laps['LapTime'].dt.total_seconds().median()
        if not np.isnan(median_s):
            lap_s = laps['LapTime'].dt.total_seconds()
            laps = laps[(lap_s > median_s * 0.7) & (lap_s < median_s * 1.5)]

        ok = 0
        for _, lap in laps.iterrows():
            if is_neutralized_lap(lap, ts):
                continue
            vec = interpolate_lap(lap)
            if vec is None:
                continue
            rows_X.append(vec)
            rows_c.append(session.event['EventName'])
            rows_d.append(str(lap['Driver']))
            ok += 1
        circuit_name = session.event.get('EventName', f'Round{r}')
        print(f'  Round {r:>2}: {circuit_name}: {ok} laps')

    if not rows_X:
        raise RuntimeError(f'No usable laps for year {year}')
    return np.vstack(rows_X), np.array(rows_c), np.array(rows_d)


def load_or_build(year, rounds):
    cache = PROC_DIR / f'objective1_{year}_24rounds_{TELEMETRY_PTS}pts.npz'
    if cache.exists():
        print(f'Loading cached dataset: {cache.name}')
        data = np.load(cache, allow_pickle=True)
        return data['X'], data['y_circuit'], data['y_driver']
    print(f'Building dataset for {year} (this can take ~10 min)...')
    X, y_c, y_d = build_dataset_for_year(year, rounds)
    np.savez_compressed(cache, X=X, y_circuit=y_c, y_driver=y_d)
    print(f'Saved to {cache.name}')
    return X, y_c, y_d


def main():
    parser = argparse.ArgumentParser(description='Cross-year circuit-classification validation.')
    parser.add_argument('--train-year', type=int, required=True, help='Year used to train the SVM (e.g. 2025)')
    parser.add_argument('--test-year',  type=int, required=True, help='Year used to evaluate the SVM (e.g. 2024)')
    parser.add_argument('--rounds',     type=str, default=','.join(str(i) for i in range(1, 25)))
    args = parser.parse_args()

    rounds = [int(r) for r in args.rounds.split(',') if r.strip()]

    print(f'\n--- TRAIN year: {args.train_year} ---')
    X_train, y_train_c, _ = load_or_build(args.train_year, rounds)

    print(f'\n--- TEST year: {args.test_year} ---')
    X_test, y_test_c, _ = load_or_build(args.test_year, rounds)

    common_circuits = sorted(set(y_train_c) & set(y_test_c))
    print()
    print(f'Circuits in {args.train_year}: {sorted(set(y_train_c))}')
    print(f'Circuits in {args.test_year}: {sorted(set(y_test_c))}')
    print(f'Common to both    : {common_circuits}')

    if len(common_circuits) < 2:
        raise SystemExit('Fewer than 2 common circuits between years. Cannot evaluate.')

    train_mask = np.isin(y_train_c, common_circuits)
    test_mask  = np.isin(y_test_c,  common_circuits)
    X_train, y_train_c = X_train[train_mask], y_train_c[train_mask]
    X_test,  y_test_c  = X_test[test_mask],   y_test_c[test_mask]

    print(f'\nTraining SVM on {len(X_train):,} laps from {args.train_year}...')
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('pca',    PCA(n_components=60, random_state=RANDOM_STATE)),
        ('svm',    SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train_c)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test_c, pred)

    print()
    print('=' * 50)
    print(f'CROSS-YEAR CIRCUIT CLASSIFICATION')
    print('=' * 50)
    print(f'Train year   : {args.train_year}  ({len(X_train):,} laps)')
    print(f'Test  year   : {args.test_year}   ({len(X_test):,} laps)')
    print(f'Circuits     : {len(common_circuits)}')
    print(f'Accuracy     : {acc:.3f}')
    print()
    print(classification_report(y_test_c, pred, zero_division=0))


if __name__ == '__main__':
    main()
