"""Ibadan -> Ghana transfer test (+ bias correction).

Trains nothing. Loads the already-trained two-stage annual Random-Forest models and:
  1. Benchmarks three configs on identical daylight+dropna preprocessing:
       (1) Ibadan RF -> Ibadan 2022   (home baseline)
       (2) Ibadan RF -> Accra 2019    (cross-region transfer)
       (3) Accra  RF -> Accra 2019    (per-region native, upper bound)
  2. Tests whether a simple LOCAL bias correction — fit on Accra 2017-2018 and applied to the
     unseen 2019 hold-out (no leakage) — closes the transfer model's GHI gap vs native.

Run from the repo root:
    python scripts/ghana_transfer_test.py

Prereqs: models/ (run "notebooks/Solar Radiation Prediction.ipynb") and
         models/accra/ (run "notebooks/Solar Radiation Prediction - Accra.ipynb").
Docs: docs/2026-07-01-ibadan-model-ghana-transfer.md
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- feature contracts ---
CLR   = ['Month', 'Day', 'Hour', 'Precipitable Water', 'Dew Point', 'Relative Humidity',
         'Pressure', 'Temperature', 'Wind Direction', 'Wind Speed']       # Ibadan (no zenith)
CLR_A = ['Month', 'Day', 'Hour', 'Solar Zenith Angle', 'Precipitable Water', 'Dew Point',
         'Relative Humidity', 'Pressure', 'Temperature', 'Wind Direction', 'Wind Speed']  # Accra
CLR_T = ['Clearsky DHI', 'Clearsky DNI', 'Clearsky GHI']
CLD   = CLR + CLR_T + ['Cloud Type']
CLD_A = CLR_A + CLR_T + ['Cloud Type']
CLD_T = ['DHI', 'DNI', 'GHI']

IBADAN_VAL = 'datasets/validation_data.csv'         # 2022
ACCRA_TRAIN = 'datasets/accra/training_data.csv'    # 2017-2018 (bias-correction calibration)
ACCRA_VAL  = 'datasets/accra/validation_data.csv'   # 2019 (unseen test)


def prep(path):
    df = pd.read_csv(path)
    return df.loc[(df['Hour'] >= 7) & (df['Hour'] <= 18)].dropna().reset_index(drop=True)


def two_stage(df, model_dir, clr_feats, cld_feats, sc='annual'):
    out = df.copy()
    clr = joblib.load(f'{model_dir}/clr_{sc}_rf.pkl')
    fs  = joblib.load(f'{model_dir}/feature_scaler_clr_{sc}_rf.pkl')
    ts  = joblib.load(f'{model_dir}/target_scaler_clr_{sc}_rf.pkl')
    out[CLR_T] = ts.inverse_transform(clr.predict(fs.transform(out[clr_feats])))
    cld = joblib.load(f'{model_dir}/cld_{sc}_rf.pkl')
    fs  = joblib.load(f'{model_dir}/feature_scaler_cld_{sc}_rf.pkl')
    ts  = joblib.load(f'{model_dir}/target_scaler_cld_{sc}_rf.pkl')
    out[CLD_T] = ts.inverse_transform(cld.predict(fs.transform(out[cld_feats])))
    return out


def metrics(y_true, y_pred, label):
    rows = []
    for i, t in enumerate(CLD_T):
        yt, yp = y_true[:, i], y_pred[:, i]
        rmse = np.sqrt(mean_squared_error(yt, yp))
        rows.append(dict(config=label, Target=t, RMSE=rmse, MAE=mean_absolute_error(yt, yp),
                         nRMSE=rmse / np.mean(yt), R2=r2_score(yt, yp),
                         bias=np.mean(yp - yt)))
    return pd.DataFrame(rows)


def main():
    # ---- Part 1: three-config benchmark ----
    ib = prep(IBADAN_VAL)
    ac = prep(ACCRA_VAL)
    ib_pred = two_stage(ib.drop(columns=CLR_T + CLD_T), 'models', CLR, CLD)
    tr_pred = two_stage(ac.drop(columns=CLR_T + CLD_T), 'models', CLR, CLD)
    na_pred = two_stage(ac.drop(columns=CLR_T + CLD_T), 'models/accra', CLR_A, CLD_A)

    bench = pd.concat([
        metrics(ib[CLD_T].values, ib_pred[CLD_T].values, '1. Ibadan->Ibadan 2022 (home)'),
        metrics(ac[CLD_T].values, tr_pred[CLD_T].values, '2. Ibadan->Accra 2019 (transfer)'),
        metrics(ac[CLD_T].values, na_pred[CLD_T].values, '3. Accra->Accra 2019 (native)'),
    ], ignore_index=True)

    print(f"Ibadan 2022 rows: {len(ib)} | Accra 2019 rows: {len(ac)}\n")
    print("=== Part 1: three-config benchmark ===")
    print(bench.round(3).to_string(index=False))

    # ---- Part 2: local bias correction (fit on Accra 2017-2018, test on 2019) ----
    cal = prep(ACCRA_TRAIN)
    cal_pred = two_stage(cal.drop(columns=CLR_T + CLD_T), 'models', CLR, CLD)

    print("\n=== Part 2: GHI/DHI/DNI bias correction (fit on Accra 2017-2018) ===")
    scale, linfit = {}, {}
    for t in CLD_T:
        a, p = cal[t].values, cal_pred[t].values
        scale[t] = float(np.sum(a * p) / np.sum(p * p))        # least-squares through origin
        linfit[t] = np.polyfit(p, a, 1)                        # slope, intercept
    print("calibration factors:")
    for t in CLD_T:
        print(f"  {t}: scale={scale[t]:.4f} | linear a={linfit[t][0]:.4f} b={linfit[t][1]:+.2f}")

    raw = tr_pred[CLD_T].values.copy()
    sc_corr = raw * np.array([scale[t] for t in CLD_T])
    lin_corr = np.column_stack([np.clip(linfit[t][0] * raw[:, i] + linfit[t][1], 0, None)
                                for i, t in enumerate(CLD_T)])

    comp = pd.concat([
        metrics(ac[CLD_T].values, raw,      'transfer (raw)'),
        metrics(ac[CLD_T].values, sc_corr,  'transfer + scale'),
        metrics(ac[CLD_T].values, lin_corr, 'transfer + linear'),
        metrics(ac[CLD_T].values, na_pred[CLD_T].values, 'native (target)'),
    ], ignore_index=True)

    print("\nnRMSE by correction (lower=better):")
    print(comp.pivot(index='config', columns='Target', values='nRMSE')
              .reindex(['transfer (raw)', 'transfer + scale', 'transfer + linear', 'native (target)'])
              .round(3).to_string())
    print("\nGHI detail (the component that needed help):")
    print(comp[comp.Target == 'GHI'][['config', 'RMSE', 'MAE', 'nRMSE', 'R2', 'bias']]
              .round(3).to_string(index=False))


if __name__ == '__main__':
    main()