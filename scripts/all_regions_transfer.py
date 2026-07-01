"""Does the model generalize to every Ghana region?

For each datasets/<region>/ folder, merge its raw NSRDB yearly CSVs (2 header rows, round the
:30 stamps, daylight 7-18, dropna) — exactly the Accra pipeline's preprocessing — then score two
models on that region's full record (all of it unseen to the Ibadan model):
  * Ibadan RF (trained on 17 yrs of Nigeria data, no Solar Zenith Angle)
  * Accra  RF (trained on 2 yrs of Accra data, uses Solar Zenith Angle)

Run from repo root:  python scripts/all_regions_transfer.py
"""
import glob
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

CLR   = ['Month', 'Day', 'Hour', 'Precipitable Water', 'Dew Point', 'Relative Humidity',
         'Pressure', 'Temperature', 'Wind Direction', 'Wind Speed']
CLR_A = ['Month', 'Day', 'Hour', 'Solar Zenith Angle', 'Precipitable Water', 'Dew Point',
         'Relative Humidity', 'Pressure', 'Temperature', 'Wind Direction', 'Wind Speed']
CLR_T = ['Clearsky DHI', 'Clearsky DNI', 'Clearsky GHI']
CLD   = CLR + CLR_T + ['Cloud Type']
CLD_A = CLR_A + CLR_T + ['Cloud Type']
CLD_T = ['DHI', 'DNI', 'GHI']

# climate zone for interpretation
ZONE = {
    'accra': 'coastal', 'takoradi': 'coastal', 'cape_coast': 'coastal',
    'kumasi': 'forest', 'koforidua': 'forest', 'ho': 'forest', 'sunyani': 'forest',
    'techiman': 'forest', 'goaso': 'forest', 'sefwi_wiawso': 'forest', 'dambai': 'forest',
    'tamale': 'northern', 'bolgatanga': 'northern', 'wa': 'northern',
    'damongo': 'northern', 'nalerigu': 'northern',
}


def adjust_time(row):
    if row['Minute'] == 30:
        return pd.Series({'Hour': 23, 'Minute': 59} if row['Hour'] == 23
                         else {'Hour': row['Hour'] + 1, 'Minute': 0})
    return pd.Series({'Hour': row['Hour'], 'Minute': row['Minute']})


def load_region(region_dir):
    files = sorted(glob.glob(os.path.join(region_dir, '20*.csv')))
    df = pd.concat([pd.read_csv(f, skiprows=2) for f in files], ignore_index=True)
    df[['Hour', 'Minute']] = df.apply(adjust_time, axis=1).astype(int)
    df = df.loc[(df['Hour'] >= 7) & (df['Hour'] <= 18)].dropna().reset_index(drop=True)
    return df, [os.path.splitext(os.path.basename(f))[0] for f in files]


def two_stage(df, model_dir, clr_feats, cld_feats, sc='annual'):
    out = df.copy()
    clr = joblib.load(f'{model_dir}/clr_{sc}_rf.pkl')
    fs, ts = joblib.load(f'{model_dir}/feature_scaler_clr_{sc}_rf.pkl'), joblib.load(f'{model_dir}/target_scaler_clr_{sc}_rf.pkl')
    out[CLR_T] = ts.inverse_transform(clr.predict(fs.transform(out[clr_feats])))
    cld = joblib.load(f'{model_dir}/cld_{sc}_rf.pkl')
    fs, ts = joblib.load(f'{model_dir}/feature_scaler_cld_{sc}_rf.pkl'), joblib.load(f'{model_dir}/target_scaler_cld_{sc}_rf.pkl')
    out[CLD_T] = ts.inverse_transform(cld.predict(fs.transform(out[cld_feats])))
    return out


def nrmse(yt, yp):
    return np.sqrt(mean_squared_error(yt, yp)) / np.mean(yt)


def main():
    regions = sorted(d for d in os.listdir('datasets')
                     if os.path.isdir(os.path.join('datasets', d)) and d in ZONE)
    rows = []
    for r in regions:
        df, years = load_region(os.path.join('datasets', r))
        base = df.drop(columns=CLR_T + CLD_T)
        ib = two_stage(base, 'models', CLR, CLD)
        ac = two_stage(base, 'models/accra', CLR_A, CLD_A)
        y = df[CLD_T].values
        rows.append(dict(
            region=r, zone=ZONE[r], yrs=len(years), rows=len(df),
            GHI_mean=np.mean(y[:, 2]),
            # Ibadan model
            ib_GHI=nrmse(y[:, 2], ib['GHI'].values), ib_GHI_R2=r2_score(y[:, 2], ib['GHI'].values),
            ib_GHI_bias=np.mean(ib['GHI'].values - y[:, 2]),
            ib_DHI=nrmse(y[:, 0], ib['DHI'].values), ib_DHI_R2=r2_score(y[:, 0], ib['DHI'].values),
            ib_DNI=nrmse(y[:, 1], ib['DNI'].values), ib_DNI_R2=r2_score(y[:, 1], ib['DNI'].values),
            # Accra model (out-of-sample except the accra row itself)
            ac_GHI=nrmse(y[:, 2], ac['GHI'].values), ac_GHI_R2=r2_score(y[:, 2], ac['GHI'].values),
            ac_DHI=nrmse(y[:, 0], ac['DHI'].values), ac_DNI=nrmse(y[:, 1], ac['DNI'].values),
        ))
    res = pd.DataFrame(rows).sort_values(['zone', 'ib_GHI'])
    pd.set_option('display.width', 240, 'display.max_columns', None)
    out_csv = 'scripts/all_regions_transfer_results.csv'
    res.to_csv(out_csv, index=False)
    print("Per-region metrics on each region's full record "
          "(nRMSE lower=better; GHI benchmarks: Ibadan-home 0.182, Accra-native 0.195)\n")
    print(res.round(3).to_string(index=False))
    print("\n--- by zone (mean Ibadan-model nRMSE) ---")
    print(res.groupby('zone')[['ib_GHI', 'ib_DHI', 'ib_DNI']].mean().round(3).to_string())
    print(f"\nwrote {out_csv}")


if __name__ == '__main__':
    main()
