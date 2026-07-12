"""
Pooled national "Ghana" model — trains ONE location-aware model set on all 16 Ghana cities
and measures how well it generalizes, vs the Ibadan-transfer baseline and Accra-native upper
bound documented in docs/2026-07-12-ibadan-model-ghana-generalization.md.

Pipeline mirrors "Solar Radiation Prediction - Accra.ipynb" (two-stage clr->cld, RF/CNN/LSTM,
annual/wet/dry) but (a) pools every city and (b) adds Latitude/Longitude/Elevation to the
feature set so one model can distinguish locations.

Outputs:
  models/ghana/                             54 artifacts (2 stages x 3 seasons x 3 algorithms)
  datasets/ghana_pooled/merged_data.csv     the pooled dataset
  <scratch>/ghana_temporal_holdout.csv      protocol B: per-city, per-algorithm, two-stage
  <scratch>/ghana_loco.csv                  protocol C: leave-one-city-out (RF), per-city

Deployable models are trained on a per-city chronological 80% split (temporal-train); the held
out 20% tail is the honest temporal-holdout test (protocol B). Protocol C (leave-one-city-out)
trains fresh RF models on 15 cities and scores the unseen 16th.

Env:
  GHANA_QUICK=1   fast smoke: annual only, 3 epochs, 2 LOCO folds (validates all code paths)
"""
import os, glob, warnings, time, sys
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = r"C:\Users\Dell\Documents\creations\personal\finalYearProject\solar_energy_forecast_nigeria"
os.chdir(ROOT)
SCRATCH = r"C:\Users\Dell\AppData\Local\Temp\claude\C--Users-Dell-Documents-creations-personal-finalYearProject-solar-energy-forecast-nigeria\01d923d1-a52f-451c-8313-b49ebd48c11a\scratchpad"
QUICK = os.environ.get("GHANA_QUICK") == "1"

CLR_F = ['Month','Day','Hour','Latitude','Longitude','Elevation','Solar Zenith Angle',
         'Precipitable Water','Dew Point','Relative Humidity','Pressure','Temperature',
         'Wind Direction','Wind Speed']
CLR_T = ['Clearsky DHI','Clearsky DNI','Clearsky GHI']
CLD_F = CLR_F + CLR_T + ['Cloud Type']
CLD_T = ['DHI','DNI','GHI']
SEASONS = ['annual'] if QUICK else ['annual','wet','dry']
WET_MONTHS = [5,6,7,8,9,10]
EXCLUDE = {'solar_weather_data','Solar_Weather_data','accra_15min','ghana_pooled'}
MODEL_DIR = 'models/ghana'
POOL_DIR = 'datasets/ghana_pooled'
EPOCHS = 3 if QUICK else 40

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import Conv1D, Dense, Input, Dropout, Flatten, MaxPooling1D, LSTM
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF = True
    print("TensorFlow", tf.__version__, "-> CNN/LSTM enabled", flush=True)
except Exception as e:
    TF = False
    print("TensorFlow unavailable -> RF only. Reason:", e, flush=True)

DEEP = ['cnn','lstm'] if TF else []

# ------------------------------------------------------------------ data
def adjust_time(df):
    is30 = df['Minute'].eq(30)
    bump = is30 & df['Hour'].ne(23); last = is30 & df['Hour'].eq(23)
    df.loc[bump,'Hour'] = df.loc[bump,'Hour'] + 1
    df.loc[bump,'Minute'] = 0
    df.loc[last,'Minute'] = 59
    return df

def load_city(c):
    frames=[]
    for fp in sorted(glob.glob(f'datasets/{c}/[0-9][0-9][0-9][0-9].csv')):
        meta = pd.read_csv(fp, nrows=1)
        d = pd.read_csv(fp, skiprows=2)
        d['Latitude']=float(meta['Latitude'][0]); d['Longitude']=float(meta['Longitude'][0])
        d['Elevation']=float(meta['Elevation'][0]); d['City']=c
        frames.append(d)
    return adjust_time(pd.concat(frames, ignore_index=True))

def clean(df, drop_ff4=False):
    df = df.loc[(df['Hour']>=7)&(df['Hour']<=18)].replace([np.inf,-np.inf],np.nan)
    if drop_ff4: df = df.query("`Fill Flag` != 4")
    return df

def season_filter(df, sc):
    if sc=='annual': return df
    if sc=='wet':    return df[df['Month'].isin(WET_MONTHS)]
    return df[~df['Month'].isin(WET_MONTHS)]

def temporal_split(df, frac=0.8):
    """Per-city chronological split: first `frac` -> train, tail -> holdout."""
    tr, te = [], []
    for c, g in df.groupby('City'):
        g = g.sort_values(['Year','Month','Day','Hour']).reset_index(drop=True)
        k = int(len(g)*frac)
        tr.append(g.iloc[:k]); te.append(g.iloc[k:])
    return pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)

# ------------------------------------------------------------------ metrics
def compute_metrics(y_true, y_pred, targets):
    rows=[]
    for i,t in enumerate(targets):
        yt=np.asarray(y_true)[:,i]; yp=np.asarray(y_pred)[:,i]
        rmse=np.sqrt(mean_squared_error(yt,yp)); mae=mean_absolute_error(yt,yp); mean=yt.mean()
        rows.append(dict(Target=t, RMSE=rmse, MAE=mae,
                         nRMSE=rmse/mean if mean else np.nan, R2=r2_score(yt,yp)))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ modelling
def _p(stage, scenario, kind, mdir=MODEL_DIR):
    return (f"{mdir}/{stage}_{scenario}_{kind}",
            f"{mdir}/feature_scaler_{stage}_{scenario}_{kind}.pkl",
            f"{mdir}/target_scaler_{stage}_{scenario}_{kind}.pkl")

def _build_deep(kind, n):
    if kind=='cnn':
        return Sequential([Input((n,1)),
            Conv1D(64,2,activation='relu',padding='same'), MaxPooling1D(2),
            Conv1D(128,2,activation='relu',padding='same'), MaxPooling1D(2),
            Conv1D(256,2,activation='relu',padding='same'),
            Flatten(), Dense(128,activation='relu'), Dropout(0.5), Dense(3)])
    return Sequential([Input((1,n)),
        LSTM(100,return_sequences=True), Dropout(0.3),
        LSTM(100,return_sequences=True), Dropout(0.3),
        LSTM(100), Dropout(0.3), Dense(3)])

def _reshape(kind, X):
    if kind=='cnn':  return X.reshape((X.shape[0], X.shape[1], 1))
    if kind=='lstm': return X.reshape((X.shape[0], 1, X.shape[1]))
    return X

def train_and_save(kind, stage, scenario, train_df, mdir=MODEL_DIR, save=True):
    feats = CLR_F if stage=='clr' else CLD_F
    tgts  = CLR_T if stage=='clr' else CLD_T
    d = season_filter(clean(train_df, drop_ff4=(stage=='cld')), scenario)
    d = d[feats+tgts].replace([np.inf,-np.inf],np.nan).dropna()
    X, y = d[feats], d[tgts]
    fs = StandardScaler().fit(X); ts = MinMaxScaler().fit(y)
    mp, fp, tp = _p(stage, scenario, kind, mdir)
    if kind=='rf':
        m = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        m.fit(fs.transform(X), ts.transform(y))
        if save: joblib.dump(m, mp+'.pkl')
        obj = m
    else:
        Xtr, Xva, ytr, yva = train_test_split(fs.transform(X), ts.transform(y),
                                              test_size=0.1, random_state=42)
        m = _build_deep(kind, X.shape[1]); m.compile(optimizer='adam', loss='mse', metrics=['mse'])
        cbs=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
             ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-4)]
        m.fit(_reshape(kind,Xtr), ytr, epochs=EPOCHS, batch_size=64,
              validation_data=(_reshape(kind,Xva), yva), callbacks=cbs, verbose=0)
        if save: m.save(mp+'.keras')
        obj = m
    if save:
        joblib.dump(fs, fp); joblib.dump(ts, tp)
    return obj, fs, ts

def load_bundle(stage, scenario, kind, mdir=MODEL_DIR):
    mp, fp, tp = _p(stage, scenario, kind, mdir)
    model = joblib.load(mp+'.pkl') if kind=='rf' else load_model(mp+'.keras')
    return model, joblib.load(fp), joblib.load(tp)

def predict_stage(kind, bundle, df, feats):
    m, fs, ts = bundle
    Xs = fs.transform(df[feats])
    p = m.predict(_reshape(kind, Xs), verbose=0) if kind!='rf' else m.predict(Xs)
    return ts.inverse_transform(p)

def two_stage(kind, scenario, df, bundles=None, mdir=MODEL_DIR):
    """bundles = {'clr':..,'cld':..} to reuse in-memory; else load from disk."""
    out = df.copy()
    clr_b = bundles['clr'] if bundles else load_bundle('clr', scenario, kind, mdir)
    out[CLR_T] = predict_stage(kind, clr_b, out, CLR_F)
    cld_b = bundles['cld'] if bundles else load_bundle('cld', scenario, kind, mdir)
    return predict_stage(kind, cld_b, out, CLD_F)

# ================================================================== run
def main():
    t0=time.time()
    os.makedirs(MODEL_DIR, exist_ok=True); os.makedirs(POOL_DIR, exist_ok=True)
    cities = [d for d in sorted(os.listdir('datasets'))
              if os.path.isdir(f'datasets/{d}') and d not in EXCLUDE
              and glob.glob(f'datasets/{d}/[0-9][0-9][0-9][0-9].csv')]
    print(f"[{time.time()-t0:6.0f}s] Cities ({len(cities)}): {cities}", flush=True)

    pool = pd.concat([load_city(c) for c in cities], ignore_index=True)
    pool.to_csv(f'{POOL_DIR}/merged_data.csv', index=False)
    train_df, hold_df = temporal_split(pool, 0.8)
    train_df.to_csv(f'{POOL_DIR}/training_data.csv', index=False)
    hold_df.to_csv(f'{POOL_DIR}/validation_data.csv', index=False)
    print(f"[{time.time()-t0:6.0f}s] Pool={len(pool)}  train={len(train_df)}  holdout={len(hold_df)}", flush=True)

    # ---- Protocol A/B: deployable full grid trained on temporal-train, scored on holdout tail
    algos = ['rf'] + DEEP
    for kind in algos:
        for stage in ('clr','cld'):
            for sc in SEASONS:
                train_and_save(kind, stage, sc, train_df)
        print(f"[{time.time()-t0:6.0f}s] trained+saved {kind} (all stages/seasons)", flush=True)

    # protocol B eval: per-city, per-algorithm, two-stage actual DHI/DNI/GHI (annual)
    rows=[]
    for kind in algos:
        for sc in SEASONS:
            for c in cities:
                sub = clean(hold_df[hold_df['City']==c], drop_ff4=True).dropna(subset=CLD_F+CLD_T)
                if len(sub) < 50: continue
                pred = two_stage(kind, sc, sub)
                mt = compute_metrics(sub[CLD_T].values, pred, CLD_T)
                for _,r in mt.iterrows():
                    rows.append(dict(protocol='temporal', model=kind, scenario=sc, city=c,
                                     lat=sub['Latitude'].iloc[0], n=len(sub),
                                     target=r['Target'], RMSE=r['RMSE'], nRMSE=r['nRMSE'], R2=r['R2']))
    B = pd.DataFrame(rows); B.to_csv(f'{SCRATCH}/ghana_temporal_holdout.csv', index=False)
    print(f"[{time.time()-t0:6.0f}s] Protocol B (temporal holdout) done, {len(B)} rows", flush=True)

    # ---- Protocol C: leave-one-city-out, RF only, two-stage actual
    loco_cities = cities[:2] if QUICK else cities
    rows=[]
    for held in loco_cities:
        tr = pool[pool['City']!=held]
        bundles = {sc: {stage: train_and_save('rf', stage, sc, tr, save=False)
                        for stage in ('clr','cld')} for sc in SEASONS}
        sub = clean(pool[pool['City']==held], drop_ff4=True).dropna(subset=CLD_F+CLD_T)
        for sc in SEASONS:
            ssub = season_filter(sub, sc)
            if len(ssub) < 50: continue
            pred = two_stage('rf', sc, ssub, bundles=bundles[sc])
            mt = compute_metrics(ssub[CLD_T].values, pred, CLD_T)
            for _,r in mt.iterrows():
                rows.append(dict(protocol='loco', model='rf', scenario=sc, city=held,
                                 lat=ssub['Latitude'].iloc[0], n=len(ssub),
                                 target=r['Target'], RMSE=r['RMSE'], nRMSE=r['nRMSE'], R2=r['R2']))
        print(f"[{time.time()-t0:6.0f}s]   LOCO fold done: {held}", flush=True)
    C = pd.DataFrame(rows); C.to_csv(f'{SCRATCH}/ghana_loco.csv', index=False)
    print(f"[{time.time()-t0:6.0f}s] Protocol C (LOCO) done, {len(C)} rows", flush=True)

    # ---- summary
    def summ(df, label):
        if df.empty: return
        a = df[(df['scenario']=='annual')]
        print(f"\n== {label} (annual, mean over cities) ==")
        for t in CLD_T:
            s = a[a['target']==t]
            for k in sorted(s['model'].unique()):
                sk = s[s['model']==k]
                print(f"  {t:4s} {k:4s}: RMSE={sk['RMSE'].mean():6.1f}  nRMSE={sk['nRMSE'].mean():.3f}  R2={sk['R2'].mean():.3f}")
    summ(B, "PROTOCOL B temporal holdout")
    summ(C, "PROTOCOL C leave-one-city-out")
    print(f"\nRef Ibadan->Ghana (annual RF): GHI 118.7 / DNI 145.9 / DHI 85.6")
    n = len(glob.glob(f'{MODEL_DIR}/*.pkl'))+len(glob.glob(f'{MODEL_DIR}/*.keras'))
    print(f"Saved artifacts in {MODEL_DIR}: {n}")
    print(f"DONE in {time.time()-t0:.0f}s  (QUICK={QUICK})", flush=True)

if __name__ == "__main__":
    main()
