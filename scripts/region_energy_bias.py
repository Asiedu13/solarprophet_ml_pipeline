"""Does per-region bias correction improve the ENERGY estimate?

For each Ghana region with >=2 years of data:
  1. Run the Ibadan two-stage RF to predict DHI/DNI/GHI (no zenith feature).
  2. Fit a per-region, per-component LINEAR bias correction (a*pred + b) on the
     EARLIER year(s) and apply it to the held-out LAST year (no leakage).
  3. Feed three radiation sets -- actual, raw-predicted, corrected-predicted --
     through the SAME PVLIB chain the Ibadan notebook uses (Trina TSM-500 module +
     Fronius Primo GEN24 inverter, tilt=lat, azimuth=180, haydavies transposition,
     albedo 0.155, faiman cell temp, ModelChain.run_model_from_poa, aoi_model='no_loss'),
     but at each region's OWN lat/lon/elevation and Ghana local time (GMT).
  4. Compare annual AC energy (kWh) and hourly AC error against the actual-radiation
     energy. If bias correction works, the corrected estimate is closer to actual.

Run from repo root:  python scripts/region_energy_bias.py
Prereqs: models/ (Ibadan RF), datasets/<region>/ (NSRDB CSVs), datasets/CEC_*.csv.
Docs: docs/<placement TBD>.
"""
import glob
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import pvlib
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.pvsystem import PVSystem
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

warnings.filterwarnings("ignore")

# --- Ibadan (no-zenith) feature contracts ---
CLR = ['Month', 'Day', 'Hour', 'Precipitable Water', 'Dew Point', 'Relative Humidity',
       'Pressure', 'Temperature', 'Wind Direction', 'Wind Speed']
CLR_T = ['Clearsky DHI', 'Clearsky DNI', 'Clearsky GHI']
CLD = CLR + CLR_T + ['Cloud Type']
CLD_T = ['DHI', 'DNI', 'GHI']

GHANA_TZ = 'Africa/Accra'      # GMT, no DST -- NSRDB fetched with utc=false (local standard time)
MODULE_KEY = 'Trina_Solar_TSM_500DE18M_II_'
INVERTER_KEY = 'Fronius_International_GmbH__Primo_GEN24_3_8_208_240_Plus__240V_'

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


def read_meta(path):
    """lat, lon, elevation from the NSRDB metadata row (line 2)."""
    meta = pd.read_csv(path, nrows=1)
    return float(meta['Latitude'][0]), float(meta['Longitude'][0]), float(meta['Elevation'][0])


def load_region(region_dir):
    files = sorted(glob.glob(os.path.join(region_dir, '20*.csv')))
    lat, lon, elev = read_meta(files[0])
    df = pd.concat([pd.read_csv(f, skiprows=2) for f in files], ignore_index=True)
    df[['Hour', 'Minute']] = df.apply(adjust_time, axis=1).astype(int)
    df = df.loc[(df['Hour'] >= 7) & (df['Hour'] <= 18)].dropna().reset_index(drop=True)
    years = sorted(df['Year'].unique())
    return df, years, lat, lon, elev


def dt_index(df):
    idx = pd.to_datetime(df[['Year', 'Month', 'Day', 'Hour', 'Minute']])
    return idx.dt.tz_localize(GHANA_TZ, ambiguous='NaT', nonexistent='shift_forward')


class Ibadan:
    """Loads the two-stage Ibadan RF once; predicts DHI/DNI/GHI for any frame."""
    def __init__(self, model_dir='models', sc='annual'):
        self.clr = joblib.load(f'{model_dir}/clr_{sc}_rf.pkl')
        self.clr_fs = joblib.load(f'{model_dir}/feature_scaler_clr_{sc}_rf.pkl')
        self.clr_ts = joblib.load(f'{model_dir}/target_scaler_clr_{sc}_rf.pkl')
        self.cld = joblib.load(f'{model_dir}/cld_{sc}_rf.pkl')
        self.cld_fs = joblib.load(f'{model_dir}/feature_scaler_cld_{sc}_rf.pkl')
        self.cld_ts = joblib.load(f'{model_dir}/target_scaler_cld_{sc}_rf.pkl')

    def predict(self, df):
        out = df.copy()
        out[CLR_T] = self.clr_ts.inverse_transform(self.clr.predict(self.clr_fs.transform(out[CLR])))
        out[CLD_T] = self.cld_ts.inverse_transform(self.cld.predict(self.cld_fs.transform(out[CLD])))
        return out[CLD_T]


def build_chain(lat, lon, elev, module, inverter, temp_params):
    location = Location(latitude=lat, longitude=lon, tz=GHANA_TZ, altitude=elev, name='site')
    system = PVSystem(surface_tilt=lat, surface_azimuth=180,
                      module_parameters=module, inverter_parameters=inverter,
                      temperature_model_parameters=temp_params,
                      modules_per_string=1, strings_per_inverter=1)
    return location, ModelChain(system, location, aoi_model='no_loss')


def ac_series(rad, weather, index, location, modelchain):
    """Run the notebook's POA->AC chain for a DHI/DNI/GHI frame. Returns AC watts."""
    solpos = location.get_solarposition(index)
    dni_extra = pvlib.irradiance.get_extra_radiation(index)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=location.latitude, surface_azimuth=180,
        solar_zenith=solpos['apparent_zenith'], solar_azimuth=solpos['azimuth'],
        dni=rad['DNI'].values, ghi=rad['GHI'].values, dhi=rad['DHI'].values,
        dni_extra=dni_extra, albedo=0.155, model='haydavies')
    tcell = pvlib.temperature.faiman(poa_global=poa['poa_global'],
                                     temp_air=weather['Temperature'].values,
                                     wind_speed=weather['Wind Speed'].values)
    tcell.name = 'cell_temperature'
    data = pd.concat([poa[['poa_global', 'poa_direct', 'poa_diffuse']], tcell], axis=1)
    data['temp_air'] = weather['Temperature'].values
    data['wind_speed'] = weather['Wind Speed'].values
    modelchain.run_model_from_poa(data)
    return modelchain.results.ac


def energy_kwh(ac):
    # hourly steps -> 1 W for 1 h = 1 Wh; clip inverter night-tare negatives to 0.
    return float(np.nansum(np.clip(ac.values, 0, None)) / 1000.0)


def main():
    print("loading Ibadan two-stage RF (this can take a minute)...", flush=True)
    ib = Ibadan()
    modules = pvlib.pvsystem.retrieve_sam(path='datasets/CEC_Modules.csv')
    inverters = pvlib.pvsystem.retrieve_sam(path='datasets/CEC_Inverters.csv')
    module = modules[MODULE_KEY]
    inverter = inverters[INVERTER_KEY]
    temp_params = TEMPERATURE_MODEL_PARAMETERS['sapm']['open_rack_glass_glass']

    regions = sorted(d for d in os.listdir('datasets')
                     if os.path.isdir(os.path.join('datasets', d)) and d in ZONE)
    rows = []
    for r in regions:
        df, years, lat, lon, elev = load_region(os.path.join('datasets', r))
        if len(years) < 2:
            print(f"-- {r}: only {len(years)} year(s); skipped (need >=2 for a clean split)")
            continue
        test_year = years[-1]
        cal = df[df['Year'].isin(years[:-1])].reset_index(drop=True)
        test = df[df['Year'] == test_year].reset_index(drop=True)

        # predict raw on both splits
        cal_pred = ib.predict(cal.drop(columns=CLR_T + CLD_T))
        test_pred = ib.predict(test.drop(columns=CLR_T + CLD_T))

        # Two per-region corrections fit on the calibration year(s), applied to test:
        #   offset  = pure bias removal  (pred + mean(actual-pred))   -- gentle
        #   linear  = full recalibration (a*pred + b)                 -- can rescale slope
        off = test_pred.copy()
        lin = test_pred.copy()
        for t in CLD_T:
            b0 = float(np.mean(cal[t].values - cal_pred[t].values))
            off[t] = np.clip(test_pred[t].values + b0, 0, None)
            a, b = np.polyfit(cal_pred[t].values, cal[t].values, 1)
            lin[t] = np.clip(a * test_pred[t].values + b, 0, None)

        # gate: how biased is the model on the calibration year(s)? (relative GHI bias)
        cal_ghi_bias_pct = 100 * np.mean(cal_pred['GHI'].values - cal['GHI'].values) / np.mean(cal['GHI'].values)

        # PVLIB energy for the test year: actual vs raw vs offset-corrected vs linear-corrected
        idx = dt_index(test)
        keep = idx.notna().values
        idx = pd.DatetimeIndex(idx[keep])
        test = test[keep].reset_index(drop=True)
        test_pred = test_pred[keep].reset_index(drop=True)
        off = off[keep].reset_index(drop=True)
        lin = lin[keep].reset_index(drop=True)
        location, mc = build_chain(lat, lon, elev, module, inverter, temp_params)

        ac_act = ac_series(test[CLD_T], test, idx, location, mc)
        ac_raw = ac_series(test_pred, test, idx, location, mc)
        ac_off = ac_series(off, test, idx, location, mc)
        ac_lin = ac_series(lin, test, idx, location, mc)

        e_act = energy_kwh(ac_act)
        e_raw, e_off, e_lin = energy_kwh(ac_raw), energy_kwh(ac_off), energy_kwh(ac_lin)

        def hourly(ac):
            d = np.clip(ac.values, 0, None) - np.clip(ac_act.values, 0, None)
            d = d[~np.isnan(d)]
            return np.sqrt(np.mean(d ** 2))

        # gated policy: only trust the offset correction where the calibration bias is material
        GATE = 2.0  # percent
        gated_err = (100 * (e_off - e_act) / e_act) if abs(cal_ghi_bias_pct) > GATE \
            else (100 * (e_raw - e_act) / e_act)

        rows.append(dict(
            region=r, zone=ZONE[r], test_year=int(test_year), rows=len(idx),
            E_actual=e_act, E_raw=e_raw, E_offset=e_off, E_linear=e_lin,
            cal_ghi_bias_pct=cal_ghi_bias_pct,
            raw_err_pct=100 * (e_raw - e_act) / e_act,
            offset_err_pct=100 * (e_off - e_act) / e_act,
            linear_err_pct=100 * (e_lin - e_act) / e_act,
            gated_err_pct=gated_err, corrected=abs(cal_ghi_bias_pct) > GATE,
            ac_rmse_raw=hourly(ac_raw), ac_rmse_offset=hourly(ac_off), ac_rmse_linear=hourly(ac_lin),
        ))
        print(f"-- {r:13s} {test_year}: actual {e_act:7.1f} | raw {e_raw:7.1f} "
              f"({rows[-1]['raw_err_pct']:+5.1f}%) | offset {e_off:7.1f} "
              f"({rows[-1]['offset_err_pct']:+5.1f}%) | linear {e_lin:7.1f} "
              f"({rows[-1]['linear_err_pct']:+5.1f}%) kWh", flush=True)

    res = pd.DataFrame(rows).sort_values(['zone', 'region'])
    out_csv = 'scripts/region_energy_bias_results.csv'
    res.to_csv(out_csv, index=False)
    pd.set_option('display.width', 240, 'display.max_columns', None)
    print("\n=== Annual AC energy on the held-out year (kWh, one 500W module) ===")
    print(res.round(2).to_string(index=False))
    print("\n=== mean |energy error| %: raw vs offset vs linear vs gated-offset ===")
    summary = pd.DataFrame({
        'metric': ['mean |energy err| %', 'mean hourly AC RMSE (W)'],
        'raw': [res['raw_err_pct'].abs().mean(), res['ac_rmse_raw'].mean()],
        'offset': [res['offset_err_pct'].abs().mean(), res['ac_rmse_offset'].mean()],
        'linear': [res['linear_err_pct'].abs().mean(), res['ac_rmse_linear'].mean()],
        'gated': [res['gated_err_pct'].abs().mean(), np.nan],
    })
    print(summary.round(2).to_string(index=False))
    for name in ['offset', 'linear', 'gated']:
        won = (res[f'{name}_err_pct'].abs() < res['raw_err_pct'].abs()).sum()
        tie = (res[f'{name}_err_pct'].abs() == res['raw_err_pct'].abs()).sum()
        worse = len(res) - won - tie
        print(f"{name:7s} vs raw on |energy err|:  better {won}  /  same {tie}  /  worse {worse}")
    print("\n--- by zone (mean |energy err| %) ---")
    print(res.assign(raw=res['raw_err_pct'].abs(), offset=res['offset_err_pct'].abs(),
                     linear=res['linear_err_pct'].abs(), gated=res['gated_err_pct'].abs())
             .groupby('zone')[['raw', 'offset', 'linear', 'gated']].mean().round(2).to_string())
    print(f"\ncorrected (gate |cal GHI bias|>2%): "
          + ", ".join(res.loc[res['corrected'], 'region']))
    print(f"wrote {out_csv}")


if __name__ == '__main__':
    main()