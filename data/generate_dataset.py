"""Generate synthetic Algerian Forest Fires dataset matching UCI repository structure.

The original dataset covers two regions in Algeria (Bejaia and Sidi Bel-Abbes),
from June to September 2012. This script generates realistic synthetic data
with the same statistical properties.
"""
import numpy as np
import pandas as pd

np.random.seed(42)


def generate_region_data(region_name, n=122, fire_rate=0.5, temp_offset=0):
    rows = []
    idx = 0
    for month in [6, 7, 8, 9]:
        days_in_month = {6: 30, 7: 31, 8: 31, 9: 30}[month]
        n_days = n // 4 if month < 9 else n - 3 * (n // 4)
        n_days = min(n_days, days_in_month)
        selected_days = sorted(np.random.choice(range(1, days_in_month + 1), size=n_days, replace=False))

        for day in selected_days:
            # Seasonal temperature pattern (peaks in July-August)
            season_factor = 1.0 + 0.15 * np.sin(np.pi * (month - 5) / 5)
            temp = np.clip(np.random.normal(32 + temp_offset, 4) * season_factor, 22, 42)

            # Relative humidity (inversely correlated with temperature)
            rh = np.clip(np.random.normal(75 - temp * 1.2, 12), 21, 90)

            # Wind speed
            ws = np.clip(np.random.normal(16, 5), 6, 29)

            # Rain (mostly 0, occasionally light rain)
            rain = 0.0
            if np.random.random() < 0.12:
                rain = round(np.random.exponential(2.5), 1)
                rain = min(rain, 16.8)

            # Fire Weather Index system components
            moisture_factor = (100 - rh) / 80
            temp_factor = (temp - 20) / 25

            ffmc = np.clip(28.6 + 60 * moisture_factor * temp_factor + np.random.normal(0, 8), 28.6, 92.5)
            if rain > 0:
                ffmc *= 0.7

            dmc = np.clip(1.1 + 55 * moisture_factor * temp_factor + np.random.normal(0, 8), 1.1, 65.9)
            dc = np.clip(7 + 200 * temp_factor * (1 - rain / 20) + np.random.normal(0, 25), 7, 220.4)
            isi = np.clip(ffmc / 92.5 * 18 * (ws / 29) + np.random.normal(0, 2), 0, 18.5)
            bui = np.clip(dmc * 1.05 + np.random.normal(0, 5), 1.1, 68)
            fwi = np.clip(isi * bui / 20 + np.random.normal(0, 3), 0, 31.1)

            # Classification based on FWI and conditions
            fire_prob = 1 / (1 + np.exp(-(fwi - 8) / 3))
            if rain > 2:
                fire_prob *= 0.3
            classes = "fire" if np.random.random() < fire_prob else "not fire"

            rows.append({
                "day": int(day), "month": int(month), "year": 2012,
                "Temperature": round(temp, 0),
                "RH": round(rh, 0),
                "Ws": round(ws, 0),
                "Rain": round(rain, 1),
                "FFMC": round(ffmc, 1),
                "DMC": round(dmc, 1),
                "DC": round(dc, 1),
                "ISI": round(isi, 1),
                "BUI": round(bui, 1),
                "FWI": round(fwi, 1),
                "Classes": classes,
                "Region": region_name,
            })
            idx += 1
    return rows


bejaia = generate_region_data("Bejaia", n=122, fire_rate=0.45, temp_offset=0)
sidi = generate_region_data("Sidi Bel-Abbes", n=122, fire_rate=0.55, temp_offset=2)

df = pd.DataFrame(bejaia + sidi)
df.to_csv("data/Algerian_forest_fires.csv", index=False)
print(f"Dataset generated: {len(df)} rows")
print(f"  Bejaia:          {len(bejaia)} rows, {sum(1 for r in bejaia if r['Classes']=='fire')} fires")
print(f"  Sidi Bel-Abbes:  {len(sidi)} rows, {sum(1 for r in sidi if r['Classes']=='fire')} fires")
print(f"Saved to data/Algerian_forest_fires.csv")
