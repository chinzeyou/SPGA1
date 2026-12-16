import numpy as np
import pandas as pd


pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

df = pd.read_csv('pv_dataset_cleaned.csv')

# Summary by Site
print("Summary by site")
print(df.groupby('Site')[['Irradiance_Wm2', 'Panel_Temp_C', 'Output_kW']].agg(['mean', 'median', 'std']))

# Correlation analysis
print("\n Correlation Analysis")
print(df[['Irradiance_Wm2', 'Ambient_Temp_C', 'Panel_Temp_C', 'Output_kW']].corr())

df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

RATED_KW = 20.0  # Nominal array rating (kWp) at STC (1000 W/m^2)
TARIFF_RM = 0.57

daily_records = []
for (site, date), grp in df.groupby(['Site', 'Date']):
    grp = grp.sort_values('Hour')
    energy_kwh = np.trapezoid(grp['Output_kW'], grp['Hour'])
    irrad_kwh_m2 = np.trapezoid(grp['Irradiance_Wm2'], grp['Hour']) / 1000.0
    pr = energy_kwh / (RATED_KW * irrad_kwh_m2)
    daily_records.append({
        'Site': site,
        'Date': date,
        'Energy_kWh': energy_kwh,
        'Irradiation_kWh_m2': irrad_kwh_m2,
        'PR': pr
    })

daily_df = pd.DataFrame(daily_records)

site_summary = daily_df.groupby('Site').agg(
    Mean_Daily_Energy_kWh=('Energy_kWh', 'mean'),
    Total_Monthly_Energy_kWh=('Energy_kWh', 'sum'),
    Mean_Daily_Irrad_kWh_m2=('Irradiation_kWh_m2', 'mean'),
    Mean_PR=('PR', 'mean')
)
site_summary['Savings_RM'] = site_summary['Total_Monthly_Energy_kWh'] * TARIFF_RM

print("\n=== 3. MONTHLY ENERGY, PR & SAVINGS BY SITE ===")
print(site_summary.round(3))

# Best and Worst Days (combined total across all 3 sites)
combined_daily = daily_df.groupby('Date')['Energy_kWh'].sum()
print(f"\nBest Day (All Sites):  {combined_daily.idxmax().date()} -> {combined_daily.max():.2f} kWh")
print(f"Worst Day (All Sites): {combined_daily.idxmin().date()} -> {combined_daily.min():.2f} kWh")


# 4. Differentiation: Ramp Rate & Largest Drop
ramp_frames = []
for (site, date), grp in df.groupby(['Site', 'Date']):
    grp = grp.sort_values('Hour').copy()
    grp['Ramp_Rate_kWh'] = np.gradient(grp['Output_kW'], grp['Hour'])
    ramp_frames.append(grp)

ramp_df = pd.concat(ramp_frames, ignore_index=True)
worst_drop = ramp_df.loc[ramp_df['Ramp_Rate_kWh'].idxmin()]

print("\n=== 4. LARGEST OUTPUT DROP ===")
print(
    f"Date: {worst_drop['Date'].date()} | "
    f"Site: {worst_drop['Site']} | "
    f"Hour: {int(worst_drop['Hour'])} | "
    f"Ramp Rate: {worst_drop['Ramp_Rate_kWh']:.2f} kW/h"
)