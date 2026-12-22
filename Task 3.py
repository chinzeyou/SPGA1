# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 19:03:23 2026

@author: User
"""

# =====================================================================
# SKEE1033 Group Assignment - Solar PV System Performance Analysis
# TASK 3: Data Visualisation
# Input : pv_dataset_cleaned.csv  (the file saved at the end of Task 1)
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# np.trapz() was renamed np.trapezoid() in NumPy 2.0 - this works on both
try:
    trapezoid = np.trapezoid
except AttributeError:
    trapezoid = np.trapz

# ---------------------------------------------------------------------
# STEP 0: Load the cleaned data and prepare it
# ---------------------------------------------------------------------
df = pd.read_csv('pv_dataset_cleaned.csv')
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, format='mixed')          # make Date a real date
df = df.sort_values(['Site', 'Date', 'Hour'])       # keep hours in order

sites = ['Rooftop', 'Carport', 'Ground']
colours = {'Rooftop': 'tab:red', 'Carport': 'tab:blue', 'Ground': 'tab:green'}

# ---------------------------------------------------------------------
# STEP 0b: Re-calculate the Task 2 results that Task 3 needs
#          (daily energy per site, best day, largest drop)
# ---------------------------------------------------------------------
# Daily energy = area under the power curve (trapezoidal rule)
results = []
for (date, site), g in df.groupby(['Date', 'Site']):
    e = trapezoid(g['Output_kW'], g['Hour'])        # kWh
    results.append({'Date': date, 'Site': site, 'Energy_kWh': e})
daily = pd.DataFrame(results)

# Best day = day with the highest TOTAL energy of all three sites
total_per_day = daily.groupby('Date')['Energy_kWh'].sum()
best_day = total_per_day.idxmax()
print('Best day :', best_day.date(), f'({total_per_day.max():.1f} kWh total)')

# Ramp rate dP/dt (kW/h) for every site and day
df['Ramp_kWh'] = 0.0
for (date, site), g in df.groupby(['Date', 'Site']):
    df.loc[g.index, 'Ramp_kWh'] = np.gradient(g['Output_kW'].values,
                                              g['Hour'].values)

# Largest drop = most NEGATIVE ramp rate in the whole dataset
worst = df.loc[df['Ramp_kWh'].idxmin()]
drop_date = worst['Date']
drop_site = worst['Site']
drop_hour = worst['Hour']
print('Largest drop:', drop_date.date(), drop_site,
      f'at {int(drop_hour)}:00 ({worst["Ramp_kWh"]:.2f} kW/h)')

# =====================================================================
# 3.1  Hourly output over the month - one subplot per site
# =====================================================================
# Make one continuous time axis: date + hour
df['Datetime'] = df['Date'] + pd.to_timedelta(df['Hour'], unit='h')

fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(12, 9))
for ax, site in zip(axes, sites):
    d = df[df['Site'] == site]
    ax.plot(d['Datetime'], d['Output_kW'], color=colours[site], linewidth=0.8)
    ax.set_title(f'{site} - Hourly PV Output, September 2026')
    ax.set_ylabel('Output (kW)')
    ax.grid(True)
axes[-1].set_xlabel('Date')
plt.tight_layout()
plt.savefig('fig_3_1_hourly_output.png', dpi=150)
plt.show()

# =====================================================================
# 3.2  Multi-line plot of daily energy (all three sites)
# =====================================================================
plt.figure(figsize=(11, 5))
for site in sites:
    d = daily[daily['Site'] == site]
    plt.plot(d['Date'], d['Energy_kWh'], marker='o', markersize=4,
             color=colours[site], label=site)
plt.title('Daily Energy of Each Site, September 2026')
plt.xlabel('Date')
plt.ylabel('Daily energy (kWh)')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('fig_3_2_daily_energy.png', dpi=150)
plt.show()

# =====================================================================
# 3.3  Best day: power curve of each site with the area shaded
# =====================================================================
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(15, 5))
for ax, site in zip(axes, sites):
    day = df[(df['Site'] == site) & (df['Date'] == best_day)]
    e = trapezoid(day['Output_kW'], day['Hour'])    # energy = area
    ax.plot(day['Hour'], day['Output_kW'], marker='o', color=colours[site])
    ax.fill_between(day['Hour'], day['Output_kW'], alpha=0.3,
                    color=colours[site], label=f'Energy = {e:.1f} kWh')
    ax.set_title(f'{site} - {best_day.date()}')
    ax.set_xlabel('Hour of day')
    ax.legend()
    ax.grid(True)
axes[0].set_ylabel('Output (kW)')
plt.suptitle('Best Day: Power Curves and Daily Energy')
plt.tight_layout()
plt.savefig('fig_3_3_best_day.png', dpi=150)
plt.show()

# =====================================================================
# 3.4  Day with the largest drop: power curve + ramp rate (stacked)
# =====================================================================
day = df[(df['Site'] == drop_site) & (df['Date'] == drop_date)]

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 7))
ax1.plot(day['Hour'], day['Output_kW'], marker='o', color=colours[drop_site])
ax1.axvline(drop_hour, color='black', linestyle='--', label='Largest drop')
ax1.set_ylabel('Output (kW)')
ax1.set_title(f'{drop_site} - {drop_date.date()}: Power Curve and Ramp Rate')
ax1.legend()
ax1.grid(True)

ax2.plot(day['Hour'], day['Ramp_kWh'], marker='s', color='red')
ax2.axhline(0, color='grey', linewidth=0.8)      # zero line: rising above, falling below
ax2.axvline(drop_hour, color='black', linestyle='--')
ax2.set_ylabel('Ramp rate (kW/h)')
ax2.set_xlabel('Hour of day')
ax2.grid(True)
plt.tight_layout()
plt.savefig('fig_3_4_largest_drop.png', dpi=150)
plt.show()

# =====================================================================
# 3.5  Scatter plots: Output vs Irradiance, Output vs Panel Temperature
#      (one colour per site)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for site in sites:
    d = df[df['Site'] == site]
    ax1.scatter(d['Irradiance_Wm2'], d['Output_kW'], s=10,
                color=colours[site], alpha=0.6, label=site)
    ax2.scatter(d['Panel_Temp_C'], d['Output_kW'], s=10,
                color=colours[site], alpha=0.6, label=site)

ax1.set_title('Irradiance vs PV Output')
ax1.set_xlabel('Irradiance (W/m²)')
ax1.set_ylabel('Output (kW)')
ax2.set_title('Panel Temperature vs PV Output')
ax2.set_xlabel('Panel temperature (°C)')
ax2.set_ylabel('Output (kW)')
for ax in (ax1, ax2):
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.savefig('fig_3_5_scatter.png', dpi=150)
plt.show()

# =====================================================================
# 3.6  Helpers for your written explanation of unusual patterns
#      (the explanation itself goes in your report)
# =====================================================================
# (a) Days with very low energy: the 3 lowest days (all sites combined)
print('\nLowest-energy days (kWh, all sites):')
print(total_per_day.nsmallest(3).round(1))

# (b) The 5 biggest sudden drops in output
print('\nFive biggest drops in output:')
print(df.nsmallest(5, 'Ramp_kWh')[['Date', 'Site', 'Hour',
                                    'Output_kW', 'Ramp_kWh']])

# (c) Scatter points far from the trend: low output despite high irradiance
far = df[(df['Irradiance_Wm2'] > 600) & (df['Output_kW'] < 8)]
print('\nHigh irradiance but low output (possible shading/soiling/fault):')
print(far[['Date', 'Site', 'Hour', 'Irradiance_Wm2', 'Output_kW']])