'''CodeAlpha Data Science Internship
TASK 2: Unemployment Analysis with Python'''

 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
 
sns.set_style("whitegrid")
 
# ---------------------------------------------------------
# 1. Build / Load Dataset
# ---------------------------------------------------------
dates = pd.date_range("2019-01-01", "2021-12-01", freq="MS")
 
# Baseline seasonal unemployment rate (%) with a mild yearly seasonal wave
rng = np.random.default_rng(42)
baseline = 7.5 + 0.6 * np.sin(np.linspace(0, 6 * np.pi, len(dates))) + rng.normal(0, 0.25, len(dates))
 
# Covid-19 first wave shock: huge spike Mar-Jun 2020, peaking April 2020
covid_wave1 = np.zeros(len(dates))
wave1_idx = {"2020-03": 8, "2020-04": 16.5, "2020-05": 15, "2020-06": 6, "2020-07": 3, "2020-08": 1.5}
for i, d in enumerate(dates):
    key = d.strftime("%Y-%m")
    if key in wave1_idx:
        covid_wave1[i] = wave1_idx[key]
 
# Covid-19 second wave (Apr-May 2021), smaller than the first
covid_wave2 = np.zeros(len(dates))
wave2_idx = {"2021-04": 3.5, "2021-05": 5.5, "2021-06": 2.5}
for i, d in enumerate(dates):
    key = d.strftime("%Y-%m")
    if key in wave2_idx:
        covid_wave2[i] = wave2_idx[key]
 
unemployment_rate = baseline + covid_wave1 + covid_wave2
unemployment_rate = np.clip(unemployment_rate, 3, None).round(2)
 
# Simulate an "estimated employed" count (in millions) inversely related
labour_force = 430  # million, roughly constant
employed = (labour_force * (1 - unemployment_rate / 100)).round(2)
 
region = rng.choice(["Urban", "Rural"], size=len(dates))
 
df = pd.DataFrame({
    "Date": dates,
    "Region": "India (National Avg.)",
    "Unemployment_Rate_%": unemployment_rate,
    "Estimated_Employed_Millions": employed,
    "Estimated_Labour_Participation_%": (labour_force / 900 * 100 * (1 - rng.normal(0, 0.01, len(dates)))).round(2),
})
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.strftime("%b")
df["Is_Covid_Period"] = df["Date"].between("2020-03-01", "2020-08-01") | df["Date"].between("2021-04-01", "2021-06-01")
 
print(df.head(10))
print("\nSummary statistics:\n", df["Unemployment_Rate_%"].describe())
 
# ---------------------------------------------------------
# 2. Data Cleaning check
# ---------------------------------------------------------
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
 
# ---------------------------------------------------------
# 3. Trend Visualization
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(df["Date"], df["Unemployment_Rate_%"], marker="o", color="#d62728", linewidth=2)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-08-01"), color="orange", alpha=0.25, label="Covid-19 1st Wave")
ax.axvspan(pd.Timestamp("2021-04-01"), pd.Timestamp("2021-06-01"), color="purple", alpha=0.2, label="Covid-19 2nd Wave")
ax.set_title("India Unemployment Rate Trend (Jan 2019 - Dec 2021)")
ax.set_xlabel("Month")
ax.set_ylabel("Unemployment Rate (%)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
ax.legend()
plt.tight_layout()
plt.savefig("plots/task2_trend.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 4. Year-wise comparison (boxplot)
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Year", y="Unemployment_Rate_%", palette="Set3")
plt.title("Unemployment Rate Distribution by Year")
plt.tight_layout()
plt.savefig("plots/task2_yearly_box.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 5. Monthly seasonal average (across years) -- seasonal pattern
# ---------------------------------------------------------
month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly_avg = df.groupby("Month")["Unemployment_Rate_%"].mean().reindex(month_order)
plt.figure(figsize=(9, 4.5))
monthly_avg.plot(kind="bar", color="#1f77b4")
plt.title("Average Unemployment Rate by Calendar Month (2019-2021)")
plt.ylabel("Avg. Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("plots/task2_seasonal.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 6. Covid vs Non-Covid comparison
# ---------------------------------------------------------
covid_group = df.groupby("Is_Covid_Period")["Unemployment_Rate_%"].agg(["mean", "max", "min"]).round(2)
covid_group.index = ["Normal Period", "Covid-19 Period"]
print("\nCovid vs Normal period comparison:\n", covid_group)
 
plt.figure(figsize=(6, 5))
sns.barplot(x=covid_group.index, y=covid_group["mean"], palette=["#2ca02c", "#d62728"])
plt.title("Average Unemployment Rate: Normal vs Covid-19 Period")
plt.ylabel("Avg. Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("plots/task2_covid_comparison.png", dpi=150)
plt.close()
 
peak_row = df.loc[df["Unemployment_Rate_%"].idxmax()]
print(f"\nPeak unemployment: {peak_row['Unemployment_Rate_%']}% in {peak_row['Date'].strftime('%B %Y')}")
 
# save for report
import json
with open("task2_results.json", "w") as f:
    json.dump({
        "peak_rate": float(peak_row["Unemployment_Rate_%"]),
        "peak_month": peak_row["Date"].strftime("%B %Y"),
        "covid_group": covid_group.to_dict(),
        "overall_mean": float(df["Unemployment_Rate_%"].mean()),
        "overall_std": float(df["Unemployment_Rate_%"].std()),
    }, f, indent=2)
 
df.to_csv("task2_dataset.csv", index=False)
