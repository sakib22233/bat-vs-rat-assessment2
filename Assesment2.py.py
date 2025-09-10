# assessment2.py
# HIT140 - Assessment 2
# Investigation A: Do bats perceive rats as competitors or predators?

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

report_lines = []

def add_to_report(text):
    print(text)
    report_lines.append(text + "\n")

# ===========================
# Load Datasets
# ===========================
try:
    dataset1 = pd.read_csv("dataset1.csv")
    dataset2 = pd.read_csv("dataset2.csv")
    print("Datasets loaded successfully.")
except FileNotFoundError as e:
    print(f"Error: {e}")
    exit()

# ===========================
# Check Required Columns
# ===========================
required_cols_dataset1 = [
    "start_time", "rat_period_start", "rat_period_end",
    "risk", "bat_landing_to_food", "month", "season", "hours_after_sunset"
]
required_cols_dataset2 = [
    "time", "month", "hours_after_sunset",
    "bat_landing_number", "food_availability", "rat_minutes", "rat_arrival_number"
]

for col in required_cols_dataset1:
    if col not in dataset1.columns:
        print(f"Missing column in dataset1: {col}")
        exit()

for col in required_cols_dataset2:
    if col not in dataset2.columns:
        print(f"Missing column in dataset2: {col}")
        exit()

# ===========================
# Feature Engineering
# ===========================
dataset1['rat_present'] = dataset1.apply(
    lambda row: 1 if (pd.notnull(row['rat_period_start']) and 
                      row['start_time'] >= row['rat_period_start'] and 
                      row['start_time'] <= row['rat_period_end']) else 0,
    axis=1
)
add_to_report("Feature Created: rat_present (1 = Rat present during bat landing, 0 = Rat absent)\n")

# Make risk categorical with labels
dataset1['risk_label'] = dataset1['risk'].map({0: "Avoid", 1: "Take"})

# ===========================
# Descriptive Statistics - Dataset1
# ===========================
add_to_report("=== Descriptive Statistics: Dataset1 ===")
add_to_report("Rat Presence Counts:\n" + str(dataset1['rat_present'].value_counts()) + "\n")
add_to_report("Risk-taking Behavior Counts:\n" + str(dataset1['risk'].value_counts()) + "\n")
add_to_report("Cross-tab of Risk vs Rat Presence:\n" + str(pd.crosstab(dataset1['rat_present'], dataset1['risk'])) + "\n")

desc_stats = dataset1.groupby('rat_present')['bat_landing_to_food'].describe()
add_to_report("Descriptive stats for landing time by rat presence:\n" + str(desc_stats) + "\n")

# ===========================
# Descriptive Statistics - Dataset2
# ===========================
add_to_report("=== Descriptive Statistics: Dataset2 ===")
add_to_report("Summary stats for rat arrivals, minutes, food availability, bat landings:\n" 
              + str(dataset2[['rat_arrival_number','rat_minutes','bat_landing_number','food_availability']].describe()) + "\n")

# ===========================
# Merge by Month + Season for Seasonal Analysis
# ===========================
dataset1['month'] = dataset1['month'].astype(str)
dataset2['month'] = dataset2['month'].astype(str)

merged = pd.merge(dataset1, dataset2, on=['month','hours_after_sunset'], how='left')

add_to_report("Merged dataset created for linking bat and rat activity.\n")

# ===========================
# Inferential Statistics
# ===========================
# Chi-square test (rat presence vs risk)
contingency = pd.crosstab(dataset1['rat_present'], dataset1['risk'])
chi2, p, _, _ = stats.chi2_contingency(contingency)
interpretation = "Significant difference (p < 0.05)" if p < 0.05 else "No significant difference"
add_to_report(f"Chi-Square Test (Risk vs Rat Presence): chi2={chi2:.4f}, p={p:.4f} -> {interpretation}\n")

# T-test (landing time with vs without rats)
rats = dataset1[dataset1['rat_present'] == 1]['bat_landing_to_food'].dropna()
no_rats = dataset1[dataset1['rat_present'] == 0]['bat_landing_to_food'].dropna()
t_stat, p_val = stats.ttest_ind(rats, no_rats, equal_var=False)
interpretation_ttest = "Significant difference (p < 0.05)" if p_val < 0.05 else "No significant difference"
add_to_report(f"T-Test (Landing to Food Time): t={t_stat:.4f}, p={p_val:.4f} -> {interpretation_ttest}\n")

# Seasonal Chi-square
season_ct = pd.crosstab(dataset1['season'], dataset1['risk'])
chi2_season, p_season, _, _ = stats.chi2_contingency(season_ct)
add_to_report(f"Chi-Square Test (Risk vs Season): chi2={chi2_season:.4f}, p={p_season:.4f}\n")

# ===========================
# Correlation Analysis - Dataset2
# ===========================
corr_vars = ['rat_arrival_number','rat_minutes','bat_landing_number','food_availability']
corr_matrix = dataset2[corr_vars].corr()
add_to_report("Correlation matrix for Dataset2 variables:\n" + str(corr_matrix) + "\n")

# Correlation Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Dataset2)")
plt.savefig("plots_assessment2/heatmap_dataset2.png")
plt.show()
plt.close()

# ===========================
# Merged Dataset Tests
# ===========================
# Correlation between rat arrivals (dataset2) and bat landing time (dataset1)
corr_val = merged[['rat_arrival_number','bat_landing_to_food']].corr().iloc[0,1]
add_to_report(f"Correlation between rat arrivals and bat landing-to-food time: {corr_val:.4f}\n")

# T-test: Does bat risk differ with high vs low rat arrivals?
median_rat_arrivals = merged['rat_arrival_number'].median()
low_rats = merged[merged['rat_arrival_number'] <= median_rat_arrivals]['risk']
high_rats = merged[merged['rat_arrival_number'] > median_rat_arrivals]['risk']
t_stat_risk, p_val_risk = stats.ttest_ind(low_rats, high_rats, equal_var=False, nan_policy='omit')
add_to_report(f"T-Test (Risk vs Rat Arrival Frequency): t={t_stat_risk:.4f}, p={p_val_risk:.4f}\n")

# ===========================
# Plots
# ===========================
os.makedirs("plots_assessment2", exist_ok=True)

# Boxplot: Landing time vs rat presence
plt.figure(figsize=(6, 4))
sns.boxplot(x='rat_present', y='bat_landing_to_food', data=dataset1)
plt.xticks([0, 1], ['No Rat', 'Rat Present'])
plt.title("Time to Food vs Rat Presence")
plt.xlabel("Rat Presence")
plt.ylabel("Time to Approach Food (seconds)")
plt.savefig("plots_assessment2/boxplot_time_vs_rat.png")
plt.show()
plt.close()

# Bar chart: Risk-taking by rat presence
plt.figure(figsize=(6, 4))
sns.countplot(x='rat_present', hue='risk_label', data=dataset1)
plt.xticks([0, 1], ['No Rat', 'Rat Present'])
plt.title("Risk-taking Behavior vs Rat Presence")
plt.xlabel("Rat Presence")
plt.ylabel("Count")
plt.legend(title="Risk")
plt.savefig("plots_assessment2/bar_risk_vs_rat.png")
plt.show()
plt.close()

# Seasonal barplot: Risk-taking across seasons
plt.figure(figsize=(7, 5))
sns.countplot(x='season', hue='risk_label', data=dataset1)
plt.title("Risk-taking Behavior Across Seasons")
plt.xlabel("Season")
plt.ylabel("Count")
plt.legend(title="Risk")
plt.savefig("plots_assessment2/bar_risk_vs_season.png")
plt.show()
plt.close()

# Line plot: Rat arrivals vs bat landings (dataset2)
plt.figure(figsize=(7, 5))
sns.lineplot(x='month', y='rat_arrival_number', data=dataset2, label="Rat Arrivals")
sns.lineplot(x='month', y='bat_landing_number', data=dataset2, label="Bat Landings")
plt.title("Rat Arrivals vs Bat Landings by Month")
plt.xlabel("Month")
plt.ylabel("Count")
plt.legend()
plt.savefig("plots_assessment2/line_rat_bat.png")
plt.show()
plt.close()

add_to_report("\nPlots saved in 'plots_assessment2' folder.\n")

# ===========================
# Save Report
# ===========================
with open("assessment2_report.txt", "w") as f:
    f.writelines(report_lines)

