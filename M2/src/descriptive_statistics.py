# %%
import pandas as pd
from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import probplot,friedmanchisquare, shapiro
from statsmodels.stats.diagnostic import acorr_ljungbox
import statsmodels.api as sm
from IPython.display import display



from extract_kpler import load_kpler_Chinese_import_supply_data
from extract_market_spreads import load_market_spreads


# %%
# LOAD DATA

df_kpler = load_kpler_Chinese_import_supply_data()
df_market = load_market_spreads()

start_date = pd.Timestamp("2017-03-01")
end_date = (pd.Timestamp.today() - pd.DateOffset(months=1)).to_period("M").to_timestamp()

df_kpler = df_kpler[
    (df_kpler["Month"] >= start_date) &
    (df_kpler["Month"] < end_date)
].copy()

df_market = df_market[
    (df_market["TransDate"] >= start_date) &
    (df_market["TransDate"] < end_date)
].copy()


# %%
# DATA CHECK

print("\nKPLER DATA")
print(df_kpler.head())

print("\nMARKET DATA")
print(df_market.head())

print("\nKPLER SHAPE:")
print(df_kpler.shape)

print("\nMARKET SHAPE:")
print(df_market.shape)

print("\nKPLER MISSING VALUES:")
print(df_kpler.isna().sum())

print("\nMARKET MISSING VALUES:")
print(df_market.isna().sum())


# %%
# DESCRIPTIVE STATISTICS

kpler_numeric = [
    "Volume_Bbls",
    "TotalImports_Bbls",
    "BasketShare",
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply"
]

market_numeric = [
    "WTI",
    "Brent",
    "Dubai",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread"
]

print("\nKPLER DESCRIPTIVE STATISTICS")
print(df_kpler[kpler_numeric].describe().T)

print("\nMARKET DESCRIPTIVE STATISTICS")
print(df_market[market_numeric].describe().T)


# %%
# TOTAL CHINESE IMPORTS BY MONTH

df_monthly_import_volume = df_kpler[
    ["Month", "TotalImports_Bbls"]
].drop_duplicates().copy()

df_monthly_import_volume["TotalImports_Mbbl"] = (
    df_monthly_import_volume["TotalImports_Bbls"] / 1_000_000
)

print(
    "\nImport Volume Data 2025:",
    df_monthly_import_volume.loc[
        df_monthly_import_volume["Month"].dt.year == 2025,
        "TotalImports_Mbbl"
    ].sum()
)

plt.figure(figsize=(12, 6))
plt.plot(
    df_monthly_import_volume["Month"],
    df_monthly_import_volume["TotalImports_Mbbl"]
)

plt.title("China Monthly Crude Oil Imports")
plt.xlabel("Month")
plt.ylabel("Imports (million bbl)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# %%
# BOXPLOT BY CRUDE QUALITY

df_box_quality = df_kpler[
    ["Month", "CrudeQuality", "Volume_Bbls"]
].copy()

df_box_quality = df_box_quality.groupby(
    ["Month", "CrudeQuality"],
    as_index=False
)["Volume_Bbls"].sum()

df_box_quality["Volume_Mbbl"] = (
    df_box_quality["Volume_Bbls"] / 1_000_000
)

color = dict(
    boxes="DarkGreen",
    whiskers="DarkOrange",
    medians="DarkBlue",
    caps="Gray"
)

flier_style = dict(
    marker=".",
    markersize=4,
    markerfacecolor="black",
    markeredgecolor="black"
)

df_box_quality.boxplot(
    column="Volume_Mbbl",
    by="CrudeQuality",
    color=color,
    flierprops=flier_style,
    figsize=(16, 8)
)

plt.title("Monthly Import Volume Distribution by Crude Quality")
plt.suptitle("")
plt.xlabel("Crude Quality")
plt.ylabel("Monthly Import Volume (million bbl)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# %%
# BOXPLOT BY REGION

df_box_region = df_kpler[
    ["Month", "Region", "Volume_Bbls"]
].copy()

df_box_region = df_box_region.groupby(
    ["Month", "Region"],
    as_index=False
)["Volume_Bbls"].sum()

df_box_region["Volume_Mbbl"] = (
    df_box_region["Volume_Bbls"] / 1_000_000
)

df_box_region.boxplot(
    column="Volume_Mbbl",
    by="Region",
    color=color,
    flierprops=flier_style,
    figsize=(16, 8)
)

plt.title("Monthly Import Volume Distribution by Region")
plt.suptitle("")
plt.xlabel("Region")
plt.ylabel("Monthly Import Volume (million bbl)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


#


# %%
# HISTOGRAMS - KPLER VARIABLES

kpler_hist_variables = [
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply"
]

for variable in kpler_hist_variables:

    data = df_kpler[variable].dropna()

    plt.figure(figsize=(10, 5))
    plt.hist(data, bins="auto", edgecolor="black")

    plt.axvline(
        data.mean(),
        linestyle="--",
        label=f"Mean: {data.mean():.3f}"
    )

    plt.axvline(
        data.median(),
        linestyle=":",
        label=f"Median: {data.median():.3f}"
    )

    plt.title(f"Distribution of {variable}")
    plt.xlabel(variable)
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


# %%
# BASKET SHARE IN %

plt.figure(figsize=(10, 5))

plt.hist(
    df_kpler["BasketShare"].dropna() * 100,
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of China Crude Import Basket Shares")
plt.xlabel("Basket Share (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# %%
# HISTOGRAMS - MARKET VARIABLES

market_hist_variables = [
    "WTI",
    "Brent",
    "Dubai",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread"
]

for variable in market_hist_variables:

    data = df_market[variable].dropna()

    plt.figure(figsize=(10, 5))
    plt.hist(data, bins="auto", edgecolor="black")

    plt.axvline(
        data.mean(),
        linestyle="--",
        label=f"Mean: {data.mean():.2f}"
    )

    plt.axvline(
        data.median(),
        linestyle=":",
        label=f"Median: {data.median():.2f}"
    )

    plt.title(f"Distribution of {variable}")
    plt.xlabel(variable)
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


# %%

#DATAFRAME WITH MISSING MONTH, REGION, AND CRUDE QUALITY COMBINATIONS AT 0
df = df_kpler.copy()

df["Month"] = pd.to_datetime(df["Month"])

# Liste complète des mois
months = pd.date_range(
    start=df["Month"].min(),
    end=df["Month"].max(),
    freq="MS"
)

# Comninations uniques de Region et CrudeQuality
categories = df[
    ["Region", "CrudeQuality"]
].drop_duplicates()

# Création du panel complet
panel = (
    pd.MultiIndex.from_product(
        [
            months,
            range(len(categories))
        ],
        names=["Month", "CategoryID"]
    )
    .to_frame(index=False)
)

categories = categories.reset_index(drop=True)
categories["CategoryID"] = categories.index

panel = panel.merge(
    categories,
    on="CategoryID",
    how="left"
).drop(columns="CategoryID")

# Join one to one
df_complete = panel.merge(
    df,
    on=["Month", "Region", "CrudeQuality"],
    how="left",
    validate="one_to_one"
)

# Fill missing values with 0 for BasketShare and Volume_Bbls
df_complete["BasketShare"] = (
    df_complete["BasketShare"].fillna(0)
)

df_complete["Volume_Bbls"] = (
    df_complete["Volume_Bbls"].fillna(0)
)

# MERGE MODEL DATASET

df_merged = pd.merge(
    df_complete,
    df_market,
    left_on="Month",
    right_on="TransDate",
    how="left"
)

print("\nMODEL DATASET")
print(df_merged.head())

print("\nMODEL DATASET SHAPE")
print(df_merged.shape)


# %%
# CORRELATION MATRIX

correlation_variables = [
    "BasketShare",
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread"
]

correlation_matrix = (
    df_merged[correlation_variables]
    .corr()
    .round(3)
)

print("\nCORRELATION MATRIX")
print(correlation_matrix)


# %%
# CORRELATION WITH TARGET

basket_correlations = (
    correlation_matrix["BasketShare"]
    .sort_values(ascending=False)
)

print("\nCORRELATION WITH BASKET SHARE")
print(basket_correlations)


# %%
# SCATTER PLOTS AGAINST TARGET

explanatory_variables = [
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
]

for variable in explanatory_variables:

    temp = df_merged[
        ["BasketShare", variable]
    ].dropna()

    plt.figure(figsize=(8, 5))

    plt.scatter(
        temp[variable],
        temp["BasketShare"],
        alpha=0.4
    )

    plt.title(f"Basket Share vs {variable}")
    plt.xlabel(variable)
    plt.ylabel("Basket Share")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

#CORRELATION BY REGION X QUALITY AND SPREADS

spreads = [
    "WTI_Dubai_Spread",
    "Brent_Dubai_Spread",
    "Brent_WTI_Spread"
]

results = []

for (region, quality), group in df_merged.groupby(
    ["Region", "CrudeQuality"]
):

    for spread in spreads:

        data = group[
            ["BasketShare", spread]
        ].dropna()

        if len(data) < 36:
            continue

        correlation = data["BasketShare"].corr(
            data[spread]
        )

        results.append({
            "Region": region,
            "CrudeQuality": quality,
            "Spread": spread,
            "Correlation": correlation
        })

df_spread_correlations = pd.DataFrame(results)

print(
    df_spread_correlations
    .sort_values("Correlation", ascending=False)
    .to_string(index=False)
)

# %%
# NORMALITY TEST

normality_variables = [
    "BasketShare",
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread"
]

print("\nNORMALITY TESTS Shapiro-Wilk")

for variable in normality_variables:

    data = df_merged[variable].dropna()
    
    #Shapiro-Wilk test for normality
    stat, p_value = shapiro(data)

    print(
        f"{variable}: "
        f"Statistic = {stat:.3f}, "
        f"P-value = {p_value:.5f}"
    )


# %%
# Q-Q PLOTS

for variable in normality_variables:

    data = df_merged[variable].dropna()

    plt.figure(figsize=(7, 5))

    probplot(
        data,
        dist="norm",
        plot=plt
    )

    plt.title(f"Q-Q Plot - {variable}")
    plt.tight_layout()
    plt.show()

    corr_by_category = (
    df_merged
    .groupby(["Region", "CrudeQuality"])
    .apply(
        lambda x: x["BasketShare"].corr(x["Supply_Bbls"]),
        include_groups=False
    )
    .sort_values(ascending=False)
)

print(corr_by_category)

#FUNCTION TO RUN FRIEDMAN TEST
def run_friedman(
    dataframe,
    group_variable,
    target="BasketShare",
    month_variable="Month"
):

    # Keep only required variables
    data = dataframe[
        [month_variable, group_variable, target]
    ].dropna()

    # Aggregate BasketShare by month and group
    # Region: sum across qualities
    # Quality: sum across regions
    data = (
        data.groupby(
            [month_variable, group_variable],
            as_index=False
        )[target]
        .sum()
    )

    # Create paired observations
    # Rows = months
    # Columns = regions or qualities
    pivot = data.pivot(
        index=month_variable,
        columns=group_variable,
        values=target
    )

    # Missing combinations represent zero imports,
    # provided the underlying data are complete
    pivot = pivot.fillna(0).sort_index()

    # Friedman test requires at least 3 groups
    if pivot.shape[1] < 3:
        raise ValueError("Friedman test requires at least 3 groups.")

    if pivot.shape[0] < 2:
        raise ValueError("Friedman test requires at least 2 monthly blocks.")

    # Create paired groups
    groups = [
        pivot[column].values
        for column in pivot.columns
    ]

    # Friedman test
    chi2_stat, p_value = friedmanchisquare(*groups)

    print("\n" + "=" * 60)
    print(f"FRIEDMAN TEST - {target} BY {group_variable.upper()}")
    print("=" * 60)

    # Number of observations by group
    print("\nOBSERVATIONS BY GROUP")
    print(
        pivot.agg(["count", "mean", "median", "std"])
        .T
        .round(4)
    )

    print("\nFRIEDMAN RESULTS")
    print(f"Chi-square statistic: {chi2_stat:.3f}")
    print(f"P-value: {p_value:.5f}")
    print(f"Number of months: {pivot.shape[0]}")
    print(f"Number of groups: {pivot.shape[1]}")

    # Interpretation
    if p_value < 0.05:

        print(
            "\nResult: Reject H0."
            f"\nThere is a statistically significant difference "
            f"in the within-month ranks of {target} "
            f"across {group_variable} groups."
        )

    else:

        print(
            "\nResult: Fail to reject H0."
            f"\nNo statistically significant difference "
            f"in the within-month ranks of {target} "
            f"was detected across {group_variable} groups."
        )

    return chi2_stat, p_value


# %%
# friedman test 1 - REGION
run_friedman(
    df_complete,
    group_variable="Region")


# %%
# friedman test 2 - CRUDE QUALITY

run_friedman(
    df_complete,
    group_variable="CrudeQuality"
)



# Ljung-Box test by Region x CrudeQuality
results = []

lags = [1, 3, 6, 12, 24, 60]

for (region, quality), group in df_complete.groupby(
    ["Region", "CrudeQuality"]
):

    series = (
        group
        .sort_values("Month")
        .set_index("Month")["BasketShare"]
        .reindex(months)
    )

    # Check missing observations
    if series.isna().any():
        print(f"Missing data: {region} - {quality}")
        continue

    # Skip constant series
    if series.nunique() <= 1:
        continue

    # Ljung-Box test
    lb = acorr_ljungbox(
        series,
        lags=lags,
        return_df=True
    )

    for lag, row in lb.iterrows():

        results.append({
            "Region": region,
            "CrudeQuality": quality,
            "Lag": lag,
            "LB_Statistic": row["lb_stat"],
            "P_Value": row["lb_pvalue"],
            "Autocorrelation": (
                "Yes" if row["lb_pvalue"] < 0.05 else "No"
            )
        })

df_ljungbox = pd.DataFrame(results)

print("\nLJUNG-BOX RESULTS")
print(df_ljungbox.to_string(index=False))

# LJUNG-BOX RESULTS MATRIX


# Pivot table
df_ljungbox_matrix = df_ljungbox.pivot(
    index=["Region", "CrudeQuality"],
    columns="Lag",
    values="Autocorrelation"
)

# Rename columns
df_ljungbox_matrix.columns = [
    f"Lag {lag}" for lag in df_ljungbox_matrix.columns
]

# Color function
def color_autocorrelation(value):
    if value == "Yes":
        return "background-color: #C6EFCE; color: #006100"
    elif value == "No":
        return "background-color: #FFC7CE; color: #9C0006"
    return ""

# Apply formatting
styled_matrix = (
    df_ljungbox_matrix
    .style
    .map(color_autocorrelation)
    .set_caption("Ljung-Box Test Results by Region and Crude Quality")
    .set_properties(**{
        "text-align": "center",
        "font-weight": "bold"
    })
)

display(styled_matrix)

#SEASONALITY TEST - HARMONIC REGRESSION

results = []

for (region, quality), group in df_complete.groupby(
    ["Region", "CrudeQuality"]
):

    group = group.sort_values("Month").copy()

    y = group["BasketShare"].to_numpy()
    t = np.arange(len(y))

    if len(y) < 36 or np.unique(y).size <= 1:
        continue

    X = pd.DataFrame({
        "trend": t,
        "sin12": np.sin(2 * np.pi * t / 12),
        "cos12": np.cos(2 * np.pi * t / 12)
    })

    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 12}
    )

    test = model.wald_test(
        "sin12 = 0, cos12 = 0",
        scalar=True
    )

    p_value = float(test.pvalue)

    results.append({
        "Region": region,
        "CrudeQuality": quality,
        "P_Value": p_value,
        "Seasonality": "Yes" if p_value < 0.05 else "No"
    })

df_seasonality_harmonic = pd.DataFrame(results)

print(df_seasonality_harmonic.to_string(index=False))

#Variables to analyze
scatter_variables = [
    "BasketShare",
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread"
]

# Select data
data_scatter = df_merged[scatter_variables].dropna()

# Scatter matrix
scatter_matrix(
    data_scatter,
    figsize=(16, 16),
    diagonal="hist",
    alpha=0.3,
    marker=".",
    hist_kwds={"bins": 30}
)

plt.suptitle(
    "Scatter Matrix - China Crude Oil Import Basket",
    fontsize=16,
    y=1.02
)

plt.tight_layout()
plt.show()


#LINE PLOTS OF BASKET SHARE BY REGION AND CRUDE QUALITY
df = df_kpler.copy()

df.columns = df.columns.str.strip()

# Convert Month to datetime
df["Month"] = pd.to_datetime(df["Month"])

# Convert BasketShare to numeric
df["BasketShare"] = pd.to_numeric(
    df["BasketShare"],
    errors="coerce"
)

# Standardize dates to monthly frequency
df["Month"] = df["Month"].dt.to_period("M").dt.to_timestamp()

df = df.dropna(subset=["Month", "BasketShare"])

#line plot function
def plot_basket_share(data, category, title):

# Aggregate BasketShare by month and category
    monthly = (
        data.groupby(["Month", category])["BasketShare"]
        .sum()
        .unstack(category)
        .sort_index()
    )

# Sort categories by average share
    monthly = monthly[
        monthly.mean().sort_values(ascending=False).index
    ]

    fig, ax = plt.subplots(figsize=(15, 7))

    monthly.plot(
        ax=ax,
        linewidth=2
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Share of Total Chinese Crude Imports (%)")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.xaxis.set_major_locator(
        mdates.YearLocator()
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )

    ax.grid(True, alpha=0.25, linestyle="--")

    ax.legend(
        title=category,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()



#region plot
plot_basket_share(
    df,
    category="Region",
    title="China's Crude Oil Import Basket — Regional Shares Over Time"
)


#quality plot

plot_basket_share(
    df,
    category="CrudeQuality",
    title="China's Crude Oil Import Basket — Quality Shares Over Time"
)