"""
Prepare monthly data for China's crude oil import basket forecasting.

The module:
    1. Loads Kpler imports and supply data.
    2. Loads market prices and spreads.
    3. Creates a complete monthly Region x CrudeQuality panel.
    4. Fills missing import observations with zero.
    5. Retrieves independent global supply for all panel rows.
    6. Merges market variables.
    7. Validates the resulting forecasting dataset.

SupplyMonth is calculated in this module as import month minus one.
Market TransDate is already shifted by one month in its SQL extractor.
"""

import numpy as np
import pandas as pd

from extract_kpler import load_kpler_Chinese_import_supply_data
from extract_market_spreads import load_market_spreads
from extract_kpler_supply import load_kpler_global_supply_data


# ============================================================
# PARAMETERS
# ============================================================

DATE_COL = "Month"

GROUP_COLS = [
    "Region",
    "CrudeQuality",
]

TARGET_COL = "BasketShare"

SUPPLY_COLS = [
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
]

MARKET_COLS = [
    "WTI",
    "Brent",
    "Dubai",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread",
]

FEATURE_COLS = SUPPLY_COLS + MARKET_COLS


# ============================================================
# HELPERS
# ============================================================

def to_month(series):
    """
    Convert date values to monthly pandas Period objects.

    Parameters
    ----------
    series : pandas.Series
        Date or datetime values.

    Returns
    -------
    pandas.Series
        Monthly periods with frequency 'M'.
    """
    return pd.to_datetime(
        series,
        errors="coerce"
    ).dt.to_period("M")


def require_columns(df, columns, name):
    """
    Validate the presence of required DataFrame columns.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame to validate.
    columns : list[str]
        Required columns.
    name : str
        Dataset name for error messages.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )


def fill_from_group(panel, column, group_levels):
    """
    Recover missing values using observations sharing the same keys.

    Only fills a missing value when the corresponding group contains
    exactly one distinct non-null value.

    This avoids silently selecting an arbitrary value when source
    observations are inconsistent.

    Parameters
    ----------
    panel : pandas.DataFrame
        DataFrame indexed by Region, CrudeQuality and Month.
    column : str
        Column to complete.
    group_levels : list[str]
        Index levels defining equivalent observations.

    Returns
    -------
    pandas.Series
        Column with recoverable missing values filled.

    Raises
    ------
    ValueError
        If conflicting non-null values exist within a group.
    """
    if column not in panel.columns:
        return pd.Series(np.nan, index=panel.index)

    grouped = panel.groupby(level=group_levels)[column]

    distinct_count = grouped.transform(
        lambda values: values.dropna().nunique()
    )

    if (distinct_count > 1).any():
        raise ValueError(
            f"Inconsistent values detected for {column} "
            f"within groups {group_levels}."
        )

    recovered = grouped.transform("first")

    return panel[column].fillna(recovered)


# ============================================================
# PREPARE FORECASTING DATA
# ============================================================

def prepare_forecasting_data(
    start_date="2017-03",
    end_date=None,
):
    """
    Build a balanced monthly dataset for crude basket forecasting.

    The function creates all combinations of observed regions,
    crude qualities and months.

    Missing Chinese import observations are filled with zero.
    Other variables are recovered from matching observations
    whenever their values can be established reliably.

    Parameters
    ----------
    start_date : str, default "2017-03"
        First import month, formatted YYYY-MM.

    end_date : str or None, default None
        Last import month, formatted YYYY-MM.
        If None, the previous calendar month is used.

    Returns
    -------
    pandas.DataFrame
        Monthly forecasting panel indexed by:
            Region
            CrudeQuality
            Month

        Contains import volumes, basket shares, supply variables,
        market prices, spreads and other available Kpler columns.

    Notes
    -----
    Market data are already aligned to the following import month
    by the SQL extractor. SupplyMonth is created in this module.

    Supply is independently extracted by loading month, region and quality.
    Absent region-quality supply rows are treated as zero volume; existing NULL volumes remain NaN.

    Model-specific imputation and scaling are not performed here.
    """

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    kpler = load_kpler_Chinese_import_supply_data().copy()
    supply = load_kpler_global_supply_data().copy()
    market = load_market_spreads().copy()

    # --------------------------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------------

    require_columns(
        kpler,
        [DATE_COL, *GROUP_COLS, "Volume_Bbls", TARGET_COL],
        "Kpler",
    )

    require_columns(
        supply,
        ["SupplyMonth", *GROUP_COLS, *SUPPLY_COLS],
        "Global supply",
    )

    require_columns(
        market,
        ["TransDate", *MARKET_COLS],
        "Market",
    )

    # --------------------------------------------------------
    # 3. CONVERT DATES
    # --------------------------------------------------------

    kpler[DATE_COL] = to_month(kpler[DATE_COL])
    market["TransDate"] = to_month(market["TransDate"])
    supply["SupplyMonth"] = to_month(supply["SupplyMonth"])

    if "SupplyMonth" in kpler.columns:
        kpler["SupplyMonth"] = to_month(
            kpler["SupplyMonth"]
        )

    # --------------------------------------------------------
    # 4. DEFINE FORECASTING PERIOD
    # --------------------------------------------------------

    first_month = pd.Period(start_date, freq="M")

    if end_date is None:
        last_month = (
            pd.Timestamp.today().to_period("M") - 1
        )
    else:
        last_month = pd.Period(end_date, freq="M")

    if first_month > last_month:
        raise ValueError(
            "start_date must be earlier than end_date."
        )

    # --------------------------------------------------------
    # 5. FILTER DATA
    # --------------------------------------------------------

    kpler = kpler.loc[
        kpler[DATE_COL].between(
            first_month,
            last_month
        )
    ].copy()

    supply = supply.loc[
        supply["SupplyMonth"].between(first_month - 1, last_month - 1)
    ].copy()

    market = market.loc[
        market["TransDate"].between(
            first_month,
            last_month + 1
        )
    ].copy()

    if kpler.empty:
        raise ValueError(
            "Kpler extraction is empty after filtering."
        )

    # --------------------------------------------------------
    # 6. VALIDATE DUPLICATES
    # --------------------------------------------------------

    if kpler.duplicated(
        [*GROUP_COLS, DATE_COL]
    ).any():
        raise ValueError(
            "Duplicate Region / CrudeQuality / Month "
            "combinations in Kpler."
        )

    if supply.duplicated(["SupplyMonth", *GROUP_COLS]).any():
        raise ValueError(
            "Duplicate SupplyMonth / Region / CrudeQuality in global supply."
        )

    if market["TransDate"].duplicated().any():
        raise ValueError(
            "Duplicate TransDate values in market data."
        )

    # --------------------------------------------------------
    # 7. CREATE COMPLETE MONTHLY PANEL
    # --------------------------------------------------------

    series = (
        kpler[GROUP_COLS]
        .drop_duplicates()
        .sort_values(GROUP_COLS)
    )

    months = pd.period_range(
        start=first_month,
        end=last_month,
        freq="M",
    )

    full_index = pd.MultiIndex.from_tuples(
        [
            (region, quality, month)

            for region, quality in series.itertuples(
                index=False,
                name=None
            )

            for month in months
        ],
        names=[*GROUP_COLS, DATE_COL],
    )

    panel = (
        kpler
        .set_index([*GROUP_COLS, DATE_COL])
        .reindex(full_index)
        .sort_index()
    )

    # Identify rows created during panel completion.
    panel["IsSyntheticRow"] = ~panel.index.isin(
        kpler.set_index(
            [*GROUP_COLS, DATE_COL]
        ).index
    )

    # --------------------------------------------------------
    # 8. COMPLETE IMPORT VARIABLES
    # --------------------------------------------------------

    # Missing import observations correspond to zero imports.

    for col in ["Volume_Bbls", TARGET_COL]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
            # Only synthetic observations are known to have zero imports.
            panel.loc[panel["IsSyntheticRow"], col] = 0.0
            if panel[col].isna().any():
                raise ValueError(f"Missing {col} in original Kpler observations.")

    # --------------------------------------------------------
    # --------------------------------------------------------
    # 9. RECOVER MONTHLY TOTAL IMPORTS
    # --------------------------------------------------------

    # Total Chinese imports are identical across all
    # Region x CrudeQuality observations for a given month.

    if "TotalImports_Bbls" in panel.columns:

        panel["TotalImports_Bbls"] = pd.to_numeric(
            panel["TotalImports_Bbls"],
            errors="coerce"
        )

        panel["TotalImports_Bbls"] = fill_from_group(
            panel,
            column="TotalImports_Bbls",
            group_levels=[DATE_COL],
        )

    # --------------------------------------------------------
    panel["Destination"] = "CHINA"

    # --------------------------------------------------------
    # 11. CREATE SUPPLY MONTH
    # --------------------------------------------------------

    # Import month M is matched with cargo loading month M-1.
    # The imports extractor does not contain SupplyMonth.
    panel["SupplyMonth"] = (
        panel.index.get_level_values(DATE_COL) - 1
    )

    # --------------------------------------------------------
    # 12. MERGE INDEPENDENT GLOBAL SUPPLY
    # --------------------------------------------------------

    # Supply comes exclusively from the independent global extractor,
    # including for synthetic zero-import observations.
    panel = panel.drop(columns=SUPPLY_COLS, errors="ignore")

    for col in SUPPLY_COLS:
        supply[col] = pd.to_numeric(supply[col], errors="coerce")

    # Align by the ACTUAL loading month: import M uses supply M-1.
    # No additional shift is applied to market data.
    panel = (
        panel.reset_index()
        .merge(
            supply[["SupplyMonth", *GROUP_COLS, *SUPPLY_COLS]],
            on=["SupplyMonth", *GROUP_COLS],
            how="left",
            validate="many_to_one",
            indicator="_supply_merge",
        )
        .set_index([*GROUP_COLS, DATE_COL])
        .sort_index()
    )

    # A missing region-quality supply row is NOT automatically zero.
    # Global quality totals may still be available for that month.
    global_by_quality = supply[
        ["SupplyMonth", "CrudeQuality", "GlobalSameQualitySupply"]
    ].drop_duplicates()

    # Verify one consistent global total per quality and loading month.
    if global_by_quality.duplicated(["SupplyMonth", "CrudeQuality"]).any():
        raise ValueError(
            "Inconsistent GlobalSameQualitySupply for a supply month / quality."
        )

    panel = (
        panel.reset_index()
        .merge(
            global_by_quality.rename(
                columns={"GlobalSameQualitySupply": "_global_quality_supply"}
            ),
            on=["SupplyMonth", "CrudeQuality"],
            how="left",
            validate="many_to_one",
        )
        .set_index([*GROUP_COLS, DATE_COL])
        .sort_index()
    )

    panel["GlobalSameQualitySupply"] = panel[
        "GlobalSameQualitySupply"
    ].combine_first(panel["_global_quality_supply"])
    panel = panel.drop(columns="_global_quality_supply")

    # Only an ABSENT regional supply record means zero recorded supply.
    # Keep genuine NULL volumes in matched source rows as NaN for diagnosis.
    missing_supply_row = panel["_supply_merge"].eq("left_only")
    panel.loc[missing_supply_row, "Supply_Bbls"] = 0.0

    # Other regions' supply = global supply for this quality minus regional supply.
    # Preserve NaN if either component is genuinely unknown.
    panel["OtherRegionsSameQualitySupply"] = (
        panel["GlobalSameQualitySupply"] - panel["Supply_Bbls"]
    )

    print("\nSUPPLY MISSING VALUES AFTER CORRECTION")
    print(panel[SUPPLY_COLS].isna().sum())

    print("\nGLOBAL SUPPLY MATCH STATUS")
    print(panel["_supply_merge"].value_counts(dropna=False))
    panel = panel.drop(columns="_supply_merge")

    # --------------------------------------------------------
    # 16. VALIDATE BASKET SHARES
    # --------------------------------------------------------

    if (
        (panel[TARGET_COL] < 0).any()
        or
        (panel[TARGET_COL] > 1).any()
    ):
        raise ValueError(
            "BasketShare must be between 0 and 1."
        )

    monthly_sum = (
        panel
        .groupby(level=DATE_COL)[TARGET_COL]
        .sum()
    )

    invalid_months = monthly_sum.loc[
        ~np.isclose(
            monthly_sum,
            1.0,
            atol=0.001,
            rtol=0,
        )
    ]

    if not invalid_months.empty:
        raise ValueError(
            "Monthly BasketShare does not sum to 100%. "
            f"Examples:\n{invalid_months.head()}"
        )

    # --------------------------------------------------------
    # 17. PREPARE MARKET DATA
    # --------------------------------------------------------

    # SQL:
    # TransDate = DATEADD(MONTH, 1, Month)
    #
    # Remove the original quotation Month to avoid
    # duplicate column names during merging.

    market = market.drop(
        columns=["Month"],
        errors="ignore"
    )

    # --------------------------------------------------------
    # 18. MERGE MARKET VARIABLES
    # --------------------------------------------------------

    # Keep all market columns except TransDate.
    # This preserves any additional market variables
    # returned by the SQL extraction.

    market_columns = [
        col
        for col in market.columns
        if col != "TransDate"
    ]

    # Prevent accidental overwriting of Kpler columns.
    overlapping_columns = (
        set(market_columns)
        & set(panel.columns)
    )

    if overlapping_columns:
        raise ValueError(
            "Overlapping Kpler and market columns: "
            f"{sorted(overlapping_columns)}"
        )

    data = (
        panel
        .reset_index()
        .merge(
            market,
            left_on=DATE_COL,
            right_on="TransDate",
            how="left",
            validate="many_to_one",
        )
        .drop(columns=["TransDate"])
        .set_index([*GROUP_COLS, DATE_COL])
        .sort_index()
    )

    # --------------------------------------------------------
    # 19. PREPARE MARKET VARIABLES
    # --------------------------------------------------------

    for col in MARKET_COLS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # --------------------------------------------------------
    # 20. HANDLE INFINITE VALUES
    # --------------------------------------------------------

    data[FEATURE_COLS] = (
        data[FEATURE_COLS]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    # --------------------------------------------------------
    # 21. FINAL VALIDATION
    # --------------------------------------------------------

    print("\n========== FORECASTING DATA ==========")

    print(f"Period: {first_month} to {last_month}")
    print(f"Number of categories: {len(series)}")
    print(f"Number of months: {len(months)}")
    print(f"Total observations: {len(data)}")

    print(
        "Synthetic rows:",
        int(data["IsSyntheticRow"].sum())
    )

    print("\nSUPPLY VARIABLES")
    print(SUPPLY_COLS)

    print("\nMARKET VARIABLES")
    print(MARKET_COLS)

    print("\nMISSING VALUES")
    print(data[FEATURE_COLS].isna().sum())

    return data


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    df = prepare_forecasting_data(
        start_date="2017-03",
        end_date="2026-09",
    )

    df.to_csv("China_Crude_Basket_Forecasting_Data.csv", index=True)

    print("\nDATA PREVIEW")
    print(df.head())

    print("\nDATA SHAPE")
    print(df.shape)

    print("\nCOLUMNS")
    print(df.columns.tolist())