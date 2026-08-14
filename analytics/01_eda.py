from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler


ANALYTICS_DIR = Path(__file__).resolve().parent
CSV_PATH = ANALYTICS_DIR / "titanic.csv"

CHARTS_DIR = ANALYTICS_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)


def load_and_profile_data():
    # This is the ONLY sns.load_dataset("titanic")
    # call in the entire analytics module.
    df = sns.load_dataset("titanic")

    # Save immediately as the required offline fallback.
    df.to_csv(CSV_PATH, index=False)

    print("=" * 60)
    print("TITANIC DATASET PROFILE")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nDataFrame Info:")
    df.info()

    print("\nDescriptive Statistics:")
    print(df.describe(include="all"))

    print("\nMissing Values:")

    missing_count = df.isnull().sum()
    missing_percentage = df.isnull().mean() * 100

    missing_report = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percentage": missing_percentage
    })

    missing_report = missing_report[
        missing_report["missing_count"] > 0
    ].sort_values(
        "missing_percentage",
        ascending=False
    )

    print(missing_report)

    print(f"\nOffline dataset saved to:\n{CSV_PATH}")

    return df


def clean_data(df):
    cleaned = df.copy()

    # Under 5% missing: drop affected rows
    cleaned = cleaned.dropna(
        subset=["embarked", "embark_town"]
    )

    # 5%–30% missing: median imputation
    age_median = cleaned["age"].median()

    cleaned["age"] = cleaned["age"].fillna(
        age_median
    )

    # Very high missingness: drop deck
    cleaned = cleaned.drop(columns=["deck"])

    print("\n" + "=" * 60)
    print("CLEANING DECISIONS")
    print("=" * 60)

    print(
        "embarked: 0.224% missing "
        "-> dropped affected rows"
    )

    print(
        "embark_town: 0.224% missing "
        "-> dropped affected rows"
    )

    print(
        "age: 19.865% missing "
        "-> median imputation"
    )

    print(
        "deck: 77.217% missing "
        "-> column dropped"
    )

    print("\nMissing values after cleaning:")
    print(cleaned.isnull().sum())

    return cleaned


def univariate_analysis(df):
    print("\n" + "=" * 60)
    print("UNIVARIATE ANALYSIS")
    print("=" * 60)

    for column in ["age", "fare"]:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_bound)
            | (df[column] > upper_bound)
        ]

        print(f"\n{column.upper()}")

        print(f"Q1: {q1:.2f}")
        print(f"Q3: {q3:.2f}")
        print(f"IQR: {iqr:.2f}")
        print(f"Lower bound: {lower_bound:.2f}")
        print(f"Upper bound: {upper_bound:.2f}")
        print(f"Outlier count: {len(outliers)}")

        # Histogram
        plt.figure(figsize=(8, 5))

        sns.histplot(
            df[column],
            kde=True
        )

        plt.title(
            f"{column.capitalize()} Distribution"
        )

        plt.xlabel(column.capitalize())
        plt.ylabel("Frequency")

        plt.tight_layout()
        plt.show()

        # Box plot
        plt.figure(figsize=(8, 4))

        sns.boxplot(
            x=df[column]
        )

        plt.title(
            f"{column.capitalize()} Box Plot"
        )

        plt.tight_layout()
        plt.show()

    # Fare statistics
    fare_mean = df["fare"].mean()
    fare_median = df["fare"].median()
    fare_mode = df["fare"].mode().iloc[0]

    print("\nFARE CENTRAL TENDENCY")

    print(f"Mean: {fare_mean:.2f}")
    print(f"Median: {fare_median:.2f}")
    print(f"Mode: {fare_mode:.2f}")

    if (
        fare_mean > fare_median
        and fare_median >= fare_mode
    ):
        skew_conclusion = "right-skewed"

    elif (
        fare_mean < fare_median
        and fare_median <= fare_mode
    ):
        skew_conclusion = "left-skewed"

    else:
        skew_conclusion = (
            "not perfectly symmetric, "
            "but central tendency must be "
            "interpreted with the histogram"
        )

    print(
        "Fare distribution conclusion:",
        skew_conclusion
    )

    print(
        "Reason: mean, median, and mode ordering = "
        f"{fare_mean:.2f}, "
        f"{fare_median:.2f}, "
        f"{fare_mode:.2f}"
    )
def bivariate_analysis(df):
    print("\n" + "=" * 60)
    print("BIVARIATE ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------
    # Survival rate by sex using boolean masking
    # --------------------------------------------------

    female_mask = df["sex"] == "female"
    male_mask = df["sex"] == "male"

    female_survival_rate = df.loc[
        female_mask,
        "survived"
    ].mean()

    male_survival_rate = df.loc[
        male_mask,
        "survived"
    ].mean()

    print("\nSURVIVAL RATE BY SEX")
    print(
        f"Female survival rate: "
        f"{female_survival_rate:.2%}"
    )
    print(
        f"Male survival rate: "
        f"{male_survival_rate:.2%}"
    )

    # --------------------------------------------------
    # Survival rate by passenger class
    # --------------------------------------------------

    print("\nSURVIVAL RATE BY PCLASS")

    for pclass in [1, 2, 3]:

        class_mask = df["pclass"] == pclass

        survival_rate = df.loc[
            class_mask,
            "survived"
        ].mean()

        print(
            f"Class {pclass}: "
            f"{survival_rate:.2%}"
        )

    # --------------------------------------------------
    # Survival rate by sex AND pclass
    # Uses & as required by the assignment
    # --------------------------------------------------

    print("\nSURVIVAL RATE BY SEX AND PCLASS")

    for sex in ["female", "male"]:
        for pclass in [1, 2, 3]:

            combined_mask = (
                (df["sex"] == sex)
                & (df["pclass"] == pclass)
            )

            survival_rate = df.loc[
                combined_mask,
                "survived"
            ].mean()

            print(
                f"{sex.capitalize()}, "
                f"Class {pclass}: "
                f"{survival_rate:.2%}"
            )

    # --------------------------------------------------
    # Exact 6-column correlation matrix
    # --------------------------------------------------

    correlation_columns = [
        "survived",
        "pclass",
        "age",
        "sibsp",
        "parch",
        "fare",
    ]

    corr_matrix = df[
        correlation_columns
    ].corr()

    print("\nCORRELATION MATRIX")
    print(corr_matrix.round(3))

    # --------------------------------------------------
    # Identify strongest two off-diagonal correlations
    # --------------------------------------------------

    correlation_pairs = []

    for i in range(len(correlation_columns)):
        for j in range(
            i + 1,
            len(correlation_columns)
        ):

            col1 = correlation_columns[i]
            col2 = correlation_columns[j]

            corr_value = corr_matrix.loc[
                col1,
                col2
            ]

            correlation_pairs.append(
                (
                    col1,
                    col2,
                    corr_value,
                    abs(corr_value),
                )
            )

    correlation_pairs.sort(
        key=lambda x: x[3],
        reverse=True
    )

    strongest_two = correlation_pairs[:2]

    print(
        "\nTWO STRONGEST "
        "ABSOLUTE CORRELATIONS"
    )

    for col1, col2, corr_value, _ in strongest_two:

        print(
            f"{col1} vs {col2}: "
            f"{corr_value:.3f}"
        )

    # --------------------------------------------------
    # Heatmap
    # --------------------------------------------------

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True
    )

    plt.title(
        "Titanic Correlation Heatmap"
    )

    plt.tight_layout()
    plt.show()

def multivariate_data_story(df):
    print("\n" + "=" * 60)
    print("MULTIVARIATE DATA STORY")
    print("=" * 60)

    chart_df = df.copy()

    # Friendly labels for charts
    chart_df["survival_status"] = chart_df["survived"].map({
        0: "Did Not Survive",
        1: "Survived"
    })

    chart_df["family_size"] = (
        chart_df["sibsp"]
        + chart_df["parch"]
        + 1
    )

    # ==================================================
    # CHART 1
    # Survival rate by sex and passenger class
    # ==================================================

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=chart_df,
        x="pclass",
        y="survived",
        hue="sex",
        errorbar=None
    )

    plt.title(
        "Survival Rate by Sex and Passenger Class"
    )

    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")

    plt.tight_layout()

    plt.savefig(
        CHARTS_DIR / "01_survival_sex_pclass.png",
        dpi=150
    )

    plt.show()

    print("\nCHART 1 INTERPRETATION:")
    print(
        "Female passengers had substantially higher "
        "survival rates than male passengers across all "
        "three passenger classes."
    )
    print(
        "First-class females had the highest survival, "
        "while third-class males had the lowest. "
        "This suggests both sex and socioeconomic class "
        "were strongly related to survival."
    )

    # ==================================================
    # CHART 2
    # Age distribution by survival and sex
    # ==================================================

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=chart_df,
        x="survival_status",
        y="age",
        hue="sex"
    )

    plt.title(
        "Age Distribution by Survival Status and Sex"
    )

    plt.xlabel("Survival Status")
    plt.ylabel("Age")

    plt.tight_layout()

    plt.savefig(
        CHARTS_DIR / "02_age_survival_sex.png",
        dpi=150
    )

    plt.show()

    print("\nCHART 2 INTERPRETATION:")
    print(
        "The chart shows age together with both survival "
        "status and passenger sex."
    )
    print(
        "Sex produces a much clearer separation in "
        "survival outcomes than age alone, although "
        "younger passengers appear among many survivors."
    )

    # ==================================================
    # CHART 3
    # Age versus Fare, survival and class
    # ==================================================

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=chart_df,
        x="age",
        y="fare",
        hue="survival_status",
        style="pclass",
        alpha=0.7
    )

    plt.title(
        "Age vs Fare by Survival Status and Passenger Class"
    )

    plt.xlabel("Age")
    plt.ylabel("Fare")

    plt.tight_layout()

    plt.savefig(
        CHARTS_DIR / "03_age_fare_survival.png",
        dpi=150
    )

    plt.show()

    print("\nCHART 3 INTERPRETATION:")
    print(
        "Passengers paying higher fares were more often "
        "associated with higher passenger classes, which "
        "also had stronger survival rates."
    )
    print(
        "The plot reinforces the relationship between "
        "fare, class, and survival, while age shows a less "
        "obvious standalone separation."
    )

    # ==================================================
    # CHART 4
    # Family size, survival and sex
    # ==================================================

    plt.figure(figsize=(11, 6))

    sns.violinplot(
        data=chart_df,
        x="survival_status",
        y="family_size",
        hue="sex",
        split=True
    )

    plt.title(
        "Family Size by Survival Status and Sex"
    )

    plt.xlabel("Survival Status")
    plt.ylabel("Family Size")

    plt.tight_layout()

    plt.savefig(
        CHARTS_DIR / "04_family_size_survival.png",
        dpi=150
    )

    plt.show()

    print("\nCHART 4 INTERPRETATION:")
    print(
        "Family size adds another dimension to the "
        "relationship between sex and survival."
    )
    print(
        "Most passengers travelled in relatively small "
        "family groups, while very large family groups "
        "were less common among survivors. This indicates "
        "that travelling-group structure may have had some "
        "relationship with survival outcomes."
    )

    print(
        f"\nMultivariate charts saved to:\n"
        f"{CHARTS_DIR}"
    )
def standardization_check(df):
    print("\n" + "=" * 60)
    print("EDA STANDARDIZATION CHECK")
    print("=" * 60)

    scale_columns = [
        "age",
        "fare"
    ]

    # Before scaling
    before_summary = pd.DataFrame({
        "mean": df[scale_columns].mean(),
        "std": df[scale_columns].std(ddof=0)
    })

    print("\nBEFORE STANDARDIZATION")
    print(before_summary.round(4))

    # EDA-only scaling.
    # Modeling will use separate train-only preprocessing.
    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(
        df[scale_columns]
    )

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=[
            "age_z",
            "fare_z"
        ],
        index=df.index
    )

    # After scaling
    after_summary = pd.DataFrame({
        "mean": scaled_df.mean(),
        "std": scaled_df.std(ddof=0)
    })

    print("\nAFTER STANDARDIZATION")
    print(after_summary.round(4))

    print("\nStandardization conclusion:")

    print(
        "After z-score standardization, age and fare "
        "both have approximately mean 0 and standard "
        "deviation 1."
    )

    print(
        "This scaling is used only as an exploratory "
        "EDA check. The predictive modeling pipeline "
        "will fit its own scaler using training data only."
    )

    return scaled_df


def main():
    titanic_df = load_and_profile_data()

    cleaned_df = clean_data(
        titanic_df
    )

    univariate_analysis(
        cleaned_df
    )

    bivariate_analysis(
        cleaned_df
    )

    multivariate_data_story(
        cleaned_df
    )

    standardization_check(
        cleaned_df
    )


if __name__ == "__main__":
    main()