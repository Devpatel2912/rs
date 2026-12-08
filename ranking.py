import pandas as pd


def calculate_ranking(
    snapshot: pd.DataFrame,
    ranking_column: str = "mansfield_rs",
) -> pd.DataFrame:
    """
    Rank separately within each date + universe + benchmark.
    Highest Mansfield RS receives rank 1.
    """
    if snapshot.empty:
        return snapshot.copy()

    required = {
        "date", "universe", "benchmark", ranking_column
    }
    missing = required - set(snapshot.columns)
    if missing:
        raise ValueError(f"Ranking input missing columns: {sorted(missing)}")

    result = snapshot.copy()
    result["rank"] = pd.NA

    valid = result[ranking_column].notna()
    result.loc[valid, "rank"] = (
        result.loc[valid]
        .groupby(["date", "universe", "benchmark"])[ranking_column]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    return result
