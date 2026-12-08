"""Inspect changes introduced by a missing-value filling step."""


# Sanity check
def display_verification(
    pre_df,
    post_df,
    step_name,
    variable="PM2.5",
    columns=None,
):
    """Print context for up to three newly filled rows.

    Use function arguments only, so this also works outside a notebook.
    """
    if columns is None:
        columns = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    # Find rows where a NaN was successfully filled during this specific step
    filled_mask = pre_df[variable].isna() & post_df[variable].notna()
    positioned = post_df.reset_index()
    time_col = post_df.index.name or "index"
    filled_positions = positioned.index[filled_mask.to_numpy()]

    print(f"\n{'=' * 50}\nVERIFICATION FOR: {step_name}\n{'=' * 50}")
    if len(filled_positions) == 0:
        print("No rows were filled, or all candidates were rejected.")
        return

    # Inspect first 3 changes
    for position in filled_positions[:3]:
        start = max(0, position - 2)
        stop = min(len(post_df), position + 3)
        target_time = positioned.loc[position, time_col]
        print(
            f"\nContext around filled row "
            f"(Position: {position}, Time: {target_time})"
        )
        selected = list(dict.fromkeys([time_col, "station", *columns]))
        print(positioned.iloc[start:stop][selected].to_string(index=False))
