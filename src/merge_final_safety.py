
import pandas as pd
from pathlib import Path

# File paths
macro_path = Path("macro_gis/data/outputs/pgh_intersections.csv")
safety_path = Path("outputs/vp_safety_by_intersection.csv")
output_path = Path("outputs/pgh_intersections_with_safety.csv")

# Load datasets
macro = pd.read_csv(macro_path)
safety = pd.read_csv(safety_path)

# Validate intersection IDs
assert macro["int_id"].is_unique, "Duplicate int_id in macro data"
assert safety["int_id"].is_unique, "Duplicate int_id in safety data"

# Normalize close-pair counts by number of matched scenarios
safety["close_pairs_5m_per_scenario"] = (
    safety["close_pair_events_5m"] / safety["scenario_count"]
)

safety["close_pairs_10m_per_scenario"] = (
    safety["close_pair_events_10m"] / safety["scenario_count"]
)

# Preserve all macro-level intersections
final = macro.merge(
    safety,
    on="int_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

final["has_argoverse_match"] = final["_merge"].eq("both")
final = final.drop(columns="_merge")

# Save merged dataset
output_path.parent.mkdir(parents=True, exist_ok=True)
final.to_csv(output_path, index=False)

# Validation
print("Macro intersections:", len(macro))
print("Safety intersections:", len(safety))
print("Final rows:", len(final))
print("Matched intersections:", final["has_argoverse_match"].sum())
print("Unmatched intersections:", (~final["has_argoverse_match"]).sum())
print("Duplicate int_id:", final["int_id"].duplicated().sum())
print("Saved:", output_path)
