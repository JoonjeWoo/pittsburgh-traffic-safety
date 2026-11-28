
import io
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from botocore import UNSIGNED
from botocore.config import Config
from pyproj import Transformer


# Configuration
MATCH_RADIUS = 25
TEST_LIMIT = None  # Set to None to analyze all matched scenarios

OUTPUT_DIR = Path("outputs")
INPUT_PATH = OUTPUT_DIR / "argoverse_intersection_matches_all.csv"
INTERSECTION_PATH = OUTPUT_DIR / "pgh_intersections_utm.csv"
RESULT_PATH = OUTPUT_DIR / "vp_safety_by_scenario_intersection.csv"
SUMMARY_PATH = OUTPUT_DIR / "vp_safety_by_intersection.csv"

# Load matched scenarios and intersections
matches = pd.read_csv(INPUT_PATH)
matches = matches.drop_duplicates(["scenario_id", "int_id"])

intersections = pd.read_csv(INTERSECTION_PATH)

matches = matches.merge(
    intersections[["int_id", "utm_x", "utm_y"]],
    on="int_id",
    how="left",
    validate="many_to_one"
)

if matches[["utm_x", "utm_y"]].isna().any().any():
    raise ValueError("Some intersection coordinates are missing.")

# Connect to public Argoverse S3
s3 = boto3.client(
    "s3",
    region_name="us-east-1",
    config=Config(signature_version=UNSIGNED)
)

# Coordinate transformations
to_utm = Transformer.from_crs(
    "EPSG:4326", "EPSG:32617", always_xy=True
)

to_nad83 = Transformer.from_crs(
    "EPSG:32617", "EPSG:26917", always_xy=True
)

origin_x, origin_y = to_utm.transform(
    -80.01294377242584,
    40.44177902989321
)


def calculate_safety(df, intersection):
    """Analyze observed vehicle-pedestrian proximity near one intersection."""

    observed = df[
        df["observed"] == True
    ].copy()

    x, y = to_nad83.transform(
        origin_x + observed["position_x"].to_numpy(),
        origin_y + observed["position_y"].to_numpy()
    )

    observed["distance_to_intersection_m"] = np.hypot(
        x - intersection["utm_x"],
        y - intersection["utm_y"]
    )

    nearby = observed[
        observed["distance_to_intersection_m"] <= MATCH_RADIUS
    ]

    vehicles = nearby[
        nearby["object_type"] == "vehicle"
    ]

    pedestrians = nearby[
        nearby["object_type"] == "pedestrian"
    ]

    # Compare only objects observed at the same timestep
    pairs = vehicles.merge(
        pedestrians,
        on="timestep",
        suffixes=("_vehicle", "_pedestrian")
    )

    if pairs.empty:
        return {
            "vehicle_count": vehicles["track_id"].nunique(),
            "pedestrian_count": pedestrians["track_id"].nunique(),
            "min_vp_distance_m": np.nan,
            "close_pairs_5m": 0,
            "close_pairs_10m": 0,
            "vp_pair_observations": 0
        }

    pairs["vp_distance_m"] = np.hypot(
        pairs["position_x_vehicle"] - pairs["position_x_pedestrian"],
        pairs["position_y_vehicle"] - pairs["position_y_pedestrian"]
    )

    # Minimum distance per unique vehicle-pedestrian pair
    pair_summary = (
        pairs.groupby(
            ["track_id_vehicle", "track_id_pedestrian"]
        )["vp_distance_m"]
        .min()
        .reset_index()
    )

    return {
        "vehicle_count": vehicles["track_id"].nunique(),
        "pedestrian_count": pedestrians["track_id"].nunique(),
        "min_vp_distance_m": pairs["vp_distance_m"].min(),
        "close_pairs_5m": int(
            (pair_summary["vp_distance_m"] <= 5).sum()
        ),
        "close_pairs_10m": int(
            (pair_summary["vp_distance_m"] <= 10).sum()
        ),
        "vp_pair_observations": len(pairs)
    }


# Resume from previously saved results
columns = [
    "scenario_id", "int_id",
    "vehicle_count", "pedestrian_count",
    "min_vp_distance_m", "close_pairs_5m",
    "close_pairs_10m", "vp_pair_observations"
]

if RESULT_PATH.exists():
    existing = pd.read_csv(RESULT_PATH)
else:
    existing = pd.DataFrame(columns=columns)

completed_pairs = set(
    zip(existing["scenario_id"], existing["int_id"])
)

scenario_groups = list(matches.groupby("scenario_id", sort=False))

if TEST_LIMIT is not None:
    scenario_groups = scenario_groups[:TEST_LIMIT]

print("Scenarios selected:", len(scenario_groups))

for number, (scenario_id, group) in enumerate(scenario_groups, 1):

    # Skip only if every intersection for this scenario is saved
    expected = {(scenario_id, int(row["int_id"])) for _, row in group.iterrows()}

    if expected.issubset(completed_pairs):
        print(f"{number}: Already analyzed - {scenario_id}")
        continue

    key = (
        f"datasets/av2/motion-forecasting/train/{scenario_id}/"
        f"scenario_{scenario_id}.parquet"
    )

    response = s3.get_object(Bucket="argoverse", Key=key)
    df = pd.read_parquet(io.BytesIO(response["Body"].read()))

    scenario_results = []

    for _, intersection in group.iterrows():

        int_id = int(intersection["int_id"])

        if (scenario_id, int_id) in completed_pairs:
            continue

        safety = calculate_safety(df, intersection)

        scenario_results.append({
            "scenario_id": scenario_id,
            "int_id": int_id,
            **safety
        })

    if scenario_results:
        result_df = pd.DataFrame(scenario_results)

        result_df.to_csv(
            RESULT_PATH,
            mode="a",
            header=not RESULT_PATH.exists(),
            index=False
        )

        completed_pairs.update(
            (row["scenario_id"], row["int_id"])
            for row in scenario_results
        )

    print(f"{number}/{len(scenario_groups)} analyzed: {scenario_id}")


# Build intersection-level summary
all_results = pd.read_csv(RESULT_PATH)

# Remove repeated scenario-intersection records if any
all_results = all_results.drop_duplicates(
    ["scenario_id", "int_id"],
    keep="last"
)

all_results.to_csv(RESULT_PATH, index=False)

summary = (
    all_results.groupby("int_id", as_index=False)
    .agg(
        scenario_count=("scenario_id", "nunique"),
        min_vp_distance_m=("min_vp_distance_m", "min"),
        close_pair_events_5m=("close_pairs_5m", "sum"),
        close_pair_events_10m=("close_pairs_10m", "sum"),
        vp_pair_observations=("vp_pair_observations", "sum")
    )
)

summary.to_csv(SUMMARY_PATH, index=False)

print("\nAnalysis completed.")
print("Analyzed scenario-intersection rows:", len(all_results))
print("Intersections summarized:", len(summary))
print("Saved:", RESULT_PATH)
print("Saved:", SUMMARY_PATH)
