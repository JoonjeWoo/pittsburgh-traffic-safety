


from pathlib import Path
import json
import os
import time

BATCH_SIZE = 500
MATCH_RADIUS_M = 25

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

CHECKPOINT_PATH = OUTPUT_DIR / "intersection_match_checkpoint.json"
RESULTS_PATH = OUTPUT_DIR / "argoverse_intersection_matches_all.csv"

# Load checkpoint if one exists
if CHECKPOINT_PATH.exists():
    with open(CHECKPOINT_PATH, "r") as f:
        checkpoint = json.load(f)

    print("Existing checkpoint found:")
    print(checkpoint)

else:
    checkpoint = {
        "next_token": None,
        "next_index": 0,
        "processed_count": 0,
        "pittsburgh_count": 0
    }

    print("Starting a new intersection matching pipeline.")

print("\nBatch size:", BATCH_SIZE)
print("Matching radius:", MATCH_RADIUS_M, "meters")
print("Results file:", RESULTS_PATH)
print("Checkpoint file:", CHECKPOINT_PATH)


# Step 145: Process scenarios with checkpoint recovery

import boto3
import io
import csv
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from pyproj import Transformer
from botocore import UNSIGNED
from botocore.config import Config

# Test 10 scenarios first; increase to 500 after verification
RUN_LIMIT = 500

s3 = boto3.client(
    "s3",
    region_name="us-east-1",
    config=Config(signature_version=UNSIGNED)
)

bucket = "argoverse"
prefix = "datasets/av2/motion-forecasting/train/"

intersections = pd.read_csv(
    "outputs/pgh_intersections_utm.csv"
)

intersection_coords = intersections[
    ["utm_x", "utm_y"]
].to_numpy()

tree = cKDTree(intersection_coords)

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

processed_this_run = 0
matches_this_run = 0

while processed_this_run < RUN_LIMIT:

    request = {
        "Bucket": bucket,
        "Prefix": prefix,
        "Delimiter": "/",
        "MaxKeys": 1000
    }

    if checkpoint["next_token"]:
        request["ContinuationToken"] = checkpoint["next_token"]

    page = s3.list_objects_v2(**request)

    scenario_ids = [
        item["Prefix"].rstrip("/").split("/")[-1]
        for item in page.get("CommonPrefixes", [])
    ]

    if not scenario_ids:
        print("No more scenarios found.")
        break

    start_index = checkpoint["next_index"]

    for i in range(start_index, len(scenario_ids)):

        if processed_this_run >= RUN_LIMIT:
            break

        scenario_id = scenario_ids[i]

        key = (
            f"{prefix}{scenario_id}/"
            f"scenario_{scenario_id}.parquet"
        )

        response = s3.get_object(Bucket=bucket, Key=key)

        df = pd.read_parquet(
            io.BytesIO(response["Body"].read())
        )

        scenario_matches = {}
        is_pittsburgh = (
            not df.empty
            and str(df["city"].iloc[0]).lower() == "pittsburgh"
        )

        if is_pittsburgh:

            vehicles = df[
                (df["object_type"] == "vehicle")
                & (df["observed"] == True)
            ]

            if not vehicles.empty:

                vx, vy = to_nad83.transform(
                    origin_x + vehicles["position_x"].to_numpy(),
                    origin_y + vehicles["position_y"].to_numpy()
                )

                coords = np.column_stack([vx, vy])

                nearby = tree.query_ball_point(
                    coords,
                    r=MATCH_RADIUS_M
                )

                for row_idx, indices in enumerate(nearby):
                    for idx in indices:

                        int_id = int(intersections.iloc[idx]["int_id"])

                        distance = np.linalg.norm(
                            coords[row_idx] - intersection_coords[idx]
                        )

                        if (
                            int_id not in scenario_matches
                            or distance < scenario_matches[int_id]
                        ):
                            scenario_matches[int_id] = distance

        # Save matches before advancing checkpoint
        file_exists = RESULTS_PATH.exists()

        with open(RESULTS_PATH, "a", newline="") as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow([
                    "scenario_id", "int_id", "min_distance_m"
                ])

            for int_id, distance in scenario_matches.items():
                writer.writerow([
                    scenario_id,
                    int_id,
                    round(distance, 3)
                ])

        processed_this_run += 1
        matches_this_run += len(scenario_matches)

        checkpoint["processed_count"] += 1
        checkpoint["pittsburgh_count"] += int(is_pittsburgh)
        checkpoint["next_index"] = i + 1

        # Advance to the next S3 page when necessary
        if checkpoint["next_index"] >= len(scenario_ids):
            checkpoint["next_token"] = page.get(
                "NextContinuationToken"
            )
            checkpoint["next_index"] = 0

        temp_path = CHECKPOINT_PATH.with_suffix(".tmp")

        with open(temp_path, "w") as f:
            json.dump(checkpoint, f, indent=2)

        
        # Retry checkpoint replacement if Windows locks the file
        for attempt in range(5):
            try:
                os.replace(temp_path, CHECKPOINT_PATH)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.5)


        print(
            f"Processed: {checkpoint['processed_count']} | "
            f"Pittsburgh: {checkpoint['pittsburgh_count']} | "
            f"Matches this scenario: {len(scenario_matches)}"
        )

        if checkpoint["next_index"] == 0:
            break

    if checkpoint["next_index"] == 0:
        if checkpoint["next_token"] is None:
            print("Reached the end of S3 listing.")
            break

print("\nRun completed.")
print("Scenarios processed this run:", processed_this_run)
print("Matches found this run:", matches_this_run)
print("Total processed:", checkpoint["processed_count"])
print("Checkpoint saved:", CHECKPOINT_PATH)
