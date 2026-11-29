
import pandas as pd
from pathlib import Path
from pyproj import Transformer

# Load intersections
df = pd.read_csv(
    "macro_gis/data/outputs/pgh_intersections.csv"
)

# Convert GPS coordinates to NAD83 / UTM Zone 17N
transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:26917",
    always_xy=True
)

df["utm_x"], df["utm_y"] = transformer.transform(
    df["centroid_lon"].to_numpy(),
    df["centroid_lat"].to_numpy()
)

# Save projected intersections
output_path = Path("outputs/pgh_intersections_utm.csv")
output_path.parent.mkdir(exist_ok=True)

df.to_csv(output_path, index=False)

print("Total intersections:", len(df))
print("\nCoordinate conversion examples:")
print(
    df[["int_id", "utm_x", "utm_y"]]
    .head()
    .round(2)
    .to_string(index=False)
)

print("\nSaved:", output_path)
