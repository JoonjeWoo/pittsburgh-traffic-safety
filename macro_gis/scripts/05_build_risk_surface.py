"""
Step 5: turn Nick's crash-model results into map layers and a citywide risk surface.

Inputs
    macro_gis/data/processed/pgh_intersections_joined.geojson   (steps 3-4: points and street names)
    outputs/eb_screening_v1/citywide_eb_ranking.csv             (Nick: model + Empirical Bayes per int_id)
    outputs/eb_screening_v1/top_5_candidates.csv                (Nick: the five for the Argoverse close-up)
    macro_gis/data/raw/pgh_city_boundary.geojson
    macro_gis/data/raw/pgh_street_centerlines.geojson           (Fifth Ave, for the locator map)
    macro_gis/data/raw/high_injury_network.geojson              (validation only, not a model input)

Outputs (macro_gis/data/processed/, which Git ignores)
    pgh_risk_intersections.geojson   one point per modelled intersection with Nick's results (ArcGIS)
    pgh_risk_top5.geojson            the five Argoverse intersections, ranked (locator map)
    fifth_ave.geojson                Fifth Ave centerline, to highlight on the locator map
    argoverse_coverage.geojson       area with Argoverse 2 scenarios (150 m around matched intersections)
    risk_intersections_25m.tif       expected crashes per year on each intersection's 25 m circle
    risk_surface_expected.tif        smoothed expected crashes per km² per year
    risk_surface_excess.tif          smoothed excess crashes per km² per year (intersections doing worse
                                     than similar ones only)
    05_risk_preview.png

What the numbers mean (Nick's model, crashes 2020-2022)
    model_pred    crashes the model predicts for an intersection like this one (traffic, design, neighborhood)
    eb_expected   Empirical Bayes estimate: the model's prediction blended with the intersection's own record,
                  so one bad year counts for less at a quiet corner
    eb_excess     eb_expected minus model_pred: crashes beyond what similar intersections have
    prob_worse    probability that the intersection's expected crashes exceed model_pred

How this feeds the analysis
    Stage 1: the risk surfaces are the proposal's "spatial risk surface". The 25 m raster uses the same
             circles as the crash counts; the smoothed surfaces show where risk clusters across the city.
    Stage 2: top5 marks the intersections Joon studies; argoverse marks every intersection with coverage.
    Stage 3: eb_expected is the baseline for the cost-benefit analysis (the crashes a fix would reduce).

Run from anywhere:  macro_gis/.venv/bin/python macro_gis/scripts/05_build_risk_surface.py
Re-run it whenever Nick updates citywide_eb_ranking.csv.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

# --- Settings ------------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "macro_gis" / "data" / "raw"
PROCESSED = REPO / "macro_gis" / "data" / "processed"
EB_DIR = REPO / "outputs" / "eb_screening_v1"

UTM = "EPSG:26917"
WGS84 = "EPSG:4326"
YEARS = 3                 # crash window 2020-2022
RADIUS_M = 25             # the agreed intersection radius
CELL_M = 25               # raster cell size (team decision, 26 Nov)
KEEP_ZONE_M = 100         # intersections up to 100 m outside the city are in the study area (step 2)
SMOOTH_SIGMA_M = 150      # Gaussian smoothing: about one to two city blocks; most weight within ~450 m
TOP_N_CHECK = (50, 100)   # High Injury Network check on the top-ranked intersections
# Infrastructure carried into the risk layer (Map 3: what is already in place on the High Injury Network)
INFRA = ["has_signal", "has_stop_sign", "has_crosswalk", "has_hiviz_crosswalk", "has_bike_lane", "max_lanes"]
COVERAGE_M = 150          # Argoverse footprint: 150 m around each matched intersection, small gaps closed

RENAME = {
    "model_baseline_loo_neighborhood": "model_pred",
    "eb_expected_crashes_2020_2022": "eb_expected",
    "eb_excess_crashes_2020_2022": "eb_excess",
    "prob_expected_count_exceeds_baseline": "prob_worse",
    "has_argoverse_match": "argoverse",
    "scenario_count": "scenarios",
}


def gaussian_blur(grid: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Separable Gaussian blur in numpy (scipy isn't a dependency). The kernel sums to 1, so the total
    is kept: a grid of crashes per cell becomes a smooth surface with the same number of crashes."""
    radius = int(np.ceil(3 * sigma_cells))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma_cells) ** 2)
    kernel /= kernel.sum()
    rows = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, grid)
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, rows)


def peaks(surface: np.ndarray, transform, n: int = 3, gap_m: float = 1000) -> list:
    """The n highest cells, each at least gap_m from the previous ones, as (x, y, value)."""
    s = np.where(np.isnan(surface), -np.inf, surface)
    out, half = [], int(gap_m / CELL_M)
    for _ in range(n):
        r, c = np.unravel_index(np.argmax(s), s.shape)
        x, y = rasterio.transform.xy(transform, r, c)
        out.append((x, y, float(surface[r, c])))
        s[max(r - half, 0):r + half, max(c - half, 0):c + half] = -np.inf
    return out


def main() -> None:
    # 1. Nick's results on our intersection points (our street names are the tidied ones).
    ints = gpd.read_file(PROCESSED / "pgh_intersections_joined.geojson").to_crs(UTM)
    eb = pd.read_csv(EB_DIR / "citywide_eb_ranking.csv").rename(columns=RENAME)
    top5 = pd.read_csv(EB_DIR / "top_5_candidates.csv")[["int_id", "argoverse_rank"]]
    risk = ints[["int_id", "street_names", "neighborhood", "crashes_int", "vru_crashes_int", *INFRA,
                 "geometry"]].merge(
        eb[["int_id", "eb_rank", *RENAME.values()]], on="int_id", how="inner")
    risk = risk.merge(top5.rename(columns={"argoverse_rank": "top5"}), on="int_id", how="left")
    risk["top5"] = risk["top5"].fillna(0).astype(int)
    risk["argoverse"] = risk["argoverse"].astype(str).str.lower().eq("true").astype(int)
    risk["scenarios"] = risk["scenarios"].fillna(0).astype(int)
    risk["eb_expected_yr"] = risk["eb_expected"] / YEARS
    risk["eb_excess_yr"] = risk["eb_excess"] / YEARS

    # 2. Validation: are top-ranked intersections on the city's High Injury Network?
    hin = gpd.read_file(RAW / "high_injury_network.geojson").to_crs(UTM)
    circles = gpd.GeoDataFrame({"int_id": risk["int_id"]}, geometry=risk.buffer(RADIUS_M), crs=UTM)
    on_hin = gpd.sjoin(circles, hin[["geometry"]], predicate="intersects")["int_id"].unique()
    risk["on_hin"] = risk["int_id"].isin(on_hin).astype(int)

    # 3. Raster grid: 25 m cells over the study area, padded so smoothing loses nothing at the edges.
    city = gpd.read_file(RAW / "pgh_city_boundary.geojson").to_crs(UTM).dissolve().geometry.iloc[0]
    zone = city.buffer(KEEP_ZONE_M)
    minx, miny, maxx, maxy = city.buffer(KEEP_ZONE_M + 3 * SMOOTH_SIGMA_M).bounds
    minx, miny = np.floor(minx / CELL_M) * CELL_M, np.floor(miny / CELL_M) * CELL_M
    maxx, maxy = np.ceil(maxx / CELL_M) * CELL_M, np.ceil(maxy / CELL_M) * CELL_M
    width, height = int((maxx - minx) / CELL_M), int((maxy - miny) / CELL_M)
    transform = from_origin(minx, maxy, CELL_M, CELL_M)
    outside = geometry_mask([zone], out_shape=(height, width), transform=transform)

    # 4a. Intersection raster: each 25 m circle carries its expected crashes per year. Larger values are
    #     drawn last, so where two circles overlap the cell keeps the riskier intersection.
    order = risk.sort_values("eb_expected_yr")
    cells = rasterize(((g.buffer(RADIUS_M), v) for g, v in zip(order.geometry, order["eb_expected_yr"])),
                      out_shape=(height, width), transform=transform, fill=np.nan, dtype="float32")

    # 4b. Smoothed surfaces: each intersection's value dropped in its cell, blurred, per km² per year.
    col = ((risk.geometry.x - minx) // CELL_M).astype(int).to_numpy()
    row = ((maxy - risk.geometry.y) // CELL_M).astype(int).to_numpy()

    def surface(values: np.ndarray) -> np.ndarray:
        grid = np.zeros((height, width))
        np.add.at(grid, (row, col), values)
        dens = gaussian_blur(grid, SMOOTH_SIGMA_M / CELL_M) / (CELL_M * CELL_M / 1e6)
        dens[outside] = np.nan
        return dens.astype("float32")

    expected = surface(risk["eb_expected_yr"].to_numpy())
    excess = surface(risk["eb_excess_yr"].clip(lower=0).to_numpy())

    # 5. Save.
    PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, arr in [("risk_intersections_25m", cells), ("risk_surface_expected", expected),
                      ("risk_surface_excess", excess)]:
        paths[name] = PROCESSED / f"{name}.tif"
        with rasterio.open(paths[name], "w", driver="GTiff", height=height, width=width, count=1,
                           dtype="float32", crs=UTM, transform=transform, nodata=np.nan,
                           compress="deflate") as dst:
            dst.write(arr, 1)

    out = risk.copy()
    floats = ["model_pred", "eb_expected", "eb_excess", "eb_expected_yr", "eb_excess_yr", "prob_worse"]
    out[floats] = out[floats].round(3)
    cols = ["int_id", "street_names", "neighborhood", "crashes_int", "vru_crashes_int", "model_pred",
            "eb_expected", "eb_expected_yr", "eb_excess", "eb_excess_yr", "prob_worse", "eb_rank",
            "argoverse", "scenarios", "top5", "on_hin", *INFRA, "geometry"]
    out = out[cols].sort_values("eb_rank")
    paths["intersections"] = PROCESSED / "pgh_risk_intersections.geojson"
    out.to_crs(WGS84).to_file(paths["intersections"], driver="GeoJSON", COORDINATE_PRECISION=7)
    five = out[out["top5"] > 0].sort_values("top5").copy()
    five["label"] = five["top5"].astype(str) + " · " + five["street_names"]
    paths["top5"] = PROCESSED / "pgh_risk_top5.geojson"
    five.to_crs(WGS84).to_file(paths["top5"], driver="GeoJSON", COORDINATE_PRECISION=7)

    cl = gpd.read_file(RAW / "pgh_street_centerlines.geojson", columns=["streetname"]).to_crs(UTM)
    fifth = cl[cl["streetname"].str.upper().eq("FIFTH AVE")].dissolve()[["geometry"]]
    fifth["name"] = "Fifth Ave"
    paths["fifth"] = PROCESSED / "fifth_ave.geojson"
    fifth.to_crs(WGS84).to_file(paths["fifth"], driver="GeoJSON", COORDINATE_PRECISION=7)

    # Where Argoverse 2 has scenarios: an outline of the matched intersections, not the exact routes driven.
    covered = risk[risk["argoverse"] == 1]
    footprint = (covered.buffer(COVERAGE_M).union_all().buffer(COVERAGE_M).buffer(-COVERAGE_M)
                 .intersection(zone).simplify(10))
    coverage = gpd.GeoDataFrame({"name": ["Argoverse 2 coverage"], "intersections": [len(covered)]},
                                geometry=[footprint], crs=UTM)
    paths["coverage"] = PROCESSED / "argoverse_coverage.geojson"
    coverage.to_crs(WGS84).to_file(paths["coverage"], driver="GeoJSON", COORDINATE_PRECISION=7)

    # 6. Report.
    print(f"INTERSECTIONS WITH MODEL RESULTS: {len(risk):,} of {len(ints):,} "
          f"(the rest have no street data or traffic volume)")
    print(f"  very likely worse than similar intersections (prob_worse >= 0.95): "
          f"{(risk['prob_worse'] >= 0.95).sum():,}")
    print(f"  with Argoverse coverage: {risk['argoverse'].sum():,}")

    show = ["eb_rank", "street_names", "neighborhood", "crashes_int", "model_pred", "eb_expected",
            "eb_excess", "argoverse"]
    print("\nTOP 10 CITYWIDE BY EXCESS CRASHES (2020-2022)")
    print(out[show].head(10).round(1).to_string(index=False))
    print("\nTHE FIVE FOR THE ARGOVERSE CLOSE-UP")
    print(five[["top5", *show]].round(1).to_string(index=False))

    print("\nCHECK AGAINST THE CITY'S HIGH INJURY NETWORK (within 25 m)")
    print(f"  all modelled intersections: {risk['on_hin'].mean():.0%}")
    for n in TOP_N_CHECK:
        print(f"  top {n} by excess crashes:  {out.head(n)['on_hin'].mean():.0%}")
    print(f"  the five:                   {five['on_hin'].mean():.0%}")

    first = int(out.loc[out["argoverse"] == 1, "eb_rank"].min())
    print(f"\nARGOVERSE 2 COVERAGE: {footprint.area / 1e6:.0f} km², {footprint.area / city.area:.0%} of the city")
    print(f"  highest-ranked intersection with Argoverse scenarios: citywide rank {first}")
    print(f"  the {first - 1} ranked above it are a median "
          f"{out.head(first - 1).distance(footprint).median() / 1000:.1f} km outside coverage")

    kept = np.nansum(expected) * CELL_M * CELL_M / 1e6 / risk["eb_expected_yr"].sum()
    print(f"\nRASTER GRID: {width} x {height} cells of {CELL_M} m, {UTM}")
    print(f"  intersection cells with a value: {np.isfinite(cells).sum():,}")
    print(f"  smoothed expected surface keeps {kept:.1%} of expected crashes inside the study area")
    print(f"  expected crashes per km² per year: max {np.nanmax(expected):.1f}")
    print(f"  excess crashes per km² per year:   max {np.nanmax(excess):.1f}")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*[(x, y) for x, y, _ in peaks(excess, transform)])),
                           crs=UTM)
    near = gpd.sjoin_nearest(pts, risk[["street_names", "neighborhood", "geometry"]])
    print("  peaks of the excess surface (nearest intersection):")
    for (_, r), (_, _, v) in zip(near.iterrows(), peaks(excess, transform)):
        print(f"    {v:5.1f}  {r['street_names']} ({r['neighborhood']})")

    print("\nSAVED")
    for p in paths.values():
        print(f"  {p.relative_to(REPO)}  ({p.stat().st_size / 1e6:.1f} MB)")

    # 7. Preview: 25 m cells downtown | smoothed expected | smoothed excess with the five and Fifth Ave.
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.5))
    extent = (minx, maxx, miny, maxy)
    city_gs = gpd.GeoSeries([city], crs=UTM)
    for ax in axes:
        ax.set_axis_off()
    centre = risk.loc[risk["int_id"] == 3732, "geometry"].iloc[0]
    ax = axes[0]
    ax.imshow(cells, extent=extent, cmap="inferno", interpolation="nearest")
    circles.boundary.plot(ax=ax, color="#888888", linewidth=0.5)
    ax.set_xlim(centre.x - 500, centre.x + 500)
    ax.set_ylim(centre.y - 500, centre.y + 500)
    ax.set_title("Downtown: expected crashes per year on 25 m cells")
    for ax, arr, title in [(axes[1], expected, "Expected crashes per km² per year"),
                           (axes[2], excess, "Excess crashes per km² per year")]:
        # Square-root colour scale: one very high peak would otherwise leave the rest of the city dark.
        im = ax.imshow(arr, extent=extent, cmap="inferno", interpolation="bilinear", norm=PowerNorm(0.5))
        city_gs.boundary.plot(ax=ax, color="#666666", linewidth=0.6)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fifth.plot(ax=axes[2], color="#4FC3F7", linewidth=1.2)
    five.plot(ax=axes[2], color="none", edgecolor="#4FC3F7", markersize=80, linewidth=1.5)
    for _, r in five.iterrows():
        axes[2].annotate(str(r["top5"]), (r.geometry.x, r.geometry.y), xytext=(6, 6),
                         textcoords="offset points", color="#4FC3F7", fontsize=10, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = PROCESSED / "05_risk_preview.png"
    fig.savefig(png, dpi=130)
    print(f"  {png.relative_to(REPO)}")


if __name__ == "__main__":
    main()
