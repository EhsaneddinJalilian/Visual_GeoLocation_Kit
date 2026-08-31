"""
Geolocation Evaluation Pipeline
=================================
Reads a ground-truth database (CSV or Excel: image_name, lat, lon columns),
runs each available geolocation method on every image, computes distance
error against ground truth, and writes:
 
  1. results_detailed.xlsx  - every image x every method, with predicted
                               lat/lon and error in km
  2. results_summary.xlsx   - per-method aggregate metrics (mean/median
                               error, accuracy within standard thresholds)
 
TWO WAYS TO RUN THIS:
 
  1. FROM VS CODE, just hit Run (no setup needed):
     Edit the CONFIG block right below this docstring with your paths,
     then click the Run button (or press F5). No command-line arguments
     needed - the script falls back to CONFIG when none are given.
 
  2. FROM A CONSOLE / TERMINAL, with explicit arguments (overrides CONFIG):
       python evaluate_pipeline.py \\
           --database ground_truth.xlsx \\
           --image-dir /path/to/images \\
           --output-dir ./results \\
           --globe-url http://0.0.0.0:8081/v1 \\
           --methods geoclip,streetclip,gaea,globe
 
     Any flag you pass on the command line overrides the CONFIG default
     for that value - you don't need to pass all of them, just the ones
     you want to change for that run.
 
  --methods accepts a comma-separated subset of: geoclip, streetclip, gaea, globe
  (Picarta and GeoVista were removed - see README.md.)
 
EXPECTED DATABASE FORMAT (csv or xlsx - detected from file extension):
  image_name,lat,lon
  photo001.jpg,34.0522,-118.2437
  photo002.jpg,51.5074,-0.1278
 
  Column name matching is case-insensitive and tries common variants
  (lat/latitude, lon/lng/longitude, image_name/filename/image/name).
 
IMPORTANT - THIS HAS NOT BEEN RUN END-TO-END ON REAL DATA:
  My sandbox can't reach huggingface.co and has no GPU, so GeoCLIP,
  StreetCLIP, GAEA, and GLOBE were never tested against real images here -
  only syntax-checked. Run this on a small (3-5 image) sample with known
  answers first, inspect results_detailed.xlsx by hand, and confirm the
  numbers look sane before running your full dataset.
"""
 
import argparse
import os
import math
import re
import sys
from datetime import datetime
 
import pandas as pd
 
from geoloc_methods import run_geoclip, run_streetclip, run_gaea, run_globe
 
 
 
# =============================================================================
# CONFIG - edit these if you're running this from VS Code's Run button.
# Anything passed on the command line overrides these defaults, so this is
# safe to leave as-is if you always run from a terminal instead.
# =============================================================================
CONFIG = {
    "database": f"/PATH_TO_THE/ground_truth.csv",    # path to your csv or xlsx with image_name/lat/lon
    "image_dir": f"/PATH_TO_THE/images",           # folder containing the images
    "output_dir": f"/PATH_TO_THE/results",         # where results_detailed.xlsx / results_summary.xlsx go
    "methods": "all",              # comma-separated: geoclip,streetclip,gaea,globe
    "globe_url": "http://0.0.0.0:8081/v1",  # only needed if 'globe' is in methods - your vLLM server URL
    "limit": None,                     # e.g. 3 to only test the first 3 rows
}
# =============================================================================


# Standard thresholds used in the geolocation literature (im2gps-style benchmarks)
ACCURACY_THRESHOLDS_KM = [1, 25, 200, 750, 2500]
 
 
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/lon points."""
    if any(v is None for v in [lat1, lon1, lat2, lon2]):
        return None
    R = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))
 
 
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
 
 
def extract_image_id(name):
    """
    Extract a matching key from an image name/filename, robust to naming
    variations like:
      'compressed_1069809111.jpg' -> '1069809111'
      '1069809111.jpg'            -> '1069809111'
      '1069809111'                -> '1069809111'
      'IMG_compressed_042.png'    -> '042'
 
    Strategy: take the last run of digits found anywhere in the string
    (extension stripped first so a numeric extension can't interfere).
    Falls back to the full lowercased stem if no digits are found at all,
    so non-numeric IDs still get an exact-match attempt.
    """
    stem = os.path.splitext(str(name).strip())[0]
    matches = re.findall(r"\d+", stem)
    if matches:
        return matches[-1]  # last numeric run = the trailing image ID
    return stem.lower()
 
 
def scan_image_folder(image_dir):
    """Return a sorted list of image filenames actually present in image_dir."""
    files = []
    for f in os.listdir(image_dir):
        ext = os.path.splitext(f)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            files.append(f)
    return sorted(files)
 
 
def load_ground_truth(database_path):
    """Load the ground-truth database (CSV or Excel), tolerantly matching column names."""
    ext = os.path.splitext(database_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(database_path)
    elif ext in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(database_path)
    else:
        # Fall back: try csv first, then excel, in case the extension is missing/unusual
        try:
            df = pd.read_csv(database_path)
        except Exception:
            df = pd.read_excel(database_path)
 
    cols_lower = {c.lower().strip(): c for c in df.columns}
 
    def find_col(*candidates):
        for cand in candidates:
            if cand in cols_lower:
                return cols_lower[cand]
        return None
 
    name_col = find_col("image_name", "image", "filename", "name", "file", "image_id", "id", "img_name", "img")
    lat_col = find_col("lat", "latitude")
    lon_col = find_col("lon", "lng", "longitude")
 
    missing = [n for n, c in [("image name", name_col), ("latitude", lat_col), ("longitude", lon_col)] if c is None]
    if missing:
        raise ValueError(
            f"Could not find columns for: {', '.join(missing)}. "
            f"Found columns: {list(df.columns)}. "
            f"Expected something like image_name/lat/lon (case-insensitive)."
        )
 
    out = df[[name_col, lat_col, lon_col]].copy()
    out.columns = ["image_name", "gt_lat", "gt_lon"]
    return out
 
 
METHOD_RUNNERS = {
    "geoclip": lambda path, args: run_geoclip(path),
    "streetclip": lambda path, args: run_streetclip(path),
    "gaea": lambda path, args: run_gaea(path),
    "globe": lambda path, args: run_globe(path, args.globe_url),
}
 
 
def main():
    parser = argparse.ArgumentParser(description="Evaluate geolocation methods against ground truth.")
    parser.add_argument("--database", default=CONFIG["database"],
                         help=f"Path to xlsx with image_name/lat/lon columns (default: {CONFIG['database']})")
    parser.add_argument("--image-dir", default=CONFIG["image_dir"],
                         help=f"Directory containing the images (default: {CONFIG['image_dir']})")
    parser.add_argument("--output-dir", default=CONFIG["output_dir"],
                         help=f"Where to write results (default: {CONFIG['output_dir']})")
    parser.add_argument("--methods", default=CONFIG["methods"],
                         help=f"Comma-separated subset of: geoclip,streetclip,gaea,globe (default: {CONFIG['methods']})")
    parser.add_argument("--globe-url", default=CONFIG["globe_url"],
                         help=f"URL of a running GLOBE vLLM server (default: {CONFIG['globe_url']})")
    parser.add_argument("--limit", type=int, default=CONFIG["limit"],
                         help="Only process the first N rows (useful for a quick test)")
    # parse_known_args tolerates the extra args VS Code / Jupyter sometimes injects
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Note: ignoring unrecognized arguments (likely injected by your IDE): {unknown}")
 
    print(f"Config in use — database: {args.database} | image_dir: {args.image_dir} | "
          f"output_dir: {args.output_dir} | methods: {args.methods}")
    if not os.path.exists(args.database):
        print(f"\nERROR: database file not found: {args.database}")
        print("Either edit the CONFIG block at the top of this script, or pass --database when running from a terminal.")
        sys.exit(1)
    if not os.path.isdir(args.image_dir):
        print(f"\nERROR: image directory not found: {args.image_dir}")
        print("Either edit the CONFIG block at the top of this script, or pass --image-dir when running from a terminal.")
        sys.exit(1)
 
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    if methods == ["all"]:
        methods = list(METHOD_RUNNERS.keys())
        print(f"'all' requested - running every registered method: {methods}")
        print("  Note: gaea/globe need a GPU (gaea) or a GPU + self-hosted vLLM server "
              "you deploy yourself (globe). streetclip/geoclip run on CPU too, just slower. "
              "Any method that isn't set up will fail gracefully per-image rather than "
              "stopping the run.")
    unknown = [m for m in methods if m not in METHOD_RUNNERS]
    if unknown:
        print(f"Unknown method(s): {unknown}. Valid options: {list(METHOD_RUNNERS.keys())} (or 'all')")
        sys.exit(1)
 
    gt_df = load_ground_truth(args.database)
    # Build a lookup dict keyed by extracted image ID (robust to prefixes like
    # 'compressed_' and to whether the CSV stores the bare ID, filename, etc.)
    gt_lookup = {}
    gt_key_collisions = []
    for _, row in gt_df.iterrows():
        key = extract_image_id(row["image_name"])
        if key in gt_lookup:
            gt_key_collisions.append(key)
        gt_lookup[key] = (row["gt_lat"], row["gt_lon"])
    if gt_key_collisions:
        print(f"WARNING: {len(gt_key_collisions)} ground-truth rows share a matching ID with "
              f"another row (last one wins). Example ID(s): {gt_key_collisions[:5]}")
 
    image_files = scan_image_folder(args.image_dir)
    if not image_files:
        print(f"\nERROR: no image files found in {args.image_dir} "
              f"(looked for extensions: {sorted(IMAGE_EXTENSIONS)})")
        sys.exit(1)
 
    if args.limit:
        image_files = image_files[:args.limit]
 
    os.makedirs(args.output_dir, exist_ok=True)
 
    n_with_gt = sum(1 for f in image_files if extract_image_id(f) in gt_lookup)
    n_without_gt = len(image_files) - n_with_gt
 
    print(f"Found {len(image_files)} images in {args.image_dir}")
    print(f"  {n_with_gt} have matching ground truth in {args.database}")
 
    if n_with_gt == 0 and image_files:
        print("\n  DIAGNOSTIC - zero matches found, here's what's actually being compared:")
        print(f"  Ground-truth column detected as image name: {list(gt_df.columns)}")
        print(f"  Sample raw values from that column (first 5): {gt_df['image_name'].head(5).tolist()}")
        print(f"  Sample extracted GT keys (first 5): {list(gt_lookup.keys())[:5]}")
        print(f"  Sample image filenames from folder (first 5): {image_files[:5]}")
        print(f"  Sample extracted image-folder keys (first 5): "
              f"{[extract_image_id(f) for f in image_files[:5]]}")
        print("  If the two key lists above don't share any values, the IDs in your CSV "
              "genuinely don't correspond to the IDs in your filenames - check the CSV is "
              "the right one for this image folder, or tell me the exact CSV format and "
              "I'll fix the matching logic.\n")
 
    if n_without_gt:
        print(f"  {n_without_gt} have NO matching ground truth row - predictions will still run, "
              f"but no error_km can be computed for them")
    print(f"Running methods: {methods}")
    print("=" * 60)
 
    detailed_rows = []
 
    for i, image_name in enumerate(image_files):
        image_path = os.path.join(args.image_dir, image_name)
        gt_entry = gt_lookup.get(extract_image_id(image_name))
        gt_lat, gt_lon = gt_entry if gt_entry else (None, None)
 
        print(f"\n[{i+1}/{len(image_files)}] {image_name}"
              + ("" if gt_entry else "  (no ground truth match)"))
 
        for method in methods:
            runner = METHOD_RUNNERS[method]
            try:
                result = runner(image_path, args)
            except Exception as e:
                print(f"  [{method}] Unexpected error: {e}")
                result = None
 
            if result is None:
                detailed_rows.append({
                    "image_name": image_name, "method": method,
                    "gt_lat": gt_lat, "gt_lon": gt_lon,
                    "pred_lat": None, "pred_lon": None,
                    "error_km": None, "status": "failed_or_skipped",
                })
                continue
 
            pred_lat, pred_lon = result.get("lat"), result.get("lon")
            if pred_lat is None or pred_lon is None:
                detailed_rows.append({
                    "image_name": image_name, "method": method,
                    "gt_lat": gt_lat, "gt_lon": gt_lon,
                    "pred_lat": None, "pred_lon": None,
                    "error_km": None, "status": "unparseable_response",
                })
                continue
 
            error_km = haversine_km(gt_lat, gt_lon, pred_lat, pred_lon)
            if error_km is not None:
                print(f"  [{method}] predicted ({pred_lat:.4f}, {pred_lon:.4f})  error={error_km:.1f} km")
                status = "ok"
            else:
                print(f"  [{method}] predicted ({pred_lat:.4f}, {pred_lon:.4f})  (no ground truth to compare against)")
                status = "ok_no_ground_truth"
            detailed_rows.append({
                "image_name": image_name, "method": method,
                "gt_lat": gt_lat, "gt_lon": gt_lon,
                "pred_lat": pred_lat, "pred_lon": pred_lon,
                "error_km": error_km, "status": status,
            })
 
    detailed_df = pd.DataFrame(detailed_rows)
    detailed_path = os.path.join(args.output_dir, "results_detailed.xlsx")
    detailed_df.to_excel(detailed_path, index=False)
    print(f"\nWrote detailed results to {detailed_path}")
 
    # --- Summary metrics per method ---
    summary_rows = []
    for method in methods:
        sub = detailed_df[detailed_df["method"] == method]
        n_total = len(sub)
        ok = sub[sub["status"] == "ok"]
        n_ok = len(ok)
        n_no_gt = len(sub[sub["status"] == "ok_no_ground_truth"])
        n_failed = n_total - n_ok - n_no_gt
 
        row = {
            "method": method,
            "n_images": n_total,
            "n_successful_with_gt": n_ok,
            "n_successful_no_gt": n_no_gt,
            "n_failed_or_skipped": n_failed,
        }
 
        if n_ok > 0:
            errors = ok["error_km"]
            row["mean_error_km"] = round(errors.mean(), 2)
            row["median_error_km"] = round(errors.median(), 2)
            for thresh in ACCURACY_THRESHOLDS_KM:
                pct = (errors <= thresh).mean() * 100
                row[f"pct_within_{thresh}km"] = round(pct, 1)
        else:
            row["mean_error_km"] = None
            row["median_error_km"] = None
            for thresh in ACCURACY_THRESHOLDS_KM:
                row[f"pct_within_{thresh}km"] = None
 
        summary_rows.append(row)
 
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.output_dir, "results_summary.xlsx")
    summary_df.to_excel(summary_path, index=False)
 
    print(f"Wrote summary results to {summary_path}")
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))
 
 
if __name__ == "__main__":
    main()