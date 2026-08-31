"""
Geolocation Test Kit — quick single-image CLI
================================================
A thin convenience wrapper for testing ONE image quickly from the command
line, with readable console output. All actual method logic lives in
geoloc_methods.py - this file just calls it and prints results.

For batch evaluation against a ground-truth database, use
evaluate_pipeline.py instead - that's the one to use for real evaluation
work. This file is just for quick one-off sanity checks (e.g. "does GeoCLIP
actually run on my machine", "let me eyeball one prediction before running
the whole dataset").

USAGE:
  python geoloc_test_kit.py path/to/image.jpg
  python geoloc_test_kit.py path/to/image.jpg --methods geoclip,streetclip,gaea
  python geoloc_test_kit.py path/to/image.jpg --methods all

--methods accepts a comma-separated subset of geoclip,streetclip,gaea,globe,
or 'all' to run everything. Defaults to geoclip (zero setup needed).

SETUP REQUIREMENTS PER METHOD - see README.md for full details on each:
  geoclip    - pip install geoclip                      (free, runs locally, no GPU needed)
  streetclip - pip install transformers torch pillow    (free, runs locally, no GPU needed)
  gaea       - pip install transformers qwen-vl-utils torch accelerate (GPU recommended)
  globe      - needs a GPU host running their vLLM server, pass --globe-url

(Picarta and GeoVista were removed - see README.md for why.)
"""

import argparse

from geoloc_methods import run_geoclip, run_streetclip, run_gaea, run_globe


METHOD_RUNNERS = {
    "geoclip": lambda path, args: run_geoclip(path, top_k=args.top_k),
    "streetclip": lambda path, args: run_streetclip(path),
    "gaea": lambda path, args: run_gaea(path),
    "globe": lambda path, args: run_globe(path, args.globe_url),
}


def main():
    parser = argparse.ArgumentParser(description="Run a single image through available geolocation tools.")
    parser.add_argument("image", help="Path to the test image")
    parser.add_argument("--methods", default="geoclip",
                         help="Comma-separated subset of geoclip,streetclip,gaea,globe, "
                              "or 'all' (default: geoclip)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of predictions to return (geoclip)")
    parser.add_argument("--globe-url", default="http://0.0.0.0:8081/v1",
                         help="URL of a running GLOBE vLLM server")
    args = parser.parse_args()

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    if methods == ["all"]:
        methods = list(METHOD_RUNNERS.keys())

    unknown = [m for m in methods if m not in METHOD_RUNNERS]
    if unknown:
        print(f"Unknown method(s): {unknown}. Valid options: {list(METHOD_RUNNERS.keys())} (or 'all')")
        return

    print("=" * 60)
    print(f"GEOLOCATION TEST KIT — image: {args.image}")
    print(f"Methods: {methods}")
    print("=" * 60)

    results = {}
    for method in methods:
        print(f"\n--- {method} ---")
        try:
            results[method] = METHOD_RUNNERS[method](args.image, args)
        except Exception as e:
            print(f"[{method}] Unexpected error: {e}")
            results[method] = None

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for method, result in results.items():
        if result and result.get("lat") is not None:
            extra = f"  ({result['country']}, {result['city']})" if result.get("country") else ""
            print(f"{method:10s}: ({result['lat']:.5f}, {result['lon']:.5f}){extra}")
        else:
            print(f"{method:10s}: no result (failed, skipped, or not configured - see log above)")

    return results


if __name__ == "__main__":
    main()