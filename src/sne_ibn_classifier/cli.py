import argparse
import json

from .classify import classify_features_csv
from .lightcurve import classify_lightcurve_csv


def main():
    parser = argparse.ArgumentParser(
        description="Classify Type Ibn supernova candidates."
    )

    parser.add_argument("input_csv", help="Input CSV file.")
    parser.add_argument(
        "--mode",
        choices=["features", "lightcurve"],
        default="features",
        help="Use 'features' for extracted GP features or 'lightcurve' for raw photometry.",
    )
    parser.add_argument("--redshift", type=float, default=None)
    parser.add_argument("--object-id", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    if args.mode == "features":
        results = classify_features_csv(args.input_csv, threshold=args.threshold)

        if args.output:
            results.to_csv(args.output, index=False)
            print(f"Saved results to {args.output}")
        else:
            print(results.to_string(index=False))

    elif args.mode == "lightcurve":
        result = classify_lightcurve_csv(
            args.input_csv,
            object_id=args.object_id,
            redshift=args.redshift,
            threshold=args.threshold,
        )

        printable = {
            "oid": result["oid"],
            "p_Ibn": result.get("p_Ibn", result.get("p_Ibn_raw")),
            "predicted_class": result["predicted_class"],
        }

        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"Saved results to {args.output}")
        else:
            print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()