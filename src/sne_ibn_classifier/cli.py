import argparse
from .classify import classify_features_csv


def main():
    parser = argparse.ArgumentParser(
        description="Classify extracted supernova light-curve features as Type Ibn candidates."
    )
    parser.add_argument("features_csv", help="CSV file containing extracted light-curve features.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None, help="Optional output CSV path.")

    args = parser.parse_args()

    results = classify_features_csv(args.features_csv, threshold=args.threshold)

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"Saved results to {args.output}")
    else:
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()