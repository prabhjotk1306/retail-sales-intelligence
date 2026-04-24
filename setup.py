"""
End-to-end pipeline runner.

Usage:
    python setup.py            # full run (generate → DB → EDA → segment → forecast)
    python setup.py --no-data  # skip data generation (use existing CSVs)
"""

import sys
import time
import argparse
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))


def banner(text: str):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-data", action="store_true",
                        help="Skip data generation, use existing CSVs")
    args = parser.parse_args()

    t0 = time.time()

    # ------------------------------------------------------------------ #
    # 1. Generate synthetic data                                           #
    # ------------------------------------------------------------------ #
    if not args.no_data:
        banner("Step 1 / 4 — Generating Synthetic Data")
        from src.data_generator import generate_all
        generate_all(verbose=True)
    else:
        print("\nSkipping data generation (--no-data flag set).")

    # ------------------------------------------------------------------ #
    # 2. Build SQLite database                                             #
    # ------------------------------------------------------------------ #
    banner("Step 2 / 4 — Building SQLite Database")
    from src.database import build_database
    db = build_database(verbose=True)

    # ------------------------------------------------------------------ #
    # 3. Exploratory Data Analysis                                         #
    # ------------------------------------------------------------------ #
    banner("Step 3 / 4 — Exploratory Data Analysis")
    from src.eda import run_eda
    stats = run_eda(db, verbose=True)

    # ------------------------------------------------------------------ #
    # 4a. Customer Segmentation                                            #
    # ------------------------------------------------------------------ #
    banner("Step 4a / 4 — Customer Segmentation (RFM + K-Means)")
    from src.segmentation import run_rfm_segmentation
    df_seg, seg_summary = run_rfm_segmentation(db)

    # ------------------------------------------------------------------ #
    # 4b. Sales Forecasting                                                #
    # ------------------------------------------------------------------ #
    banner("Step 4b / 4 — Sales Forecasting (Random Forest)")
    from src.forecasting import run_forecasting
    forecast_df, metrics_df = run_forecasting(db, test_months=3, horizon=6)

    # ------------------------------------------------------------------ #
    # Done                                                                 #
    # ------------------------------------------------------------------ #
    db.close()

    elapsed = time.time() - t0
    banner(f"Pipeline Complete in {elapsed:.1f}s")

    report_dir = os.path.join(os.path.dirname(__file__), "reports", "static")
    plots = [f for f in os.listdir(report_dir) if f.endswith(".png")]
    print(f"\n  Reports saved : {len(plots)} plots in reports/static/")
    print(f"  Database      : data/retail.db")
    print(f"  Processed data: data/processed/")

    print("\n  Launch the dashboard:")
    print("    streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()
