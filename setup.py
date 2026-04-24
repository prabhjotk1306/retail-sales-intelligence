"""
End-to-end pipeline runner for the UCI Online Retail dataset.

Usage:
    python setup.py           # full run
    python setup.py --no-load # skip loading (use existing CSVs)
"""

import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(__file__))


def banner(text: str):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-load", action="store_true",
                        help="Skip data loading, use existing CSVs")
    args = parser.parse_args()
    t0 = time.time()

    # 1. Load & clean real data
    if not args.no_load:
        banner("Step 1 / 4 — Loading UCI Online Retail Data")
        from src.data_loader import load_and_clean
        load_and_clean(verbose=True)
    else:
        print("\nSkipping data load (--no-load flag).")

    # 2. Build SQLite DB
    banner("Step 2 / 4 — Building SQLite Database")
    from src.database import build_database
    db = build_database(verbose=True)

    # 3. EDA
    banner("Step 3 / 4 — Exploratory Data Analysis")
    from src.eda import run_eda
    stats = run_eda(db, verbose=True)

    # 4a. Segmentation
    banner("Step 4a / 4 — Customer Segmentation (RFM + K-Means)")
    from src.segmentation import run_rfm_segmentation
    df_seg, seg_summary = run_rfm_segmentation(db)

    # 4b. Forecasting
    banner("Step 4b / 4 — Sales Forecasting")
    from src.forecasting import run_forecasting
    forecast_df, metrics_df = run_forecasting(db, test_months=2, horizon=6)

    db.close()

    elapsed = time.time() - t0
    banner(f"Pipeline Complete in {elapsed:.1f}s")

    report_dir = os.path.join(os.path.dirname(__file__), "reports", "static")
    plots = [f for f in os.listdir(report_dir) if f.endswith(".png")]
    print(f"  Reports : {len(plots)} plots in reports/static/")
    print(f"  Database: data/retail.db")
    print(f"\n  Launch dashboard:")
    print(f"    streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()
