"""Load IEEE-CIS CSVs into MySQL using native LOAD DATA LOCAL INFILE."""

import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()


def load_csv_fast(csv_path, table_name, engine):
    """Load CSV into MySQL using native bulk loader."""
    print(f"\nLoading {csv_path} -> {table_name}")

    # Read 1000 rows just to infer the schema
    print("  Inferring schema from sample...")
    sample = pd.read_csv(csv_path, nrows=1000)
    print(f"  {sample.shape[1]} columns detected")

    # Create empty table with proper schema
    print(f"  Creating empty table '{table_name}'...")
    sample.head(0).to_sql(table_name, engine, if_exists="replace", index=False)

    # Bulk load full CSV using MySQL native loader
    print(f"  Bulk loading...")
    abs_path = os.path.abspath(csv_path).replace("\\", "/")

    sql = f"""
        LOAD DATA LOCAL INFILE '{abs_path}'
        INTO TABLE {table_name}
        FIELDS TERMINATED BY ','
        OPTIONALLY ENCLOSED BY '"'
        LINES TERMINATED BY '\r\\n'
        IGNORE 1 ROWS
    """

    with engine.connect() as conn:
        conn.execute(text(sql))
        conn.commit()

        count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()
        print(f"  Done. {count:,} rows loaded.")


def main():
    # Client-side local_infile must also be enabled
    engine = create_engine(
        os.getenv("DATABASE_URL"),
        connect_args={"local_infile": 1}
    )

    load_csv_fast("data/preprocessed/txn_cleaned.csv", "transactions", engine)
    load_csv_fast("data/preprocessed/idt_cleaned.csv", "identity", engine)

    print("\nAll done.")


if __name__ == "__main__":
    main()