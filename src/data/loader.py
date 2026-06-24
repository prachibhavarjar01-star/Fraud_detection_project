import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


load_dotenv()


def load_csv_to_mysql(csv_file, table_name, engine):
    """Create table schema from sample and bulk load full CSV."""

    print(f"\nLoading {table_name}...")

    # Read a small sample to infer schema
    sample_df = pd.read_csv(csv_file, nrows=1000)

    # Replace existing table with fresh schema
    sample_df.head(0).to_sql(
        table_name,
        engine,
        if_exists="replace",
        index=False
    )

    # Convert Windows paths to MySQL-friendly format
    csv_path = os.path.abspath(csv_file).replace("\\", "/")

    load_sql = f"""
    LOAD DATA LOCAL INFILE '{csv_path}'
    INTO TABLE {table_name}
    FIELDS TERMINATED BY ','
    ENCLOSED BY '"'
    LINES TERMINATED BY '\n'
    IGNORE 1 LINES
    """

    with engine.begin() as conn:
        conn.execute(text(load_sql))

    print(f"Finished loading {table_name}")


def main():
    database_url = os.getenv("DATABASE_URL")

    engine = create_engine(
        database_url,
        connect_args={"local_infile": 1}
    )

    load_csv_to_mysql(
        "data/raw/train_transaction.csv",
        "transactions",
        engine
    )

    load_csv_to_mysql(
        "data/raw/train_identity.csv",
        "identity",
        engine
    )

    print("\nAll tables loaded successfully.")


if __name__ == "__main__":
    main()