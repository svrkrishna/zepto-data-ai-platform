import re
import sqlite3
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_URL = "https://books.toscrape.com/"
GBP_TO_INR = 105.50

DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "zepto_books.db"
CSV_PATH = DATA_DIR / "cleaned_books.csv"
OUTPUT_PATH = DATA_DIR / "sql_outputs.txt"


RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}
def get_soup(url):
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")
    except requests.RequestException as exc:
        print(f"Request failed for {url}: {exc}")
        return None
def get_book_category(book_url):
    soup = get_soup(book_url)

    if soup is None:
        return None

    breadcrumb = soup.select("ul.breadcrumb li a")

    if len(breadcrumb) >= 3:
        return breadcrumb[-1].get_text(strip=True)

    return None
def scrape_books(pages=5):
    books = []

    for page_number in range(1, pages + 1):
        page_url = (
            f"{BASE_URL}catalogue/page-{page_number}.html"
        )

        print(f"Scraping page {page_number}: {page_url}")

        soup = get_soup(page_url)

        if soup is None:
            continue

        products = soup.select("article.product_pod")

        for product in products:
            title_element = product.select_one("h3 a")
            price_element = product.select_one("p.price_color")
            rating_element = product.select_one("p.star-rating")
            availability_element = product.select_one(
                "p.instock.availability"
            )

            if title_element is None:
                continue

            title = title_element.get("title")

            relative_url = title_element.get("href")
            relative_url = relative_url.replace("../", "")

            book_url = f"{BASE_URL}catalogue/{relative_url}"

            price = (
                price_element.get_text(strip=True)
                if price_element
                else None
            )

            rating_classes = (
                rating_element.get("class", [])
                if rating_element
                else []
            )

            star_rating = None

            for value in rating_classes:
                if value in RATING_MAP:
                    star_rating = value
                    break

            availability = (
                availability_element.get_text(
                    " ",
                    strip=True
                )
                if availability_element
                else None
            )

            category = get_book_category(book_url)

            books.append(
                {
                    "title": title,
                    "price": price,
                    "star_rating": star_rating,
                    "availability": availability,
                    "category": category,
                }
            )

    return pd.DataFrame(books)
def clean_books(df):
    cleaned = df.copy()

    cleaned["price_gbp"] = (
        cleaned["price"]
        .astype(str)
        .str.extract(r"(\d+(?:\.\d+)?)")[0]
        .astype(float)
    )

    cleaned["rating"] = cleaned["star_rating"].map(RATING_MAP)

    cleaned["in_stock"] = (
        cleaned["availability"]
        .astype(str)
        .str.lower()
        .str.contains("in stock")
    )

    # Handle malformed numeric values using median imputation.
    if cleaned["price_gbp"].isna().any():
        median_price = cleaned["price_gbp"].median()
        cleaned["price_gbp"] = cleaned["price_gbp"].fillna(
            median_price
        )

    if cleaned["rating"].isna().any():
        median_rating = cleaned["rating"].median()

        if pd.isna(median_rating):
            median_rating = 3

        median_rating = int(round(median_rating))

        cleaned["rating"] = cleaned["rating"].fillna(
            median_rating
        )

    # Rows without essential identifying/category information
    # are dropped rather than inventing text values.
    cleaned = cleaned.dropna(
        subset=[
            "title",
            "category",
            "availability",
        ]
    )

    cleaned["rating"] = cleaned["rating"].astype(int)
    cleaned["in_stock"] = cleaned["in_stock"].astype(bool)

    cleaned["price_inr"] = (
        cleaned["price_gbp"] * GBP_TO_INR
    ).round(2)

    return cleaned[
        [
            "title",
            "price_gbp",
            "price_inr",
            "rating",
            "in_stock",
            "category",
        ]
    ]
def create_database(df):
    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = sqlite3.connect(DB_PATH)

    connection.execute("PRAGMA foreign_keys = ON")

    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT NOT NULL UNIQUE
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE books (
            book_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            price_gbp REAL NOT NULL,
            price_inr REAL NOT NULL,
            rating INTEGER NOT NULL
                CHECK (rating BETWEEN 1 AND 5),
            in_stock INTEGER NOT NULL
                CHECK (in_stock IN (0, 1)),
            category_id INTEGER NOT NULL,
            FOREIGN KEY (category_id)
                REFERENCES categories(category_id)
        )
        """
    )

    categories = sorted(df["category"].unique())

    cursor.executemany(
        """
        INSERT INTO categories (category_name)
        VALUES (?)
        """,
        [(category,) for category in categories],
    )

    category_lookup = {
        row[1]: row[0]
        for row in cursor.execute(
            """
            SELECT category_id, category_name
            FROM categories
            """
        )
    }

    book_rows = []

    for _, row in df.iterrows():
        book_rows.append(
            (
                row["title"],
                float(row["price_gbp"]),
                float(row["price_inr"]),
                int(row["rating"]),
                int(row["in_stock"]),
                category_lookup[row["category"]],
            )
        )

    cursor.executemany(
        """
        INSERT INTO books (
            title,
            price_gbp,
            price_inr,
            rating,
            in_stock,
            category_id
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        book_rows,
    )

    connection.commit()

    return connection
def run_sql_queries(connection):
    queries = {
        "Q1 - SELECT and WHERE": """
            SELECT title, price_gbp, rating
            FROM books
            WHERE rating = 5;
        """,

        "Q2 - ORDER BY and LIMIT": """
            SELECT title, price_gbp, price_inr
            FROM books
            ORDER BY price_gbp DESC
            LIMIT 10;
        """,

        "Q3 - DISTINCT": """
            SELECT DISTINCT category_name
            FROM categories
            ORDER BY category_name;
        """,

        "Q4 - BETWEEN": """
            SELECT title, price_gbp, rating
            FROM books
            WHERE price_gbp BETWEEN 20 AND 40
            ORDER BY price_gbp;
        """,

        "Q5 - JOIN": """
            SELECT
                b.book_id,
                b.title,
                b.price_gbp,
                b.price_inr,
                b.rating,
                b.in_stock,
                c.category_name
            FROM books AS b
            INNER JOIN categories AS c
                ON b.category_id = c.category_id
            ORDER BY b.rating DESC,
                     b.price_gbp DESC
            LIMIT 20;
        """,

        "Q6 - IN": """
            SELECT
                b.title,
                b.rating,
                c.category_name
            FROM books AS b
            JOIN categories AS c
                ON b.category_id = c.category_id
            WHERE b.rating IN (4, 5)
            ORDER BY b.rating DESC;
        """,
    }

    outputs = {}

    for name, query in queries.items():
        result = pd.read_sql_query(query, connection)
        outputs[name] = result

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as output_file:

        for name, dataframe in outputs.items():
            output_file.write(
                "=" * 80 + "\n"
            )
            output_file.write(
                name + "\n"
            )
            output_file.write(
                "=" * 80 + "\n"
            )
            output_file.write(
                dataframe.to_string(index=False)
            )
            output_file.write("\n\n")

    return queries, outputs
def compare_sql_and_pandas_join(
    connection,
    cleaned_df,
    join_query,
):
    sql_join_df = pd.read_sql_query(
        join_query,
        connection,
    )

    books_df = pd.read_sql_query(
        """
        SELECT *
        FROM books
        """,
        connection,
    )

    categories_df = pd.read_sql_query(
        """
        SELECT *
        FROM categories
        """,
        connection,
    )

    pandas_join_df = pd.merge(
        books_df,
        categories_df,
        on="category_id",
        how="inner",
    )

    pandas_join_df = (
        pandas_join_df[
            [
                "book_id",
                "title",
                "price_gbp",
                "price_inr",
                "rating",
                "in_stock",
                "category_name",
            ]
        ]
        .sort_values(
            ["rating", "price_gbp"],
            ascending=[False, False],
        )
        .head(20)
        .reset_index(drop=True)
    )

    sql_join_df = sql_join_df.reset_index(
        drop=True
    )

    print("\nSQL JOIN OUTPUT")
    print(sql_join_df)

    print("\nPANDAS MERGE OUTPUT")
    print(pandas_join_df)

    equivalent = sql_join_df.equals(
        pandas_join_df
    )

    print(
        "\nDo SQL JOIN and pandas merge match?",
        equivalent,
    )

    return equivalent
def main():
    print(
        "\nStarting Zepto Data Pipeline Capstone..."
    )

    raw_df = scrape_books(pages=5)

    print(
        f"\nRaw books scraped: {len(raw_df)}"
    )

    if raw_df.empty:
        raise RuntimeError(
            "No books were scraped."
        )

    cleaned_df = clean_books(raw_df)

    print(
        f"Clean books after processing: "
        f"{len(cleaned_df)}"
    )

    print(
        f"Categories found: "
        f"{cleaned_df['category'].nunique()}"
    )

    print(
        "\nData types:"
    )
    print(cleaned_df.dtypes)

    if len(cleaned_df) < 60:
        raise ValueError(
            "Acceptance criterion failed: "
            "fewer than 60 books."
        )

    if cleaned_df["category"].nunique() < 3:
        raise ValueError(
            "Acceptance criterion failed: "
            "fewer than 3 categories."
        )

    cleaned_df.to_csv(
        CSV_PATH,
        index=False,
    )

    connection = create_database(
        cleaned_df
    )

    queries, outputs = run_sql_queries(
        connection
    )

    # Read two query results using pd.read_sql_query
    pandas_query_1 = pd.read_sql_query(
        queries["Q1 - SELECT and WHERE"],
        connection,
    )

    pandas_query_2 = pd.read_sql_query(
        queries["Q2 - ORDER BY and LIMIT"],
        connection,
    )

    print(
        "\nPandas read_sql result 1:"
    )
    print(pandas_query_1.head())

    print(
        "\nPandas read_sql result 2:"
    )
    print(pandas_query_2.head())

    equivalent = compare_sql_and_pandas_join(
        connection,
        cleaned_df,
        queries["Q5 - JOIN"],
    )

    if not equivalent:
        raise AssertionError(
            "SQL JOIN and pandas merge "
            "results do not match."
        )

    connection.close()

    print(
        "\nPipeline completed successfully."
    )

    print(
        f"CSV saved to: {CSV_PATH}"
    )

    print(
        f"SQLite database saved to: "
        f"{DB_PATH}"
    )

    print(
        f"SQL outputs saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
