# Module 1 - Data Pipeline

## Overview

This module scrapes book catalogue data from Books to Scrape, cleans and transforms the data, converts GBP prices to INR using the fixed project baseline rate, stores the data in a normalized SQLite database, and demonstrates SQL and pandas-based querying.

## Data Source

https://books.toscrape.com/

The pipeline scrapes the first five catalogue pages, producing at least 60 book records.

## Currency Conversion

The project-defined fixed conversion rate used is:

1 GBP = 105.50 INR

No live exchange-rate API is required for the graded baseline.

## Fields Collected

- title
- price
- star_rating
- availability
- category

The cleaned dataset contains:

- title
- price_gbp
- price_inr
- rating
- in_stock
- category

## Cleaning Decisions

The GBP currency symbol is removed and the price is converted to float.

Star ratings from One to Five are mapped to integer values from 1 to 5.

Availability text is converted into a boolean in_stock field.

Numeric parsing failures are handled using median imputation.

Rows missing essential descriptive fields such as title or category are dropped because generating artificial descriptive values would reduce data quality.

## Database Design

The SQLite database uses two normalized tables.

### categories

- category_id - Primary Key
- category_name - Unique category name

### books

- book_id - Primary Key
- title
- price_gbp
- price_inr
- rating
- in_stock
- category_id - Foreign Key referencing categories

This design avoids repeating category names unnecessarily across book records.

## SQL Queries

The pipeline executes queries demonstrating:

- SELECT
- WHERE
- ORDER BY
- LIMIT
- DISTINCT
- BETWEEN
- IN
- JOIN

The query outputs are saved in:

sql_outputs.txt

## Pandas Validation

SQL query results are loaded using pd.read_sql_query().

The SQL JOIN result is also reproduced using pd.merge().

The two results are compared to confirm that they are equivalent.

## Run Instructions

From the project root:

```bash
python -m venv .venv