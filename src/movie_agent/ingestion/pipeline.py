"""
Unified data ingestion pipeline.

Orchestrates CSV extraction, SQL database population, and vector index building.
"""

import json
import sqlite3
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from movie_agent.config.settings import (
    CREDITS_CSV,
    CREDITS_CSV_FILE_NAME,
    MOVIES_CSV,
    MOVIES_CSV_FILE_NAME,
    RAW_DATA_DIR,
    SQLITE_DB,
    TMDB_ZIP_FILE_NAME,
    TMDB_ZIP_PATH,
    VECTOR_DB_CONFIG,
)
from movie_agent.ingestion.csv_reader import TMDBReader
from movie_agent.ingestion.data_processor import DataProcessor
from movie_agent.ingestion.sql_builder import SQLiteMovieDB
from movie_agent.ingestion.vector_builder import FaissHNSWMovieVectorDB
from movie_agent.logging.logger import get_logger

logger = get_logger(__name__)

# Required CSV files in the zip
REQUIRED_FILES = [CREDITS_CSV_FILE_NAME, MOVIES_CSV_FILE_NAME]


class IngestionPipeline:
    """Main data ingestion pipeline."""

    def __init__(self):
        """Initialize ingestion pipeline."""
        self.reader = TMDBReader(MOVIES_CSV, CREDITS_CSV)
        self.processor = DataProcessor()
        logger.info("Ingestion pipeline initialized")

    def process_movie_record(
        self, movie_row: pd.Series, credits_row: pd.Series
    ) -> dict[str, Any]:
        """
        Process a single movie record by combining movies and credits data.

        Args:
            movie_row: Row from movies DataFrame
            credits_row: Row from credits DataFrame (matched by ID)

        Returns:
            Processed movie dictionary
        """
        # Extract basic information
        movie_id = int(movie_row["id"])
        title = movie_row["title"]
        overview = movie_row.get("overview", "")

        # Extract year from release_date
        year = self.processor.extract_year_from_date(movie_row.get("release_date", ""))

        # Extract and process genres
        genres_list = self.processor.extract_genres(movie_row.get("genres", "[]"))
        genres_json = json.dumps(genres_list)

        # Extract and process keywords
        keywords_list = self.processor.extract_keywords(movie_row.get("keywords", "[]"))
        keywords_json = json.dumps(keywords_list)

        # Extract and process production companies
        production_list = self.processor.extract_production_companies(
            movie_row.get("production_companies", "[]")
        )
        production_json = json.dumps(production_list)

        # Process credits data
        cast_json_str = (
            credits_row.get("cast", "[]") if credits_row is not None else "[]"
        )
        crew_json_str = (
            credits_row.get("crew", "[]") if credits_row is not None else "[]"
        )

        # Extract director from crew
        director = self.processor.extract_director(crew_json_str)

        # Extract cast names
        cast_names = self.processor.extract_cast_names(cast_json_str)
        cast_json = json.dumps(cast_names)

        # Extract crew names
        crew_names = self.processor.extract_crew_names(crew_json_str)
        crew_json = json.dumps(crew_names)

        # Build movie dict
        movie_dict = {
            "id": movie_id,
            "title": title,
            "year": year,
            "director": director,
            "overview": overview,
            "rating": movie_row.get("vote_average"),
            "genres": genres_json,
            "cast": cast_json,
            "crew": crew_json,
            "keywords": keywords_json,
            "production": production_json,
            "budget": int(movie_row.get("budget", 0)),
            "revenue": int(movie_row.get("revenue", 0)),
            "runtime": movie_row.get("runtime"),
            "popularity": movie_row.get("popularity"),
            "vote_count": int(movie_row.get("vote_count", 0)),
            "release_date": movie_row.get("release_date"),
            "original_language": movie_row.get("original_language"),
        }

        return movie_dict

    def run(self):
        """
        Execute complete ingestion pipeline.

        Steps:
            1. Read CSV files
            2. Merge movies and credits by ID
            3. Process and transform data
            4. Create SQL database
            5. Populate database
        """
        logger.info("=" * 70)
        logger.info("STARTING DATA INGESTION PIPELINE")
        logger.info("=" * 70)

        # Step 1: Read CSV files
        logger.info("Step 1: Reading CSV files...")
        movies_df, credits_df = self.reader.read_all()
        self.reader.validate_datasets(movies_df, credits_df)

        # Step 2: Merge datasets
        logger.info("Step 2: Merging datasets...")
        # Rename 'id' in credits to 'movie_id' for clarity
        credits_df = credits_df.rename(columns={"movie_id": "id"})

        # Merge on 'id'
        merged_df = movies_df.merge(
            credits_df[["id", "cast", "crew"]], on="id", how="left"
        )
        logger.info(f"Merged dataset: {len(merged_df)} records")

        # Step 3: Process all records
        logger.info("Step 3: Processing movie records...")
        processed_movies = []

        for idx, (_, row) in enumerate(merged_df.iterrows(), start=1):
            try:
                # Create a mock credits row from merged data
                credits_data = pd.Series(
                    {"cast": row.get("cast", "[]"), "crew": row.get("crew", "[]")}
                )

                movie_dict = self.process_movie_record(row, credits_data)
                processed_movies.append(movie_dict)

                if (idx + 1) % 500 == 0:
                    logger.info(f"Processed {idx + 1}/{len(merged_df)} movies")

            except Exception as e:
                logger.error(f"Error processing movie ID {row.get('id')}: {str(e)}")
                continue

        logger.info(f"Processed {len(processed_movies)} movies successfully")

        # Step 4: Create and populate database
        logger.info("Step 4: Creating SQL database...")
        with SQLiteMovieDB(SQLITE_DB) as db:
            db.create_schema()
            db.bulk_insert_movies(processed_movies)
            db.verify_data()

        logger.info("" + "=" * 70)
        logger.info("DATA INGESTION COMPLETE")
        logger.info(f"Database created at: {SQLITE_DB}")
        logger.info("=" * 70)


class VectorDBIngestionPipeline:
    """Vector database ingestion pipeline."""

    def read_movies_from_sql(self, db_path: Path) -> list[dict[str, Any]]:
        """Read movies from SQLite."""
        logger.info(f"Reading from: {db_path}")

        if not db_path.exists():
            logger.error(f"Database not found: {db_path}")
            raise FileNotFoundError(f"Database not found: {db_path}")

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM movies")
        rows = cursor.fetchall()
        movies = [dict(row) for row in rows]
        conn.close()

        logger.info(f"Read {len(movies)} movies")
        return movies

    def run(self):
        """Execute pipeline."""
        logger.info("=" * 70)
        logger.info("STARTING VECTOR DB INGESTION")
        logger.info("=" * 70)

        logger.info("Step 1: Reading movies...")
        try:
            movies = self.read_movies_from_sql(SQLITE_DB)
        except Exception as e:
            logger.error(f"Failed: {str(e)}")
            logger.info("Run SQL ingestion first: python scripts/ingest.py")
            raise

        logger.info("Step 2: Initializing FAISS HNSW...")
        vector_db = FaissHNSWMovieVectorDB(
            embedding_model=VECTOR_DB_CONFIG["embedding_model"],
            vector_index_path=VECTOR_DB_CONFIG["index_path"],
            meta_path=VECTOR_DB_CONFIG["meta_path"],
        )

        logger.info("Step 3: Building index...")
        logger.info(f"Model: {VECTOR_DB_CONFIG['embedding_model']}")
        logger.info(f"Movies: {len(movies)}")
        vector_db.build_index(
            movies,
            M=VECTOR_DB_CONFIG["default_m"],
            efConstruction=VECTOR_DB_CONFIG["default_ef_construction"],
        )

        logger.info("Step 4: Saving...")
        vector_db.save()

        logger.info("=" * 70)
        logger.info("VECTOR DB CREATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Index: {VECTOR_DB_CONFIG['index_path']}")
        logger.info(f"Metadata: {VECTOR_DB_CONFIG['meta_path']}")
        stats = vector_db.get_stats()
        logger.info(f"Stats: {stats} vectors, dim={stats.get('embedding_dim')}")


def extract_csv_files() -> bool:
    """
    Extract required CSV files from zip archive.

    Returns:
        True if extraction successful, False otherwise
    """
    zip_path = TMDB_ZIP_PATH

    # Check if zip file exists
    if not zip_path.exists():
        logger.error(f"Zip file not found at {zip_path}")
        logger.error("Please download the correct zip file from:")
        logger.error("https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
        return False

    # Validate it's a valid zip file
    if not zipfile.is_zipfile(zip_path):
        logger.error(f"{zip_path} is not a valid zip file")
        logger.error("Please download the correct zip file from:")
        logger.error("https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
        return False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Get all files in the zip
            zip_contents = zf.namelist()

            # Check if required files exist in zip
            missing_files = []
            for required_file in REQUIRED_FILES:
                # Check if file exists (could be in root or subdirectory)
                matching_files = [f for f in zip_contents if f.endswith(required_file)]
                if not matching_files:
                    missing_files.append(required_file)

            if missing_files:
                logger.error(f"Required files missing from zip: {missing_files}")
                logger.error(f"Files found in zip: {zip_contents}")
                logger.error("Please extract correct CSV files from:")
                logger.error("https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
                return False

            logger.info(f"Extracting CSV files from {TMDB_ZIP_FILE_NAME}")
            for required_file in REQUIRED_FILES:
                # Find the file in zip (handle subdirectories)
                matching_files = [f for f in zip_contents if f.endswith(required_file)]

                for file_in_zip in matching_files:
                    # Extract to RAW_DATA_DIR with just the filename (no subdirs)
                    source = zf.open(file_in_zip)
                    target_path = RAW_DATA_DIR / required_file

                    with open(target_path, "wb") as target:
                        target.write(source.read())

                    # Get file size
                    size_mb = target_path.stat().st_size / (1024 * 1024)
                    logger.info(f"Extracted {required_file} ({size_mb:.2f} MB)")

            logger.info(f"Successfully extracted all CSV files to {RAW_DATA_DIR}")
            return True

    except Exception as e:
        logger.error(f"Error extracting files: {e}")
        logger.error("Please extract correct CSV files from:")
        logger.error("https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
        return False


def main():
    """Main entry point: extract CSVs, run SQL pipeline, run vector pipeline."""
    # Extract CSV files from zip
    extraction_success = extract_csv_files()

    if not extraction_success:
        logger.error("Extraction failed. Data ingestion execution aborted.")
        sys.exit(1)

    logger.info("Starting data ingestion...")
    try:
        sql_pipeline = IngestionPipeline()
        sql_pipeline.run()

        vector_pipeline = VectorDBIngestionPipeline()
        vector_pipeline.run()

        logger.info("Data ingestion completed successfully!")
    except Exception as e:
        logger.error(f"Data ingestion execution failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
