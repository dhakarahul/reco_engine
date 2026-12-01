import io
import os
import ssl
import urllib.request
import zipfile
import pandas as pd

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download_and_extract_movielens(raw_dir: str = "data/raw") -> str:
    """Downloads MovieLens 100K zip and extracts it to raw_dir if not present."""
    os.makedirs(raw_dir, exist_ok=True)
    target_folder = os.path.join(raw_dir, "ml-100k")

    if os.path.exists(target_folder) and os.path.exists(os.path.join(target_folder, "u.data")):
        print(f"Dataset already exists at {target_folder}.")
        return target_folder

    print(f"Downloading MovieLens 100K from {MOVIELENS_URL}...")
    req = urllib.request.Request(
        MOVIELENS_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )

    # Bypass local Windows certificate store validation for GroupLens download
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(req, context=ctx) as response:
        zip_bytes = response.read()

    print("Extracting archive...")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        z.extractall(raw_dir)

    print(f"Extracted files to {target_folder}.")
    return target_folder


def load_raw_interactions(ml_100k_dir: str) -> pd.DataFrame:
    """Loads u.data (interactions) using compact primitive types."""
    data_path = os.path.join(ml_100k_dir, "u.data")
    names = ["user_id", "item_id", "rating", "timestamp"]
    dtypes = {
        "user_id": "int32",
        "item_id": "int32",
        "rating": "float32",
        "timestamp": "int64",
    }
    return pd.read_csv(data_path, sep="\t", names=names, dtype=dtypes, engine="c")


def load_raw_items(ml_100k_dir: str) -> pd.DataFrame:
    """Loads u.item (movie catalog metadata)."""
    item_path = os.path.join(ml_100k_dir, "u.item")
    columns = [
        "item_id", "title", "release_date", "video_release_date", "imdb_url",
        "unknown", "action", "adventure", "animation", "children", "comedy",
        "crime", "documentary", "drama", "fantasy", "film_noir", "horror",
        "musical", "mystery", "romance", "sci_fi", "thriller", "war", "western"
    ]
    df = pd.read_csv(
        item_path,
        sep="|",
        names=columns,
        encoding="latin-1",
        usecols=["item_id", "title", "release_date"]
    )
    df["item_id"] = df["item_id"].astype("int32")
    return df