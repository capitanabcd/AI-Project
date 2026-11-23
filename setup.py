import os, json, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
from tqdm.auto import tqdm

# ---------- config ----------
BASE = "https://api.themoviedb.org/3"
HEADERS = {"accept": "application/json"}

START_YEAR, END_YEAR = 2016, 2026
PER_YEAR = 100
SORT_BY = "vote_count.desc"

DATA = Path("data")
RAW = DATA / "raw"
DISCOVER_CSV = DATA / "discover_ids.csv"
MOVIES_CSV = DATA / "tmdb_movies_raw.csv"

MAX_WORKERS = 8
MIN_INTERVAL = 0.03          # ~33 req/s

_last_call = [0.0]
_lock = threading.Lock()


# ---------- token ----------
def _token():
    p = Path(__file__).parent / "token.txt"
    if not p.exists():
        raise RuntimeError(
            "token.txt not found. Copy token.example.txt to token.txt and paste your TMDB token."
        )
    tok = p.read_text(encoding="utf-8").strip()
    if not tok or tok == "paste_your_tmdb_token_here":
        raise RuntimeError("token.txt is empty or still has the placeholder. Fill it in.")
    return tok


# ---------- http ----------
def get(path, params=None, retries=5):
    params = dict(params or {})
    params["api_key"] = _token()
    for attempt in range(retries):
        r = requests.get(f"{BASE}{path}", headers=HEADERS, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 2)))
        else:
            time.sleep(1.5 * (attempt + 1))
    r.raise_for_status()


def _throttle():
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


# ---------- discovery ----------
def discover_year(year):
    ids, rows, page = [], [], 1
    while len(ids) < PER_YEAR:
        data = get("/discover/movie", {
            "primary_release_date.gte": f"{year}-01-01",
            "primary_release_date.lte": f"{year}-12-31",
            "sort_by": SORT_BY,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        })
        for m in data["results"]:
            if m["id"] not in ids and len(ids) < PER_YEAR:
                ids.append(m["id"])
                rows.append({"id": m["id"], "discover_year": year,
                             "discover_page": page, "discover_rank": len(ids)})
        if page >= data["total_pages"] or page >= 500:
            break
        page += 1
    print(f"{year}: {len(ids)} ids (total_results available = {data['total_results']})")
    return rows


def run_discover():
    all_rows = []
    for y in range(START_YEAR, END_YEAR + 1):
        all_rows += discover_year(y)
    df = pd.DataFrame(all_rows).drop_duplicates("id")
    df.to_csv(DISCOVER_CSV, index=False)
    return df


# ---------- details ----------
def fetch_details(movie_id):
    f = RAW / f"{movie_id}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    _throttle()
    d = get(f"/movie/{movie_id}", {"append_to_response": "credits", "language": "en-US"})
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(f)
    return d


def join_names(items, key="name", n=None):
    names = [i[key] for i in (items or []) if i.get(key)]
    return "|".join(names[:n] if n else names)


def flatten(d):
    credits = d.get("credits") or {}
    cast, crew = credits.get("cast", []), credits.get("crew", [])
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    return {
        "id": d["id"], "imdb_id": d.get("imdb_id"), "title": d.get("title"),
        "budget": d.get("budget"), "revenue": d.get("revenue"), "runtime": d.get("runtime"),
        "popularity": d.get("popularity"), "vote_average": d.get("vote_average"),
        "vote_count": d.get("vote_count"),
        "release_date": d.get("release_date") or None,
        "original_language": d.get("original_language"), "status": d.get("status"),
        "genres": join_names(d.get("genres")),
        "production_companies": join_names(d.get("production_companies")),
        "production_countries": join_names(d.get("production_countries")),
        "spoken_languages": join_names(d.get("spoken_languages"), key="english_name"),
        "director": directors[0] if directors else None,
        "top_cast": join_names(cast, n=3),
        "adult": d.get("adult"), "video": d.get("video"),
        "in_collection": d.get("belongs_to_collection") is not None,
        "has_homepage": bool(d.get("homepage")),
        "has_tagline": bool(d.get("tagline")),
        "n_genres": len(d.get("genres") or []),
        "n_prod_companies": len(d.get("production_companies") or []),
        "n_spoken_languages": len(d.get("spoken_languages") or []),
        "cast_size": len(cast), "crew_size": len(crew),
        "overview": d.get("overview"), "tagline": d.get("tagline"),
    }


def run_details(ids_df, max_workers=MAX_WORKERS):
    ids = ids_df["id"].tolist()
    rows, failed = [], []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_details, int(mid)): mid for mid in ids}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="details"):
            mid = futures[fut]
            try:
                rows.append(flatten(fut.result()))
            except Exception as e:
                print("failed", mid, e)
                failed.append(mid)

    df = pd.DataFrame(rows).merge(ids_df, on="id", how="left")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df.to_csv(MOVIES_CSV, index=False)

    if failed:
        print(f"{len(failed)} failed — rerun run_all() to retry (cache skips successes)")
    return df


# ---------- orchestrator ----------
def run_all(force=False):
    """
    Idempotent pipeline.
      force=False -> skip stages whose outputs already exist
      force=True  -> redownload everything (still skips individual JSONs unless deleted)
    """
    DATA.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    # 1. discovery
    if DISCOVER_CSV.exists() and not force:
        ids = pd.read_csv(DISCOVER_CSV)
        print(f"[skip] {DISCOVER_CSV} exists ({len(ids)} rows)")
    else:
        print("[run] discover")
        ids = run_discover()
        print(ids.shape)

    # 2. details
    if MOVIES_CSV.exists() and not force:
        df = pd.read_csv(MOVIES_CSV, parse_dates=["release_date"])
        print(f"[skip] {MOVIES_CSV} exists ({len(df)} rows)")
    else:
        print("[run] details")
        df = run_details(ids)
        print(df.shape)
        print("Duplicate IDs:", df["id"].duplicated().sum())
        print(df.groupby("discover_year").size())
        print("Share of zeros:")
        print((df[["budget", "revenue", "runtime"]] == 0).mean().round(3))

    return ids, df


if __name__ == "__main__":
    run_all()