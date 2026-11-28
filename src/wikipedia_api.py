import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def wiki_article_title(player_name):
    title = player_name.strip().replace("'", "")
    title = title.replace(" ", "_")
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "titles": title, "prop": "info", "format": "json", "inprop": "url"}
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return None
    for page in pages.values():
        if page.get("missing") is not None:
            return None
        return page.get("title")
    return None


def get_pageviews_for_title(title, start_date, end_date):
    safe_title = title.replace(" ", "_")
    start_ts = start_date.strftime("%Y%m%d00")
    end_ts = end_date.strftime("%Y%m%d00")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{safe_title}/daily/{start_ts}/{end_ts}"
    )
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code == 404:
        return pd.DataFrame(columns=["date", "pageviews"])
    r.raise_for_status()
    payload = r.json()
    rows = []
    for item in payload.get("items", []):
        rows.append({
            "date": pd.to_datetime(item["timestamp"], format="%Y%m%d%H").date(),
            "pageviews": int(item.get("views", 0)),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "pageviews"]].sort_values("date").reset_index(drop=True)
