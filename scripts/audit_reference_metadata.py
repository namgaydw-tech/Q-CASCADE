"""Compare archived reference identifiers against Crossref registrant metadata."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def canonical(text):
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def check(row):
    identifier = row["identifier"]
    endpoint = f"https://api.crossref.org/works/{quote(identifier, safe='/')}"
    request = Request(endpoint, headers={"User-Agent": "Q-CASCADE bibliographic audit/1.0"})
    try:
        with urlopen(request, timeout=20) as response:
            metadata = json.load(response)["message"]
    except Exception as err:
        return dict(doi=identifier, error=str(err), query=endpoint)
    return dict(doi=metadata["DOI"], link=metadata["URL"], title=metadata["title"][0],
                title_matches=canonical(row["title"]) == canonical(metadata["title"][0]),
                venue=metadata.get("container-title", []), year=metadata["published"]["date-parts"][0][0],
                online=metadata.get("published-online", {}).get("date-parts"),
                published_print=metadata.get("published-print", {}).get("date-parts"),
                retraction_metadata=metadata.get("update-to", []),
                authors=[" ".join((a.get("given", ""), a.get("family", ""))).strip()
                         for a in metadata.get("author", [])])


def main():
    with (ROOT / "references/reference_validation.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with ThreadPoolExecutor(max_workers=3) as pool:
        evidence = list(pool.map(check, rows))
    if any("error" in result for result in evidence):
        print(json.dumps(evidence, indent=2))
        raise SystemExit("Crossref registry lookup incomplete")
    path = ROOT / "references/final_crossref_audit.json"
    path.write_bytes((json.dumps(evidence, indent=2) + "\n").encode())
    print(f"Resolved {len(evidence)} DOI records")


if __name__ == "__main__":
    main()
