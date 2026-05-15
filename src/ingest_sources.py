"""
DHS Annual Report PDF ingestion — verified download URLs.
All URLs confirmed working as of SFY 2025 report cycle.
"""
from pathlib import Path
import urllib.request

BASE = "https://dhs.georgia.gov/document/document"

ANNUAL_REPORT_URLS = {
    2015: f"{BASE}/state-fiscal-year-2015-fact-book/download",
    2016: f"{BASE}/state-fiscal-year-2016-fact-book/download",
    2017: f"{BASE}/state-fiscal-year-2017-fact-book/download",
    2018: f"{BASE}/dhs-2018-annual-reportinside-pages0114pdf/download",
    2019: "https://dhs.georgia.gov/document/publication/2019annualreportprintpdf/download",
    2020: f"{BASE}/sfy20-dhs-annual-reportprint-0/download",
    2021: f"{BASE}/dhsannualreport2021/download",
    2022: f"{BASE}/sfy2022-annual-report/download",
    2023: f"{BASE}/sfy2023-annual-report/download",
    2024: f"{BASE}/sfy-2024-annual-report/download",
    2025: f"{BASE}/sfy-2025-annual-reportpdf/download",
}

APPENDIX_URLS = {
    2019: "https://dhs.georgia.gov/document/publication/2019-appendencies/download",
    2020: f"{BASE}/sfy2020-annual-report-appendices/download",
    2021: f"{BASE}/sfy-2021-annual-report-appendices/download",
    2022: f"{BASE}/sfy2022-annual-report-appendices/download",
}


def download_pdf(year: int, dest_dir: str = "data/raw/annual_reports") -> Path:
    """Download DHS annual report PDF for a given fiscal year."""
    url = ANNUAL_REPORT_URLS.get(year)
    if not url:
        raise ValueError(f"No URL registered for SFY {year}")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"dhs_sfy{year}.pdf"
    if path.exists():
        return path
    headers = {"User-Agent": "Mozilla/5.0 (research; georgia-finance-control-tower)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        path.write_bytes(r.read())
    return path
