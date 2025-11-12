# veritasllm/description_cleaner.py

from __future__ import annotations
from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from markdownify import markdownify as md
from tabulate import tabulate
import pandas as pd
import re
import warnings
from io import StringIO
from typing import Tuple, List
import base64

# This file contains reusable functions for cleaning eBay HTML descriptions.

# --- Helper functions ---

_SURROGATE_RE = re.compile(r'[\ud800-\udfff]')

def strip_surrogates(text: str, replacement: str = '') -> str:
    if not isinstance(text, str): return text
    return _SURROGATE_RE.sub(replacement, text)

def _looks_blank(tbl: Tag, *, min_text_len=30, empty_ratio=0.95) -> bool:
    text = re.sub(r'\s+', ' ', tbl.get_text(strip=True, separator=' '))
    if len(text) <= min_text_len: return True
    cells = tbl.find_all(['td', 'th'])
    if not cells: return True
    empties = sum(1 for c in cells if not c.get_text(strip=True).replace('\xa0', '').strip())
    return empties / len(cells) >= empty_ratio

def _tidy_html(html: str) -> str:
    return re.sub(r'\n{3,}', '\n\n', html).strip()

def _postprocess(md: str) -> str:
    noise = re.compile(r'^(eBay\s*$|[#\-\*]{2,}\s*$)', re.I)
    out: List[str] = []
    for line in md.splitlines():
        if noise.match(line): continue
        if out and line.strip() == out[-1].strip(): continue
        out.append(line.rstrip())
    md = '\n'.join(out)
    md = re.sub(r'\n{3,}', '\n\n', md)
    return re.sub(r'[ \t]+\n', '\n', md).strip()

def _is_default_header(cols) -> bool:
    for c in cols:
        s = str(c)
        if s.isdigit() or s.startswith('Unnamed'): continue
        return False
    return True

def _df_to_md(df: pd.DataFrame) -> str:
    if _is_default_header(df.columns):
        return tabulate(df.values.tolist(), tablefmt='github')
    return tabulate(df.values.tolist(), headers=list(df.columns), tablefmt='github')

def _cleanup_pipes(md: str) -> str:
    cleaned: List[str] = []
    for ln in md.splitlines():
        s = ln.strip()
        if s.startswith("|"):
            if re.fullmatch(r"\|\s*(\|\s*)+\s*", s): continue
            if re.fullmatch(r"\|\s*(?:\s*:?-+:?\s*\|)+\s*", s): continue
            if s.count("|") == 1:
                cleaned.append(s.lstrip("|").lstrip())
                continue
        cleaned.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))

# --- Main Functions to be called from other scripts ---

def decode_base64_description(base64_desc: str) -> str | None:
    """Decodes a base64 string, returning None on failure."""
    if not isinstance(base64_desc, str) or not base64_desc.strip():
        return None
    try:
        decoded_bytes = base64.b64decode(base64_desc)
        return decoded_bytes.decode('utf-8', errors='ignore')
    except Exception:
        return None

def clean_ebay_html_to_markdown(html: str) -> str:
    """
    Main cleaning function that takes raw HTML and returns clean Markdown.
    This function consolidates the logic from clean_ebay_description.
    """
    if not isinstance(html, str) or not html.strip():
        return ""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            soup = BeautifulSoup(html, 'lxml')

            # Strip non-content, comments, links, and flatten styles
            for t in soup(['script', 'style', 'noscript', 'iframe', 'head', 'link', 'meta']): t.decompose()
            for c in soup.find_all(string=lambda s: isinstance(s, Comment)): c.extract()
            for a in soup.find_all('a'): a.unwrap()
            for tag in soup.find_all(['span', 'font', 'b', 'strong', 'i', 'u', 'em', 'br']): tag.unwrap()
            for tag in soup.find_all(['div', 'p', 'li']): tag.attrs = {}
            for tbl in list(soup.find_all('table')):
                if tbl.find('table'): tbl.unwrap()
            for cell in soup.find_all(['td', 'th']):
                if cell.find_parent('table') is None: cell.unwrap()

            # Process tables
            for tbl in list(soup.find_all('table')):
                if _looks_blank(tbl):
                    tbl.decompose()
                    continue
                try:
                    df = pd.read_html(StringIO(str(tbl)), flavor='lxml')[0]
                    df.replace(r'^\s*$', pd.NA, regex=True, inplace=True)
                    df.dropna(axis=1, how='all', inplace=True)
                    df = df.loc[:, ~df.T.duplicated()]
                    if df.empty: continue
                    if df.shape[1] == 1:
                        text = ' '.join(df.iloc[:, 0].dropna().astype(str).tolist()).strip()
                        tbl.replace_with(NavigableString(text + '\n'))
                    else:
                        tbl.replace_with(NavigableString('\n' + _df_to_md(df) + '\n'))
                except Exception:
                    pass

            # Final conversion and post-processing
            md_text = md(str(soup), strip=['img'], bullets='*', heading_style='ATX')
            md_text = _postprocess(md_text)
            md_text = _cleanup_pipes(md_text)
            cleaned_text = strip_surrogates(md_text).strip()
            
            return cleaned_text if len(cleaned_text) > 10 else "" # Return empty if result is too short
    except Exception:
        return "" # Return empty string on any failure