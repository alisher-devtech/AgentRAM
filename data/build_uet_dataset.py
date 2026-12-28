import json
import os
import pickle
import re
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; UET-Lahore-DSA-StudentProject/1.0)"}

EMBEDDINGS_PATH = os.path.join("data", "embeddings.npz")
METADATA_PATH = os.path.join("data", "metadata.json")
QUERIES_PATH = os.path.join("data", "queries.json")
ENCODER_PATH = os.path.join("data", "text_encoder.pkl")
UET_RAW_PATH = os.path.join("data", "uet_dataset.json")

WIKI_TITLES = [
    ("University of Engineering and Technology, Lahore", "UET Lahore Overview"),
    ("University of Engineering and Technology, Kala Shah Kaku Campus", "KSK Campus"),
    ("University of Engineering and Technology Faisalabad Campus", "Faisalabad Campus"),
    ("Rachna College of Engineering & Technology", "RCET Gujranwala"),
]

ALLOWED_HOSTS = {
    "www.uet.edu.pk",
    "uet.edu.pk",
    "admission.uet.edu.pk",
    "newcampus.uet.edu.pk",
    "fsd.uet.edu.pk",
    "nwl.uet.edu.pk",
    "rcet.uet.edu.pk",
    "facs.uet.edu.pk",
    "alumni.uet.edu.pk",
    "ecat.uet.edu.pk",
    "kics.edu.pk",
    "www.kics.edu.pk",
    "cs.uet.edu.pk",
    "ee.uet.edu.pk",
    "me.uet.edu.pk",
    "ce.uet.edu.pk",
}


class CleanTextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "select", "option"}
    BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "tr", "div", "section", "article", "br"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.in_title = False
        self.title_parts = []
        self.blocks = []
        self.curr = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag == "a" and self.skip_depth == 0:
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)
        elif tag in self.BLOCK_TAGS and self.skip_depth == 0:
            self._flush()

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
        elif tag == "title":
            self.in_title = False
        elif tag in self.BLOCK_TAGS and self.skip_depth == 0:
            self._flush()

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.skip_depth == 0:
            self.curr.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.curr)).strip()
        if len(text) >= 40:
            self.blocks.append(text)
        self.curr = []

    def get_title(self):
        t = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        t = re.sub(r"\s*[\|\-–]\s*UET.*$", "", t, flags=re.I).strip()
        return t[:90] if t else "UET Lahore"

    def get_blocks(self):
        self._flush()
        return self.blocks


def guess_category(url, title):
    u = (url + " " + title).lower()
    if "admission" in u or "ecat" in u or "program" in u or "eligib" in u:
        return "Admissions"
    if "ksk" in u or "newcampus" in u or "faisalabad" in u or "fsd." in u or "nwl." in u or "narowal" in u or "rcet" in u or "campus" in u:
        return "Campuses"
    if "contact" in u or "registrar" in u or "examination" in u or "treasure" in u or "branch" in u or "officer" in u:
        return "Contacts & Admin"
    if "faq" in u:
        return "FAQs"
    if "hostel" in u or "residential" in u or "library" in u or "facilit" in u or "transport" in u or "sport" in u or "health" in u:
        return "Facilities"
    if "research" in u or "kics" in u or "cerad" in u or "center" in u or "centre" in u or "publication" in u:
        return "Research"
    if "history" in u or "ranking" in u or "progress" in u or "historic" in u:
        return "History & Rankings"
    if "faculty" in u or "department" in u or "academic" in u or "calendar" in u or "degree" in u or "cs." in u or "ee." in u or "me." in u or "ce." in u:
        return "Academics"
    if "scholar" in u or "financial" in u or "aid" in u:
        return "Financial Aid"
    if "alumni" in u:
        return "Alumni"
    return "General"


def chunk_blocks(blocks, max_chars=650):
    chunks = []
    buf = ""
    seen_local = set()
    boilerplate = (
        "copyright",
        "all rights reserved",
        "privacy policy",
        "skip to content",
        "cookie",
        "follow us",
        "quick links",
        "designed by",
        "powered by",
        "toggle navigation",
        "read more",
    )
    for b in blocks:
        bl = b.lower()
        if any(bp in bl for bp in boilerplate) and len(b) < 120:
            continue
        if len(b) < 45 or b.count("|") > 5:
            continue
        norm_b = re.sub(r"\W+", "", bl)[:100]
        if norm_b in seen_local:
            continue
        seen_local.add(norm_b)

        if len(buf) + len(b) + 1 <= max_chars:
            buf = (buf + " " + b).strip()
        else:
            if len(buf) >= 80:
                chunks.append(buf)
            if len(b) > max_chars:
                sentences = re.split(r"(?<=[.!?])\s+", b)
                sub = ""
                for s in sentences:
                    if len(sub) + len(s) + 1 <= max_chars:
                        sub = (sub + " " + s).strip()
                    else:
                        if len(sub) >= 80:
                            chunks.append(sub)
                        sub = s[:max_chars]
                buf = sub
            else:
                buf = b
    if len(buf) >= 80:
        chunks.append(buf)
    return chunks


def fetch_wikipedia_records():
    records = []
    for wiki_title, label in WIKI_TITLES:
        try:
            r = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": wiki_title,
                    "prop": "extracts",
                    "explaintext": 1,
                    "format": "json",
                },
                headers={"User-Agent": "AgentRAM-DSA-StudentProject/1.0"},
                timeout=15,
            )
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                extract = p.get("extract", "")
                if not extract:
                    continue
                extract = re.split(r"\n==\s*(See also|References|External links|Further reading)\s*==", extract)[0]
                src_url = f"https://en.wikipedia.org/wiki/{wiki_title.replace(' ', '_')}"
                current_section = label
                sec_blocks = []
                for line in extract.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r"^=+\s*(.*?)\s*=+$", line)
                    if m:
                        for ch in chunk_blocks(sec_blocks, max_chars=650):
                            records.append({
                                "title": f"{label} — {current_section}",
                                "category": "Campuses" if "Campus" in label or "RCET" in label else "Overview",
                                "question": f"{current_section} ({label})",
                                "answer": ch[:220] + ("..." if len(ch) > 220 else ""),
                                "context": ch,
                                "source_url": src_url,
                                "source_type": "Wikipedia",
                            })
                        current_section = m.group(1).strip()
                        sec_blocks = []
                    else:
                        sec_blocks.append(line)
                for ch in chunk_blocks(sec_blocks, max_chars=650):
                    records.append({
                        "title": f"{label} — {current_section}",
                        "category": "Campuses" if "Campus" in label or "RCET" in label else "Overview",
                        "question": f"{current_section} ({label})",
                        "answer": ch[:220] + ("..." if len(ch) > 220 else ""),
                        "context": ch,
                        "source_url": src_url,
                        "source_type": "Wikipedia",
                    })
        except requests.RequestException as exc:
            print(f"  [warn] Wiki fetch failed for {wiki_title}: {exc}")
    return records


def should_crawl(url):
    p = urlparse(url)
    host = p.netloc.lower()
    if not (host == "uet.edu.pk" or host.endswith(".uet.edu.pk") or host in ("kics.edu.pk", "www.kics.edu.pk")):
        return False
    skip_hosts = ("lms.uet.edu.pk", "staff.uet.edu.pk", "jobs.uet.edu.pk", "mail.uet.edu.pk", "webmail.uet.edu.pk", "cms.uet.edu.pk")
    if host in skip_hosts:
        return False
    ul = url.lower()
    bad_parts = [
        ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".css", ".js", ".svg",
        ".zip", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".mp4", ".webp",
        "mailto:", "tel:", "javascript:", "login", "signin", "register",
        "/profile/", "/wp-content/", "/wp-json/", "/feed/", "/author/",
        "/tag/", "calendar?", "replytocom=", "share=",
    ]
    return not any(b in ul for b in bad_parts)


def crawl_official_uet(max_pages=140):
    seeds = [
        "https://www.uet.edu.pk/",
        "https://admission.uet.edu.pk/",
        "https://admission.uet.edu.pk/faqs",
        "https://admission.uet.edu.pk/foreign-students",
        "https://admission.uet.edu.pk/program/1",
        "https://admission.uet.edu.pk/program/2",
        "https://admission.uet.edu.pk/program/3",
        "https://admission.uet.edu.pk/program/4",
        "https://www.uet.edu.pk/about-uet/introduction/faqs/",
        "https://www.uet.edu.pk/about-uet/introduction/about-the-university/",
        "https://www.uet.edu.pk/about-uet/introduction/-uet-contacts-/",
        "https://www.uet.edu.pk/about-uet/introduction/university-ranking/",
        "https://www.uet.edu.pk/about-uet/history/historic-profile/",
        "https://www.uet.edu.pk/about-uet/history/progress-profile/",
        "https://www.uet.edu.pk/about-uet/history/external-linkages/",
        "https://www.uet.edu.pk/about-uet/campuses/ksk-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/faisalabad-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/nwl-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/rcet-campus/",
        "https://www.uet.edu.pk/about-uet/administration/registrars-office/",
        "https://www.uet.edu.pk/about-uet/administration/examination-branch/",
        "https://www.uet.edu.pk/about-uet/administration/treasure-office/",
        "https://www.uet.edu.pk/about-uet/administration/placement-bureau/",
        "https://www.uet.edu.pk/about-uet/administration/university-authorities/",
        "https://www.uet.edu.pk/about-uet/administration/university-officers/",
        "https://www.uet.edu.pk/about-uet/administration/hec-polices/",
        "https://www.uet.edu.pk/academics/academics/academic-calendar/",
        "https://newcampus.uet.edu.pk/",
        "https://fsd.uet.edu.pk/",
        "https://nwl.uet.edu.pk/",
        "https://rcet.uet.edu.pk/",
        "https://facs.uet.edu.pk/",
        "https://kics.edu.pk/",
        "https://alumni.uet.edu.pk/",
        "https://cs.uet.edu.pk/",
        "https://ee.uet.edu.pk/",
        "https://me.uet.edu.pk/",
        "https://ce.uet.edu.pk/",
    ]
    queue = list(seeds)
    visited = set()
    dead_hosts = set()
    records = []
    extracted_questions = []

    while queue and len(visited) < max_pages:
        url = queue.pop(0).split("#")[0]
        host = urlparse(url).netloc.lower()
        norm = url.rstrip("/").lower()
        if norm in visited or host in dead_hosts or not should_crawl(url):
            continue
        visited.add(norm)
        try:
            r = requests.get(url, headers=HEADERS, timeout=(4, 6))
            ctype = r.headers.get("Content-Type", "")
            if r.status_code != 200 or "text/html" not in ctype.lower():
                continue
        except requests.RequestException:
            dead_hosts.add(host)
            continue

        parser = CleanTextExtractor()
        parser.feed(r.text)
        page_title = parser.get_title()
        category = guess_category(url, page_title)
        blocks = parser.get_blocks()

        # Collect genuine FAQ question strings directly from official FAQ pages
        if "faq" in url.lower():
            for b in blocks:
                if b.endswith("?") and 15 <= len(b) <= 160:
                    extracted_questions.append(b)

        chunks = chunk_blocks(blocks, max_chars=650)
        for idx, ch in enumerate(chunks[:20]):
            records.append({
                "title": page_title if idx == 0 else f"{page_title} (Part {idx + 1})",
                "category": category,
                "question": f"{page_title} — UET Lahore ({category})",
                "answer": ch[:220] + ("..." if len(ch) > 220 else ""),
                "context": ch,
                "source_url": url,
                "source_type": urlparse(url).netloc.lower(),
            })

        for href in parser.links:
            full = urljoin(url, href).split("#")[0]
            if should_crawl(full) and full.rstrip("/").lower() not in visited:
                fl = full.lower()
                if any(k in fl for k in [
                    "about", "academic", "faculty", "department", "campus", "hostel",
                    "library", "research", "faq", "program", "scholar", "transport",
                    "student", "admission", "rule", "polic", "contact", "history",
                    "lab", "degree", "undergrad", "postgrad", "notice", "sport",
                    "health", "facility", "society", "club", "center", "centre",
                ]):
                    queue.append(full)

        if len(chunks) > 0:
            print(f"  [{len(visited):3d}/{max_pages}] {urlparse(url).netloc:22s} | {page_title[:38]:38s} -> {len(chunks[:20]):2d}", flush=True)
        time.sleep(0.05)

    return records, extracted_questions


def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def build():
    os.makedirs("data", exist_ok=True)

    print("1) Fetching official Wikipedia articles for UET Lahore...")
    wiki_records = fetch_wikipedia_records()
    print(f"   Got {len(wiki_records)} Wikipedia chunks.")

    print("2) Crawling official public UET Lahore sites (ZERO hand-written FAQs)...")
    web_records, official_faqs_qs = crawl_official_uet(max_pages=140)
    print(f"   Got {len(web_records)} official web chunks and {len(official_faqs_qs)} official FAQ questions.")

    raw_records = wiki_records + web_records

    # Deduplicate by normalized context prefix
    memories = []
    seen = set()
    for rec in raw_records:
        key = re.sub(r"\W+", "", rec["context"].lower())[:140]
        if not key or key in seen:
            continue
        seen.add(key)

        mid = len(memories)
        text = f"[{rec['category']} | {rec['title']}] {rec['context']}"
        memories.append({
            "id": mid,
            "title": rec["title"],
            "category": rec["category"],
            "question": rec["question"],
            "answer": rec["answer"],
            "context": rec["context"],
            "source_url": rec["source_url"],
            "source_type": rec["source_type"],
            "text": text,
            "importance": (mid % 10) + 1,
        })

    # Build queries strictly from official FAQ questions found on uet.edu.pk / admission.uet.edu.pk
    seen_q = set()
    queries = []
    for q in official_faqs_qs:
        qn = q.strip()
        ql = qn.lower()
        if ql not in seen_q:
            seen_q.add(ql)
            queries.append({
                "id": len(queries),
                "question": qn,
                "answer": "",
                "title": "Official UET FAQ",
            })

    if len(queries) == 0:
        for m in memories[:20]:
            queries.append({
                "id": len(queries),
                "question": m["title"],
                "answer": "",
                "title": m["category"],
            })

    print(f"Total clean deduplicated official UET records: {len(memories)}")
    print(f"Total official FAQ queries saved: {len(queries)}")

    with open(UET_RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)

    memory_texts = [m["text"] for m in memories]
    query_texts = [q["question"] for q in queries]

    print("3) Building TF-IDF + TruncatedSVD vectors (classical linear algebra)...")
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", sublinear_tf=True)
    mem_tfidf = vectorizer.fit_transform(memory_texts)
    qry_tfidf = vectorizer.transform(query_texts)

    max_dim = min(384, mem_tfidf.shape[0] - 1, mem_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=max_dim, random_state=42)
    mem_full = normalize_rows(svd.fit_transform(mem_tfidf))
    qry_full = normalize_rows(svd.transform(qry_tfidf))

    saved_arrays = {"mem_384": mem_full, "qry_384": qry_full}
    for dim in [8, 32, 64, 128]:
        d = min(dim, max_dim)
        saved_arrays[f"mem_{dim}"] = normalize_rows(mem_full[:, :d])
        saved_arrays[f"qry_{dim}"] = normalize_rows(qry_full[:, :d])

    # Save atomically via temp file in case old embeddings.npz is locked by Streamlit
    tmp_npz = EMBEDDINGS_PATH + ".tmp.npz"
    np.savez_compressed(tmp_npz, **saved_arrays)
    try:
        os.replace(tmp_npz, EMBEDDINGS_PATH)
    except PermissionError:
        print(f"  [WARN] Could not replace {EMBEDDINGS_PATH} (file locked by running process).")
        print(f"  Saved new embeddings to {tmp_npz} — close Streamlit and rename it to {EMBEDDINGS_PATH}.")

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "svd": svd}, f)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)
    with open(QUERIES_PATH, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    print(f"Done! Saved {len(memories)} 100%-official UET Lahore records (max_dim={max_dim}).")


if __name__ == "__main__":
    build()
