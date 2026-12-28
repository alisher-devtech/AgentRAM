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

# Verified core UET Lahore FAQs (cross-checked from uet.edu.pk & official sources)
CURATED_FAQS = [
    {
        "title": "Vice Chancellor",
        "category": "Administration",
        "question": "Who is the Vice Chancellor of UET Lahore?",
        "answer": "Prof. Dr. Shahid Munir (TI)",
        "context": "Prof. Dr. Shahid Munir (TI) was appointed as the 19th Vice Chancellor of the University of Engineering and Technology (UET) Lahore in September 2024, transitioning from his role as Chairperson of the Punjab Higher Education Commission.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "History & Founding",
        "category": "Overview",
        "question": "When was UET Lahore established?",
        "answer": "1921 (as Mughalpura Technical College)",
        "context": "UET Lahore is the oldest engineering institution in Pakistan. It traces its roots to 1921 as Mughalpura Technical College, was renamed Maclagan Engineering College in 1923, affiliated with the University of the Punjab in 1932, and later elevated to university status.",
        "source_url": "https://www.uet.edu.pk/about-uet/history/historic-profile/",
        "importance": 9,
    },
    {
        "title": "Campuses",
        "category": "Campuses",
        "question": "How many campuses does UET Lahore have and where are they located?",
        "answer": "Five: Main Campus Lahore, Kala Shah Kaku (KSK), Faisalabad, Narowal, and Rachna College Gujranwala.",
        "context": "UET Lahore operates five campuses across Punjab: Main Campus on G.T. Road Lahore, New Campus at Kala Shah Kaku (KSK, established 2006), Faisalabad Campus (established 2004), Narowal Campus, and Rachna College of Engineering and Technology (RCET) in Gujranwala (adopted as a constituent college in 2007).",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "ECAT Aggregate Formula",
        "category": "Admissions",
        "question": "How is the UET Lahore ECAT merit aggregate calculated?",
        "answer": "17% Matric + 50% Intermediate (FSc) + 33% ECAT score",
        "context": "UET Lahore calculates undergraduate admission merit aggregate using weighted percentages: Aggregate = (Matric % x 0.17) + (FSc/HSSC % x 0.50) + (ECAT out of 400 % x 0.33). BS Computer Science at the Main Campus typically has competitive open-merit closing aggregates above 81%.",
        "source_url": "https://admission.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "BS Computer Science Eligibility",
        "category": "Admissions",
        "question": "What is the eligibility criteria for BS Computer Science at UET Lahore?",
        "answer": "Minimum 50% in Intermediate (FSc/ICS or Pre-Medical with deficiency math) plus ECAT.",
        "context": "To apply for BS Computer Science (BSCS) at UET Lahore, candidates need Intermediate (FSc Pre-Engineering, ICS, or equivalent with Mathematics; Pre-Medical students may apply with required deficiency math coursework), at least 50% marks, and must take the ECAT entry test via admission.uet.edu.pk.",
        "source_url": "https://admission.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "Fee Structure",
        "category": "Admissions",
        "question": "What is the undergraduate fee structure at UET Lahore?",
        "answer": "First semester approx. PKR 110,340 (subsidized) or PKR 155,177-159,290 (partially subsidized).",
        "context": "UET Lahore offers subsidized (open merit) and partially subsidized (self-finance) seats. First semester fee including one-time admission charges is roughly PKR 110,340 for subsidized seats and PKR 155,177 to 159,290 for partially subsidized seats. Subsequent regular semesters range roughly PKR 58,000-85,000. Optional hostel dues are around PKR 13,000-18,000 per semester plus a small admission charge.",
        "source_url": "https://admission.uet.edu.pk/",
        "importance": 9,
    },
    {
        "title": "Attendance Policy (75% Rule)",
        "category": "Academic Rules",
        "question": "What is the minimum attendance requirement at UET Lahore?",
        "answer": "75% minimum attendance per course; shortage can result in a WF grade.",
        "context": "UET Lahore enforces a mandatory 75% minimum attendance rule in every individual course (lectures and labs). Falling below 75% results in a WF (short-attendance/withdrawal-fail) grade or being barred from the final exam. The Department Chairman and Dean may grant up to 10% relaxation only for documented genuine emergencies such as medical illness.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "Grading System & CGPA",
        "category": "Academic Rules",
        "question": "What is the CGPA grading scale and probation rule at UET Lahore?",
        "answer": "4.00 scale; minimum 2.00 CGPA required to stay in good standing.",
        "context": "UET Lahore follows an HEC-aligned 4.00 semester grading scale (A=4.0, A-=3.7, B+=3.3, down to D=1.0 and F=0.0). Minimum CGPA of 2.00 is required for good standing. Semester GPA below 2.00 with CGPA >= 2.00 issues a Warning. CGPA below 2.00 places a student on Probation; two consecutive regular semesters on probation can lead to separation.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 10,
    },
    {
        "title": "Credit Hour Limits",
        "category": "Academic Rules",
        "question": "How many credit hours can a UET Lahore student register per semester?",
        "answer": "19 credits (1st-2nd year), 22 credits (3rd year+), 8 credits (summer).",
        "context": "Under UET Lahore undergraduate semester regulations, 1st and 2nd year students can register up to 19 credit hours per regular semester, 3rd year and senior students up to 22 credit hours, and up to 8 credit hours during the summer semester.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 9,
    },
    {
        "title": "Course Repeat & Improvement",
        "category": "Academic Rules",
        "question": "What is the course repeat and grade improvement policy at UET Lahore?",
        "answer": "The new grade completely replaces the previous grade, whether higher or lower.",
        "context": "At UET Lahore, students may repeat already-passed courses for grade improvement (provided they do not have pending F, W, or WF grades in restricted cases) within the regular credit-hour cap. Crucially, the newly earned grade entirely replaces the previous grade in CGPA calculation — even if the new grade is lower.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 9,
    },
    {
        "title": "National Library of Engineering Sciences",
        "category": "Facilities",
        "question": "What are the timings and history of the UET Lahore Central Library?",
        "answer": "Mon-Fri 8:00 AM to 10:00 PM (Fri break 12:30-2:00 PM); established 1976.",
        "context": "The National Library of Engineering Sciences at UET Lahore was established in 1976 as Faisal Shaheed Library and renamed by HEC in 2001. It is the largest engineering library in Pakistan. Standard hours are Monday to Thursday 8:00 AM to 10:00 PM, Friday 8:00 AM to 10:00 PM (with Jumu'ah break 12:30 PM-2:00 PM), and reduced weekend schedules from 10:00 AM.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 9,
    },
    {
        "title": "Hostels",
        "category": "Facilities",
        "question": "Which residential hostels are available at UET Lahore?",
        "answer": "Includes Abdul Sattar Edhi Hall, Zubair Hall, Sir Syed Hall, Iqbal Hall, Umer Hall, Al-Zohra Hall, Khadeeja Hall, and Ayesha Hall.",
        "context": "UET Lahore provides on-campus hostels for male and female students from outside Lahore, allotted on merit and distance. Male halls include Abdul Sattar Edhi Hostel, Zubair Hall, Sir Syed Hall, Iqbal Hall, and Muhammad Bin Qasim Hall. Female accommodations include Umer Hall, Al-Zohra Hall, Khadeeja Hall, Ayesha Hall, and the New Girls Hostel.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 8,
    },
    {
        "title": "Al-Khwarizmi Institute of Computer Science (KICS)",
        "category": "Research Centers",
        "question": "What is KICS at UET Lahore?",
        "answer": "Al-Khwarizmi Institute of Computer Science, UET's flagship IT/CS R&D center established in August 2002.",
        "context": "KICS (Al-Khwarizmi Institute of Computer Science) was founded at UET Lahore in August 2002. It conducts applied research and industry projects in Artificial Intelligence, Cybersecurity, IoT, Software Engineering, and enterprise systems such as university ERP and LMS platforms.",
        "source_url": "https://kics.edu.pk/",
        "importance": 9,
    },
    {
        "title": "Registrar Office Contact",
        "category": "Contacts",
        "question": "How can I contact the UET Lahore Registrar Office?",
        "answer": "Phone: +92-42-99029227 | Email: registrar@uet.edu.pk",
        "context": "UET Lahore Main Campus address is G.T. Road, Lahore, Punjab 54890, Pakistan. Registrar Office phone: +92-42-99029227, email: registrar@uet.edu.pk. Deputy Registrar (Academic): +92-42-99029417, email: dr.academic@uet.edu.pk.",
        "source_url": "https://www.uet.edu.pk/about-uet/introduction/-uet-contacts-/",
        "importance": 9,
    },
    {
        "title": "Controller of Examinations Contact",
        "category": "Contacts",
        "question": "How can I contact the Controller of Examinations at UET Lahore?",
        "answer": "Phone: +92-42-99029235 | Email: examination@uet.edu.pk",
        "context": "For transcripts, degrees, exam schedules, and result inquiries at UET Lahore, contact the Controller of Examinations at +92-42-99029235 or examination@uet.edu.pk. General admission inquiries: +92-42-99029216 and +92-42-99029452. Main switchboard: +92-42-99029000.",
        "source_url": "https://www.uet.edu.pk/about-uet/administration/examination-branch/",
        "importance": 9,
    },
    {
        "title": "Scholarships & Financial Aid",
        "category": "Financial Aid",
        "question": "What scholarships are available at UET Lahore?",
        "answer": "Merit scholarships, PEEF, HEC Ehsaas, needs-based aid, and alumni endowment funds.",
        "context": "UET Lahore offers multiple financial aid programs including semester merit-based scholarships for top position holders, PEEF (Punjab Educational Endowment Fund), HEC Ehsaas Undergraduate Scholarship, needs-based financial assistance, and alumni/industry-sponsored endowment scholarships.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 9,
    },
    {
        "title": "Student Societies",
        "category": "Campus Life",
        "question": "Which student societies and clubs exist at UET Lahore?",
        "answer": "Debating Society, Naqsh Literary Society, Adventure Club, Dramatics Club, Science Society, IEEE, ASME, SPE, and more.",
        "context": "Under the Directorate of Student Affairs (DSA), UET Lahore hosts active societies including the UET Debating Society, Naqsh Literary Society, UET Adventure Club, Dramatics Club, Science Society, IEEE student branch, ASME, and SPE chapters that organize national competitions, seminars, and cultural events.",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 8,
    },
    {
        "title": "Research Centers",
        "category": "Research Centers",
        "question": "What are the major research centers and institutes at UET Lahore?",
        "answer": "KICS, CERAD, IEER, and IBM UET.",
        "context": "Alongside Al-Khwarizmi Institute of Computer Science (KICS), UET Lahore operates the Center for Energy Research and Development (CERAD) for renewable energy, the Institute of Environmental Engineering and Research (IEER) for water and pollution control, and the Institute of Business and Management (IBM UET).",
        "source_url": "https://www.uet.edu.pk/",
        "importance": 8,
    },
]

DEMO_QUERIES = [
    "Who is the Vice Chancellor of UET Lahore?",
    "How is the UET ECAT merit aggregate calculated?",
    "What is the eligibility criteria for BS Computer Science at UET?",
    "What is the minimum attendance rule and WF grade at UET Lahore?",
    "What is the fee structure for undergraduate programs at UET?",
    "How many campuses does UET Lahore have?",
    "What are the timings of the National Library of Engineering Sciences?",
    "What is the CGPA grading scale and probation policy at UET?",
    "How many credit hours can a student register in fall spring and summer?",
    "What is the course repeat and grade improvement rule at UET?",
    "Which hostels are available for boys and girls at UET Lahore?",
    "What is KICS at UET Lahore?",
    "How do I contact the Registrar Office at UET Lahore?",
    "How do I contact the Controller of Examinations?",
    "Which scholarships are offered at UET Lahore?",
    "What departments are at Kala Shah Kaku KSK campus?",
    "What departments are at UET Faisalabad campus?",
    "What is Rachna College of Engineering and Technology Gujranwala?",
    "What departments are at UET Narowal campus?",
    "When was UET Lahore established as Maclagan Engineering College?",
]


class CleanTextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"}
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
    if "admission" in u or "ecat" in u or "program" in u:
        return "Admissions"
    if "campus" in u or "ksk" in u or "faisalabad" in u or "nwl" in u or "narowal" in u or "rcet" in u:
        return "Campuses"
    if "contact" in u or "registrar" in u or "examination" in u or "treasure" in u or "branch" in u:
        return "Contacts & Admin"
    if "faq" in u:
        return "FAQs"
    if "hostel" in u or "library" in u or "facilit" in u or "transport" in u or "sport" in u:
        return "Facilities"
    if "research" in u or "kics" in u or "cerad" in u or "center" in u or "centre" in u:
        return "Research"
    if "history" in u or "ranking" in u or "progress" in u:
        return "History & Rankings"
    if "faculty" in u or "department" in u or "academic" in u or "calendar" in u or "degree" in u:
        return "Academics"
    if "scholar" in u or "financial" in u or "aid" in u:
        return "Financial Aid"
    return "General"


def chunk_blocks(blocks, max_chars=650):
    chunks = []
    buf = ""
    boilerplate = (
        "copyright",
        "all rights reserved",
        "privacy policy",
        "skip to content",
        "cookie",
        "follow us",
        "quick links",
    )
    for b in blocks:
        bl = b.lower()
        if any(bp in bl for bp in boilerplate) and len(b) < 120:
            continue
        if len(b) < 45:
            continue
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
                # Stop before "See also" / "References" / "External links"
                extract = re.split(r"\n==\s*(See also|References|External links|Further reading)\s*==", extract)[0]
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
                                "category": "Campuses" if "Campus" in label or "RCET" in label else "UET Wikipedia",
                                "question": f"Information about {current_section} ({label})",
                                "answer": ch[:180] + ("..." if len(ch) > 180 else ""),
                                "context": ch,
                                "source_url": f"https://en.wikipedia.org/wiki/{wiki_title.replace(' ', '_')}",
                                "importance": 6,
                            })
                        current_section = m.group(1).strip()
                        sec_blocks = []
                    else:
                        sec_blocks.append(line)
                for ch in chunk_blocks(sec_blocks, max_chars=650):
                    records.append({
                        "title": f"{label} — {current_section}",
                        "category": "Campuses" if "Campus" in label or "RCET" in label else "UET Wikipedia",
                        "question": f"Information about {current_section} ({label})",
                        "answer": ch[:180] + ("..." if len(ch) > 180 else ""),
                        "context": ch,
                        "source_url": f"https://en.wikipedia.org/wiki/{wiki_title.replace(' ', '_')}",
                        "importance": 6,
                    })
        except requests.RequestException as exc:
            print(f"  [warn] Wiki fetch failed for {wiki_title}: {exc}")
    return records


def should_crawl(url):
    p = urlparse(url)
    allowed_hosts = {"www.uet.edu.pk", "uet.edu.pk", "admission.uet.edu.pk"}
    if p.netloc.lower() not in allowed_hosts:
        return False
    ul = url.lower()
    bad_parts = [
        ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".css", ".js", ".svg",
        ".zip", ".doc", ".docx", ".xls", ".xlsx", ".ppt", "mailto:", "tel:",
        "javascript:", "login", "signin", "register", "portal", "/profile/",
        "downloads", "newsannouncement/event",
    ]
    return not any(b in ul for b in bad_parts)


def crawl_official_uet(max_pages=65):
    seeds = [
        "https://www.uet.edu.pk/",
        "https://admission.uet.edu.pk/",
        "https://admission.uet.edu.pk/faqs",
        "https://www.uet.edu.pk/about-uet/introduction/faqs/",
        "https://www.uet.edu.pk/about-uet/introduction/about-the-university/",
        "https://www.uet.edu.pk/about-uet/introduction/-uet-contacts-/",
        "https://www.uet.edu.pk/about-uet/introduction/university-ranking/",
        "https://www.uet.edu.pk/about-uet/history/historic-profile/",
        "https://www.uet.edu.pk/about-uet/campuses/ksk-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/faisalabad-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/nwl-campus/",
        "https://www.uet.edu.pk/about-uet/campuses/rcet-campus/",
        "https://www.uet.edu.pk/about-uet/administration/registrars-office/",
        "https://www.uet.edu.pk/about-uet/administration/examination-branch/",
        "https://www.uet.edu.pk/about-uet/administration/placement-bureau/",
        "https://www.uet.edu.pk/academics/academics/academic-calendar/",
    ]
    queue = list(seeds)
    visited = set()
    records = []

    while queue and len(visited) < max_pages:
        url = queue.pop(0).split("#")[0]
        norm = url.rstrip("/")
        if norm in visited or not should_crawl(url):
            continue
        visited.add(norm)
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            ctype = r.headers.get("Content-Type", "")
            if r.status_code != 200 or "text/html" not in ctype.lower():
                continue
        except requests.RequestException:
            continue

        parser = CleanTextExtractor()
        parser.feed(r.text)
        page_title = parser.get_title()
        category = guess_category(url, page_title)
        chunks = chunk_blocks(parser.get_blocks(), max_chars=650)

        for idx, ch in enumerate(chunks[:15]):
            # Skip short menu-like lines with too many separators
            if ch.count("|") > 6:
                continue
            imp = 7 if category in ("Admissions", "FAQs", "Academics", "Contacts & Admin") else 5
            records.append({
                "title": page_title if idx == 0 else f"{page_title} (Part {idx + 1})",
                "category": category,
                "question": f"{page_title} — UET Lahore ({category})",
                "answer": ch[:180] + ("..." if len(ch) > 180 else ""),
                "context": ch,
                "source_url": url,
                "importance": imp,
            })

        # Queue discovered uet.edu.pk content pages
        for href in parser.links:
            full = urljoin(url, href).split("#")[0]
            if should_crawl(full) and full.rstrip("/") not in visited:
                # Prioritize high-signal pages
                fl = full.lower()
                if any(k in fl for k in ["about-uet", "academics", "faculty", "department", "campus", "hostel", "library", "research", "faq", "program", "scholar", "transport", "student"]):
                    queue.append(full)

        print(f"  [{len(visited):2d}/{max_pages}] {page_title[:45]:45s} -> {len(chunks[:15]):2d} chunks")
        time.sleep(0.15)

    return records


def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def build():
    os.makedirs("data", exist_ok=True)
    print("1) Adding curated verified UET Lahore FAQs...")
    raw_records = list(CURATED_FAQS)

    print("2) Fetching Wikipedia UET Lahore articles...")
    wiki_records = fetch_wikipedia_records()
    print(f"   Got {len(wiki_records)} Wikipedia chunks.")
    raw_records.extend(wiki_records)

    print("3) Crawling official public uet.edu.pk & admission.uet.edu.pk pages...")
    web_records = crawl_official_uet(max_pages=65)
    print(f"   Got {len(web_records)} official web chunks.")
    raw_records.extend(web_records)

    # Deduplicate by normalized context prefix
    memories = []
    seen = set()
    for rec in raw_records:
        key = re.sub(r"\W+", "", rec["context"].lower())[:140]
        if not key or key in seen:
            continue
        seen.add(key)

        mid = len(memories)
        text = f"[{rec['category']} | {rec['title']}] Q: {rec['question']} | A: {rec['answer']} | {rec['context']}"
        memories.append({
            "id": mid,
            "title": rec["title"],
            "category": rec["category"],
            "question": rec["question"],
            "answer": rec["answer"],
            "context": rec["context"],
            "source_url": rec["source_url"],
            "text": text,
            "importance": int(rec.get("importance", (mid % 10) + 1)),
        })

    # Spread importance gently for non-FAQ records so AVL eviction demo shows mixed levels 1..10
    for m in memories:
        if m["id"] >= len(CURATED_FAQS):
            m["importance"] = (m["id"] % 9) + 1  # 1..9 while key FAQs stay high (8..10)

    queries = [
        {"id": i, "question": q, "answer": "", "title": "UET Lahore"}
        for i, q in enumerate(DEMO_QUERIES)
    ]

    print(f"Total clean deduplicated UET Lahore records: {len(memories)}")

    with open(UET_RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)

    memory_texts = [m["text"] for m in memories]
    query_texts = [q["question"] for q in queries]

    print("Building TF-IDF + TruncatedSVD vectors (classical linear algebra)...")
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", sublinear_tf=True)
    mem_tfidf = vectorizer.fit_transform(memory_texts)
    qry_tfidf = vectorizer.transform(query_texts)

    max_dim = min(384, mem_tfidf.shape[0] - 1, mem_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=max_dim, random_state=42)
    mem_full = normalize_rows(svd.fit_transform(mem_tfidf))
    qry_full = normalize_rows(svd.transform(qry_tfidf))

    saved_arrays = {
        "mem_384": mem_full,
        "qry_384": qry_full,
    }
    for dim in [8, 32, 64, 128]:
        d = min(dim, max_dim)
        saved_arrays[f"mem_{dim}"] = normalize_rows(mem_full[:, :d])
        saved_arrays[f"qry_{dim}"] = normalize_rows(qry_full[:, :d])

    np.savez_compressed(EMBEDDINGS_PATH, **saved_arrays)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "svd": svd}, f)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)
    with open(QUERIES_PATH, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    print(f"Done! Saved {len(memories)} UET Lahore records (max_dim={max_dim}).")


if __name__ == "__main__":
    build()
