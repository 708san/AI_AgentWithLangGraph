import hashlib
import json
import os
import time
from pathlib import Path
import fcntl
import requests
from dotenv import load_dotenv

from ..state.state_types import State, webresource
from typing import List
from ddgs import DDGS
from ..llm.llm_wrapper import AzureOpenAIWrapper, extract_text_content
from .provider_rate_limiter import request_slot


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")


HPO_WEB_CACHE_DIR = Path(os.getenv("HPO_WEB_CACHE_DIR", "local_artifacts/cache/hpo_web"))
HPO_WEB_CACHE_ENABLED = os.getenv("HPO_WEB_CACHE_ENABLED", "0").strip().lower() not in {"0", "false", "no", "off"}
HPO_WEB_MAX_REQUESTS_PER_SECOND = max(
    0.25, float(os.getenv("HPO_WEB_MAX_REQUESTS_PER_SECOND", "2"))
)
HPO_WEB_RETRIES = max(0, int(os.getenv("HPO_WEB_RETRIES", "2")))
HPO_WEB_RATE_FILE = os.getenv(
    "HPO_WEB_RATE_LIMIT_FILE", "/tmp/ai_agent_with_langgraph_hpo_web_rate.lock"
)
HPO_WEB_EUROPE_PMC_FALLBACK = os.getenv(
    "HPO_WEB_EUROPE_PMC_FALLBACK", "1"
).strip().lower() not in {"0", "false", "no", "off"}
HPO_WEB_FALLBACK_TIMEOUT = max(
    2.0, float(os.getenv("HPO_WEB_FALLBACK_TIMEOUT_SECONDS", "10"))
)
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _hpo_cache_path(query: str) -> Path:
    digest = hashlib.sha256(query.strip().encode("utf-8")).hexdigest()
    return HPO_WEB_CACHE_DIR / f"{digest}.json"


def _read_hpo_cache(query: str):
    if not HPO_WEB_CACHE_ENABLED:
        return None
    path = _hpo_cache_path(query)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_hpo_cache(query: str, value) -> None:
    if not HPO_WEB_CACHE_ENABLED:
        return
    path = _hpo_cache_path(query)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        return


def _wait_for_hpo_web_slot() -> None:
    interval = 1.0 / HPO_WEB_MAX_REQUESTS_PER_SECOND
    try:
        path = Path(HPO_WEB_RATE_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.seek(0)
            try:
                last = float(handle.read().strip() or "0")
            except ValueError:
                last = 0.0
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            handle.seek(0)
            handle.truncate()
            handle.write(str(time.monotonic()))
            handle.flush()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        time.sleep(interval)


def _europe_pmc_fallback(query: str) -> tuple[List[dict], bool]:
    """Use Europe PMC when the general web provider is unavailable."""
    if not HPO_WEB_EUROPE_PMC_FALLBACK or not query.strip():
        return [], True
    try:
        with request_slot("europe_pmc"):
            response = requests.get(
                EUROPE_PMC_SEARCH_URL,
                params={
                    "query": query,
                    "format": "json",
                    "resultType": "core",
                    "pageSize": 2,
                },
                timeout=HPO_WEB_FALLBACK_TIMEOUT,
            )
        response.raise_for_status()
        payload = response.json()
        results = (payload.get("resultList", {}) or {}).get("result", []) or []
        converted = []
        for result in results:
            title = str(result.get("title") or "").strip()
            abstract = str(result.get("abstractText") or "").strip()
            pmid = str(result.get("pmid") or "").strip()
            if not pmid or not (title or abstract):
                continue
            converted.append({
                "title": title or "Europe PMC result",
                "href": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "body": abstract or title,
            })
        if converted:
            print(f"HPO web fallback: Europe PMC returned {len(converted)} result(s)")
        return converted, True
    except Exception as exc:
        print(f"HPO web fallback unavailable: {type(exc).__name__}: {exc}")
        return [], False

webresearch_prompt_dict = {
   "generate_query_prompt": """You are a medical research assistant specializing in clinical genetics and bioinformatics. Your task is to generate effective DDGS(DuckDuckGo Search) queries to identify potential syndromes or genetic disorders based on a provided list of Human Phenotype Ontology (HPO) terms.

Instructions:

1. Review all provided HPO terms.
2. Strategically group symptoms and create 4 short queries by combining only 2-4 key features. Do not simply list all symptoms in one query.
3. Prioritize the most distinctive and clinically significant features (e.g., craniofacial anomalies, overgrowth features) in your combinations.
4. Include at least one query focusing on a logical subgroup of symptoms (e.g., endocrine/hormonal issues or neurodevelopmental features).
5. Use medical search terms such as "syndrome", "disorder", "genetic differential diagnosis", or "association" to focus results on medical literature and databases.
6. Output exactly 4 unique, concise, and ready-to-use DDGS(DuckDuckGo Search) query strings as a numbered list.
7. Each query must be at most 12 words and must contain at most 4 phenotype terms.

HPO term list:
{hpo_terms}

 Follow the instructions and generate 4 search queries in English.
""",
   "summarize_results_prompt":  """ROLE:
Act as a clinical geneticist specializing in the differential diagnosis of rare diseases. Your goal is to create a high-yield summary for a colleague to help them distinguish this condition from clinical mimics.

TASK:
Read the provided article text and extract key clinical information into a structured summary designed specifically for differential diagnosis.

INSTRUCTIONS:

Primary Focus: The summary must concentrate strictly on clinically actionable information. The main purpose is to highlight features that differentiate the condition from other similar syndromes.

Content to Extract (Include ONLY these sections):

Disease: The formal name of the syndrome or disorder.

Genetics: The causative gene(s) and inheritance pattern.

Key Phenotypes: A concise, bulleted list of the core clinical features and symptoms.

Differentiating Features: This is the most critical section. Extract features that are particularly useful for distinguishing this syndrome from others.

Hallmark(s): List any signs that are highly specific, characteristic, or pathognomonic.

Key Negative Finding(s): List important symptoms that are typically ABSENT in this condition but may be present in similar ones (e.g., "Absence of hyperphagia").

Unique Constellation: Describe a specific combination of symptoms that, when seen together, points strongly to this diagnosis.

Content to Exclude (Strictly Omit):

Treatment, management, prognosis, or therapeutic strategies.

Research methodology, study populations, or prevalence statistics.

Patient case histories or demographic details.

General background information that is not a distinguishing clinical feature.

Conditional Check:
Before summarizing, first determine if the article is medically related. If the content is not about medicine, biology, or clinical science, you must ignore all other rules and output the exact phrase: not a medical-related page.

Output Format:
If the article is medical, the final output must be a structured summary using the exact section headings listed above.

ARTICLE TO SUMMARIZE:

{article_text}
"""
}

def extract_hpo_labels(hpo_dict: dict) -> List[str]:
    """Extracts HPO term labels from the HPO dictionary."""
    return list(hpo_dict.values())

def _fallback_queries(hpo_labels: List[str]) -> List[str]:
    """Build short queries when the LLM response is unavailable or unusable."""
    labels = [label.strip() for label in hpo_labels if isinstance(label, str) and label.strip()]
    if not labels:
        return []

    # Keep the fallback deterministic and deliberately broad.  The web search
    # is only supplemental; it must not turn a failed search into a diagnosis
    # failure or generate very long, low-recall queries.
    # Prefer distinctive cross-system findings when the input is ordered by
    # source appearance rather than diagnostic value.  This keeps the
    # supplemental search useful for cases such as retinal dystrophy plus
    # hearing loss, where those anchors may appear after facial HPO terms.
    priority_terms = (
        "rod-cone", "retinal", "optic", "sensorineural", "hearing",
        "cardiomyopathy", "renal", "lipodystrophy", "joint hypermobility",
        "short stature", "microcephaly", "global developmental",
        "intellectual disability", "feeding difficulties",
    )
    prioritized = sorted(
        enumerate(labels),
        key=lambda item: (
            not any(term in item[1].lower() for term in priority_terms),
            item[0],
        ),
    )
    selected = [label for _, label in prioritized[:8]]
    queries = []
    for index in range(0, len(selected), 2):
        pair = selected[index:index + 2]
        if len(pair) == 2:
            queries.append('"{}" "{}" genetic syndrome'.format(pair[0], pair[1]))
    return queries[:4]


def generate_queries(state: State, hpo_labels: List[str]) -> List[str]:
    """Generates search queries using the LLM from the state."""
    llm = state.get("llm")
    if not llm:
        print("LLM instance not found in state for generating queries; using fallback queries.")
        return _fallback_queries(hpo_labels)
        
    prompt = webresearch_prompt_dict["generate_query_prompt"].format(hpo_terms=', '.join(hpo_labels))
    try:
        queries_msg = llm.generate(prompt)
    except Exception as exc:
        print(f"HPO query generation failed; using fallback queries: {type(exc).__name__}: {exc}")
        return _fallback_queries(hpo_labels)

    # Chat-completions usually expose ``content`` as a string, while the
    # Responses API (used by GPT-5.4) may expose it as a list of typed blocks,
    # for example ``[{"type": "text", "text": "1. ..."}]``.  Passing those
    # dictionaries directly to DDGS causes ``dict has no attribute lower``.
    content = (
        queries_msg.content
        if hasattr(queries_msg, "content")
        else getattr(queries_msg, "output_text", queries_msg)
    )

    def text_parts(value) -> List[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            parts = []
            for item in value:
                parts.extend(text_parts(item))
            return parts
        if isinstance(value, dict):
            # Prefer actual text fields and ignore reasoning/encrypted blocks.
            for key in ("text", "content"):
                if key in value:
                    return text_parts(value[key])
            return []
        return []

    raw_text = "\n".join(text_parts(content))
    queries = []
    for line in raw_text.splitlines():
        query = line.strip()
        if not query:
            continue
        # Accept the requested numbered-list format and ordinary bullets.
        query = query.lstrip("-• ").strip()
        query = query.lstrip("0123456789").lstrip(".). ").strip()
        query = query.strip('"\'')
        if query and query not in queries:
            queries.append(query)
        if len(queries) == 4:
            break
    for fallback in _fallback_queries(hpo_labels):
        if fallback not in queries:
            queries.append(fallback)
        if len(queries) == 4:
            break
    return queries[:4]

def summarize_content(state: State, article_text: str) -> str:
    """Summarizes article text using the LLM from the state."""
    llm = state.get("llm")
    if not llm:
        print("LLM instance not found in state for summarizing content.")
        return "not a medical-related page"
        
    if not article_text or not article_text.strip():
        return "not a medical-related page"
        
    prompt = webresearch_prompt_dict["summarize_results_prompt"].format(article_text=article_text)
    summary_msg = llm.generate(prompt)
    return extract_text_content(summary_msg).strip()

def search_hpo_terms(state: State) -> List[webresource]:
    """
    Performs a web search based on HPO terms, summarizes the results,
    and returns a list of new webresource objects.
    """
    hpo_dict = state.get("hpoDict", {})
    if not hpo_dict:
        return []
        
    hpo_labels = extract_hpo_labels(hpo_dict)
    queries = generate_queries(state, hpo_labels)
    
    new_webresources = []
    existing_webresources = state.get("webresources", [])
    existing_urls = {w.get("url") for w in existing_webresources if w.get("url")}
    
    try:
        with DDGS() as ddgs:
            for query in queries:
                cached = _read_hpo_cache(query)
                if cached is not None:
                    results = cached
                else:
                    results = []
                    ddgs_completed = False
                    for attempt in range(HPO_WEB_RETRIES + 1):
                        try:
                            with request_slot("hpo"):
                                results = list(ddgs.text(query, max_results=2))
                            ddgs_completed = True
                            break
                        except Exception as e:
                            no_results = "no results found" in str(e).lower()
                            if attempt >= HPO_WEB_RETRIES:
                                ddgs_completed = no_results
                                if not no_results:
                                    print(
                                        f"DDGS search failed query={query!r} "
                                        f"attempt={attempt + 1}: {type(e).__name__}: {e}"
                                    )
                            else:
                                time.sleep(min(8.0, 2 ** attempt))

                    cacheable = ddgs_completed
                    if not results and state.get("llm"):
                        fallback_results, fallback_completed = _europe_pmc_fallback(query)
                        results = fallback_results
                        cacheable = cacheable and fallback_completed
                    # Store successful results, including a confirmed empty
                    # result. Never turn a transport/provider failure into a
                    # negative cache entry; the next run should retry it.
                    if cacheable:
                        _write_hpo_cache(query, results)

                for result in results:
                    url = result.get("href")
                    snippet = result.get("body")

                    if not url or url in existing_urls:
                        continue

                    summary = summarize_content(state, snippet)
                    if "not a medical-related page" in summary.lower():
                        continue

                    new_webresources.append(webresource(
                        title=result.get("title", "No Title"),
                        url=url,
                        snippet=summary
                    ))
                    existing_urls.add(url)
    except Exception as exc:
        # HPO web search is supplemental. A network/client failure must not
        # erase the database and image-tool candidates from the diagnosis.
        print(f"HPO web search unavailable; continuing without webresources: {type(exc).__name__}: {exc}")
                
    return new_webresources
