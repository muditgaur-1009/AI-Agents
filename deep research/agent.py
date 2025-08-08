"""
Deep Research Agent using LangGraph + Tavily (skeleton / scaffold)
- Clarifying agent
- Instruction clarifier
- Research + tools agent (search, synthesize, build tables)
- PDF report generation with bibliography using reportlab
- Interrupt / human-in-the-loop flow

Requirements:
pip install langgraph pandas reportlab langchain_tavily
(Replace tavily client import with your actual SDK if names differ.)
"""

import os
import json
import time
import traceback
from typing import List, Dict, Any, Optional

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Table, TableStyle, SimpleDocTemplate, Spacer
from reportlab.lib import colors

# LangGraph imports (use actual package API; this is based on common patterns)
from langgraph.graph import StateGraph, START, END

# Tavily search client import — adapt if your package name differs
from langchain_tavily import TavilySearch  # ensure this matches your actual tavily client

# -------------------------
# Config / credentials
# -------------------------
TAVILY_API_KEY = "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"
OUTPUT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# Utilities & types
# -------------------------
class ClarifyNeeded(Exception):
    """Raised when an agent needs a human clarification/interrupt."""
    def __init__(self, question: str, context: dict = None):
        super().__init__(question)
        self.question = question
        self.context = context or {}

def format_bib_entry(source: dict) -> str:
    """
    Simple bibliographic formatter for collected sources.
    Expects source dict: {'title', 'url', 'author', 'date'}
    Returns an APA-ish string.
    """
    author = source.get("author") or "Unknown author"
    date = source.get("date") or "n.d."
    title = source.get("title") or source.get("url") or "Untitled"
    url = source.get("url", "")
    return f"{author} ({date}). {title}. Retrieved from {url}"

# -------------------------
# Long descriptive prompts
# -------------------------
CLARIFYING_PROMPT = """
You are the Clarifying Agent. Your job: turn a short or ambiguous user query into a clear,
actionable research question. Ask targeted follow-up questions to resolve:
- scope (time period, geography, population),
- depth (summary vs. exhaustive literature review),
- format (bullet list, numeric table, PDF report, presentation),
- constraints (word count, citation style, specific sources to include/exclude).

When you have enough to proceed, produce a JSON with:
{
  "final_query": "...",
  "scope": { "start_date": "...", "end_date": "...", "region": "..." },
  "deliverables": ["pdf", "summary", "tables"],
  "confidence": 0.0-1.0
}

If ambiguous aspects remain, ask the user one precise follow-up question and pause the pipeline.
"""

INSTRUCTION_CLARIFIER_PROMPT = """
You are the Instruction Clarifier. Convert user instructions into step-by-step tasks the Research Agent can execute.
For each task include:
- description,
- expected output format (text, table, pdf, figure),
- tools required (tavily_search, pdf_generator, table_builder),
- success criteria and stop conditions.

Return a JSON list of ordered tasks.
If tasks seem incomplete or inconsistent with user goals, request clarification.
"""

RESEARCH_AGENT_PROMPT_TEMPLATE = """
You are the Research/Tool Agent. Using the final_query: "{final_query}",
execute the following plan:
1) Perform targeted web searches using Tavily for the query and sub-queries.
2) Collect top N=10 sources, prioritizing authoritative sources (journals, gov, reputable news).
3) Extract: title, url, author, date, snippet, and any tabular data.
4) Synthesize an executive summary (200-400 words) and detailed findings with sections.
5) Produce tables for quantitative data (if present) and include them in the report.
6) Log all sources and produce a bibliography in APA-like style.

Important:
- Keep detailed provenance: for each claim attach source(s) and snippets.
- If you detect conflicting claims across sources, clearly present both views and flag for review.
- If insufficient evidence is found, raise ClarifyNeeded with a concrete query (e.g., "Do you want me to expand to non-English sources?").
"""

# -------------------------
# Tavily wrapper
# -------------------------
class TavilyWrapper:
    def __init__(self, api_key: str):
        self.client = TavilySearch(tavily_api_key=api_key)  # ✅ correct param

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Run Tavily search and return normalized results."""
        raw = self.client.search(query, num_results=limit)  # adapt to actual API
        results = []
        for item in raw:
            results.append({
                "title": item.get("title"),
                "url": item.get("url"),
                "author": item.get("author"),
                "date": item.get("date"),
                "snippet": item.get("snippet"),
                "raw": item
            })
        return results

# -------------------------
# PDF generation
# -------------------------
def generate_pdf_report(report_id: str, title: str, summary: str, sections: List[Dict], tables: List[pd.DataFrame], sources: List[Dict]):
    """
    Create a styled PDF report with:
    - title page
    - executive summary
    - sections (each with heading + paragraphs)
    - tables (with captions)
    - bibliography (sources)
    """
    filename = os.path.join(OUTPUT_DIR, f"{report_id}.pdf")
    doc = SimpleDocTemplate(filename, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph(f"<b><font size=18>{title}</font></b>", styles['Title']))
    story.append(Spacer(1, 12))

    # Exec summary
    story.append(Paragraph("<b>Executive Summary</b>", styles['Heading2']))
    story.append(Spacer(1,6))
    story.append(Paragraph(summary, styles['BodyText']))
    story.append(Spacer(1,12))

    # Sections
    for s in sections:
        story.append(Paragraph(f"<b>{s.get('heading')}</b>", styles['Heading3']))
        story.append(Spacer(1,6))
        for p in s.get("paragraphs", []):
            story.append(Paragraph(p, styles['BodyText']))
            story.append(Spacer(1,6))

        # Tables for this section
        for tbl_idx, tbl in enumerate(tables):
            # Add a caption and the table
            story.append(Paragraph(f"Table {tbl_idx+1}: {s.get('heading')} - data snapshot", styles['Italic']))
            story.append(Spacer(1,6))
            data = [list(tbl.columns)] + tbl.fillna("").astype(str).values.tolist()
            t = Table(data, hAlign='LEFT')
            t.setStyle(TableStyle([
                ('GRID', (0,0), (-1,-1), 0.5, colors.black),
                ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ]))
            story.append(t)
            story.append(Spacer(1,12))

    # Bibliography
    story.append(Paragraph("<b>Bibliography</b>", styles['Heading2']))
    story.append(Spacer(1,6))
    for src in sources:
        bib = format_bib_entry(src)
        story.append(Paragraph(bib, styles['BodyText']))
        story.append(Spacer(1,4))

    doc.build(story)
    return filename

# -------------------------
# Agent implementations (LangGraph nodes)
# -------------------------
def clarifying_agent(state: dict) -> dict:
    """
    Input: state with "user_input"
    Output: state updated with "final_query" or raise ClarifyNeeded for more info.
    """
    user_text = state.get("user_input", "").strip()
    # Heuristic parsing to detect missing items
    # (In real system, run an LLM to generate follow-up Qs using CLARIFYING_PROMPT)
    missing = []
    if len(user_text) < 10:
        missing.append("scope/goal (what do you want researched?)")
    # look for keywords for time or region - naive
    if "since" not in user_text and "from" not in user_text:
        missing.append("time frame (e.g., last 5 years, 2010-2020)")
    if "country" not in user_text and "India" not in user_text and "global" not in user_text:
        missing.append("geographic scope (e.g., global, India, EU)")

    if missing:
        # craft a single precise follow-up question
        q = (
            f"I need a bit more detail to scope the research. Please specify: "
            f"{'; '.join(missing)}. For example: 'Trends in renewable energy investments in India from 2018-2024, "
            f"deliverables: PDF report with tables and bibliography.'"
        )
        raise ClarifyNeeded(q, {"detected_missing": missing})

    # Compose a final_query (in production, use an LLM to rewrite)
    final_query = user_text  # here we assume user_text is fine after clarification
    state.update({
        "final_query": final_query,
        "scope": {"detected": True},
        "deliverables": ["pdf", "summary", "tables"],
        "confidence": 0.9
    })
    return state

def instruction_clarifier_agent(state: dict) -> dict:
    """
    Convert the final_query into step-by-step tasks.
    Returns state with 'tasks' key.
    """
    final_q = state.get("final_query")
    if not final_q:
        raise ClarifyNeeded("No final_query found. Please re-run the clarifying agent.")

    # Long descriptive transformation (in prod, call LLM with INSTRUCTION_CLARIFIER_PROMPT)
    tasks = [
        {
            "id": "search",
            "description": f"Search the web for authoritative sources about: {final_q}",
            "output": "list_of_sources_with_snippets",
            "tool": "tavily_search",
            "params": {"top_k": 10}
        },
        {
            "id": "extract",
            "description": "From each source, extract title, url, author, date, important assertions, and any tables or numeric data.",
            "output": "extracted_evidence",
            "tool": "parser",
        },
        {
            "id": "synthesize",
            "description": "Synthesize findings into sections, produce an executive summary and note any contradictions or data gaps.",
            "output": "synthesis_document",
            "tool": "llm"
        },
        {
            "id": "report",
            "description": "Assemble a styled PDF (with tables and bibliography).",
            "output": "pdf_file_path",
            "tool": "pdf_generator"
        }
    ]
    state["tasks"] = tasks
    return state

def research_tool_agent(state: dict, tavily: TavilyWrapper) -> dict:
    """
    Execute tasks: search, extract, synthesize, and prepare tables.
    This is the long-running agent that can raise ClarifyNeeded for coverage issues.
    """
    final_q = state.get("final_query")
    tasks = state.get("tasks", [])

    all_sources = []
    extracted = []

    # 1) Search
    search_task = next((t for t in tasks if t['id'] == 'search'), None)
    if search_task:
        queries = [final_q,
                   final_q + " review article",
                   final_q + " statistics",
                   final_q + " recent developments"]
        for q in queries:
            try:
                results = tavily.search(q, limit=8)
            except Exception as e:
                traceback.print_exc()
                results = []
            for r in results:
                # dedupe by url
                if r['url'] not in {s['url'] for s in all_sources}:
                    all_sources.append(r)

    if len(all_sources) == 0:
        raise ClarifyNeeded("No sources found for the query. Do you want to broaden scope or allow non-English sources?")

    # 2) Extract (naive extractor here; use an LLM for production)
    for s in all_sources:
        snippet = s.get("snippet") or ""
        title = s.get("title") or snippet[:80]
        author = s.get("author", "Unknown")
        date = s.get("date", "")
        extracted.append({
            "title": title,
            "url": s.get("url"),
            "author": author,
            "date": date,
            "snippet": snippet,
        })

    # 3) Build simple tables if numeric patterns exist (placeholder: build a table of results metadata)
    df_sources = pd.DataFrame([{"Title": e['title'], "URL": e['url'], "Author": e['author'], "Date": e['date']} for e in extracted])
    tables = [df_sources.head(20)]

    # 4) Synthesize (placeholder summary — use LLM for better write-up)
    summary = f"This report synthesizes {len(extracted)} sources about: {final_q}. The key themes: (1) theme A, (2) theme B. " \
              "Please run the LLM synthesizer for detailed, citation-linked paragraphs."

    sections = [
        {"heading": "Background & Context", "paragraphs": [
            "Provide background synthesized from top sources. Attach citations inline (see bibliography)."
        ]},
        {"heading": "Key Findings", "paragraphs": [
            "List and describe key findings. Ensure each claim references its provenance."
        ]},
        {"heading": "Gaps & Conflicting Evidence", "paragraphs": [
            "Highlight where sources disagree and what further clarification is required."
        ]},
    ]

    # Save intermediate state
    state.update({
        "sources": extracted,
        "tables": tables,
        "summary": summary,
        "sections": sections
    })
    return state

# -------------------------
# Orchestrator (uses LangGraph states)
# -------------------------
def run_deep_research_agent(user_input: str, interrupt_handler=None) -> dict:
    """
    High level orchestration. interrupt_handler is a callback function that receives a ClarifyNeeded
    instance and should return the user's answer (string) or raise to abort.
    """
    state = {"user_input": user_input}
    tavily = TavilyWrapper(TAVILY_API_KEY)

    try:
        # Clarify
        state = clarifying_agent(state)

        # Instruction clarify
        state = instruction_clarifier_agent(state)

        # Research & tools
        state = research_tool_agent(state, tavily)

        # Generate PDF
        report_id = f"research_{int(time.time())}"
        pdf_path = generate_pdf_report(
            report_id=report_id,
            title=f"Research Report: {state.get('final_query')}",
            summary=state.get("summary"),
            sections=state.get("sections"),
            tables=state.get("tables", []),
            sources=state.get("sources", [])
        )

        state["pdf_path"] = pdf_path
        state["status"] = "completed"
        return state

    except ClarifyNeeded as c:
        # Pause and call interrupt handler (human-in-loop)
        if interrupt_handler:
            answer = interrupt_handler(c.question, c.context)
            # assume answer is a text we can merge into state
            state["user_clarification"] = answer
            # simple handling: append answer to user_input and retry once
            state["user_input"] = state["user_input"] + " " + answer
            # naive retry - in production implement retry policies
            return run_deep_research_agent(state["user_input"], interrupt_handler)
        else:
            # bubble up the clarification question
            return {"status": "needs_clarification", "question": c.question, "context": c.context}

    except Exception as e:
        return {"status": "error", "error": str(e), "trace": traceback.format_exc()}

# -------------------------
# Example interrupt handler (CLI)
# -------------------------
def cli_interrupt_handler(question: str, context: dict):
    print("\n--- Agent needs clarification ---")
    print(question)
    resp = input("Your answer (type 'abort' to stop): ").strip()
    if resp.lower() == 'abort':
        raise Exception("User aborted the research.")
    return resp

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    user_query = "Trends in renewable energy investments in India since 2018, include tables and a bibliography"
    result = run_deep_research_agent(user_query, interrupt_handler=cli_interrupt_handler)
    print("Result:", json.dumps({k:v if k!="sections" else "[sections]" for k,v in result.items()}, indent=2, default=str))
    if result.get("pdf_path"):
        print("PDF created:", result["pdf_path"])
