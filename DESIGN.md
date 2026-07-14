# AI Support System — Design Document

**Version:** 1.0.0  
**Prompt Version:** 1.0.0  
**Author:** AI Support System Engineering  
**Last Updated:** 2024-01-01  

---

## 1. System Overview

The AI Support System is a production-grade platform that automates two
critical workflows inside an enterprise B2B SaaS support organisation:

- **Task 1 — Ticket Triage Agent:** Classifies incoming support tickets by
  product area, issue category, and urgency (P1–P4), retrieves relevant
  knowledge base articles via RAG, recommends a responder team, and
  generates a professional draft first-response.

- **Task 2 — TAM Account Health Summarizer:** Analyses 90 days of support
  ticket history for a given account and produces an executive summary,
  open risk register, escalation signal detection with verbatim evidence,
  churn risk assessment, and prioritised TAM talking points using prompt
  chaining across three sequential LLM calls.

The system is built on FastAPI, Pydantic, SentenceTransformers, FAISS,
and OpenAI GPT-4o. All data is sourced exclusively from the provided
repository — no external APIs, web scraping, or synthetic data is used
anywhere in the pipeline.

---
