# 🤖 AI Support System

> Production-grade AI platform for intelligent ticket triage and
> TAM account health analysis. Built for technical interview submission.

[![Evaluation](https://github.com/YOUR_USERNAME/ai-support-system/actions/workflows/eval.yml/badge.svg)](https://github.com/YOUR_USERNAME/ai-support-system/actions/workflows/eval.yml)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Task 1 — Ticket Triage](#task-1--ticket-triage)
- [Task 2 — Account Health](#task-2--account-health)
- [Task 3 — Evaluation Harness](#task-3--evaluation-harness)
- [Task 4 — Design Document](#task-4--design-document)
- [FastAPI Server](#fastapi-server)
- [Streamlit UI](#streamlit-ui)
- [GitHub Actions](#github-actions)
- [Prompt Versioning](#prompt-versioning)
- [Environment Variables](#environment-variables)
- [Tech Stack](#tech-stack)

---

## Overview

The AI Support System automates two critical workflows inside an
enterprise B2B SaaS support organisation:

| Task | Description |
|------|-------------|
| **Task 1** | Intelligent Ticket Triage — classify, route, and draft responses |
| **Task 2** | TAM Account Health — summarise, detect risks, generate talking points |
| **Task 3** | Evaluation Harness — rule-based + LLM-as-Judge with reports |
| **Task 4** | Design Document — production architecture decisions |
| **Bonus** | Streamlit UI + GitHub Actions CI + Prompt Versioning |

### Key Properties

- ✅ All data sourced exclusively from the provided repository
- ✅ `temperature=0` on all LLM calls for deterministic output
- ✅ RAG retrieval via FAISS + SentenceTransformers (fully local)
- ✅ Prompt chaining (3 sequential LLM calls for Task 2)
- ✅ Verbatim quotes from ticket bodies for all risk evidence
- ✅ Pydantic v2 validation on all inputs and outputs
- ✅ Full FastAPI REST API with Swagger docs
- ✅ Streamlit UI with modern dark theme
- ✅ Evaluation harness with JSON + Markdown reports
- ✅ GitHub Actions CI that runs on every push

---

Architecture

User

↓

Streamlit UI

↓

FastAPI

↓

AI Agents

↓

RAG (FAISS)

↓

Knowledge Base

↓

OpenAI / Groq

## Project Structure

ai-support-system/
│
├── src/
│   ├── agents/
│   ├── api/
│   ├── config/
│   ├── data/
│   ├── models/
│   ├── prompts/
│   ├── rag/
│   └── utils/
│
├── streamlit_app/
│
├── eval/
│
├── data/
│
├── knowledge-base/
│
├── README.md
├── DESIGN.md
├── requirements.txt
└── .env.example

## Installation

## Installation

Clone the repository

cd ai-support-system

Create virtual environment

python -m venv venv

Activate

Windows

venv\Scripts\activate

Install dependencies

pip install -r requirements.txt


## Environment Variables

Create a .env file

OPENAI_API_KEY=

OPENAI_MODEL=

OPENAI_BASE_URL=

OPENAI_TEMPERATURE=0

(Never commit your real API key.)

## Running the Project

Run FastAPI

uvicorn src.api.main:app --reload

Run Streamlit

streamlit run streamlit_app/app.py

### Task 1 Sample Run

## Task 1 — Ticket Triage

Example

Subject

Authentication outage for enterprise users

Body

Users cannot login after deployment.

Output

• Product Area : Authentication

• Urgency : P1

• SLA : 1 hour

• Recommended Team : Engineering

• Draft Response generated

• RAG retrieved KB articles


### Task 2 Sample Run

## Task 2 — TAM Summary

Input

Account

ACC-3336

Window

90 days

Output

Executive Summary

Open Risks

Escalation Signals

Talking Points

Churn Risk

Evidence Quotes

### Evaluation Harness

Run

python eval/run_eval.py

Dry Run

python eval/run_eval.py --dry-run

### DESIGN.md

The design document explains

• Failure modes

• Latency tradeoffs

• Scaling

• Security

• PII handling

• Prompt Versioning

## API

http://localhost:8000/docs

## Streamlit

streamlit run streamlit_app/app.py

http://localhost:8501

### Tech Stack

Python

FastAPI

Streamlit

LangChain

FAISS

SentenceTransformers

OpenAI

Groq

Pydantic

Uvicorn

GitHub Actions

## Screenshots

### Home

![Home](images/home.png)

### Ticket Triage

![Task1](images/ticket_triage.png)
(images/ticket_triage_1.png)
(images/ticket_triage_2.png)

### TAM Summary

![Task2](images/tam_summary.png)
![Task2](images/tam_summary_1.png)
![Task2](images/tam_summary_2.png)

### Loom Link

https://www.loom.com/share/fcac1b99fc6c47a590e0ee53f3560ef2