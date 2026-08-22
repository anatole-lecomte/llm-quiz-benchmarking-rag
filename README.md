# Benchmarking & Optimizing LLMs for Real-Time Quiz Question Answering

A systematic evaluation of open-source LLMs on a "Who Wants to Be a Millionaire?"-style multiple-choice quiz game, comparing prompting strategies, fine-tuning, retrieval-augmented generation (RAG), speech-to-text input, and ensemble methods under real-time constraints.

*University project — Natural Language Processing, Politecnico di Milano (2025–2026). Team "QuizMaster", 4 students.*

## Overview

The game (PoliMillionaire) asks multiple-choice questions across 6 categories (Entertainment, History & Politics, Science & Nature, Maths, Philosophy & Psychology, News), with a 30-second time limit per question. The goal was not just to build a working agent, but to run rigorous, statistically meaningful comparisons — every model/strategy was evaluated across enough runs to fall within a defined confidence interval, rather than relying on single-run scores.

The project is organized around six research questions, tackled in sequence:

1. **Base model comparison** — do bigger models perform better? Do all models struggle with the same categories?
2. **Prompting strategy comparison** — zero/one/few-shot, direct answer vs. chain-of-thought reasoning, persona-based prompts (quiz player vs. expert)
3. **Fine-tuning** — LoRA fine-tuning of Llama 3 8B (general Q&A on MMLU) and Llama 3.2 3B / Qwen2.5-Math 7B (math reasoning on MathInstruct)
4. **Retrieval-Augmented Generation** — real-time vs. local Wikipedia retrieval (HNSW), a TF-IDF baseline, tool-calling for math, and a Serper (Google SERP) + Wikipedia hybrid pipeline
5. **Speech-to-text** — Whisper-based audio question transcription, compared against text input
6. **Ensemble method** — majority-vote combination of multiple models

## Key results

- **No single model or technique dominates across categories** — the best-performing configuration is category-dependent.
- **Fine-tuning changed response patterns more than raw knowledge**: LoRA-tuned Llama 3 8B on MMLU gave a large, consistent accuracy gain across knowledge categories.
- **RAG effects were inconsistent**: real-time Wikipedia RAG helped History & News but *hurt* several factual categories for the base model; it clearly helped once combined with the fine-tuned model.
- **Math required a different approach entirely**: retrieval-based methods underperformed a deterministic tool-calling pipeline combined with a math-specialized fine-tuned model (Qwen2.5-Math-7B).
- **Whisper-based speech input consistently underperformed text input** (accuracy drop of ~8 to ~20 points depending on category), showing transcription errors compound with reasoning errors.
- **Best model per category** (final conclusion): fine-tuned Llama 8B + RAG for Science/Entertainment/News, fine-tuned Llama 8B (no RAG) for History, base Qwen2.5-7B for Philosophy, fine-tuned Qwen2.5-Math-7B + tool calling for Maths.

## Method highlights

- **Confidence-interval-driven evaluation**: every configuration was run repeatedly until its result stabilized within a statistical confidence interval, rather than relying on single noisy runs.
- **RAG**: hybrid retrieval combining a Wikipedia REST API lookup with HNSW-based semantic search; a classical TF-IDF + cosine similarity pipeline was also implemented as a comparison baseline.
- **Fine-tuning**: QLoRA (4-bit quantization + LoRA adapters, r=16, α=32) on Llama 3 8B, Llama 3.2 3B, and Qwen2.5-Math-7B, trained with `SFTTrainer` and pushed to the Hugging Face Hub.
- **Speech-to-text**: `faster-whisper` with voice activity detection to filter silence/hallucinations, compared across model sizes (medium.en vs. large).
- **Ensemble**: majority-vote across a subset of the best-performing individual models.

## Tech stack

`PyTorch` · `Hugging Face Transformers / PEFT / TRL` · `bitsandbytes` (4-bit quantization) · `faster-whisper` · `Wikipedia REST API` · `Serper API` · HNSW-based vector search · Google Colab / Kaggle (GPU)

## Repository structure

```
.
├── README.md
└── QuizMaster.ipynb   # Full notebook: all experiments, results, and analysis
```

This notebook was built to run on Google Colab (Drive-mounted paths, Colab secrets for API keys) or Kaggle (for longer fine-tuning runs with better GPU quotas). It is not intended to be run end-to-end outside those environments without adapting the paths and credentials at the top of the notebook.

## Authors

Team QuizMaster — Politecnico di Milano, NLP course

- CARONZOLO Giorgia 
- HERRERA Carolina 
- LECOMTE Anatole 
- LUPI Isaac 

  
Supervised by Prof. Mark James Carman
