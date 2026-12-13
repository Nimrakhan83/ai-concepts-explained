# 25 Modern AI Concepts Explained Simply: From Training to Agents

### A practical field guide to how large language models are built, served, adapted, and put to work, with examples for every concept.

> **Who this is for:** engineers, data folks, product managers, and curious teammates who keep hearing these terms and want one clear, honest reference.
> **Reading time:** ~20 minutes. Read it start to finish, or jump to the concept you need.

---

## Why this guide exists

Over the last few years, the vocabulary around AI has exploded. In a single meeting you might hear *"we quantized the model, it's served with paged attention, and we added RAG with a vector DB plus a few MCP tools"*, and nod along while quietly wondering what half of it means.

This guide walks through **25 core concepts** in a logical order. Each one has:

- a **one-line definition**,
- a **plain-English explanation**,
- a **concrete example**, and
- **why it matters** in real projects.

No heavy math required. Where a formula or snippet helps, it's there; where it doesn't, it isn't.

---

## TL;DR: The big picture

```mermaid
flowchart LR
    A["1. Training<br/>(learn from data)"] --> B["2. Parameters<br/>(what is learned)"]
    B --> C["Adapt the model<br/>16 Fine-tuning · 17 LoRA<br/>18 RLHF · 19 Distillation"]
    C --> D["13. Quantization<br/>(make it smaller)"]
    D --> E["Serve it (3. Inference)<br/>8 Prefill · 9 Decode<br/>10 KV cache · 11 Paged attention<br/>12 Continuous batching"]
    E --> F["Build apps<br/>20 RAG · 21 Vector DB<br/>22 Tool calling · 23 Agents · 24 MCP"]
    F --> G["25. Evals<br/>(measure quality)"]
    G -.->|"improve"| C
```

| Part | Concepts | The question it answers |
|---|---|---|
| **1. The core** | Training, Parameters, Inference, Tokens, Embeddings, Attention, Context windows | *What is an LLM and how does it "think"?* |
| **2. Serving and speed** | Prefill, Decode, KV cache, Paged attention, Continuous batching, Quantization | *How do we run it fast and cheaply?* |
| **3. Behavior and reliability** | Temperature, Hallucination | *Why does it sometimes behave unpredictably?* |
| **4. Adapting models** | Fine-tuning, LoRA, RLHF, Distillation | *How do we make a model better for our needs?* |
| **5. Building applications** | RAG, Vector databases, Tool calling, Agents, MCP, Evals | *How do we turn a model into a product we can trust?* |

---

## Table of contents

1. [Training](#1-training)
2. [Parameters](#2-parameters)
3. [Inference](#3-inference)
4. [Tokens](#4-tokens)
5. [Embeddings](#5-embeddings)
6. [Attention](#6-attention)
7. [Context windows](#7-context-windows)
8. [Prefill](#8-prefill)
9. [Decode](#9-decode)
10. [KV cache](#10-kv-cache)
11. [Paged attention](#11-paged-attention)
12. [Continuous batching](#12-continuous-batching)
13. [Quantization](#13-quantization)
14. [Temperature](#14-temperature)
15. [Hallucination](#15-hallucination)
16. [Fine-tuning](#16-fine-tuning)
17. [LoRA](#17-lora)
18. [RLHF](#18-rlhf)
19. [Distillation](#19-distillation)
20. [RAG](#20-rag-retrieval-augmented-generation)
21. [Vector databases](#21-vector-databases)
22. [Tool calling](#22-tool-calling)
23. [Agents](#23-agents)
24. [MCP](#24-mcp-model-context-protocol)
25. [Evals](#25-evals)

---

# Part 1: The Core

## 1. Training

**In one line:** Training is the process of teaching a model by showing it huge amounts of data and adjusting it, over and over, until its predictions improve.

A language model is trained on one deceptively simple task: **predict the next token**. Given the text *"The capital of France is ___"*, the model guesses a probability for every possible next token. If it assigns a low probability to *"Paris"*, a loss function measures the mistake, and an algorithm (**backpropagation with gradient descent**) nudges the model's internal numbers so the right answer becomes slightly more likely next time.

Repeat this trillions of times across books, websites, and code, and the model absorbs grammar, facts, reasoning patterns, and even programming syntax, all from the single goal of predicting what comes next.

**Example:** Training on the sentence *"Water boils at 100 degrees Celsius"* teaches the model that after *"Water boils at 100 degrees"* the token *"Celsius"* is very likely.

**Why it matters:** Pre-training is the most expensive stage in the lifecycle, often requiring thousands of GPUs for weeks or months. This is why most teams *use* or *adapt* existing models rather than train from scratch.

---

## 2. Parameters

**In one line:** Parameters (also called *weights*) are the numbers inside the model that training adjusts. They are where the model's "knowledge" lives.

When someone says *"a 7B model"* or *"a 70B model"*, the B stands for **billions of parameters**. Each parameter is a single number, and together they define how the model transforms input into output.

**Example: memory math you can do on a napkin**

```
7 billion parameters × 2 bytes (16-bit precision) = ~14 GB of memory just for the weights
```

That is why a 7B model fits on one decent GPU, while a 70B model (~140 GB at 16-bit) needs several.

| Model size | Approx. weight memory at 16-bit |
|---|---|
| 7B | ~14 GB |
| 13B | ~26 GB |
| 70B | ~140 GB |

**Why it matters:** More parameters generally means more capacity, but also more cost, more memory, and slower responses. Choosing model size is a core trade-off in every AI project.

---

## 3. Inference

**In one line:** Inference is *using* a trained model to produce an output. No learning happens; the parameters stay fixed.

Training is school; inference is the job. Every time you send a prompt to a chatbot, an inference request runs: your text goes in, tokens come out.

**Example:** You ask, *"Summarize this email in two lines."* The model reads the email, then generates the summary one token at a time. Your request does **not** change the model.

Inference has two distinct phases, **prefill** and **decode**, which we cover in concepts 8 and 9. Most performance engineering in AI is really *inference engineering*.

**Why it matters:** Training is a one-time cost; inference is a **recurring cost** paid on every request. For production systems, inference speed and cost often decide whether a product is viable.

---

## 4. Tokens

**In one line:** Tokens are the small chunks of text a model actually reads and writes. They are usually pieces of words, not whole words.

Models don't see letters or words; a **tokenizer** first splits text into tokens and maps each to an integer ID.

**Example (illustrative; real splits vary by tokenizer):**

```
"Unbelievable results!"  →  ["Un", "believ", "able", " results", "!"]  →  [4821, 19934, 540, 3101, 0]
```

Useful rules of thumb for English: **1 token ≈ 4 characters ≈ ¾ of a word**. Code, numbers, and non-English languages often use more tokens per word.

**Why it matters:**

- **Cost:** APIs bill per token (input and output).
- **Limits:** context windows are measured in tokens.
- **Quirks:** tokenization explains oddities like models struggling to count letters in a word, since they never see individual letters.

---

## 5. Embeddings

**In one line:** An embedding is a list of numbers (a vector) that represents the *meaning* of a token, sentence, or document, so that similar meanings sit close together.

Computers can't compare "meaning" directly, but they can compare numbers. Embeddings turn text into points in a high-dimensional space where distance equals semantic difference.

**Example with toy 3-D vectors:**

```python
import numpy as np

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

cat    = np.array([0.90, 0.80, 0.10])
kitten = np.array([0.85, 0.75, 0.20])
car    = np.array([0.10, 0.20, 0.90])

print(cosine(cat, kitten))  # ≈ 0.996  → very similar
print(cosine(cat, car))     # ≈ 0.30   → quite different
```

Real embeddings have hundreds or thousands of dimensions, but the idea is identical.

**Why it matters:** Embeddings power **semantic search**, recommendations, clustering, and **RAG** (concept 20). They let you find a document about *"refund policy"* even when the user typed *"how do I get my money back?"*.

---

## 6. Attention

**In one line:** Attention is the mechanism that lets each token look at *every other token* in the input and decide which ones matter most for understanding it.

Introduced in the 2017 paper *"Attention Is All You Need"*, attention is the heart of the Transformer architecture.

**Example:** In the sentence *"The animal didn't cross the street because **it** was too tired,"* what does *"it"* refer to? Attention lets the model assign a high weight between *"it"* and *"animal"*, and a low weight to *"street"*, resolving the reference.

Under the hood, each token produces three vectors, a **Query** (what am I looking for?), a **Key** (what do I contain?), and a **Value** (what do I offer?):

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d ) · V
```

**Why it matters:** Attention gives models a flexible, learnable way to connect information across a sequence. It is also the reason long inputs are expensive: comparing every token with every other token grows quickly, which motivates the optimizations in concepts 10 and 11.

---

## 7. Context windows

**In one line:** The context window is the maximum number of tokens a model can consider at once, covering your prompt, any documents, the conversation history, **and** the model's own reply.

Think of it as the model's **working memory**. Anything outside the window is simply invisible to it.

**Example:** If a model has an 8,000-token window and you paste a 10,000-token report, something has to be cut or summarized. Early models offered a few thousand tokens; many modern ones offer hundreds of thousands or more.

**Things to know:**

- A bigger window is not free: it increases cost, latency, and memory (see KV cache).
- Models can pay uneven attention across a long context. Information buried in the middle is sometimes missed, a behavior often called *"lost in the middle."*
- Long context and **RAG** are complementary, not rivals: RAG selects *what* belongs in the window.

**Why it matters:** The window determines what tasks are possible, such as analyzing a whole contract or only a section of it, and directly influences your bill.

---

# Part 2: Serving and Speed

> Concepts 8 to 13 are about **running models efficiently**. If you build with APIs, you'll mostly feel them as *latency* and *price*. If you self-host, you'll tune them directly.

## 8. Prefill

**In one line:** Prefill is the first phase of inference, where the model processes your **entire prompt in parallel** before generating anything.

All the prompt tokens are available up front, so the GPU can crunch them together. This phase is **compute-bound** (limited by raw math speed) and determines **time to first token (TTFT)**, the pause you feel before the answer starts streaming.

**Example:** Sending a 20-page document with the question *"What are the key risks?"* means a long prefill, so a noticeable wait before the first word appears. A short prompt like *"Hi"* prefills almost instantly.

**Why it matters:** Long prompts mean slower first response. Techniques like **prompt caching** (reusing the prefill of a repeated prefix, such as a long system prompt) can cut both cost and latency.

---

## 9. Decode

**In one line:** Decode is the second phase, where the model generates the answer **one token at a time**, each new token depending on all the previous ones.

This is **autoregressive** generation. Token 1 is produced, appended to the context, then token 2 is produced, and so on, until the model emits a stop token. Unlike prefill, decode can't be parallelized across the *same* sequence, and each step mostly waits on moving model weights and cached data through memory. It is **memory-bandwidth-bound**.

**Example:** When you watch a chatbot "type" its answer word by word, you're watching decode. The speed you see is often measured as **tokens per second**.

| Phase | What happens | Limited by | Metric you feel |
|---|---|---|---|
| **Prefill** | Process the whole prompt in parallel | Compute | Time to first token |
| **Decode** | Generate tokens one by one | Memory bandwidth | Tokens per second |

**Why it matters:** Long answers cost far more time than long questions of the same size, and most serving optimizations target the decode bottleneck.

---

## 10. KV cache

**In one line:** The KV cache stores the **Keys and Values** already computed for previous tokens, so the model doesn't recompute them at every decode step.

Without a cache, generating token 500 would require re-processing tokens 1 to 499 from scratch. With it, the model computes Keys and Values **once per token** and just reuses them.

**Example: how big is it?** For a Llama-2-7B-style model (32 layers, 32 heads, head size 128, 16-bit):

```
Per token  = 2 (K and V) × 32 layers × 32 heads × 128 dims × 2 bytes
           = 524,288 bytes ≈ 0.5 MB
4,096 tokens ≈ 2 GB   (for just ONE conversation)
```

**Why it matters:** The KV cache trades **memory for speed**. It grows with context length *and* with the number of simultaneous users, so on busy servers it often becomes the limiting resource, not the weights. That motivates the next concept.

---

## 11. Paged attention

**In one line:** Paged attention stores the KV cache in small, fixed-size **blocks** (pages) that don't have to be contiguous, the same idea operating systems use for virtual memory.

Naively, a server must reserve one large contiguous chunk of memory per request, sized for the *maximum* possible length. Most of it sits unused, causing **fragmentation and waste**.

Paged attention (popularized by the **vLLM** serving engine) allocates blocks **on demand** and keeps a lookup table mapping each sequence to its blocks.

**Example:** Two requests share the same long system prompt. With paged attention, they can **share the physical blocks** for that prefix instead of storing two copies.

**Why it matters:** Less wasted memory means **more concurrent requests per GPU**, which translates directly into higher throughput and lower cost per token.

---

## 12. Continuous batching

**In one line:** Continuous batching lets a server add new requests to the running batch and remove finished ones **at every generation step**, instead of waiting for a whole batch to finish.

**Static batching:** gather 8 requests, run them together, and wait until the *longest* one finishes. The GPU idles while short requests sit finished.

**Continuous batching:** the moment a request completes, a waiting request takes its slot on the very next step.

**Example:**

```
Static:      [Req A: 20 tokens][Req B: 200 tokens]  → A's slot idles for 180 steps
Continuous:  [A: 20 tokens][C joins immediately][D joins]... → slots stay full
```

**Why it matters:** Higher GPU utilization means substantially better throughput, which is why modern serving stacks use it by default.

---

## 13. Quantization

**In one line:** Quantization reduces the numeric precision of a model's weights, for example from 16-bit to 8-bit or 4-bit, to shrink memory use and speed up inference.

**Example:**

| Precision | Bytes per parameter | 7B model weights |
|---|---|---|
| FP16 | 2 | ~14 GB |
| INT8 | 1 | ~7 GB |
| INT4 | 0.5 | ~3.5 GB |

At 4-bit, a 7B model can run on a laptop-class GPU or even a CPU. Common formats and methods include **GPTQ**, **AWQ**, and **GGUF** (used by llama.cpp).

**The trade-off:** Fewer bits means a small loss in accuracy. Well-done 8-bit quantization is usually near-lossless; 4-bit is often acceptable; going lower gets riskier. Always **test on your own task**.

**Why it matters:** Quantization is often the cheapest way to make a model fit on your hardware and serve faster.

---

# Part 3: Behavior and Reliability

## 14. Temperature

**In one line:** Temperature controls how **random or deterministic** the model's word choices are when it generates text.

At each step, the model produces a score (logit) for every token. These are turned into probabilities with softmax. Temperature **divides the scores first**: low values sharpen the distribution (the top choice dominates), high values flatten it (more variety).

```python
import numpy as np

def softmax(logits, temperature=1.0):
    z = np.array(logits) / temperature
    z -= z.max()                      # numerical stability
    p = np.exp(z)
    return p / p.sum()

logits = [4.0, 3.0, 1.0]              # "Paris", "Lyon", "banana"

for t in (0.2, 1.0, 2.0):
    print(t, softmax(logits, t).round(3))

# 0.2 → [0.993 0.007 0.   ]   very confident, almost deterministic
# 1.0 → [0.705 0.26  0.035]   balanced
# 2.0 → [0.547 0.332 0.122]   flatter, more surprising picks
```

| Temperature | Behavior | Good for |
|---|---|---|
| **0 to 0.3** | Focused, repeatable | Code, extraction, factual Q&A |
| **0.7 to 1.0** | Balanced | General chat, summaries |
| **1.0+** | Creative, riskier | Brainstorming, fiction, naming ideas |

**Related knobs:** `top_p` (nucleus sampling) and `top_k` also limit which tokens are eligible. **Note:** even at temperature 0, outputs can occasionally differ slightly between runs because of hardware-level numerical effects.

**Why it matters:** Choosing the wrong temperature is a common cause of "my results are inconsistent" or "my outputs are boring."

---

## 15. Hallucination

**In one line:** A hallucination is when a model produces something **fluent and confident but false** or unsupported.

Remember: a model is trained to produce *plausible* text, not *verified* text. When it lacks the knowledge, it can still generate something that *sounds* right.

**Example:** Asked for academic references on a niche topic, a model may invent a realistic-looking paper title, authors, and journal that don't exist.

**Common causes:**

- Gaps or errors in training data
- Questions about events after the training cutoff
- Vague prompts that invite guessing
- High temperature
- Pressure to always answer instead of saying *"I don't know"*

**How teams reduce it:**

1. **Ground the model** with trusted data using RAG and ask for citations.
2. **Instruct it** to say "I don't know" when the context lacks the answer.
3. **Lower the temperature** for factual tasks.
4. **Verify** outputs with tools (calculators, search, databases).
5. **Measure it** with evals (concept 25).

> [!IMPORTANT]
> Hallucination can be **reduced**, but not fully eliminated. For high-stakes domains such as medical, legal, and financial, always keep a human in the loop.

---

# Part 4: Adapting Models

## 16. Fine-tuning

**In one line:** Fine-tuning continues training an existing model on a smaller, task-specific dataset so it specializes in a style, format, or domain.

The most common form is **supervised fine-tuning (SFT)** on input and output pairs.

**Example:** A support team fine-tunes a base model on 5,000 past tickets and their ideal replies. The model now answers in the company's **tone**, uses the right **template**, and follows internal conventions without long prompts.

**Fine-tuning vs RAG, a common confusion:**

| Need | Better tool |
|---|---|
| Fresh or private **facts** that change often | **RAG** |
| Consistent **style, format, or behavior** | **Fine-tuning** |
| Teaching a narrow **skill** (e.g., a custom classification) | **Fine-tuning** |
| Citations and traceability | **RAG** |

> **Rule of thumb:** *Prompting first, then RAG, then fine-tuning.* Escalate only when the simpler option isn't enough.

**Why it matters:** Done well, it improves quality *and* can let a smaller, cheaper model do the job of a larger one.

---

## 17. LoRA

**In one line:** LoRA (Low-Rank Adaptation) fine-tunes a model by training **tiny add-on matrices** while keeping the original weights frozen.

Fully fine-tuning every parameter is heavy. LoRA's insight: the *change* needed is usually low-rank, so instead of updating a big matrix `W`, learn two small ones, `A` and `B`:

```
W_new = W + B · A        (W stays frozen; only A and B are trained)
```

**Example: the savings**

```
One 4096 × 4096 weight matrix        = 16,777,216 parameters
LoRA adapter with rank r = 8:
    A (8 × 4096) + B (4096 × 8)      =     65,536 parameters  (≈ 0.4%)
```

**Benefits:**

- Far less GPU memory and faster training
- Adapters are small files (often megabytes), so you can keep **many adapters for one base model** (one per customer or task) and swap them at serving time
- **QLoRA** combines LoRA with 4-bit quantization to fine-tune large models on a single GPU

**Why it matters:** LoRA made fine-tuning accessible to small teams and is now the default starting point.

---

## 18. RLHF

**In one line:** RLHF (Reinforcement Learning from Human Feedback) teaches a model to produce answers humans **prefer**, making it helpful, harmless, and better at following instructions.

A pre-trained model predicts text, but that doesn't mean it follows instructions politely. RLHF bridges the gap in three steps:

1. **SFT:** fine-tune on example instructions and good responses.
2. **Reward model:** show people several answers to the same prompt and have them **rank** them. Train a model to predict those preferences.
3. **Optimize:** use reinforcement learning (classically **PPO**) to tune the language model toward higher reward scores.

**Example:** For *"Explain quantum computing to a 10-year-old,"* annotators prefer the answer that is accurate **and** simple over one that is accurate but full of jargon. Over many comparisons, the model learns that preference.

**Variants worth knowing:**

- **DPO** (Direct Preference Optimization) learns from preference pairs *without* a separate reward model, which makes it simpler and popular.
- **RLAIF / Constitutional approaches** use AI-generated feedback guided by written principles to scale supervision.

**Why it matters:** This alignment stage is a big part of why modern chat assistants feel useful rather than like raw text predictors.

---

## 19. Distillation

**In one line:** Distillation trains a small **student** model to imitate a large **teacher** model, keeping much of the quality at a fraction of the size.

Instead of learning only from raw data, the student learns from the teacher's outputs, including its full probability distributions ("soft labels"), which carry richer information than a single correct answer.

**Example:** *DistilBERT* was reported to be about **40% smaller** and **60% faster** than BERT while retaining roughly **97%** of its language-understanding performance. Today, teams also generate high-quality synthetic data with a large model and use it to train a compact one.

**Distillation vs quantization:** Distillation creates a *different, smaller* model; quantization *compresses the same* model. They can be combined.

**Why it matters:** You get lower latency and cost, and you can run on-device, without a big quality sacrifice for focused tasks.

> [!NOTE]
> Always check a provider's **license and terms** before distilling from its model outputs.

---

# Part 5: Building Applications

## 20. RAG (Retrieval-Augmented Generation)

**In one line:** RAG gives a model **relevant documents at question time**, so it answers from your data rather than from memory alone.

```mermaid
flowchart LR
    Q["User question"] --> E["Embed the question"]
    E --> S["Search vector DB"]
    S --> C["Top matching chunks"]
    C --> P["Build prompt:<br/>question + chunks"]
    P --> L["LLM generates answer"]
    L --> A["Answer with sources"]
```

**Example: an HR policy assistant**

1. Split the employee handbook into chunks and store their embeddings (**indexing**, done once).
2. Employee asks: *"How many days of parental leave do I get?"*
3. The system finds the 3 most relevant chunks.
4. The prompt becomes: *"Using only the context below, answer the question and cite the section. If the answer isn't there, say so."*
5. The model replies with the policy and a citation.

```python
def answer(question):
    q_vec  = embed(question)
    chunks = vector_db.search(q_vec, top_k=3)
    context = "\n\n".join(c.text for c in chunks)
    prompt = (
        "Answer using ONLY the context. If unsure, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return llm(prompt)
```

**Tips for quality:** sensible **chunk sizes**, overlap between chunks, **metadata filters**, hybrid search (keyword + semantic), and re-ranking the retrieved results.

**Why it matters:** RAG reduces hallucination, keeps knowledge **fresh and private**, and enables citations, all without retraining.

---

## 21. Vector databases

**In one line:** A vector database stores embeddings and quickly finds the ones **closest in meaning** to a query.

Comparing a query against millions of vectors one by one is too slow, so vector databases use **approximate nearest neighbor (ANN)** indexes (such as **HNSW**) that trade a tiny bit of accuracy for huge speed gains. Most also support **metadata filtering** (e.g., *"only documents from 2024 in the Legal department"*).

**Example:** Searching *"how to reset my password"* returns the help article titled *"Recover your account access"* because their embeddings are close, even though they share almost no words.

**Options you'll meet:**

| Type | Examples |
|---|---|
| Dedicated vector DBs | Pinecone, Weaviate, Milvus, Qdrant, Chroma |
| Extensions to existing databases | pgvector (PostgreSQL) and similar |
| Libraries | FAISS |

**Why it matters:** It's the retrieval engine behind RAG and semantic search. For small projects, a simple library or extension is often enough; for large-scale, low-latency systems, dedicated stores shine.

---

## 22. Tool calling

**In one line:** Tool calling (or *function calling*) lets a model **request** that your application run a function, such as a search, a database query, or a calculator, and then use the result.

Important: the model **doesn't execute anything itself**. It outputs a structured request; **your code** runs it and returns the result.

**Example flow:**

```
User:   "What's the weather in Mumbai right now?"
Model:  → tool request
        {
          "name": "get_weather",
          "arguments": { "city": "Mumbai" }
        }
App:    runs get_weather("Mumbai") → {"temp_c": 31, "condition": "Humid"}
Model:  "It's currently 31°C and humid in Mumbai."
```

You describe each tool to the model with a name, a description, and a **JSON schema** for its parameters. The model decides *when* and *how* to call it.

**Why it matters:** Tools give models **fresh data and the ability to act**, covering real-time information, exact math, and system actions that pure text generation can't do reliably.

---

## 23. Agents

**In one line:** An agent is an LLM that works toward a goal in a **loop**, deciding what to do next, using tools, observing results, and repeating until done.

```mermaid
flowchart LR
    G["Goal"] --> P["Plan next step"]
    P --> T["Use a tool"]
    T --> O["Observe result"]
    O --> D{"Goal reached?"}
    D -- "No" --> P
    D -- "Yes" --> R["Final answer"]
```

**Example: a coding agent** asked to *"fix the failing test"* will read the test output, open the relevant files, edit the code, rerun the tests, see a new error, adjust, and finish only when the tests pass.

**Agent vs. simple chatbot:** a chatbot replies once; an agent takes **multiple autonomous steps**.

**Good practices:**

- Start with the **simplest design** that works. Often a fixed workflow beats a free-roaming agent.
- Give tools **narrow permissions** (least privilege).
- Add **step limits**, logging, and **human approval** for risky actions (payments, deletions, emails).
- Evaluate **end-to-end task success**, not just single answers.

**Why it matters:** Agents turn LLMs from *answer machines* into *workers*, but more autonomy brings more ways to fail, so guardrails matter.

---

## 24. MCP (Model Context Protocol)

**In one line:** MCP is an **open standard** for connecting AI applications to tools and data sources in a consistent way, often described as *"a USB-C port for AI."*

Introduced by Anthropic in late 2024 and since adopted widely, MCP solves an integration headache. Without a standard, connecting *N* apps to *M* tools means writing *N × M* custom integrations. With MCP, a tool is wrapped **once** as an MCP **server**, and any MCP-compatible **client** can use it.

**What an MCP server can expose:**

| Primitive | Purpose | Example |
|---|---|---|
| **Tools** | Actions the model can invoke | `create_ticket`, `run_query` |
| **Resources** | Data the model can read | A file, a database record |
| **Prompts** | Reusable prompt templates | "Summarize this PR" |

**Example:** A team builds one MCP server for their internal ticketing system. Now a chat assistant, an IDE agent, and a custom workflow tool can all use it without three separate integrations.

**Why it matters:** Standardization means **less glue code**, a growing ecosystem of ready-made connectors, and easier portability between AI apps. As with any tool access, apply **security best practices**: authentication, least-privilege scopes, and review of what each server can do.

---

## 25. Evals

**In one line:** Evals are systematic tests that measure how well your AI system performs, so you can improve it with evidence instead of guesswork.

Software has unit tests; AI systems need evals. Because LLM outputs are open-ended, you can't just check `output == expected`. A solid eval setup usually includes:

1. **A dataset:** a "golden set" of realistic inputs (and, where possible, reference answers), including tricky edge cases and past failures.
2. **Metrics:** exact match for structured outputs, **rubric-based scoring**, or **LLM-as-judge** for open-ended quality, plus human review for calibration.
3. **Automation:** run on every change (prompt, model, retrieval settings) to catch **regressions**.

**Example: evals for the HR RAG bot from concept 20**

| What you measure | Question it answers |
|---|---|
| **Retrieval quality** | Did we fetch the right policy section? |
| **Faithfulness** | Is the answer supported by the retrieved text? |
| **Correctness** | Does it match the reference answer? |
| **Refusal behavior** | Does it say "I don't know" when the policy isn't covered? |
| **Latency and cost** | Is it fast and affordable enough? |

```
Run #14  |  50 test questions
Correct: 44/50 (88%)   Faithful: 47/50 (94%)   Refused properly: 5/6
```

**Why it matters:** Evals are how you safely swap models, tune prompts, add features, and defend quality claims. They're arguably the highest-leverage habit for any serious AI team.

---

## Cheat sheet

| # | Concept | One-line meaning |
|---|---|---|
| 1 | Training | Learning by predicting the next token, at massive scale |
| 2 | Parameters | The learned numbers (weights) inside the model |
| 3 | Inference | Using the trained model to generate outputs |
| 4 | Tokens | Sub-word chunks the model reads and writes |
| 5 | Embeddings | Vectors representing meaning |
| 6 | Attention | Each token weighs the relevance of every other token |
| 7 | Context window | Max tokens the model can see at once |
| 8 | Prefill | Parallel processing of the prompt (sets time to first token) |
| 9 | Decode | Token-by-token generation of the answer |
| 10 | KV cache | Stored Keys and Values to avoid recomputation |
| 11 | Paged attention | KV cache in on-demand blocks to cut memory waste |
| 12 | Continuous batching | Add and remove requests every step to keep GPUs busy |
| 13 | Quantization | Lower-precision weights for smaller, faster models |
| 14 | Temperature | Dial between deterministic and creative output |
| 15 | Hallucination | Confident but unsupported output |
| 16 | Fine-tuning | Specializing a model on task data |
| 17 | LoRA | Train tiny adapters instead of all weights |
| 18 | RLHF | Align models with human preferences |
| 19 | Distillation | Small student learns from a big teacher |
| 20 | RAG | Retrieve documents, then generate from them |
| 21 | Vector DB | Fast similarity search over embeddings |
| 22 | Tool calling | Model requests functions your code executes |
| 23 | Agents | LLMs that plan, act, and observe in a loop |
| 24 | MCP | Open standard for connecting AI to tools and data |
| 25 | Evals | Systematic measurement of AI quality |

---

## Final thoughts

If you remember only a few ideas from this guide, make them these:

1. **Models predict tokens**; everything else is engineering around that fact.
2. **Serving is a memory and bandwidth problem** as much as a compute problem, so KV cache, paged attention, batching, and quantization are the levers.
3. **Escalate gradually:** prompting, then RAG, then fine-tuning, and start with the simplest agent design that works.
4. **If you can't measure it, you can't improve it.** Build evals early.

The field moves quickly, and specific model names, sizes, and benchmarks change month to month, but these underlying concepts have stayed remarkably stable. Master them, and new releases become much easier to understand.

---

## Further reading

These landmark papers are a good next step. Titles and authors are listed from memory, so verify them before citing:

- Vaswani et al. (2017), *Attention Is All You Need*
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Sanh et al. (2019), *DistilBERT, a distilled version of BERT*
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*
- Ouyang et al. (2022), *Training language models to follow instructions with human feedback*
- Kwon et al. (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*
- Yu et al. (2022), *Orca: A Distributed Serving System for Transformer-Based Generative Models* (continuous batching)
- Model Context Protocol documentation: `modelcontextprotocol.io`

---

*Found this useful? Give the repo a ⭐, share it with a teammate who keeps nodding in AI meetings, and feel free to open an issue or pull request with corrections or suggestions.*

**Tags:** `#AI` `#LLM` `#MachineLearning` `#GenerativeAI` `#RAG` `#AIAgents` `#MCP` `#MLOps`
