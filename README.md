# Agentic AI with Real Tools (ReAct + OpenAI Policy)

## 1. What this repo is
This repo shows a real agentic AI assistant using the ReAct loop:
Reason → Act → Observe → Repeat → Final Answer.

Instead of hallucinating, the model plans, selects a tool (API), gets evidence, and then answers.
We capture that entire chain for audit.

This is how you move from "chatbot" to "enterprise assistant".

---

## 2. Human thought process
A good human assistant, given:
"I'm flying to Hyderabad for meetings. Give me: city context, live weather, and a policy-approved hotel near Hitech City."

That assistant will:
1. Understand intent: business trip, Hyderabad, proximity to Hitech City matters.
2. Fetch facts instead of guessing:
   - City background
   - Current weather for that latitude/longitude
   - A hotel that's already approved by corporate travel policy
3. Synthesize the answer with justification.

They don't just guess. They verify, then answer with evidence.

---

## 3. Orchestrating that human thought process as an agentic workflow
This repo encodes that same process in code using ReAct.

Loop:
1. We ask a reasoning model from OpenAI to decide the next step.
   We give it:
   - The conversation trace so far
   - A list of allowed tools (Wikipedia summary, live weather API, corporate hotel recommender)
2. The model responds with:
   Thought: why it wants to act
   Action: which tool to call
   Action Input: arguments for that tool
3. Python runs that tool for real (HTTP request, policy function, etc.)
4. We append:
   Observation: <tool result>
5. We ask the model again with that new Observation.
6. When the model is confident, it returns:
   Final Answer: ...

Why this matters:
- The model is not just "talking". It is *planning* and *calling into business logic*.
- The trace is preserved. Compliance, finance, legal, and leadership can inspect why the answer was produced.

---

## 4. Repo layout
- `AgenticAI_ReAct_LiveTools_Demo.ipynb`
  - Teaching notebook
  - Runs the full loop in cells and prints the full Thought → Action → Observation trace
- `run_agent.py`
  - CLI runner for the agent loop
  - Ask a question from terminal, get trace + answer
- `requirements.txt`
  - Minimal deps

---

## 5. Setup and run

### Install
```bash
pip install -r requirements.txt
```

### Environment variables
```bash
export OPENAI_API_KEY="sk-your-key"
export OPENWEATHER_API_KEY="your-openweather-key"
```

You can get an OpenWeather free-tier API key from openweathermap.org.  
You must supply lat,lon coordinates (for example Hyderabad ~17.44,78.38).

Wikipedia REST summary endpoint is public and does not require a key.

### Run from CLI
```bash
python run_agent.py "I'm traveling to Hyderabad. Tell me what the city is known for, give current weather at 17.44,78.38, and suggest a business hotel near Hitech City."
```

This prints:
- the full reasoning trace (Thought / Action / Observation / Final Answer)
- the final synthesized answer

### Run from notebook
Open `AgenticAI_ReAct_LiveTools_Demo.ipynb` in Jupyter or VS Code,
run all cells in order, and study the printed trace.

---

## 6. Why executives care
1. Grounded answers  
   - Weather comes from OpenWeather's live API.
   - City intel comes from Wikipedia's REST summary.
   - Hotel recommendation comes from a corporate policy tool, not hallucination.

2. Traceability  
   You keep the chain of Thought / Action / Observation.  
   You can prove how the answer was created.

3. Extensibility  
   Add more tools:
   - `expense_submit()`
   - `risk_score_transaction()`
   - `check_meeting_calendar()`

   The model will learn to call them when relevant.

This is not an LLM "chatting."  
This is an AI system that can act with guardrails, justify itself, and align with policy.
