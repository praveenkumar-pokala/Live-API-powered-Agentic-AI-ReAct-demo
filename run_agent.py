import os, json, re, requests, sys
from typing import Dict, Callable
from openai import OpenAI

# ---------- Setup ----------

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in environment.")

OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "<PUT_YOUR_KEY_HERE>")
client = OpenAI(api_key=OPENAI_API_KEY)

WIKI_HEADERS = {"User-Agent": "agentic-ai-cli-demo/1.0"}

# ---------- Tools ----------

def tool_wikipedia_summary(topic: str) -> str:
    """
    Live factual context from Wikipedia REST API.
    """
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}"
    r = requests.get(url, headers=WIKI_HEADERS, timeout=10)
    if r.status_code != 200:
        return f"[wiki] error {r.status_code}: {r.text[:200]}"
    d = r.json()
    return f"{d.get('title','')} — {d.get('description','')}
{d.get('extract','')}"

def tool_weather_brief(latlon: str) -> str:
    """
    Live weather snapshot from OpenWeather.
    Input format: 'LAT,LON'
    """
    if OPENWEATHER_API_KEY.startswith("<PUT_"):
        return "[weather] Please set OPENWEATHER_API_KEY."
    try:
        lat, lon = [float(x.strip()) for x in latlon.split(",")]
    except Exception as e:
        return f"[weather] bad lat/lon input: {latlon} ({e})"
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY}
    r = requests.get(url, params=params, timeout=10)
    if r.status_code != 200:
        return f"[weather] error {r.status_code}: {r.text[:200]}"
    d = r.json()
    kelvin_to_c = lambda k: round(k - 273.15, 1)
    temp_now = kelvin_to_c(d["main"]["temp"])
    desc = d["weather"][0]["description"]
    return f"{desc}, {temp_now}°C"

def tool_corporate_hotel(city: str) -> str:
    """
    Internal travel policy logic.
    This is hardcoded for demo. In production this would hit internal services.
    """
    if city.lower() == "hyderabad":
        return (
            "MetroLink Executive Suites (~₹5400/night). "
            "Walkable to Hitech City offices. Breakfast+gym included. "
            "Policy-approved for business stays."
        )
    return "No approved hotel found for this location."

TOOLS: Dict[str, Callable[..., str]] = {
    "wikipedia_summary": tool_wikipedia_summary,
    "weather_brief": tool_weather_brief,
    "corporate_hotel": tool_corporate_hotel,
}

# ---------- LLM policy prompt ----------

SYSTEM_PROMPT = """
You are a ReAct-style reasoning agent.

You have access to TOOLS. Your job:
1. Think step-by-step as Thought:
2. If you need external info, choose a tool and call it.
3. Use Observation to continue reasoning.
4. Stop only when you can confidently answer the user.

TOOLS:

1. wikipedia_summary(topic: str)
   Get factual summary of a city / company / concept.

2. weather_brief(latlon: str)
   Get live weather. Input format: "LAT,LON" like "17.44,78.38".

3. corporate_hotel(city: str)
   Get a corporate-approved, business-friendly hotel suggestion for that city.

Protocol:
- ALWAYS show your reasoning as Thought: ...
- When using a tool, respond with:
  Action: <tool_name>
  Action Input: <arg>
- After the tool runs, you will receive:
  Observation: <tool result>
- Continue reasoning.
- When done, answer with:
  Final Answer: <answer>

Rules:
- Use tools instead of guessing, especially for factual info, weather, or business travel guidance.
- Be concise, direct, and helpful.
"""

ACTION_RE = re.compile(
    r"Action:\s*(?P<tool>\w+)\s*[\r\n]+Action Input:\s*(?P<input>.+)",
    re.I
)
FINAL_RE = re.compile(
    r"Final Answer:\s*(?P<final>.*)",
    re.I | re.S
)

def call_policy_llm(question: str, trace_so_far: str) -> str:
    """
    Ask the reasoning model:
    - Here's the trace so far
    - Here's the new question
    """
    resp = OpenAI(api_key=os.environ.get("OPENAI_API_KEY")).responses.create(
        model="o4-mini",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"TRACE:\n{trace_so_far}\n\nQUESTION:\n{question}\n\nFollow protocol exactly."},
        ],
    )

    if hasattr(resp, "output_text"):
        return resp.output_text

    if hasattr(resp, "output"):
        if isinstance(resp.output, list):
            return "\n".join(str(x) for x in resp.output)
        return str(resp.output)

    try:
        return resp.choices[0].message.content
    except Exception:
        return str(resp)

def interpret_llm_step(llm_text: str):
    """
    Turn the model output into either:
    - a final answer
    - or an action request
    """
    m_final = FINAL_RE.search(llm_text)
    if m_final:
        return {"type": "final", "answer": m_final.group("final").strip(), "raw": llm_text}

    m_action = ACTION_RE.search(llm_text)
    if m_action:
        tool_name = m_action.group("tool").strip()
        tool_input = m_action.group("input").strip()
        return {"type": "action", "tool": tool_name, "input": tool_input, "raw": llm_text}

    return {"type": "final", "answer": llm_text.strip(), "raw": llm_text}

def react_loop(question: str, max_steps: int = 5):
    trace = ""
    final_answer = None

    for _ in range(max_steps):
        llm_raw = call_policy_llm(question, trace)
        decision = interpret_llm_step(llm_raw)

        # record reasoning block
        trace += llm_raw + "\n"

        if decision["type"] == "final":
            final_answer = decision["answer"]
            break

        # run tool
        tool_fn = TOOLS.get(decision["tool"])
        if tool_fn is None:
            obs = f"[ERROR] Unknown tool '{decision['tool']}'"
        else:
            obs = tool_fn(decision["input"])

        # feed observation
        trace += f"Observation: {obs}\n"

    return trace, final_answer

def main():
    if len(sys.argv) < 2:
        print("Usage: python run_agent.py "your question here"")
        sys.exit(1)

    question = sys.argv[1]
    trace, answer = react_loop(question)

    print("========== AGENT TRACE ==========")
    print(trace)
    print("\n========== FINAL ANSWER ==========")
    print(answer)

if __name__ == "__main__":
    main()

