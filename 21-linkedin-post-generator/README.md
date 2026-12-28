# AI-Powered LinkedIn Post Generator

**Nazmul Hossain** · Ostad AI & ML Engineering Bootcamp · Module 21

A LinkedIn post generator with a Streamlit interface and a Python CLI. Both accept a topic and a language and show the classification, a short reason, the writer that ran, and the final post.

[Open the live Streamlit app](https://nazmul-linkedin-post-generator.streamlit.app/)

[Watch the demo video](Ostad_M_A-21.mp4)

## Setup

Use Python 3.11 or later. From this folder, run the following commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell and use `Copy-Item .env.example .env` to create the configuration file.

Set `GROQ_API_KEY` in `.env` with your own API key. You can also supply it as an environment variable. Both interfaces load `.env` from the project directory. [GroqCloud API keys](https://console.groq.com/keys)

## Run the Streamlit app

From this folder, start the local app.

```bash
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Enter a topic and a language, or load one of the two assignment examples. Click **Generate post** to see the selected writer, the routing reason, and the final draft.

## Run from the terminal

Prompt for both inputs interactively.

```bash
python linkedin_agent.py
```

Pass a custom topic and language, or run the assignment examples in order.

```bash
python linkedin_agent.py --topic "Remote Work Productivity" --language Spanish
python linkedin_agent.py --examples
```

Each request uses the Groq-hosted `openai/gpt-oss-120b` model. Model wording can vary across runs.

## Agent workflow

```mermaid
flowchart LR
    Input[Topic and language] --> Router[Routing Agent]
    Router -->|Tech| Tech[Tech Writer Agent]
    Router -->|General| General[General Writer Agent]
    Tech --> Post[Validated LinkedIn post]
    General --> Post
```

1. **Routing Agent.** A LangChain prompt asks the model to classify the topic by its main subject, independently of the requested post language. Groq returns a structured `RouteDecision` with a `Tech` or `General` category and a short reason. AI applied to healthcare is `Tech`. Mentoring junior colleagues is `General`.
2. **Conditional handover.** LangGraph's `add_conditional_edges` maps `Tech` to `tech_writer` and `General` to `general_writer`. The selected node receives the original topic and language. Each request runs the router and exactly one writer.
3. **Specialist writing.** The Tech Writer Agent focuses on how the technology works, its applications, or its trade-offs. The General Writer Agent focuses on people, work practices, and actionable ideas. Both writers use LangChain and the same model with role-specific instructions.
4. **Post validation.** The `Draft` schema checks for two to four short paragraphs and a final question mark. The writer prompt sets the language, professional tone, and purpose of the closing question. For Bengali, the CLI also checks each paragraph for Bengali script.

## Assignment examples

Run `python linkedin_agent.py --examples` or load the examples from the Streamlit form.

| Topic | Post language | Classification | Writer |
| --- | --- | --- | --- |
| AI in Healthcare | English | Tech | Tech Writer Agent |
| কর্মক্ষেত্রে জুনিয়র সহকর্মীদের মেন্টরিং | Bengali | General | General Writer Agent |

## References

- [LangChain ChatGroq integration](https://docs.langchain.com/oss/python/integrations/chat/groq)
- [LangGraph conditional routing](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- [Groq structured outputs](https://console.groq.com/docs/structured-outputs)
