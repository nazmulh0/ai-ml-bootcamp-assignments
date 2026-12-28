"""Browser interface for the LinkedIn post generator."""

from html import escape

import streamlit as st
from groq import APIConnectionError, APIStatusError, AuthenticationError
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from linkedin_agent import EXAMPLES, MissingGroqKeyError, load_workflow, validate_input


def load_example(topic: str, language: str) -> None:
    st.session_state.topic = topic
    st.session_state.language = language


st.set_page_config(page_title="LinkedIn Post Generator", layout="wide")

with st.container(width=1100):
    st.title("LinkedIn Post Generator", anchor=False)
    form_column, post_column = st.columns([2, 3], gap="medium")

    with form_column, st.container(border=True):
        st.subheader("Draft a post", anchor=False)
        tech_example, general_example = st.columns(2, gap="small")
        tech_example.button("Tech example", on_click=load_example, args=EXAMPLES[0], width="stretch")
        general_example.button("General example", on_click=load_example, args=EXAMPLES[1], width="stretch")

        with st.form("post_form", border=False):
            topic = st.text_input("Topic", placeholder="e.g. AI in Healthcare", max_chars=300, key="topic")
            language = st.text_input("Language", value="English", max_chars=60, key="language")
            submitted = st.form_submit_button("Generate post", type="primary", width="stretch")

        if submitted:
            st.session_state.pop("generated_post", None)
            try:
                request = {
                    "topic": validate_input(topic, "topic", 300),
                    "language": validate_input(language, "language", 60),
                }
                with st.spinner("Choosing a writer and drafting your post…"):
                    st.session_state.generated_post = load_workflow().invoke(request)
            except MissingGroqKeyError as error:
                st.error(str(error))
            except AuthenticationError:
                st.error("Groq rejected the API key. Check GROQ_API_KEY and try again.")
            except APIConnectionError:
                st.error("Could not reach Groq. Check your connection and try again.")
            except APIStatusError as error:
                st.error(f"Groq returned HTTP {error.status_code}. Try again shortly.")
            except (OutputParserException, ValidationError):
                st.error("The draft did not meet the post format. Generate it again.")
            except ValueError as error:
                st.error(str(error))

    with post_column, st.container(border=True):
        st.subheader("Final post", anchor=False)
        result = st.session_state.get("generated_post")
        if result is None:
            st.caption("Generate a post to see the selected writer and the draft here.")
        else:
            decision = result["decision"]
            st.html(f"<p><strong>{escape(result['topic'])}</strong> · {escape(result['language'])}</p>")
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.badge(decision.category, color="blue" if decision.category == "Tech" else "green")
                st.markdown(f"**{result['writer']}**")
            st.html(f"<p>{escape(decision.reason)}</p>")
            st.divider()
            st.html("".join(f'<p dir="auto">{escape(paragraph)}</p>' for paragraph in result["paragraphs"]))
