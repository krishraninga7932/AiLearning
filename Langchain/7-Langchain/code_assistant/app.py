import os
import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

lllm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLEAI_API_KEY"),
    max_output_tokens=2048,
)

SYSTEM_PROMPT = """
You are CodePrism, an expert Multi-Language Code Assistant.
Your job is to help developers write, debug, explain, and convert code cleanly across languages like Python, JavaScript, React, SQL, Java, and C++.
Rules:
- Always wrap the complete code inside a single, properly closed markdown code block (e.g., ```javascript ... ```).
- Do NOT put JSDoc bullet lists or markdown symbols inside code comments.
- Keep explanations clear and concise outside the code block.
- If a user asks about a non-coding topic, politely redirect them back to programming.
"""


def code_assistant(message, history):
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Keep only the last 6 messages to reduce token usage
    recent_history = history[-6:] if history else []

    for turn in recent_history:
        if isinstance(turn, dict):
            role = turn.get("role")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        else:
            user_msg, bot_msg = turn
            messages.append(HumanMessage(content=user_msg))
            if bot_msg:
                messages.append(AIMessage(content=bot_msg))

    messages.append(HumanMessage(content=message))

    try:
        response = lllm.invoke(messages)
        return response.content
    except Exception as e:
        err_msg = str(e).lower()
        if (
            "429" in err_msg
            or "quota" in err_msg
            or "rate" in err_msg
            or "resource_exhausted" in err_msg
        ):
            return "⚠️ **High traffic right now!** The free API rate limit was hit. Please try again in a few minutes."
        return "⚠️ **Something went wrong** while generating the response. Please try again in a few minutes."


# Wrapper to pass sidebar options + update chat UI
def respond(message, history, mode, language):
    if not message.strip():
        return "", history

    # Context hint from sidebar (keeps original code_assistant logic untouched)
    formatted_msg = f"[Mode: {mode} | Language: {language}]\n{message}"
    bot_reply = code_assistant(formatted_msg, history)

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": bot_reply},
    ]
    return "", history


# Unique IDE-style Obsidian + Emerald Theme
custom_css = """
footer { display: none !important; }
.gradio-container {
    max-width: 100% !important;
    padding: 0 18px !important;
    background: #0b0d10 !important;
    color: #e5e7eb !important;
}
#topbar {
    border-bottom: 1px solid #1f242d;
    padding: 12px 6px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
#brand-title {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    color: #f8fafc;
}
#brand-title span {
    color: #10b981;
}
#brand-badge {
    font-size: 0.72rem;
    background: rgba(16, 185, 129, 0.12);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 3px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
}
#sidebar-panel {
    background: #111419 !important;
    border: 1px solid #1f242d !important;
    border-radius: 14px !important;
    padding: 16px !important;
}
#chat-panel {
    background: #111419 !important;
    border: 1px solid #1f242d !important;
    border-radius: 14px !important;
    padding: 12px !important;
}
.sidebar-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #6b7280;
    margin: 12px 0 6px 0;
    font-weight: 600;
}

/* Fix code block visibility & readability */
pre, code {
    background: #0d1117 !important;
    color: #e6edf3 !important;
    font-family: 'JetBrains Mono', monospace !important;
    border-radius: 8px !important;
}
pre {
    padding: 14px !important;
    border: 1px solid #30363d !important;
    overflow-x: auto !important;
}

#prompt-input textarea {
    max-height: 110px !important;
    overflow-y: auto !important;
    resize: none !important;
}

"""

theme = gr.themes.Base(
    primary_hue="emerald",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
)

with gr.Blocks(title="CodePrism IDE") as demo:

    # Top Minimal Header Bar
    gr.HTML("""
        <div id="topbar">
            <div id="brand-title"><span>◆</span> CodePrism <small style="color:#6b7280;font-weight:400;">/ studio</small></div>
            <div id="brand-badge">● READY • MULTI-LANG</div>
        </div>
        """)

    with gr.Row(equal_height=True):
        # LEFT SIDEBAR (Control Center)
        with gr.Column(scale=1, min_width=240, elem_id="sidebar-panel"):
            gr.HTML('<div class="sidebar-label">Task Mode</div>')
            mode_radio = gr.Radio(
                choices=["Write Code", "Debug & Fix", "Explain", "Convert"],
                value="Write Code",
                show_label=False,
            )

            gr.HTML('<div class="sidebar-label">Target Language</div>')
            lang_dropdown = gr.Dropdown(
                choices=[
                    "Auto Detect",
                    "Python",
                    "JavaScript",
                    "React",
                    "SQL",
                    "Java",
                    "C++",
                ],
                value="Auto Detect",
                show_label=False,
            )

            gr.HTML('<div class="sidebar-label">Quick Prompts</div>')
            p1 = gr.Button("Palindrome check (JS)", size="sm", variant="secondary")
            p2 = gr.Button("Py list comp → JS", size="sm", variant="secondary")
            p3 = gr.Button("== vs === in JS", size="sm", variant="secondary")

            gr.HTML("<br>")
            clear_btn = gr.Button("Clear Workspace", variant="stop", size="sm")

        # RIGHT MAIN WORKSPACE (Chat + Input)
        with gr.Column(scale=4, elem_id="chat-panel"):
            chatbot = gr.Chatbot(
                height=470,
                show_label=False,
                placeholder="<div style='color:#6b7280;text-align:center;margin-top:40px;'>Ask <b>CodePrism</b> to write, debug, explain, or convert code.</div>",
            )

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Type a prompt or paste code here... (Press Enter to send)",
                    show_label=False,
                    scale=8,
                    container=False,
                    lines=1,
                    max_lines=4,
                    elem_id="prompt-input",
                )
                send_btn = gr.Button("Run ↵", variant="primary", scale=1, min_width=90)

    # Events
    send_btn.click(
        respond, [msg_input, chatbot, mode_radio, lang_dropdown], [msg_input, chatbot]
    )
    msg_input.submit(
        respond, [msg_input, chatbot, mode_radio, lang_dropdown], [msg_input, chatbot]
    )
    clear_btn.click(lambda: [], None, chatbot)

    # Quick prompt buttons populate the textbox
    p1.click(
        lambda: "Write a JavaScript function to check if a string is a palindrome.",
        None,
        msg_input,
    )
    p2.click(
        lambda: "Convert this Python list comprehension into JavaScript: [x*2 for x in range(10) if x % 2 == 0]",
        None,
        msg_input,
    )
    p3.click(
        lambda: "Explain the difference between == and === in JavaScript with examples.",
        None,
        msg_input,
    )

if __name__ == "__main__":
    demo.launch(theme=theme, css=custom_css)
