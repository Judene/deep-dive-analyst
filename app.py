import streamlit as st
import time
import re
import requests
from openai import OpenAI
from fpdf import FPDF

# --- PAGE CONFIG ---
st.set_page_config(page_title="Deep Dive Analyst", layout="wide")
st.title("🧠 Deep Dive Analyst: Logic & Context Extractor")
st.caption("Powered by Qwen 2.5 72B via OpenRouter")

# --- API SETUP ---
try:
    OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]
    RAPIDAPI_KEY = st.secrets["RAPIDAPI_KEY"]
except:
    OPENROUTER_API_KEY = st.sidebar.text_input("Enter your OpenRouter API Key:", type="password")
    RAPIDAPI_KEY = st.sidebar.text_input("Enter your RapidAPI Key:", type="password")

if not OPENROUTER_API_KEY or not RAPIDAPI_KEY:
    st.warning("Please enter your OpenRouter and RapidAPI keys in the sidebar to begin.")
    st.stop()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

# --- STATE INITIALIZATION (Fixes the disappearing summaries bug) ---
if 'summaries' not in st.session_state:
    st.session_state.summaries = {}
if 'transcripts' not in st.session_state:
    st.session_state.transcripts = {}
if 'category' not in st.session_state:
    st.session_state.category = "Geopolitical Events"

# --- RAPIDAPI TRANSCRIPT SOURCES ---
TRANSCRIPT_APIS = [
    {
        "name": "Solid API (Youtube Transcript)",
        "host": "youtube-transcript3.p.rapidapi.com",
        "url": "https://youtube-transcript3.p.rapidapi.com/api/transcript-with-url",
        "params": {"url": "{FULL_URL}", "flat_text": "true", "lang": "en"},
    },
    {
        "name": "youtube-2-transcript",
        "host": "youtube-2-transcript.p.rapidapi.com",
        "url": "https://youtube-2-transcript.p.rapidapi.com/transcript-with-url",
        "params": {"url": "{FULL_URL}", "flat_text": "true"},
    },
]

# --- ADVANCED PROMPT ENGINEERING (Forced Depth) ---
def get_system_prompt(category):
    # We explicitly forbid high-level summaries and demand granular "Why/How" analysis.
    depth_instruction = """
    CRITICAL INSTRUCTION: DO NOT provide a brief, high-level overview. I need an exhaustive, granular, and deeply analytical breakdown. 
    For every major argument the speaker makes, you must explain the underlying 'Why' and 'How'. 
    - What specific evidence, data, or historical precedents do they cite to support their claim?
    - What is the exact chain of reasoning (premises to conclusion) they follow?
    - If they make a controversial claim, deconstruct the specific logic they use to arrive at it.
    Use detailed bullet points. Do not skip complex sections. If the speaker spends 10 minutes on a topic, your analysis of that topic must be equally detailed.
    """

    anti_hallucination = """
    STRICT RULE: Base your analysis ONLY on the provided transcript. 
    If the speaker does not cover a specific analytical angle, DO NOT invent, assume, or use outside knowledge. 
    Simply state: 'Not addressed in this interview.' Do not hallucinate context.
    """

    if category == "Geopolitical Events":
        return f"""You are an expert geopolitical analyst and psychological profiler. Your goal is to deconstruct the speaker's thought process, logic, and underlying worldview.
        
        1. EXHAUSTIVE LOGICAL DECONSTRUCTION (The 'Why' and 'How'): Map out the speaker's core premises. How do they connect A to B? What is their underlying worldview that makes them interpret events this way?
        2. POWER DYNAMICS & LEVERAGE: Analyze how the speaker views the balance of power between the actors discussed. Who has the leverage and why?
        3. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
           - Place a `$` immediately before any statement that contradicts mainstream media narratives or consensus.
           - Place a `*` immediately before any theory, claim, or perspective that is widely rejected, ignored, or considered fringe by mainstream institutions.
        4. TONE & BIAS: Note the speaker's underlying assumptions and emotional tone.
        
        {depth_instruction}
        {anti_hallucination}"""
        
    elif category == "Macroeconomic Analysis":
        return f"""You are an expert macroeconomic strategist and portfolio manager. Your goal is to dissect the trader/economist's market thesis and understand exactly WHY they are making these statements.
        
        1. EXHAUSTIVE THESIS DECONSTRUCTION (The 'Why' and 'How'): Map out their investment thesis step-by-step. How does Data A lead to Market Outcome B? What is the specific transmission mechanism they are relying on?
        2. CATALYSTS & TIME HORIZONS: What specific upcoming events or data releases does the speaker believe will trigger their thesis?
        3. FALSIFICATION CRITERIA: What specific data points or market actions would prove their thesis wrong? (If they don't state this, note that they omitted risk management).
        4. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
           - Place a `$` before any contrarian trade idea or view that goes against Wall Street consensus.
           - Place a `*` before any structural market theory or economic prediction that mainstream media/institutions ignore or dismiss.
        
        {depth_instruction}
        {anti_hallucination}"""

# --- HELPER FUNCTIONS ---
def get_video_id(url):
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", url)
    return match.group(1) if match else None

def get_video_metadata(url):
    try:
        r = requests.get(f"https://www.youtube.com/oembed?url={url}&format=json", timeout=15)
        if r.status_code == 200:
            d = r.json()
            return d.get('title', 'Unknown Title'), d.get('author_name', 'Unknown Channel')
    except Exception:
        pass
    return "Title Unavailable", "Channel Unavailable"

def _extract_text(data):
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return " ".join(_extract_text(x) for x in data)
    if isinstance(data, dict):
        for k in ("transcript", "text", "content", "snippet"):
            if k in data and isinstance(data[k], str):
                return data[k]
        return " ".join(_extract_text(v) for v in data.values()
                        if isinstance(v, (list, dict, str)))
    return ""

def get_transcript(video_url, video_id):
    headers = {"X-RapidAPI-Key": RAPIDAPI_KEY, "X-RapidAPI-Host": ""}
    for api in TRANSCRIPT_APIS:
        headers["X-RapidAPI-Host"] = api["host"]
        try:
            params = {}
            for k, v in api["params"].items():
                if v == "{FULL_URL}": params[k] = video_url
                elif v == "{VID}": params[k] = video_id
                else: params[k] = v

            r = requests.get(api["url"], headers=headers, params=params, timeout=30)
            if r.status_code == 200:
                text = _extract_text(r.json()).strip()
                if len(text) > 100: return text
        except Exception:
            continue
    return "Error: all transcript APIs failed for this video."

def _chat_with_retry(messages, temperature=0.3):
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model="qwen/qwen-2.5-72b-instruct",
                messages=messages,
                temperature=temperature,
            )
            return resp.choices[0].message.content
        except Exception as e:
            msg = str(e).lower()
            if ("429" in msg or "rate" in msg or "overloaded" in msg) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            return f"Error: {e}"
    return "Error: rate limit exceeded."

def summarize_text(text, category):
    system_prompt = get_system_prompt(category)
    # We pass up to 40,000 tokens to ensure we don't cut off long interviews
    return _chat_with_retry([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Analyze the following transcript in exhaustive detail:\n\n{text[:40000]}"},
    ], temperature=0.4) # Slightly higher temp for more expansive reasoning

def generate_pdf(summaries_dict):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    for (title, channel), content in summaries_dict.items():
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 16)
        safe_title = title.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 10, safe_title)

        pdf.set_font("Helvetica", "I", 12)
        safe_channel = channel.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 8, f"Channel / Interviewer: {safe_channel}")
        pdf.ln(5)

        pdf.set_font("Helvetica", "", 11)
        safe_content = content.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, safe_content)
        
    return bytes(pdf.output())

# --- MAIN APP UI ---
category = st.selectbox("Select Analysis Category:", ["Geopolitical Events", "Macroeconomic Analysis"], 
                        index=0 if st.session_state.category == "Geopolitical Events" else 1)
st.session_state.category = category

urls_input = st.text_area("Paste your list of YouTube URLs here (one per line):", height=150)

if st.button("Generate Deep Dive Report"):
    if not urls_input:
        st.error("Please provide URLs.")
    else:
        urls = [url.strip() for url in urls_input.split('\n') if url.strip()]
        summaries = {}
        transcripts = {}
        
        with st.status("Processing videos...", expanded=True) as status:
            for url in urls:
                vid_id = get_video_id(url)
                if not vid_id:
                    st.write(f"❌ Invalid URL: {url}")
                    continue
                    
                st.write(f"📥 Fetching metadata and transcript for {vid_id}...")
                title, channel = get_video_metadata(url)
                transcript = get_transcript(url, vid_id)
                
                if transcript.startswith("Error"):
                    st.write(f"❌ {transcript} for {vid_id}")
                    continue
                    
                st.write(f"🧠 Qwen 72B is performing deep logical deconstruction for '{title}'...")
                summary = summarize_text(transcript, category)
                
                summaries[(title, channel)] = summary
                transcripts[f"{title} ({channel})"] = transcript
                
                time.sleep(1.5)
                
            status.update(label="Processing complete!", state="complete", expanded=False)

        # SAVE TO SESSION STATE (This is the magic fix for disappearing content)
        st.session_state.summaries = summaries
        st.session_state.transcripts = transcripts

# --- PERSISTENT DISPLAY & DOWNLOAD (Fixes the missing PDF bug) ---
if st.session_state.summaries:
    st.divider()
    st.subheader("📄 Download Your Report")
    pdf_bytes = generate_pdf(st.session_state.summaries)
    st.download_button(
        label="⬇️ Download Combined PDF Report",
        data=pdf_bytes,
        file_name=f"{st.session_state.category.replace(' ', '_')}_Deep_Dive.pdf",
        mime="application/pdf",
        use_container_width=True
    )
    
    st.subheader("📊 Detailed Analysis")
    for (title, channel), content in st.session_state.summaries.items():
        st.markdown(f"### {title}")
        st.caption(f"Channel: {channel}")
        st.markdown(content)
        st.divider()

# --- INTERACTIVE CHAT FEATURE (Fixes the lost context bug) ---
if st.session_state.summaries:
    st.header("💬 Ask Deeper Questions")
    st.caption("Ask clarifying questions. The AI retains the full transcripts and summaries.")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about a specific video's logic..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking deeply..."):
                context = "Here are the full transcripts and deep analyses you have processed:\n\n"
                for vid_title, transcript in st.session_state.transcripts.items():
                    context += f"--- {vid_title} ---\n{transcript[:6000]}...\n\n"
                
                response = _chat_with_retry([
                    {"role": "system", "content": f"You are an expert analyst. Use the provided transcripts to answer the user's questions with extreme depth and detail, focusing on the speaker's underlying logic. Category: {st.session_state.category}. Do not hallucinate."},
                    {"role": "user", "content": f"{context}\n\nUser Question: {prompt}"},
                ], temperature=0.4)
                st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
