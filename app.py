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

# Point the OpenAI-compatible client at OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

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

# --- ADVANCED PROMPT ENGINEERING ---
def get_system_prompt(category):
    anti_hallucination = """
    STRICT RULE: Base your analysis ONLY on the provided transcript. 
    If the speaker does not cover a specific analytical angle (e.g., they don't mention commodities in a geopolitical video), DO NOT invent, assume, or use outside knowledge to fill the gap. 
    Simply state: 'Not addressed in this interview.' Do not hallucinate context.
    """

    if category == "Geopolitical Events":
        return f"""You are an expert geopolitical analyst and psychological profiler. Your goal is to deconstruct the speaker's thought process, logic, and underlying worldview.
        
        1. COMPREHENSIVE SUMMARY: Capture all key arguments, historical context, and conclusions. Do not omit important details.
        2. LOGICAL DECONSTRUCTION: Explicitly outline the logical steps the speaker takes. What are their core premises? How do they connect A to B?
        3. POWER DYNAMICS & LEVERAGE: Analyze how the speaker views the balance of power between the actors discussed. Who has the leverage and why?
        4. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
           - Place a `$` immediately before any statement that contradicts mainstream media narratives or consensus.
           - Place a `*` immediately before any theory, claim, or perspective that is widely rejected, ignored, or considered fringe by mainstream institutions.
        5. TONE & BIAS: Note the speaker's underlying assumptions and emotional tone.
        
        {anti_hallucination}"""
        
    elif category == "Macroeconomic Analysis":
        return f"""You are an expert macroeconomic strategist and portfolio manager. Your goal is to dissect the trader/economist's market thesis and understand exactly WHY they are making these statements.
        
        1. COMPREHENSIVE SUMMARY: Detail all mentioned asset classes (stocks, bonds, commodities, currencies), price targets, and time horizons.
        2. LOGICAL DECONSTRUCTION & TRANSMISSION MECHANISMS: Map out their investment thesis. How does Data A lead to Market Outcome B? What is the underlying economic model?
        3. CATALYSTS & TIME HORIZONS: What specific upcoming events or data releases does the speaker believe will trigger their thesis?
        4. FALSIFICATION CRITERIA: What specific data points or market actions would prove their thesis wrong? (If they don't state this, note that they omitted risk management).
        5. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
           - Place a `$` before any contrarian trade idea or view that goes against Wall Street consensus.
           - Place a `*` before any structural market theory or economic prediction that mainstream media/institutions ignore or dismiss.
        
        {anti_hallucination}"""

# --- HELPER FUNCTIONS ---
def get_video_id(url):
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", url)
    return match.group(1) if match else None

def get_video_metadata(url):
    """Uses YouTube's official oEmbed endpoint — never blocked on cloud IPs."""
    try:
        r = requests.get(f"https://www.youtube.com/oembed?url={url}&format=json", timeout=15)
        if r.status_code == 200:
            d = r.json()
            return d.get('title', 'Unknown Title'), d.get('author_name', 'Unknown Channel')
    except Exception:
        pass
    return "Title Unavailable", "Channel Unavailable"

def _extract_text(data):
    """Recursively pull transcript text from ANY JSON shape."""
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
    """Try each subscribed API in order; roll to the next on failure/empty."""
    headers = {"X-RapidAPI-Key": RAPIDAPI_KEY, "X-RapidAPI-Host": ""}
    for api in TRANSCRIPT_APIS:
        headers["X-RapidAPI-Host"] = api["host"]
        try:
            params = {}
            for k, v in api["params"].items():
                if v == "{FULL_URL}":
                    params[k] = video_url
                elif v == "{VID}":
                    params[k] = video_id
                else:
                    params[k] = v

            r = requests.get(api["url"], headers=headers, params=params, timeout=30)
            if r.status_code == 200:
                text = _extract_text(r.json()).strip()
                if len(text) > 100:
                    return text
        except Exception:
            continue
    return "Error: all transcript APIs failed for this video."

def _chat_with_retry(messages, temperature=0.3):
    """Shared retry helper so both summarizer and chat survive transient 429s."""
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
    return "Error: rate limit exceeded. Try again in a minute."

def summarize_text(text, category):
    system_prompt = get_system_prompt(category)
    return _chat_with_retry([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Analyze the following transcript:\n\n{text[:25000]}"},
    ])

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
        
    pdf_output = pdf.output(dest='S').encode('latin-1')
    return pdf_output

# --- MAIN APP UI ---
category = st.selectbox("Select Analysis Category:", ["Geopolitical Events", "Macroeconomic Analysis"])
urls_input = st.text_area("Paste your list of YouTube URLs here (one per line):", height=150)

if st.button("Generate Deep Dive Report"):
    if not urls_input or not OPENROUTER_API_KEY or not RAPIDAPI_KEY:
        st.error("Please provide URLs and API keys.")
    else:
        urls = [url.strip() for url in urls_input.split('\n') if url.strip()]
        summaries = {}
        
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
                    
                st.write(f"🧠 Qwen 72B is analyzing logic and context for '{title}'...")
                summary = summarize_text(transcript, category)
                
                summaries[(title, channel)] = summary
                
                if 'transcripts' not in st.session_state:
                    st.session_state.transcripts = {}
                st.session_state.transcripts[f"{title} ({channel})"] = transcript
                
                time.sleep(1.5)
                
            status.update(label="Processing complete!", state="complete", expanded=False)

        if summaries:
            pdf_bytes = generate_pdf(summaries)
            st.download_button(
                label="📄 Download Combined PDF Report",
                data=pdf_bytes,
                file_name=f"{category.replace(' ', '_')}_Report.pdf",
                mime="application/pdf"
            )
            
            for (title, channel), content in summaries.items():
                st.markdown(f"### {title}")
                st.caption(f"Channel: {channel}")
                st.markdown(content)
                st.divider()
            
            st.session_state.summaries = summaries
            st.session_state.category = category

# --- INTERACTIVE CHAT FEATURE ---
if 'summaries' in st.session_state and st.session_state.summaries:
    st.header("💬 Ask Deeper Questions")
    st.caption("Ask clarifying questions about the videos. The AI has access to the full transcripts.")
    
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
            with st.spinner("Thinking..."):
                context = "Here are the transcripts and summaries you have analyzed:\n\n"
                for vid_title, transcript in st.session_state.transcripts.items():
                    context += f"--- {vid_title} ---\n{transcript[:5000]}...\n\n"
                
                response = _chat_with_retry([
                    {"role": "system", "content": f"You are an expert analyst. Use the provided transcripts to answer the user's questions deeply, focusing on the speaker's underlying logic and context. Category: {st.session_state.category}. Do not hallucinate."},
                    {"role": "user", "content": f"{context}\n\nUser Question: {prompt}"},
                ], temperature=0.4)
                st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
