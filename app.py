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

# --- STATE INITIALIZATION ---
if 'summaries' not in st.session_state:
    st.session_state.summaries = {}
if 'transcripts' not in st.session_state:
    st.session_state.transcripts = {}
if 'category' not in st.session_state:
    st.session_state.category = "Geopolitical Events"

# --- RAPIDAPI TRANSCRIPT SOURCES ---
TRANSCRIPT_APIS = [
    {
        "name": "Solid API",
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

# --- THE "QWEN STUDIO" STYLE PROMPT ---
def get_system_prompt(category):
    # This prompt forces a narrative, exhaustive summary instead of brief bullets.
    base_prompt = """
    You are an expert analyst. Your goal is to provide a highly detailed, comprehensive, and narrative summary of the provided transcript. 
    CRITICAL INSTRUCTIONS:
    1. DO NOT use brief, high-level bullet points. I want a deep, exhaustive breakdown.
    2. Capture every important nuance, argument, data point, and piece of evidence the speaker mentions.
    3. Explain the 'why' and 'how' behind the speaker's logic. If they make a claim, explain the reasoning they use to get there.
    4. Maintain a narrative flow. Use detailed paragraphs and sub-sections.
    5. STRICT RULE: Base your analysis ONLY on the provided transcript. Do not hallucinate.
    """
    
    if category == "Geopolitical Events":
        return base_prompt + """
    6. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
       - Place a `$` immediately before any statement that contradicts mainstream media narratives or consensus.
       - Place a `*` immediately before any theory, claim, or perspective that is widely rejected, ignored, or considered fringe by mainstream institutions.
    7. Analyze the speaker's underlying worldview, power dynamics, and tone.
    """
    elif category == "Macroeconomic Analysis":
        return base_prompt + """
    6. MAINSTREAM DIVERGENCE MARKERS (CRITICAL):
       - Place a `$` before any contrarian trade idea or view that goes against Wall Street consensus.
       - Place a `*` before any structural market theory or economic prediction that mainstream media/institutions ignore or dismiss.
    7. Map out their investment thesis step-by-step. What is the transmission mechanism? What are the catalysts and falsification criteria?
    """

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
    if isinstance(data, str): return data
    if isinstance(data, list): return " ".join(_extract_text(x) for x in data)
    if isinstance(data, dict):
        for k in ("transcript", "text", "content", "snippet"):
            if k in data and isinstance(data[k], str): return data[k]
        return " ".join(_extract_text(v) for v in data.values() if isinstance(v, (list, dict, str)))
    return ""

def get_transcript(video_url, video_id):
    headers = {"X-RapidAPI-Key": RAPIDAPI_KEY, "X-RapidAPI-Host": ""}
    for api in TRANSCRIPT_APIS:
        headers["X-RapidAPI-Host"] = api["host"]
        try:
            params = {k: (video_url if v == "{FULL_URL}" else video_id if v == "{VID}" else v) for k, v in api["params"].items()}
            r = requests.get(api["url"], headers=headers, params=params, timeout=30)
            if r.status_code == 200:
                text = _extract_text(r.json()).strip()
                if len(text) > 100: return text
        except Exception:
            continue
    return "Error: API failed."

def _chat_with_retry(messages, temperature=0.4):
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(model="qwen/qwen-2.5-72b-instruct", messages=messages, temperature=temperature)
            return resp.choices[0].message.content
        except Exception as e:
            if ("429" in str(e).lower() or "rate" in str(e).lower()) and attempt < 3:
                time.sleep(10 * (attempt + 1)); continue
            return f"Error: {e}"
    return "Error: rate limit exceeded."

def summarize_text(text, category):
    system_prompt = get_system_prompt(category)
    return _chat_with_retry([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Analyze the following transcript in exhaustive detail:\n\n{text[:40000]}"},
    ])

def generate_pdf(summaries_dict):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    for (title, channel), content in summaries_dict.items():
        pdf.add_page()
        # Title
        pdf.set_font("Helvetica", "B", 18)
        safe_title = title.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 12, safe_title)
        # Channel
        pdf.set_font("Helvetica", "I", 12)
        safe_channel = channel.encode('latin-1', 'replace').decode('latin-1')
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 8, f"Channel: {safe_channel}")
        pdf.ln(8)
        # Body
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

# MANUAL OVERRIDE FOR FAILED TRANSCRIPTS
st.caption("💡 If the API fails for a video (due to YouTube blocking cloud servers), paste the transcript below in the format: `VideoID | Transcript Text`")
manual_override = st.text_area("Manual Transcript Override (Optional):", height=100)
manual_dict = {}
if manual_override:
    for line in manual_override.split('\n'):
        if '|' in line:
            vid, text = line.split('|', 1)
            manual_dict[vid.strip()] = text.strip()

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
                    st.write(f"❌ Invalid URL: {url}"); continue
                    
                st.write(f"📥 Fetching metadata and transcript for {vid_id}...")
                title, channel = get_video_metadata(url)
                transcript = get_transcript(url, vid_id)
                
                # CHECK MANUAL OVERRIDE IF API FAILS
                if transcript.startswith("Error") and vid_id in manual_dict:
                    st.warning(f"⚠️ API failed for {vid_id}. Using manual transcript.")
                    transcript = manual_dict[vid_id]
                
                if transcript.startswith("Error"):
                    st.write(f"❌ {transcript} for {vid_id}. (Try pasting it in the Manual Override box above)"); continue
                    
                st.write(f"🧠 Qwen 72B is generating comprehensive narrative summary for '{title}'...")
                summary = summarize_text(transcript, category)
                
                summaries[(title, channel)] = summary
                transcripts[f"{title} ({channel})"] = transcript
                time.sleep(1.5)
                
            status.update(label="Processing complete!", state="complete", expanded=False)

        st.session_state.summaries = summaries
        st.session_state.transcripts = transcripts

# --- PERSISTENT DISPLAY & DOWNLOAD ---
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

# --- INTERACTIVE CHAT FEATURE ---
if st.session_state.summaries:
    st.header("💬 Ask Deeper Questions")
    if "messages" not in st.session_state: st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]): st.markdown(message["content"])

    if prompt := st.chat_input("Ask about a specific video's logic..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking deeply..."):
                context = "Here are the full transcripts:\n\n"
                for vid_title, transcript in st.session_state.transcripts.items():
                    context += f"--- {vid_title} ---\n{transcript[:6000]}...\n\n"
                response = _chat_with_retry([
                    {"role": "system", "content": f"You are an expert analyst. Answer with extreme depth and detail. Category: {st.session_state.category}."},
                    {"role": "user", "content": f"{context}\n\nUser Question: {prompt}"},
                ])
                st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
