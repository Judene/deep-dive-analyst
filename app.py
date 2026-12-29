import streamlit as st
import os
import time
import re
import yt_dlp
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi
from fpdf import FPDF

# --- PAGE CONFIG ---
st.set_page_config(page_title="Deep Dive Analyst", layout="wide")
st.title("🧠 Deep Dive Analyst: Logic & Context Extractor")
st.caption("Powered by Qwen 2.5 via Groq")

# --- API SETUP ---
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except:
    GROQ_API_KEY = st.sidebar.text_input("Enter your Groq API Key:", type="password")

if not GROQ_API_KEY:
    st.warning("Please enter your Groq API key in the sidebar to begin.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# --- ADVANCED PROMPT ENGINEERING ---
def get_system_prompt(category):
    # STRICT ANTI-HALLUCINATION RULE FOR BOTH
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
    """Fetches the actual YouTube Title and Channel Name"""
    try:
        ydl_opts = {'quiet': True, 'no_warnings': True, 'skip_download': True}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get('title', 'Unknown Title')
            channel = info.get('channel', 'Unknown Channel')
            return title, channel
    except Exception as e:
        return "Title Unavailable", "Channel Unavailable"

def get_transcript(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    
    # Attempt 1: youtube-transcript-api
    for attempt in range(3):
        try:
            fetched = YouTubeTranscriptApi().fetch(video_id, languages=['en'])
            text = " ".join([s.text for s in fetched]).strip()
            if text:
                return text
        except Exception as e:
            if "429" in str(e) or "Too Many" in str(e):
                time.sleep(20 * (attempt + 1)) # Wait longer if blocked
                continue
            break

    # Attempt 2: yt-dlp fallback
    for attempt in range(3):
        try:
            ydl_opts = {
                'skip_download': True, 'writesubtitles': True, 'writeautomaticsub': True,
                'subtitleslangs': ['en', 'en-US'], 'subtitlesformat': 'vtt',
                'outtmpl': '%(id)s.%(ext)s', 'quiet': True, 'no_warnings': True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
            req_subs = info.get('requested_subtitles') or {}
            vtt_path = next((d['filepath'] for d in req_subs.values() if d.get('filepath')), None)
            if vtt_path and os.path.exists(vtt_path):
                with open(vtt_path, 'r', encoding='utf-8', errors='ignore') as f:
                    raw = f.read()
                lines = []
                for line in raw.splitlines():
                    line = line.strip()
                    if (not line or '-->' in line or line.upper().startswith('WEBVTT')
                        or line.startswith('Kind:') or line.startswith('Language:') or line.isdigit()):
                        continue
                    lines.append(line)
                text = " ".join(lines).strip()
                if text: return text
        except Exception as e:
            if "429" in str(e):
                time.sleep(20 * (attempt + 1))
                continue
            return f"Error fetching transcript: {e}"
            
    return "Error fetching transcript: YouTube blocked this request."

def summarize_text(text, category):
    system_prompt = get_system_prompt(category)
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze the following transcript:\n\n{text[:25000]}"} 
        ],
        model="qwen-2.5-72b",
        temperature=0.3,
    )
    return chat_completion.choices[0].message.content

def generate_pdf(summaries_dict):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    for metadata, content in summaries_dict.items():
        title = metadata['title']
        channel = metadata['channel']
        
        pdf.add_page()
        # Heading: Video Title
        pdf.set_font("Helvetica", "B", 16)
        safe_title = title.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 10, safe_title)
        
        # Subheading: Channel/Interviewer
        pdf.set_font("Helvetica", "I", 12)
        safe_channel = channel.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 8, f"Channel / Interviewer: {safe_channel}")
        pdf.ln(5)
        
        # Body: The Analysis
        pdf.set_font("Helvetica", "", 11)
        safe_content = content.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 6, safe_content)
        
    pdf_output = pdf.output(dest='S').encode('latin-1')
    return pdf_output

# --- MAIN APP UI ---
category = st.selectbox("Select Analysis Category:", ["Geopolitical Events", "Macroeconomic Analysis"])
urls_input = st.text_area("Paste your list of YouTube URLs here (one per line):", height=150)

if st.button("Generate Deep Dive Report"):
    if not urls_input or not GROQ_API_KEY:
        st.error("Please provide URLs and an API key.")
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
                transcript = get_transcript(vid_id)
                
                if transcript.startswith("Error"):
                    st.write(f"❌ {transcript} for {vid_id}")
                    continue
                    
                st.write(f"🧠 Qwen is analyzing logic and context for '{title}'...")
                summary = summarize_text(transcript, category)
                
                # Store with metadata for the PDF
                summaries[{'title': title, 'channel': channel}] = summary
                
                # Save to session state for the chat feature
                if 'transcripts' not in st.session_state:
                    st.session_state.transcripts = {}
                st.session_state.transcripts[f"{title} ({channel})"] = transcript
                
                time.sleep(15)
                
            status.update(label="Processing complete!", state="complete", expanded=False)

        if summaries:
            # Generate and offer PDF download
            pdf_bytes = generate_pdf(summaries)
            st.download_button(
                label="📄 Download Combined PDF Report",
                data=pdf_bytes,
                file_name=f"{category.replace(' ', '_')}_Report.pdf",
                mime="application/pdf"
            )
            
            # Display summaries on screen
            for metadata, content in summaries.items():
                st.markdown(f"### {metadata['title']}")
                st.caption(f"Channel: {metadata['channel']}")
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
                
                chat_response = client.chat.completions.create(
                    model="qwen-2.5-72b",
                    messages=[
                        {"role": "system", "content": f"You are an expert analyst. Use the provided transcripts to answer the user's questions deeply, focusing on the speaker's underlying logic and context. Category: {st.session_state.category}. Do not hallucinate."},
                        {"role": "user", "content": f"{context}\n\nUser Question: {prompt}"}
                    ],
                    temperature=0.4
                )
                response = chat_response.choices[0].message.content
                st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
