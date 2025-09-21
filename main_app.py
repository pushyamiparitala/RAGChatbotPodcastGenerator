import streamlit as st
import os
import tempfile
import base64
from datetime import datetime
import json

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If python-dotenv is not installed, try to load .env manually
    try:
        with open('.env', 'r') as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value
    except FileNotFoundError:
        pass

# Import our custom modules
from simple_rag_utils import SimpleRAGProcessor, extract_paper_metadata
from dynamic_podcast_generator import DynamicPodcastGenerator

# Page configuration
st.set_page_config(
    page_title="RAG Paper Chat & Podcast Generator",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'rag_processor' not in st.session_state:
    st.session_state.rag_processor = None
if 'podcast_generator' not in st.session_state:
    st.session_state.podcast_generator = DynamicPodcastGenerator()
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'paper_processed' not in st.session_state:
    st.session_state.paper_processed = False
if 'paper_metadata' not in st.session_state:
    st.session_state.paper_metadata = {}
if 'paper_analysis' not in st.session_state:
    st.session_state.paper_analysis = {}

def get_audio_download_link(file_path, link_text="Download Audio"):
    """Create a download link for the audio file"""
    with open(file_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    href = f'<a href="data:audio/mp3;base64,{b64}" download="{file_path}">{link_text}</a>'
    return href

def main():
    st.title("🎙️ RAG Paper Chat & Dynamic Podcast Generator")
    st.markdown("Transform your research papers into engaging conversations and dynamic podcasts!")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Check if token is already in environment
        env_token = os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        
        if env_token:
            st.success("✅ HuggingFace API Token found in environment!")
            api_token = env_token
        else:
            # API Token input
            api_token = st.text_input(
                "HuggingFace API Token",
                type="password",
                help="Get a free token from huggingface.co (optional but recommended)"
            )
        
        # Show token status
        if api_token:
            st.success("✅ Token configured!")
            # Set environment variable for the session
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = api_token
        else:
            st.warning("⚠️ No API token found. Basic functionality will be used.")
        
        st.markdown("---")
        st.header("📊 Status")
        
        if st.session_state.paper_processed:
            st.success("✅ Paper Processed")
            if st.session_state.paper_metadata:
                st.info(f"📄 {st.session_state.paper_metadata.get('file_name', 'Unknown')}")
                st.info(f"📑 {st.session_state.paper_metadata.get('total_pages', 0)} pages")
        else:
            st.warning("⚠️ No Paper Processed")
        
        st.markdown("---")
        st.header("🎯 Features")
        st.markdown("- 📄 PDF Document Processing")
        st.markdown("- 💬 RAG-powered Chat")
        st.markdown("- 🎙️ Dynamic Podcast Generation")
        st.markdown("- 🔊 Text-to-Speech Audio")
        st.markdown("- 📊 Chat Analytics")
        st.markdown("- 🔍 Content Analysis")
        
        st.markdown("---")
        st.header("📖 Instructions")
        st.markdown("1. **Process Paper**: Upload or use existing RAGPaper.pdf")
        st.markdown("2. **Start Chatting**: Ask questions about the paper")
        st.markdown("3. **Generate Podcast**: Create dynamic 15-min podcast")
        st.markdown("4. **Download Audio**: Get your podcast MP3 file")
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Document Processing", "💬 Chat Interface", "🎙️ Dynamic Podcast", "📊 Analytics"])
    
    with tab1:
        st.header("Document Processing")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Check if RAGPaper.pdf exists
            if os.path.exists("RAGPaper.pdf"):
                st.success("✅ RAGPaper.pdf found!")
                
                if st.button("🚀 Process RAGPaper.pdf", type="primary"):
                    with st.spinner("Processing PDF..."):
                        # Initialize RAG processor with token
                        st.session_state.rag_processor = SimpleRAGProcessor(api_token)
                        
                        # Process PDF
                        vectorstore, splits = st.session_state.rag_processor.load_pdf("RAGPaper.pdf")
                        
                        if vectorstore:
                            st.session_state.paper_processed = True
                            st.session_state.paper_metadata = extract_paper_metadata("RAGPaper.pdf")
                            
                            # Analyze paper content for podcast generation
                            paper_content = st.session_state.rag_processor.get_document_summary()
                            st.session_state.paper_analysis = st.session_state.podcast_generator.analyze_paper_content(
                                paper_content, st.session_state.chat_history
                            )
                            
                            st.success("✅ PDF processed and content analyzed!")
                            st.balloons()
                        else:
                            st.error("❌ Failed to process PDF.")
            else:
                st.warning("⚠️ RAGPaper.pdf not found. Please upload a PDF file.")
                
                uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
                if uploaded_file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    if st.button("🚀 Process Uploaded PDF", type="primary"):
                        with st.spinner("Processing uploaded PDF..."):
                            # Initialize RAG processor with token
                            st.session_state.rag_processor = SimpleRAGProcessor(api_token)
                            
                            # Process PDF
                            vectorstore, splits = st.session_state.rag_processor.load_pdf(tmp_file_path)
                            
                            if vectorstore:
                                st.session_state.paper_processed = True
                                st.session_state.paper_metadata = extract_paper_metadata(tmp_file_path)
                                
                                # Analyze paper content for podcast generation
                                paper_content = st.session_state.rag_processor.get_document_summary()
                                st.session_state.paper_analysis = st.session_state.podcast_generator.analyze_paper_content(
                                    paper_content, st.session_state.chat_history
                                )
                                
                                st.success("✅ PDF processed and content analyzed!")
                                st.balloons()
                            else:
                                st.error("❌ Failed to process PDF.")
                    
                    # Clean up temporary file
                    os.unlink(tmp_file_path)
        
        with col2:
            if st.session_state.paper_metadata:
                st.subheader("📋 Document Info")
                metadata = st.session_state.paper_metadata
                
                st.metric("Pages", metadata.get('total_pages', 0))
                st.metric("File Size", f"{metadata.get('file_size', 0) / 1024:.1f} KB")
                
                with st.expander("📄 Preview"):
                    st.text(metadata.get('first_page_preview', 'No preview available'))
    
    with tab2:
        st.header("Chat Interface")
        
        if not st.session_state.paper_processed:
            st.info("ℹ️ Please process a PDF document first to enable RAG-powered chat.")
            
            # Demo chat interface
            st.subheader("Demo Chat")
            user_question = st.text_input("Ask a question about RAG:")
            if user_question:
                st.info("💡 This is a demo response. Process a PDF to get RAG-powered answers.")
                st.write("RAG (Retrieval-Augmented Generation) is a technique that combines the power of large language models with the ability to retrieve relevant information from external knowledge sources.")
        else:
            # RAG-powered chat
            st.subheader("💬 Chat with Your Paper")
            
            # Helpful instructions
            with st.expander("💡 How to chat effectively", expanded=False):
                st.markdown("""
                **Tips for better conversations:**
                - Ask specific questions about concepts, methods, or findings
                - Request explanations in simple terms
                - Ask for examples or applications
                - Request comparisons between different approaches
                - Ask about implications or future directions
                
                **Example questions:**
                - "What is RAG and how does it work?"
                - "Can you explain this in simple terms?"
                - "What are the main benefits of this approach?"
                - "How does this compare to other methods?"
                - "What are the practical applications?"
                """)
            
            # Chat input
            user_question = st.text_input("Ask a question about the paper:", placeholder="What is RAG and how does it work?")
            
            if user_question:
                with st.spinner("🤔 Thinking..."):
                    try:
                        response = st.session_state.rag_processor.query(user_question)
                        
                        if response:
                            # Display response in ChatGPT-like format
                            st.markdown("---")
                            
                            # User question
                            st.markdown(f"**👤 You:** {user_question}")
                            
                            # AI response
                            st.markdown("**🤖 AI Assistant:**")
                            st.markdown(response["answer"])
                            
                            # Source documents in a collapsible section
                            if response.get("source_documents"):
                                with st.expander("📚 View Sources", expanded=False):
                                    st.markdown("**Sources from the paper:**")
                                    for i, doc in enumerate(response["source_documents"]):
                                        st.markdown(f"**Source {i+1}:**")
                                        st.markdown(f"*{doc.page_content[:300]}...*")
                                        st.markdown("---")
                            
                            st.markdown("---")
                            
                            # Add to chat history
                            st.session_state.chat_history.append({
                                "question": user_question,
                                "answer": response["answer"],
                                "timestamp": datetime.now().isoformat(),
                                "sources": len(response.get("source_documents", []))
                            })
                            
                            # Update paper analysis with new chat insights
                            if st.session_state.paper_analysis:
                                paper_content = st.session_state.rag_processor.get_document_summary()
                                st.session_state.paper_analysis = st.session_state.podcast_generator.analyze_paper_content(
                                    paper_content, st.session_state.chat_history
                                )
                            
                        else:
                            st.error("❌ Failed to generate response.")
                            
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
                        st.info("💡 Here's a general response about RAG:")
                        st.write("RAG (Retrieval-Augmented Generation) enhances language models by allowing them to retrieve relevant information from external sources, making responses more accurate and up-to-date.")
            
            # Chat history
            if st.session_state.chat_history:
                st.subheader("💭 Recent Conversations")
                
                # Display recent chats in conversation format
                for i, chat in enumerate(reversed(st.session_state.chat_history[-5:])):
                    with st.expander(f"💬 {chat['question'][:60]}...", expanded=False):
                        st.markdown(f"**👤 You:** {chat['question']}")
                        st.markdown(f"**🤖 AI Assistant:** {chat['answer']}")
                        
                        # Metadata
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.caption(f"📅 {chat['timestamp'][:19]}")
                        with col2:
                            if chat.get('sources'):
                                st.caption(f"📚 {chat['sources']} sources")
    
    with tab3:
        st.header("Dynamic Podcast Generator")
        
        if not st.session_state.paper_processed:
            st.info("ℹ️ Please process a PDF document first to generate dynamic podcast content.")
        else:
            st.subheader("Create Your Dynamic 15-Minute Podcast")
            
            # Podcast generation options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                podcast_style = st.selectbox(
                    "Podcast Style",
                    ["educational", "storytelling", "professional", "conversational"],
                    help="Choose the style for your podcast"
                )
            
            with col2:
                target_duration = st.slider(
                    "Target Duration (minutes)",
                    5, 30, 15,
                    help="Set the target duration for your podcast"
                )
            
            with col3:
                # Voice selection for podcast generation
                podcast_voice_options = {
                    "en-us": "🇺🇸 American (US)",
                    "en-uk": "🇬🇧 British (UK)",
                    "en-au": "🇦🇺 Australian",
                    "en-in": "🇮🇳 Indian English",
                    "en-ca": "🇨🇦 Canadian",
                    "en-ie": "🇮🇪 Irish",
                    "en-za": "🇿🇦 South African",
                    "en-gh": "🇬🇭 Ghanaian",
                    "en-ng": "🇳🇬 Nigerian",
                    "en-ph": "🇵🇭 Philippine",
                    "en-nz": "🇳🇿 New Zealand",
                    "en-tz": "🇹🇿 Tanzanian",
                    "en": "🌍 International English"
                }
                
                podcast_voice = st.selectbox(
                    "Podcast Voice",
                    list(podcast_voice_options.keys()),
                    index=0,  # Default to en-us (more energetic)
                    format_func=lambda x: podcast_voice_options[x],
                    help="🇺🇸 American English is typically the most energetic and engaging for podcasts"
                )
 
                # Force Google TTS only (no local models or other providers)
                st.caption("Using Google Text-to-Speech (gTTS). Other providers are disabled.")
                provider = "google"
                eleven_voice_id = None
                piper_voice_path = None
            
            show_outline = st.checkbox("Show detailed outline", value=True)
            
            # Automatically generate outline, script, and audio when settings change
            settings = {
                "style": podcast_style,
                "duration": int(target_duration),
                "voice": podcast_voice,
            }
            should_regenerate = (
                "last_podcast_settings" not in st.session_state
                or st.session_state.last_podcast_settings != settings
            )

            if should_regenerate:
                with st.spinner("🎬 Creating outline, writing script, and generating audio..."):
                    try:
                        outline = st.session_state.podcast_generator.create_podcast_outline(
                            st.session_state.paper_analysis,
                            style=podcast_style,
                            target_duration=target_duration,
                        )

                        if outline:
                            # Store outline
                            st.session_state.current_outline = outline

                            # Generate script
                            script = st.session_state.podcast_generator.generate_full_script(outline)
                            st.session_state.current_script = script

                            # Clean up old audio if present
                            old_audio = st.session_state.get("current_audio_file")
                            if old_audio and os.path.exists(old_audio):
                                try:
                                    os.remove(old_audio)
                                except Exception:
                                    pass

                            # Generate audio
                            audio_file = st.session_state.podcast_generator.text_to_speech(
                                script,
                                voice=podcast_voice,
                                provider=provider,
                                eleven_voice_id=eleven_voice_id,
                                piper_voice_path=piper_voice_path,
                            )
                            if audio_file and os.path.exists(audio_file):
                                st.session_state.current_audio_file = audio_file
                                st.session_state.last_podcast_settings = settings
                                st.success("✅ Podcast generated!")
                            else:
                                st.session_state.current_audio_file = None
                                st.error("❌ Failed to generate audio. Please try a different voice or check your internet connection.")

                    except Exception as e:
                        st.error(f"Error generating podcast: {str(e)}")

            # Display generated results
            outline = st.session_state.get("current_outline")
            script = st.session_state.get("current_script")
            audio_file = st.session_state.get("current_audio_file")

            if outline and show_outline:
                st.subheader("📋 Podcast Outline")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Title", outline.get("title", "RAG Technology Deep Dive"))
                with col2:
                    st.metric("Duration", f"{outline.get('target_duration', 15)} minutes")
                with col3:
                    st.metric("Sections", len(outline.get("sections", [])))

                st.markdown("### 📝 Section Breakdown")
                for i, section in enumerate(outline.get("sections", [])):
                    with st.expander(
                        f"Section {i+1}: {section['type'].replace('_', ' ').title()} ({section['duration_minutes']} min)",
                        expanded=True,
                    ):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown("**Content:**")
                            st.write(section["content"])
                        with col2:
                            st.markdown("**Details:**")
                            st.metric("Words", section.get("word_count", 0))
                            if section.get("transitions"):
                                st.markdown("**Transitions:**")
                                for transition in section["transitions"]:
                                    st.caption(f"• {transition}")

            if audio_file:
                st.subheader("🔊 Audio Podcast")
                st.audio(audio_file)

                # Download options
                st.subheader("📥 Download Options")
                download_col1, download_col2, download_col3 = st.columns(3)

                with download_col1:
                    st.markdown(get_audio_download_link(audio_file, "📥 Download MP3"), unsafe_allow_html=True)
                with download_col2:
                    if script:
                        script_filename = f"dynamic_podcast_script_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                        st.download_button(
                            label="📄 Download Script",
                            data=script,
                            file_name=script_filename,
                            mime="text/plain",
                        )
                with download_col3:
                    if outline:
                        outline_json = json.dumps(outline, indent=2)
                        outline_filename = f"podcast_outline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                        st.download_button(
                            label="📋 Download Outline",
                            data=outline_json,
                            file_name=outline_filename,
                            mime="application/json",
                        )

            # Metadata (if available)
            if outline and script and audio_file:
                metadata = st.session_state.podcast_generator.create_podcast_metadata(outline, script, audio_file)
                with st.expander("📊 Podcast Metadata"):
                    st.json(metadata)


if __name__ == "__main__":
    main() 