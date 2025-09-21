# 🎙️ RAG Paper Chat & Dynamic Podcast Generator

A Streamlit application that uses Retrieval-Augmented Generation (RAG) to chat about research papers and convert them into engaging **15-minute dynamic podcast conversations** with proper content analysis and structure.

## ✨ Features

- **📄 PDF Document Processing**: Load and process research papers using advanced text chunking
- **💬 RAG-Powered Chat**: Interactive conversations about paper content with source citations
- **🎙️ Dynamic Podcast Generation**: Create structured 15-minute podcasts based on actual paper content analysis
- **🔍 Content Analysis**: Extract key concepts, sections, results, and implications from papers
- **📋 Smart Outlines**: Generate detailed podcast outlines with timing and structure
- **🔊 Text-to-Speech**: Generate audio files from podcast scripts
- **📊 Analytics Dashboard**: Track chat history and generate insights
- **🎯 Multiple Styles**: Educational, conversational, storytelling, and professional podcast styles



## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project files**
   ```bash
   # If you have the files locally, navigate to the project directory
   cd podcastGen
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On macOS/Linux
   source venv/bin/activate
   
   # On Windows
   venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Optional: Get a free HuggingFace API token**
   - Visit [huggingface.co](https://huggingface.co)
   - Create a free account
   - Go to Settings → Access Tokens
   - Create a new token
   - Copy the token for use in the app

### Running the Application

1. **Start the Streamlit app**
   ```bash
   streamlit run main_app.py
   ```

2. **Open your browser**
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't open automatically, manually navigate to the URL

## 📖 Step-by-Step Usage Guide

### Step 1: Document Processing
1. **Use existing PDF**
   - The app will automatically detect `RAGPaper.pdf` if it exists

2. **Process the document**
   - Click "Process RAGPaper.pdf" 
   - Wait for the processing to complete (this may take a few minutes)
   - The system will analyze the content for podcast generation
   - You'll see a success message when complete

### Step 2: Chat Interface
1. **Start chatting**
   - Navigate to the "Chat Interface" tab
   - Ask questions about the paper content
   - Get RAG-powered responses with source citations

2. **Explore the content**
   - Ask about specific concepts, methodologies, or findings
   - View source documents for each response
   - Track your conversation history
   - The system learns from your questions to improve podcast generation

### Step 3: Dynamic Podcast Generation
1. **Configure podcast settings**
   - Choose podcast style (educational, conversational, storytelling, professional)
   - Select target duration (10, 15, 20, or 25 minutes - default: 15 minutes)
   - Enable detailed outline view
   - Include content analysis

2. **Generate podcast outline**
   - Click "Generate Dynamic Podcast Outline"
   - Review the detailed section breakdown
   - See timing allocation for each section
   - Check word count estimates

3. **Generate full script**
   - Click "Generate Full Script"
   - Review the complete podcast script
   - Make any manual edits if needed

4. **Convert to audio**
   - Click "Convert to Audio"
   - Wait for text-to-speech processing
   - Play the generated audio
   - Download the MP3 file, script, and outline

### Step 4: Content Analysis
1. **View paper analysis**
   - Check total content length and key concepts found
   - Explore paper sections and extracted results
   - Review implications and applications
   - See chat insights and common questions

### Step 5: Analytics
1. **View chat analytics**
   - Check total questions asked
   - See average sources per answer
   - Track total words generated

2. **Export data**
   - Download chat history as JSON
   - Export analytics data
   - Save podcast scripts and outlines

## 🎙️ Dynamic Podcast Features

### Smart Content Analysis
- **Automatic Section Detection**: Identifies introduction, methodology, results, discussion, and conclusion
- **Key Concept Extraction**: Finds and defines important terms and concepts
- **Result Identification**: Extracts key findings and outcomes
- **Implication Analysis**: Identifies applications and future directions
- **Chat Learning**: Incorporates insights from your conversations

### Structured 15-Minute Podcasts
- **Proper Timing**: Each section is allocated appropriate time (e.g., 1 min intro, 4 min main content, 3 min insights, etc.)
- **Natural Flow**: Smooth transitions between sections
- **Engaging Content**: Conversational tone with real-world examples
- **Comprehensive Coverage**: Covers all major aspects of the paper
- **Audience Adaptation**: Adjusts complexity based on target audience

### Multiple Podcast Styles
- **Educational**: Clear explanations with step-by-step breakdowns
- **Conversational**: Casual, friendly tone with personal anecdotes
- **Storytelling**: Narrative approach with engaging hooks and conclusions
- **Professional**: Business-focused with emphasis on applications and impact

## 🛠️ Technical Details

### Architecture
- **Frontend**: Streamlit web interface
- **RAG System**: LangChain + HuggingFace embeddings + Chroma vector store
- **LLM**: HuggingFace Hub models (free tier)
- **Text-to-Speech**: Google Text-to-Speech (gTTS)
- **Document Processing**: PyPDF2 + LangChain document loaders
- **Content Analysis**: Custom NLP algorithms for concept extraction

### Key Components
- `main_app.py`: Main Streamlit application
- `rag_utils.py`: RAG processing utilities
- `dynamic_podcast_generator.py`: Advanced podcast generation with content analysis
- `requirements.txt`: Python dependencies
- `demo_dynamic_podcast.py`: Demo script showcasing the system

### Free Tools Used
- **HuggingFace**: Free LLM models and embeddings
- **gTTS**: Free text-to-speech conversion
- **Chroma**: Free vector database
- **Streamlit**: Free web app framework

## 🎯 Use Cases

### For Researchers
- Quickly understand and discuss research papers
- Generate educational content from your work
- Create professional podcast episodes about your research
- Share complex concepts in accessible formats

### For Students
- Learn complex topics through interactive chat
- Generate study materials in podcast format
- Understand research papers more easily
- Create presentations from paper content

### For Content Creators
- Convert research into engaging audio content
- Generate podcast scripts automatically
- Create educational content from academic papers
- Produce structured content with proper timing

### For Educators
- Create teaching materials from research papers
- Generate lecture content in podcast format
- Develop interactive learning experiences
- Share complex topics in digestible formats
