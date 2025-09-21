import os
import tempfile
from typing import List, Tuple, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import logging
import re
import requests
import hashlib
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleRAGProcessor:
    """RAG processor that uses Hugging Face Inference API for LLM answers if available"""
    
    def __init__(self, api_token: Optional[str] = None):
        raw = api_token or os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        self.api_token = self._sanitize_hf_token(raw)
        self.vectorstore = None
        self.cache_base_dir = os.path.abspath("./chroma_db")

    def _sanitize_hf_token(self, token: Optional[str]) -> Optional[str]:
        """Trim quotes/commas and extract a valid-looking hf_ token if present."""
        try:
            if not token:
                return None
            t = str(token).strip()
            # Remove surrounding quotes
            if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
                t = t[1:-1].strip()
            # Drop trailing commas/spaces
            t = t.rstrip(',; ').strip()
            # If extra characters exist, extract the first hf_XXXX run
            m = re.search(r"hf_[A-Za-z0-9]{10,}", t)
            if m:
                t = m.group(0)
            # Basic validity check
            if t.startswith("hf_") and len(t) >= 20:
                return t
            return None
        except Exception:
            return None
    
    def _compute_cache_dir(self, pdf_path: str) -> str:
        """Compute a stable cache directory name based on the PDF contents."""
        try:
            with open(pdf_path, "rb") as f:
                data = f.read()
            digest = hashlib.sha1(data).hexdigest()[:12]
            return os.path.join(self.cache_base_dir, f"pdf_{digest}")
        except Exception:
            # Fallback to filename-based cache
            safe_name = os.path.basename(pdf_path).replace(" ", "_")
            return os.path.join(self.cache_base_dir, f"pdf_{safe_name}")
    
    def _write_meta(self, cache_dir: str, pdf_path: str) -> None:
        try:
            meta = {
                "pdf_path": os.path.abspath(pdf_path),
                "size": os.path.getsize(pdf_path),
                "mtime": os.path.getmtime(pdf_path),
            }
            os.makedirs(cache_dir, exist_ok=True)
            with open(os.path.join(cache_dir, "meta.json"), "w") as f:
                json.dump(meta, f)
        except Exception:
            pass
    
    def _has_cached_index(self, cache_dir: str) -> bool:
        # Chroma creates several files in the persist directory; use existence as signal
        return os.path.isdir(cache_dir) and len(os.listdir(cache_dir)) > 0
    
    def load_pdf(self, pdf_path: str) -> Tuple[Optional[Chroma], Optional[List]]:
        """Load and process PDF document"""
        try:
            logger.info(f"Loading PDF from: {pdf_path}")
            
            cache_dir = self._compute_cache_dir(pdf_path)
            os.makedirs(self.cache_base_dir, exist_ok=True)
            
            # Create embeddings (needed for both load and build)
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            
            # If cached index exists, load it directly
            if self._has_cached_index(cache_dir):
                logger.info(f"Loading cached vector store from: {cache_dir}")
                vectorstore = Chroma(
                    embedding_function=embeddings,
                    persist_directory=cache_dir
                )
                self.vectorstore = vectorstore
                return vectorstore, None

            # Load PDF
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from PDF")
            
            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            splits = text_splitter.split_documents(documents)
            logger.info(f"Created {len(splits)} text chunks")
            
            # Create vector store
            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                persist_directory=cache_dir
            )
            self._write_meta(cache_dir, pdf_path)
            
            self.vectorstore = vectorstore
            return vectorstore, splits
            
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            return None, None

    def _generate_hf_response(self, question: str, docs: List) -> Optional[str]:
        """Generate a conversational response using Hugging Face Inference API.
        The prompt explicitly asks for a short, paraphrased answer that avoids quoting
        the paper verbatim and explains in simple words."""
        try:
            if not self.api_token:
                return None
            # Basic token format validation to avoid 401 due to malformed values
            if not isinstance(self.api_token, str) or not self.api_token.startswith("hf_") or len(self.api_token) < 20:
                logger.error("Hugging Face API token appears invalid or misformatted. It should start with 'hf_' with no quotes or spaces.")
                return None
            # Build and clean a compact context from the top-k docs
            raw_context = "\n\n".join([doc.page_content for doc in docs])
            context = self._clean_text_for_prompt(raw_context)
            # Instruct the model to paraphrase and avoid verbatim copying
            prompt = (
                "You are an expert tutor. Using ONLY the context below, answer the user's question in your own words. "
                "Paraphrase the ideas; do not copy sentences from the context. Prefer short, simple sentences. "
                "Start with a one-sentence answer, then add 2-3 short supporting sentences. "
                "If the context does not contain the answer, say 'I couldn't find that in the paper.'\n\n"
                f"Context:\n{context}\n\nQuestion: {question}\n\nConcise, paraphrased answer:"
            )
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            # Allow overriding the HF model via env var; try a list of public options
            preferred = os.getenv("HUGGINGFACE_INFER_MODEL")
            model_candidates = [
                m for m in [
                    preferred,
                    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",   # public, lightweight
                    "tiiuae/falcon-7b-instruct",             # may require access
                    "google/gemma-2-2b-it",                  # may require access
                ] if m
            ]

            payload = {"inputs": prompt, "parameters": {"max_new_tokens": 160, "temperature": 0.6}}

            for model in model_candidates:
                url = f"https://api-inference.huggingface.co/models/{model}"
                try:
                    response = requests.post(url, headers=headers, json=payload, timeout=60)
                except Exception as e:
                    logger.error(f"Hugging Face API request failed for {model}: {e}")
                    continue

                if response.status_code == 200:
                    result = response.json()
                    if isinstance(result, list) and len(result) > 0 and 'generated_text' in result[0]:
                        text = result[0]['generated_text']
                        ans = self._postprocess_hf_output(prompt, text)
                        ans = self._clean_text_for_prompt(ans)
                        # If output is too similar to context (likely copied), fall back to local summarizer
                        if self._too_similar(ans, context):
                            return self._generate_smart_response(question, docs)
                        return ans
                    elif isinstance(result, dict) and 'generated_text' in result:
                        ans = self._postprocess_hf_output(prompt, result['generated_text'])
                        ans = self._clean_text_for_prompt(ans)
                        if self._too_similar(ans, context):
                            return self._generate_smart_response(question, docs)
                        return ans
                    elif isinstance(result, list) and len(result) > 0 and 'generated_text' in result[-1]:
                        ans = self._postprocess_hf_output(prompt, result[-1]['generated_text'])
                        ans = self._clean_text_for_prompt(ans)
                        if self._too_similar(ans, context):
                            return self._generate_smart_response(question, docs)
                        return ans
                    elif isinstance(result, list) and len(result) > 0 and 'generated_text' in result[0].get('generated_text', {}):
                        ans = self._postprocess_hf_output(prompt, result[0]['generated_text']['generated_text'])
                        ans = self._clean_text_for_prompt(ans)
                        if self._too_similar(ans, context):
                            return self._generate_smart_response(question, docs)
                        return ans
                    elif isinstance(result, list) and len(result) > 0 and 'text' in result[0]:
                        ans = self._postprocess_hf_output(prompt, result[0]['text'])
                        ans = self._clean_text_for_prompt(ans)
                        if self._too_similar(ans, context):
                            return self._generate_smart_response(question, docs)
                        return ans
                else:
                    return str(result)

                # On 401/403/404, try next candidate; log concise hint
                if response.status_code in (401, 403):
                    logger.error("Hugging Face API error: %s Unauthorized/Forbidden for model %s. Check token or model access.", response.status_code, model)
                    continue
                if response.status_code == 404:
                    logger.error("Hugging Face API error: 404 Not Found for model %s. Verify model name or choose a public model.", model)
                    continue
                # Other errors: log and try next
                logger.error("Hugging Face API error for %s: %s %s", model, response.status_code, response.text[:200])
                continue
            return None
        except Exception as e:
            logger.error(f"Hugging Face API exception: {str(e)}")
            return None

    def _postprocess_hf_output(self, prompt: str, text: str) -> str:
        """Clean HF output by removing echoed prompt and trimming to the answer."""
        try:
            t = text or ""
            # Remove the prompt if it's echoed
            if prompt and t.startswith(prompt):
                t = t[len(prompt):]
            # Prefer content after our cue
            marker = "Concise, paraphrased answer:"
            if marker in t:
                t = t.split(marker, 1)[-1]
            return t.strip()
        except Exception:
            return (text or "").strip()

    def _clean_text_for_prompt(self, text: str) -> str:
        """Remove URLs, repo paths, bracketed citations, and collapse whitespace."""
        try:
            t = text or ""
            # Remove URLs
            t = re.sub(r"https?://\S+", "", t)
            # Remove repo-like paths (e.g., blob/master/examples/...)
            t = re.sub(r"\bblob/master/\S+", "", t)
            t = re.sub(r"\b(?:[\w.-]+/){2,}[\w.-]+", "", t)
            # Remove bracketed citations [1], [A], etc.
            t = re.sub(r"\[(?:\d+|[A-Za-z])\]", "", t)
            # Remove stray number sequences like "2 3 17"
            t = re.sub(r"(?<=\s)(?:\d{1,3}\s+){2,}\d{1,3}(?=\s|[\.,;!?])", "", t)
            # Collapse whitespace
            t = re.sub(r"\s+", " ", t).strip()
            return t
        except Exception:
            return (text or "").strip()

    def _too_similar(self, output: str, context: str) -> bool:
        """Return True if output likely copies long sequences from context."""
        try:
            out_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", output)
            if len(out_tokens) < 12:
                return False
            # Check for any exact 8-word window from output appearing in context
            ctx_lower = context.lower()
            for i in range(len(out_tokens) - 7):
                window = " ".join(out_tokens[i:i+8]).lower()
                if window and window in ctx_lower:
                    return True
            return False
        except Exception:
            return False
    
    def _generate_smart_response(self, question: str, docs: List) -> str:
        """Generate a short response using ONLY retrieved paper text (no external LLM).
        Selects relevant sentences from the paper and lightly rewrites them into
        a clear 2–4 sentence answer. If nothing relevant is found, explicitly say so."""
        try:
            # Merge the top-k docs into one text blob for heuristic analysis
            blob = "\n".join([d.page_content for d in docs]) if docs else ""
            if not blob.strip():
                return "I couldn't find that in the paper."

            # Normalize whitespace and strip links/citations
            blob = re.sub(r"https?://\S+", "", blob)
            blob = re.sub(r"\[(?:\d+|\w+)\]", "", blob)  # remove simple [1] style refs
            blob = re.sub(r"\bblob/master/\S+", "", blob)
            blob = re.sub(r"\b(?:[\w.-]+/){2,}[\w.-]+", "", blob)
            blob = re.sub(r"(?<=\s)(?:\d{1,3}\s+){2,}\d{1,3}(?=\s|[\.,;!?])", "", blob)
            blob = re.sub(r"\s+", " ", blob).strip()

            # Split into candidate sentences
            sentences = [s.strip() for s in re.split(r"(?<=[\.!?])\s+", blob) if len(s.strip().split()) >= 6]
            if not sentences:
                return "I couldn't find that in the paper."

            # Build keyword set from the question (simple, stopword‑light)
            q = question.lower()
            base_stops = {"the","a","an","is","are","was","were","be","to","of","and","or","for","in","on","with","by","about","from","that","this","these","those","can","how","what","why","when","which","does","do","it","as","at","if"}
            q_words = {w for w in re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", q) if w not in base_stops}

            # Score sentences by keyword overlap and presence of explanatory cues
            def score(sent: str) -> float:
                s = sent.lower()
                tokens = set(re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", s))
                overlap = len(q_words & tokens)
                cues = sum(1 for k in ["means", "refers to", "involves", "works", "results", "reduces", "increases", "evidence", "shows", "indicates"] if k in s)
                return overlap * 2 + cues

            ranked = sorted(sentences, key=score, reverse=True)

            # Select up to 3 diverse sentences (avoid near-duplicates)
            chosen: List[str] = []
            def jaccard(a: str, b: str) -> float:
                ta = set(re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", a.lower()))
                tb = set(re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", b.lower()))
                if not ta or not tb:
                    return 0.0
                return len(ta & tb) / max(1, len(ta | tb))

            for s in ranked:
                if all(jaccard(s, c) < 0.5 for c in chosen):
                    chosen.append(s)
                if len(chosen) >= 3:
                    break

            if not chosen:
                return "I couldn't find that in the paper."

            # Light rewrite to avoid first‑person and tighten phrasing
            def rewrite(s: str) -> str:
                s = re.sub(r"\b[Tt]his work\b", "The paper", s)
                s = re.sub(r"\b[Tt]his paper\b", "The paper", s)
                s = re.sub(r"\bW[eE]\b", "the authors", s)
                s = re.sub(r"\b[Oo]ur\b", "the authors'", s)
                s = re.sub(r"\(.*?\)", "", s)  # drop parenthetical asides/acronyms
                s = re.sub(r"\s+", " ", s).strip()
                return s

            rewritten = [rewrite(s) for s in chosen]
            # Compose short answer: first sentence is the conclusion‑like one, then support
            answer = rewritten[:3]
            # Keep it concise
            return (" ".join(answer)).strip()

        except Exception as e:
            logger.error(f"Error generating smart response: {str(e)}")
            return (
                "I found relevant information in the paper but had trouble formatting it. "
                "Please try rephrasing your question."
            )

    def query(self, question: str) -> Optional[dict]:
        """Query the RAG system using document similarity and LLM for response generation"""
        try:
            if not self.vectorstore:
                return {
                    "answer": "No document has been processed yet. Please upload and process a PDF first.",
                    "source_documents": []
                }
            
            # Get relevant documents (a few more for better coverage)
            try:
                # Prefer diverse results if available
                if hasattr(self.vectorstore, "max_marginal_relevance_search"):
                    docs = self.vectorstore.max_marginal_relevance_search(question, k=5, fetch_k=10)
                else:
                    docs = self.vectorstore.similarity_search(question, k=5)
            except Exception:
                docs = self.vectorstore.similarity_search(question, k=5)
            
            if docs:
                # If Hugging Face API key is available, use it
                if self.api_token:
                    answer = self._generate_hf_response(question, docs)
                    if not answer:
                        answer = self._generate_smart_response(question, docs)
                else:
                    answer = self._generate_smart_response(question, docs)
                
                return {
                    "answer": answer,
                    "source_documents": docs
                }
            else:
                return {
                    "answer": "I couldn't find relevant information in the paper for your question. Please try rephrasing your question or ask about a different topic related to the paper content.",
                    "source_documents": []
                }
            
        except Exception as e:
            logger.error(f"Error querying RAG system: {str(e)}")
            return {
                "answer": "I encountered an error while processing your question. Please try again, or you can ask me about general topics related to the paper content.",
                "source_documents": []
            }
    
    def get_document_summary(self) -> str:
        """Get a summary of the processed document"""
        try:
            if not self.vectorstore:
                return "No document processed yet."
            
            # Get a sample of documents for summary
            docs = self.vectorstore.similarity_search("", k=5)
            summary = " ".join([doc.page_content[:200] for doc in docs])
            return summary[:1000] + "..." if len(summary) > 1000 else summary
            
        except Exception as e:
            logger.error(f"Error getting document summary: {str(e)}")
            return "Error retrieving document summary."

def extract_paper_metadata(pdf_path: str) -> dict:
    """Extract basic metadata from the PDF"""
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Extract first page for metadata
        first_page = documents[0].page_content if documents else ""
        
        # Simple metadata extraction
        metadata = {
            "total_pages": len(documents),
            "first_page_preview": first_page[:500] + "..." if len(first_page) > 500 else first_page,
            "file_size": os.path.getsize(pdf_path),
            "file_name": os.path.basename(pdf_path)
        }
        
        return metadata
        
    except Exception as e:
        logger.error(f"Error extracting metadata: {str(e)}")
        return {"error": str(e)} 
