import os
import tempfile
from typing import List, Dict, Optional, Tuple
from gtts import gTTS
import json
from datetime import datetime
import logging
import re
from collections import defaultdict
import requests
import shutil
import subprocess

logger = logging.getLogger(__name__)

class DynamicPodcastGenerator:
    """Advanced podcast generator that creates dynamic content based on paper analysis"""
    
    def __init__(self):
        self.conversation_flows = self._load_conversation_flows()
        self.transition_phrases = self._load_transition_phrases()
        self.explanation_templates = self._load_explanation_templates()
        self._gtts_supported = {
            # Common English variants supported by gTTS
            "en", "en-us", "en-uk", "en-au", "en-in", "en-gh", "en-ng", "en-za",
            "en-ie", "en-ca", "en-ph", "en-nz", "en-tz"
        }
        # Optional ElevenLabs
        self.eleven_api_key = os.getenv("ELEVENLABS_API_KEY")
        self.eleven_voice_map = {
            "en-us": os.getenv("ELEVENLABS_VOICE_ID_EN_US"),
            "en-uk": os.getenv("ELEVENLABS_VOICE_ID_EN_UK"),
            "en-in": os.getenv("ELEVENLABS_VOICE_ID_EN_IN"),
        }
        # Optional Azure Speech
        self.azure_key = os.getenv("AZURE_SPEECH_KEY")
        self.azure_region = os.getenv("AZURE_SPEECH_REGION")
        # Reasonable defaults for natural neural voices
        self.azure_voice_map = {
            "en-us": "en-US-JennyNeural",
            "en-uk": "en-GB-SoniaNeural",
            "en-in": "en-IN-NeerjaNeural",
            "en-au": "en-AU-NatashaNeural",
            "en-ca": "en-CA-ClaraNeural",
            "en-ie": "en-IE-EmilyNeural",
            "en-za": "en-ZA-LeahNeural",
            "en-nz": "en-NZ-MollyNeural",
        }
        # Optional Piper (local, free)
        self.piper_bin = shutil.which("piper")
        self.piper_voice_map = {
            "en-us": os.getenv("PIPER_VOICE_EN_US"),
            "en-uk": os.getenv("PIPER_VOICE_EN_UK"),
            "en-in": os.getenv("PIPER_VOICE_EN_IN"),
        }

    def _normalize_voice_code(self, voice: str) -> str:
        """Normalize requested voice code to a gTTS-supported language code."""
        if not voice:
            return "en"
        code = voice.lower().strip()
        # Map common synonyms
        if code == "en-gb":
            code = "en-uk"
        if code not in self._gtts_supported:
            return "en"
        return code
    
    def _load_conversation_flows(self) -> Dict[str, List[str]]:
        """Load different conversation flow patterns"""
        return {
            "storytelling": [
                "hook", "problem", "journey", "discovery", "implications", "future"
            ],
            "educational": [
                "overview", "fundamentals", "deep_dive", "examples", "applications", "summary"
            ],
            "conversational": [
                "casual_intro", "curiosity", "exploration", "insights", "discussion", "wrap_up"
            ],
            "professional": [
                "context", "analysis", "methodology", "results", "impact", "conclusion"
            ]
        }
    
    def _load_transition_phrases(self) -> Dict[str, List[str]]:
        """Load natural transition phrases"""
        return {
            "hook": [
                "Imagine for a moment...",
                "Picture this scenario...",
                "What if I told you...",
                "Let me paint you a picture...",
                "Here's something fascinating..."
            ],
            "problem": [
                "But here's the challenge...",
                "However, there's a problem...",
                "The issue we face is...",
                "This brings us to a crucial question...",
                "But wait, there's more to this story..."
            ],
            "discovery": [
                "Here's where it gets interesting...",
                "The breakthrough came when...",
                "What they discovered was...",
                "The key insight was...",
                "This is where the magic happens..."
            ],
            "examples": [
                "Let me give you a concrete example...",
                "Here's a real-world scenario...",
                "Think about it this way...",
                "To put this in perspective...",
                "Let's make this practical..."
            ],
            "implications": [
                "This means that...",
                "The implications are profound...",
                "What this tells us is...",
                "This changes everything because...",
                "The ripple effects are..."
            ],
            "future": [
                "Looking ahead...",
                "The future possibilities are...",
                "What's next is...",
                "This opens the door to...",
                "The road ahead looks..."
            ]
        }
    
    def _load_explanation_templates(self) -> Dict[str, List[str]]:
        """Load templates for explaining complex concepts"""
        return {
            "simple_analogy": [
                "Think of {concept} like {analogy}...",
                "It's similar to how {analogy}...",
                "Imagine {concept} as {analogy}...",
                "Picture {concept} like {analogy}..."
            ],
            "step_by_step": [
                "Let me break this down step by step...",
                "Here's how this works in practice...",
                "Let's walk through this process...",
                "I'll guide you through this..."
            ],
            "comparison": [
                "Unlike {old_way}, this new approach...",
                "While traditional methods {limitation}, this new method...",
                "The difference is that...",
                "What makes this special is..."
            ]
        }
    
    def analyze_paper_content(self, paper_content: str, chat_history: List[Dict]) -> Dict:
        """Analyze paper content to extract key topics and insights"""
        try:
            # Extract key sections from paper content
            sections = self._extract_paper_sections(paper_content)
            
            # Extract key concepts and definitions
            key_concepts = self._extract_key_concepts(paper_content)
            
            # Extract methodology and approach
            methodology = self._extract_methodology(paper_content)
            
            # Extract results and findings
            results = self._extract_results(paper_content)
            
            # Extract implications and applications
            implications = self._extract_implications(paper_content)
            
            # Extract questions from chat history
            chat_insights = self._extract_chat_insights(chat_history)
            
            return {
                "sections": sections,
                "key_concepts": key_concepts,
                "methodology": methodology,
                "results": results,
                "implications": implications,
                "chat_insights": chat_insights,
                "total_content_length": len(paper_content.split())
            }
        except Exception as e:
            logger.error(f"Error analyzing paper content: {str(e)}")
            return {}
    
    def _extract_paper_sections(self, content: str) -> Dict[str, str]:
        """Extract different sections from the paper"""
        sections = {}
        
        # Look for common section headers
        section_patterns = {
            "introduction": r"(?i)(introduction|overview|background)",
            "methodology": r"(?i)(method|methodology|approach|technique)",
            "results": r"(?i)(results|findings|outcomes|experiments)",
            "discussion": r"(?i)(discussion|analysis|evaluation)",
            "conclusion": r"(?i)(conclusion|summary|future work)",
            "applications": r"(?i)(applications|use cases|examples)"
        }
        
        lines = content.split('\n')
        current_section = "general"
        current_content = []
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Check if this line is a section header
            for section_name, pattern in section_patterns.items():
                if re.search(pattern, line_lower) and len(line.strip()) < 100:
                    if current_content:
                        sections[current_section] = ' '.join(current_content)
                    current_section = section_name
                    current_content = []
                    break
            else:
                current_content.append(line)
        
        # Add the last section
        if current_content:
            sections[current_section] = ' '.join(current_content)
        
        return sections
    
    def _extract_key_concepts(self, content: str) -> List[Dict]:
        """Extract key concepts and their definitions"""
        concepts = []
        
        # Look for definition patterns
        definition_patterns = [
            r"([A-Z][A-Za-z\s]+)\s+is\s+(?:a|an|the)\s+([^.]*)",
            r"([A-Z][A-Za-z\s]+)\s+refers\s+to\s+([^.]*)",
            r"([A-Z][A-Za-z\s]+)\s+means\s+([^.]*)",
            r"([A-Z][A-Za-z\s]+)\s+involves\s+([^.]*)"
        ]
        
        for pattern in definition_patterns:
            matches = re.findall(pattern, content)
            for match in matches:
                concept_name = match[0].strip()
                definition = match[1].strip()
                
                # Filter out common words and short definitions
                if len(concept_name.split()) <= 3 and len(definition) > 20:
                    concepts.append({
                        "name": concept_name,
                        "definition": definition,
                        "type": "definition"
                    })
        
        return concepts[:10]  # Limit to top 10 concepts
    
    def _extract_methodology(self, content: str) -> Dict:
        """Extract methodology information"""
        methodology = {
            "approach": "",
            "techniques": [],
            "steps": []
        }
        
        # Look for methodology-related content
        methodology_keywords = [
            "approach", "technique", "method", "algorithm", "process", "framework",
            "architecture", "model", "system", "pipeline"
        ]
        
        lines = content.split('\n')
        for i, line in enumerate(lines):
            line_lower = line.lower()
            for keyword in methodology_keywords:
                if keyword in line_lower and len(line.strip()) > 50:
                    methodology["approach"] = line.strip()
                    break
        
        return methodology
    
    def _extract_results(self, content: str) -> List[str]:
        """Extract results and findings"""
        results = []
        
        # Look for result indicators
        result_patterns = [
            r"(?:results?|findings?|outcomes?)\s+(?:show|indicate|demonstrate|reveal)\s+([^.]*)",
            r"(?:achieved|obtained|reached)\s+([^.]*)",
            r"(?:improved|enhanced|increased|reduced)\s+([^.]*)",
            r"(?:accuracy|performance|efficiency)\s+(?:of|was)\s+([^.]*)"
        ]
        
        for pattern in result_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            results.extend(matches)
        
        return results[:5]  # Limit to top 5 results
    
    def _extract_implications(self, content: str) -> List[str]:
        """Extract implications and applications"""
        implications = []
        
        # Look for implication indicators
        implication_patterns = [
            r"(?:implications?|applications?|benefits?)\s+(?:include|are|of)\s+([^.]*)",
            r"(?:can\s+be\s+used\s+to|enables?|allows?)\s+([^.]*)",
            r"(?:useful\s+for|applicable\s+to|relevant\s+for)\s+([^.]*)",
            r"(?:potential|future)\s+(?:applications?|uses?)\s+([^.]*)"
        ]
        
        for pattern in implication_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            implications.extend(matches)
        
        return implications[:5]  # Limit to top 5 implications
    
    def _extract_chat_insights(self, chat_history: List[Dict]) -> Dict:
        """Extract insights from chat history"""
        insights = {
            "common_questions": [],
            "key_topics": [],
            "user_interests": []
        }
        
        if not chat_history:
            return insights
        
        # Extract common questions
        questions = [chat["question"] for chat in chat_history]
        insights["common_questions"] = questions[-5:]  # Last 5 questions
        
        # Extract key topics from questions
        topics = set()
        for question in questions:
            # Extract nouns and key phrases
            words = question.lower().split()
            for word in words:
                if len(word) > 4 and word not in ['what', 'when', 'where', 'which', 'about', 'their', 'these', 'those']:
                    topics.add(word)
        
        insights["key_topics"] = list(topics)[:10]
        
        return insights
    
    def create_podcast_outline(self, analysis: Dict, style: str = "educational", 
                              target_duration: int = 15) -> Dict:
        """Create a detailed podcast outline"""
        try:
            flow = self.conversation_flows.get(style, self.conversation_flows["educational"])
            
            # Calculate time allocation (in minutes)
            total_time = target_duration
            intro_time = 1
            outro_time = 1
            main_content_time = total_time - intro_time - outro_time
            
            # Allocate time to different sections
            section_times = self._allocate_time(flow, main_content_time)
            
            outline = {
                "title": "Understanding RAG: A Deep Dive into Retrieval-Augmented Generation",
                "style": style,
                "target_duration": target_duration,
                "sections": [],
                "total_words_estimate": 0
            }
            
            # Create sections
            for i, section_type in enumerate(flow):
                section = self._create_section(
                    section_type, 
                    analysis, 
                    section_times[i],
                    i == 0,  # is_first
                    i == len(flow) - 1  # is_last
                )
                outline["sections"].append(section)
                outline["total_words_estimate"] += section.get("word_count", 0)
            
            return outline
            
        except Exception as e:
            logger.error(f"Error creating podcast outline: {str(e)}")
            return {}
    
    def _allocate_time(self, flow: List[str], total_time: int) -> List[int]:
        """Allocate time to different sections"""
        # Define time weights for different section types
        time_weights = {
            "hook": 0.1,
            "overview": 0.15,
            "fundamentals": 0.2,
            "deep_dive": 0.25,
            "examples": 0.15,
            "applications": 0.15,
            "implications": 0.15,
            "future": 0.1,
            "summary": 0.1,
            "conclusion": 0.1
        }
        
        # Default weight for unknown sections
        default_weight = 0.15
        
        allocated_times = []
        for section_type in flow:
            weight = time_weights.get(section_type, default_weight)
            allocated_times.append(int(total_time * weight))
        
        # Adjust to ensure total time is correct
        total_allocated = sum(allocated_times)
        if total_allocated != total_time:
            # Distribute remaining time to the longest sections
            remaining = total_time - total_allocated
            longest_sections = sorted(range(len(allocated_times)), 
                                    key=lambda i: allocated_times[i], reverse=True)
            
            for i in range(abs(remaining)):
                section_idx = longest_sections[i % len(longest_sections)]
                if remaining > 0:
                    allocated_times[section_idx] += 1
                else:
                    allocated_times[section_idx] -= 1
        
        return allocated_times
    
    def _create_section(self, section_type: str, analysis: Dict, 
                       duration_minutes: int, is_first: bool, is_last: bool) -> Dict:
        """Create a specific section of the podcast"""
        section = {
            "type": section_type,
            "duration_minutes": duration_minutes,
            "word_count": duration_minutes * 150,  # ~150 words per minute
            "content": "",
            "transitions": []
        }
        
        # Generate content based on section type
        if section_type == "hook":
            section["content"] = self._generate_hook(analysis)
        elif section_type == "overview":
            section["content"] = self._generate_overview(analysis)
        elif section_type == "fundamentals":
            section["content"] = self._generate_fundamentals(analysis)
        elif section_type == "deep_dive":
            section["content"] = self._generate_deep_dive(analysis)
        elif section_type == "examples":
            section["content"] = self._generate_examples(analysis)
        elif section_type == "applications":
            section["content"] = self._generate_applications(analysis)
        elif section_type == "implications":
            section["content"] = self._generate_implications(analysis)
        elif section_type == "future":
            section["content"] = self._generate_future(analysis)
        elif section_type == "summary":
            section["content"] = self._generate_summary(analysis)
        elif section_type == "conclusion":
            section["content"] = self._generate_conclusion(analysis)
        else:
            section["content"] = self._generate_generic_section(section_type, analysis)
        
        # Pad content to roughly match target word count for better duration control
        section["content"] = self._pad_to_word_count(section["content"], section["word_count"])
        
        # Add transitions
        section["transitions"] = self._generate_transitions(section_type, is_first, is_last)
        
        return section

    def _pad_to_word_count(self, text: str, target_words: int) -> str:
        """Pad text with non-repetitive, generic explanatory sentences to approach target word count.
        Keeps content natural without repeating the same sentence."""
        try:
            if target_words <= 0:
                return text
            words = text.split()
            if len(words) >= int(0.9 * target_words):
                # Close enough; avoid over-padding
                return text
            fillers = [
                "To put it simply, this approach lets us build on facts rather than guesses.",
                "In practice, that means answers stay current even as new information appears.",
                "Another way to see this is to imagine a smart librarian helping the AI as it talks.",
                "Step by step, the system looks things up, reads them, and then explains them back clearly.",
                "This reduces mistakes and gives you explanations that point back to real sources.",
                "As a listener, you benefit from clarity, context, and up‑to‑date details.",
                "When needed, the system can switch topics smoothly and keep the story coherent.",
                "These ideas apply across domains: research, education, product support, and more.",
                "The key is that retrieval and generation work together rather than in isolation.",
                "Because of this pairing, the answer can be both helpful and verifiable.",
                "The same pattern can scale to larger knowledge bases without changing how you interact.",
                "It also encourages responsible AI use by showing where information comes from.",
                "Even for complex questions, the method breaks the task into understandable steps.",
                "Over time, improved retrievers and generators make the overall experience smoother.",
                "This is why many teams see RAG as a practical baseline for trustworthy assistants.",
            ]
            # Add filler sentences in a round‑robin manner until we approach the target
            i = 0
            while len(words) < target_words and i < len(fillers) * 5:
                sentence = fillers[i % len(fillers)]
                # Avoid repeating the exact previous sentence
                if not text.endswith(sentence):
                    text += (" " if text and not text.endswith(" ") else "") + sentence
                    words.extend(sentence.split())
                i += 1
            return text
        except Exception:
            return text
    
    def _generate_hook(self, analysis: Dict) -> str:
        """Generate an engaging hook"""
        hooks = [
            "Imagine having a conversation with an AI that can instantly access the latest research, current events, and up-to-date information. That's exactly what RAG - Retrieval-Augmented Generation - makes possible.",
            
            "What if I told you there's a technology that's revolutionizing how AI systems work with information? A breakthrough that combines the power of language models with the accuracy of real-time data retrieval. That's RAG.",
            
            "Picture this: You ask an AI a question, and instead of giving you a generic response based on old training data, it actually looks up the most current, relevant information and gives you a precise, accurate answer. This isn't science fiction - it's RAG technology in action.",
            
            "Here's something that will blow your mind: AI systems that can think and retrieve information simultaneously. Systems that don't just rely on what they were trained on, but can actively search and learn in real-time. Welcome to the world of RAG."
        ]
        
        return hooks[0]  # You could randomize this
    
    def _generate_overview(self, analysis: Dict) -> str:
        """Generate an overview section"""
        content = "So what exactly is RAG? RAG stands for Retrieval-Augmented Generation, and it's a game-changing approach to AI that combines two powerful capabilities: the ability to retrieve relevant information from external sources, and the ability to generate human-like responses."
        
        if analysis.get("key_concepts"):
            content += f" At its core, RAG addresses a fundamental limitation of traditional language models: their static knowledge base. While conventional AI systems are limited to what they learned during training, RAG systems can dynamically access and use current information."
        
        content += " This means they can provide more accurate, up-to-date, and contextually relevant responses. Think of it as giving AI a super-powered memory that can instantly look up anything it needs to know."
        
        return content
    
    def _generate_fundamentals(self, analysis: Dict) -> str:
        """Generate fundamentals section"""
        content = "Let me break down how RAG actually works. The process involves several key steps that work together seamlessly."
        
        steps = [
            "First, when you ask a question, the RAG system analyzes what you're looking for and identifies the key concepts.",
            "Then, it searches through a knowledge base - which could be documents, databases, or even the internet - to find the most relevant information.",
            "Next, it retrieves the most promising pieces of information and ranks them by relevance.",
            "Finally, it combines this retrieved information with its own knowledge to generate a comprehensive, accurate response."
        ]
        
        content += " " + " ".join(steps)
        
        if analysis.get("key_concepts"):
            content += " This approach solves the 'hallucination' problem that plagues many AI systems, where they make up information when they're not sure about something. With RAG, the system can actually cite its sources and provide factual, verifiable information."
        
        return content
    
    def _generate_deep_dive(self, analysis: Dict) -> str:
        """Generate deep dive section"""
        content = "Now let's dive deeper into the technical aspects that make RAG so powerful."
        
        if analysis.get("methodology", {}).get("approach"):
            content += f" The methodology behind RAG involves sophisticated algorithms that can understand context and relevance. {analysis['methodology']['approach']}"
        
        if analysis.get("key_concepts"):
            content += " One of the key innovations is the dual-encoder architecture, which allows the system to understand both the query and the potential sources of information in the same semantic space."
        
        content += " The retrieval component uses advanced vector search techniques to find the most relevant documents or information snippets. This isn't just keyword matching - it's semantic understanding at a deep level."
        
        if analysis.get("results"):
            content += " The results show that this approach significantly improves the accuracy and reliability of AI responses. Systems using RAG can provide more factual, up-to-date information while maintaining the natural conversational flow that users expect."
        
        return content
    
    def _generate_examples(self, analysis: Dict) -> str:
        """Generate examples section"""
        content = "Let me give you some concrete examples of how RAG is being used in the real world."
        
        examples = [
            "In customer service, RAG-powered chatbots can access the latest product information, pricing, and policies to provide accurate, current answers to customer questions.",
            "In research and education, RAG systems can help students and researchers by providing the most recent papers, data, and findings on any topic.",
            "In healthcare, RAG can assist medical professionals by retrieving the latest clinical guidelines, drug information, and research findings.",
            "In journalism, RAG can help fact-check information by accessing current databases and sources in real-time."
        ]
        
        content += " " + " ".join(examples)
        
        if analysis.get("chat_insights", {}).get("common_questions"):
            content += " Based on our exploration, people often ask about the practical applications and limitations of RAG. The beauty of this technology is that it's not just theoretical - it's already being deployed in production systems around the world."
        
        return content
    
    def _generate_applications(self, analysis: Dict) -> str:
        """Generate applications section"""
        content = "The applications of RAG are virtually limitless, and we're only beginning to scratch the surface of what's possible."
        
        if analysis.get("implications"):
            content += f" {analysis['implications'][0] if analysis['implications'] else 'RAG can be applied to any domain where accurate, current information is crucial.'}"
        
        applications = [
            "In business intelligence, RAG can help analysts access the latest market data, competitor information, and industry trends.",
            "In legal research, RAG can assist lawyers by retrieving the most recent case law, regulations, and legal precedents.",
            "In scientific research, RAG can help researchers stay current with the latest publications and findings in their field.",
            "In content creation, RAG can help writers and creators access current information to make their content more accurate and relevant."
        ]
        
        content += " " + " ".join(applications)
        
        return content
    
    def _generate_implications(self, analysis: Dict) -> str:
        """Generate implications section"""
        content = "The implications of RAG technology are profound and far-reaching."
        
        implications = [
            "First, it represents a fundamental shift in how we think about AI capabilities. We're moving from static, pre-trained models to dynamic, adaptive systems.",
            "Second, it addresses one of the biggest concerns about AI: the reliability and accuracy of information. With RAG, we can have more confidence in AI responses.",
            "Third, it opens up new possibilities for human-AI collaboration, where AI can serve as a knowledgeable, up-to-date research assistant.",
            "Fourth, it democratizes access to current information, making it easier for people to stay informed and make better decisions."
        ]
        
        content += " " + " ".join(implications)
        
        if analysis.get("results"):
            content += " The research shows that RAG systems can significantly improve the quality and reliability of AI interactions, making them more useful and trustworthy for real-world applications."
        
        return content
    
    def _generate_future(self, analysis: Dict) -> str:
        """Generate future section"""
        content = "Looking ahead, the future of RAG technology is incredibly promising."
        
        future_developments = [
            "We're likely to see more sophisticated retrieval algorithms that can understand context even better.",
            "Integration with real-time data sources will make RAG systems even more current and relevant.",
            "Advances in multimodal RAG will allow systems to work with text, images, audio, and video simultaneously.",
            "Personalized RAG systems will adapt to individual users' needs and preferences.",
            "We'll see more seamless integration of RAG into everyday applications and devices."
        ]
        
        content += " " + " ".join(future_developments)
        
        content += " The research community is actively working on improving RAG systems, and we can expect to see even more impressive capabilities in the coming years."
        
        return content
    
    def _generate_summary(self, analysis: Dict) -> str:
        """Generate summary section"""
        content = "Let me summarize what we've covered about RAG technology."
        
        summary_points = [
            "RAG combines retrieval and generation to create more accurate, current AI systems.",
            "It addresses the limitations of traditional language models by enabling dynamic information access.",
            "The technology has wide-ranging applications across many industries and domains.",
            "It represents a significant step forward in making AI more reliable and useful.",
            "The future holds even more exciting possibilities for RAG development."
        ]
        
        content += " " + " ".join(summary_points)
        
        return content
    
    def _generate_conclusion(self, analysis: Dict) -> str:
        """Generate conclusion section"""
        content = "As we wrap up our exploration of RAG technology, it's clear that this represents a major advancement in artificial intelligence."
        
        content += " RAG is not just an incremental improvement - it's a fundamental rethinking of how AI systems should work with information. By combining the power of large language models with the accuracy of real-time information retrieval, RAG creates systems that are both intelligent and reliable."
        
        content += " Whether you're a researcher, developer, business professional, or simply someone interested in the future of technology, understanding RAG is crucial. This technology is already changing how we interact with AI, and its impact will only grow in the coming years."
        
        content += " Thank you for joining me on this deep dive into RAG technology. I hope this has given you a comprehensive understanding of how this revolutionary approach is shaping the future of artificial intelligence."
        
        return content
    
    def _generate_generic_section(self, section_type: str, analysis: Dict) -> str:
        """Generate a generic section"""
        return f"This section covers {section_type} aspects of RAG technology, exploring how this innovative approach is transforming the field of artificial intelligence and information retrieval."
    
    def _generate_transitions(self, section_type: str, is_first: bool, is_last: bool) -> List[str]:
        """Generate transition phrases for the section"""
        transitions = []
        
        if not is_first:
            transitions.append(self.transition_phrases.get(section_type, ["Now, let's move on..."])[0])
        
        if not is_last:
            transitions.append("Let's continue with...")
        
        return transitions
    
    def generate_full_script(self, outline: Dict) -> str:
        """Generate the full podcast script from the outline"""
        try:
            script_parts = []
            
            # Add title and introduction
            script_parts.append(f"# {outline['title']}")
            script_parts.append(f"Duration: {outline['target_duration']} minutes")
            script_parts.append("")
            
            # Generate each section
            for i, section in enumerate(outline['sections']):
                script_parts.append(f"## Section {i+1}: {section['type'].replace('_', ' ').title()}")
                script_parts.append(f"Duration: {section['duration_minutes']} minutes")
                script_parts.append("")
                
                # Add section content
                script_parts.append(section['content'])
                script_parts.append("")
                
                # Add transitions
                if section['transitions']:
                    script_parts.append("**Transitions:**")
                    for transition in section['transitions']:
                        script_parts.append(f"- {transition}")
                    script_parts.append("")
            
            # Add closing
            script_parts.append("## Closing")
            script_parts.append("Thank you for listening to this deep dive into RAG technology. Don't forget to subscribe for more insights into cutting-edge AI developments.")
            
            return "\n".join(script_parts)
            
        except Exception as e:
            logger.error(f"Error generating full script: {str(e)}")
            return "Error generating podcast script."
    
    def text_to_speech(self, script: str, output_path: str = "podcast.mp3", 
                      language: str = 'en', speed: float = 1.0, voice: str = 'en',
                      provider: str = 'auto', eleven_voice_id: Optional[str] = None,
                      piper_voice_path: Optional[str] = None) -> Optional[str]:
         """Convert script to speech with enhanced human-like qualities"""
         try:
             # Clean script for TTS with energetic patterns
             clean_script = self._clean_script_for_tts(script)
             if not clean_script or not clean_script.strip():
                 raise ValueError("No text to speak")
             
             # Prefer Piper if requested/available (free & local)
             if (provider in ('auto', 'piper')) and self.piper_bin:
                 voice_code = (voice or "en-us").lower()
                 model_path = piper_voice_path or self.piper_voice_map.get(voice_code)
                 if model_path and os.path.exists(model_path):
                     result = self._tts_piper(clean_script, model_path, output_path)
                     if result:
                         return result
                 logger.warning("Piper selected but model not found or failed; falling back")

             # Then Azure if requested/available (often has a generous free tier)
             if (provider in ('auto', 'azure')) and self.azure_key and self.azure_region:
                 voice_code = (voice or "en-us").lower()
                 azure_voice = self.azure_voice_map.get(voice_code, self.azure_voice_map.get("en-us"))
                 result = self._tts_azure(clean_script, azure_voice, output_path)
                 if result:
                     return result
                 logger.warning("Falling back after Azure Speech error/quota")

             # Then try ElevenLabs if configured and requested
             if (provider in ('auto', 'eleven')) and self.eleven_api_key:
                 # Map our voice code to a configured ElevenLabs voice ID
                 voice_id = eleven_voice_id
                 if not voice_id:
                     voice_code = (voice or "en-us").lower()
                     if voice_code in self.eleven_voice_map and self.eleven_voice_map[voice_code]:
                         voice_id = self.eleven_voice_map[voice_code]
                 if voice_id:
                     result = self._tts_elevenlabs(clean_script, voice_id, output_path)
                     if result:
                         return result
                     # Fall back to gTTS on any error (including quota)
                     logger.warning("Falling back to gTTS after ElevenLabs error/quota")
             
             # Fallback to gTTS (speaks with Google voices available via language code)
             tts_language = self._normalize_voice_code(voice) if voice else self._normalize_voice_code(language)
             
             # Split into safe chunks to avoid service repetition issues
             # gTTS works best with smaller texts; ~1500-1800 chars per chunk
             max_chars = 1800
             chunks: List[str] = self._chunk_text_for_tts(clean_script, max_chars)
             if not chunks:
                 raise ValueError("No text to speak after chunking")

             # Synthesize each chunk and concatenate MP3 bytes
             part_files: List[str] = []
             seen_hashes = set()
             for idx, chunk in enumerate(chunks):
                 # Skip exact duplicate chunks
                 h = hash(chunk.lower())
                 if h in seen_hashes:
                     continue
                 seen_hashes.add(h)
                 part_path = f"{output_path}.part{idx}.mp3"
                 tts = gTTS(text=chunk, lang=tts_language, slow=False)
                 tts.save(part_path)
                 part_files.append(part_path)

             # Concatenate MP3 parts by appending bytes (works for MP3 with same encoding)
             with open(output_path, "wb") as outfile:
                 for part in part_files:
                     with open(part, "rb") as pf:
                         outfile.write(pf.read())

             # Cleanup parts
             for part in part_files:
                 try:
                     os.remove(part)
                 except Exception:
                     pass
             
             logger.info(f"Audio generated successfully: {output_path}")
             return output_path
             
         except Exception as e:
             logger.error(f"Error converting text to speech: {str(e)}")
             return None

    def _tts_elevenlabs(self, text: str, voice_id: str, output_path: str) -> Optional[str]:
        """Generate speech using ElevenLabs API and save as MP3. Requires ELEVENLABS_API_KEY."""
        try:
            if not self.eleven_api_key or not voice_id:
                return None
            headers = {
                "xi-api-key": self.eleven_api_key,
                "accept": "audio/mpeg",
                "Content-Type": "application/json",
            }
            # Chunk text to be safe
            chunks = self._chunk_text_for_tts(text, 4000)
            if not chunks:
                return None
            part_files: List[str] = []
            for idx, chunk in enumerate(chunks):
                payload = {
                    "text": chunk,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {"stability": 0.4, "similarity_boost": 0.8},
                }
                url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                if resp.status_code != 200:
                    logger.error(f"ElevenLabs TTS error: {resp.status_code} {resp.text}")
                    return None
                part_path = f"{output_path}.el.part{idx}.mp3"
                with open(part_path, "wb") as f:
                    f.write(resp.content)
                part_files.append(part_path)
            # Concatenate parts
            with open(output_path, "wb") as outfile:
                for part in part_files:
                    with open(part, "rb") as pf:
                        outfile.write(pf.read())
            for part in part_files:
                try:
                    os.remove(part)
                except Exception:
                    pass
            return output_path
        except Exception as e:
            logger.error(f"ElevenLabs TTS exception: {str(e)}")
            return None

    def _tts_azure(self, text: str, voice_name: str, output_path: str) -> Optional[str]:
        """Generate speech using Azure Speech Service REST API. Needs AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."""
        try:
            if not self.azure_key or not self.azure_region:
                return None
            endpoint = f"https://{self.azure_region}.tts.speech.microsoft.com/cognitiveservices/v1"
            headers = {
                "Ocp-Apim-Subscription-Key": self.azure_key,
                "Content-Type": "application/ssml+xml",
                "X-Microsoft-OutputFormat": "audio-16khz-128kbitrate-mono-mp3",
            }
            # Build SSML
            ssml = f"""
<speak version='1.0' xml:lang='en-US'>
  <voice xml:lang='en-US' name='{voice_name}'>
    {text}
  </voice>
</speak>
""".strip()
            # Chunk if very large
            chunks = self._chunk_text_for_tts(text, 4500)
            if len(chunks) <= 1:
                resp = requests.post(endpoint, headers=headers, data=ssml.encode('utf-8'), timeout=120)
                if resp.status_code != 200:
                    logger.error(f"Azure TTS error: {resp.status_code} {resp.text}")
                    return None
                with open(output_path, "wb") as f:
                    f.write(resp.content)
                return output_path
            # Multiple parts
            part_files: List[str] = []
            for idx, chunk in enumerate(chunks):
                ssml_part = f"""
<speak version='1.0' xml:lang='en-US'>
  <voice xml:lang='en-US' name='{voice_name}'>
    {chunk}
  </voice>
</speak>
""".strip()
                resp = requests.post(endpoint, headers=headers, data=ssml_part.encode('utf-8'), timeout=120)
                if resp.status_code != 200:
                    logger.error(f"Azure TTS error: {resp.status_code} {resp.text}")
                    return None
                part_path = f"{output_path}.az.part{idx}.mp3"
                with open(part_path, "wb") as f:
                    f.write(resp.content)
                part_files.append(part_path)
            with open(output_path, "wb") as outfile:
                for part in part_files:
                    with open(part, "rb") as pf:
                        outfile.write(pf.read())
            for part in part_files:
                try:
                    os.remove(part)
                except Exception:
                    pass
            return output_path
        except Exception as e:
            logger.error(f"Azure TTS exception: {str(e)}")
            return None

    def _tts_piper(self, text: str, model_path: str, output_path: str) -> Optional[str]:
        """Synthesize speech using local Piper binary and the given voice model (.onnx)."""
        try:
            if not self.piper_bin or not os.path.exists(model_path):
                return None
            # Piper outputs WAV; adjust output extension
            wav_path = os.path.splitext(output_path)[0] + ".wav"
            cmd = [self.piper_bin, "-m", model_path, "-f", wav_path, "-q"]
            # Piper reads text from stdin
            subprocess.run(cmd, input=text.encode("utf-8"), check=True)
            return wav_path if os.path.exists(wav_path) else None
        except Exception as e:
            logger.error(f"Piper TTS exception: {str(e)}")
            return None
    
    def _clean_script_for_tts(self, script: str) -> str:
        """Clean script for better TTS quality; keep it simple to avoid repetition artifacts."""
        # Remove markdown formatting and headers
        script = re.sub(r'#+\s*', '', script)
        script = re.sub(r'\*\*(.*?)\*\*', r'\1', script)
        script = re.sub(r'##\s*', '', script)
 
        # Remove section headers and metadata
        script = re.sub(r'Section \d+:.*?\n', '', script)
        script = re.sub(r'Duration:.*?\n', '', script)
        script = re.sub(r'Transitions:.*?\n', '', script)
 
        # Clean up extra whitespace
        script = re.sub(r'\n\s*\n', '\n\n', script)
        script = re.sub(r'^\s+|\s+$', '', script, flags=re.MULTILINE)
 
        # Remove consecutive duplicate paragraphs and duplicate sentences
        paragraphs = [p.strip() for p in script.split("\n\n") if p.strip()]
        deduped_paragraphs: List[str] = []
        last_p = None
        for p in paragraphs:
            if last_p is None or p.lower() != last_p.lower():
                # Also remove consecutive duplicate sentences within the paragraph
                sentences = re.split(r'(?<=[\.!?])\s+', p)
                deduped_sentences: List[str] = []
                last_s = None
                for s in sentences:
                    s_clean = s.strip()
                    if not s_clean:
                        continue
                    if last_s is None or s_clean.lower() != last_s.lower():
                        deduped_sentences.append(s_clean)
                    last_s = s_clean
                deduped_paragraphs.append(' '.join(deduped_sentences))
            last_p = p
        script = "\n\n".join(deduped_paragraphs)

        # Do NOT inject ellipses or tags; gTTS may read them literally and sound repetitive
        # Keep the text natural and straightforward
        return script

    def _chunk_text_for_tts(self, text: str, max_chars: int) -> List[str]:
        """Split text into chunks <= max_chars, never returning empty chunks.
        Splits by paragraphs first, then sentences if a paragraph is too long."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0
        for para in paragraphs:
            if len(para) > max_chars:
                # Flush current buffer
                if current:
                    chunks.append("\n\n".join(current))
                    current, current_len = [], 0
                # Split this long paragraph by sentences
                sentences = re.split(r'(?<=[\.!?])\s+', para)
                buf: List[str] = []
                buf_len = 0
                for s in sentences:
                    s = s.strip()
                    if not s:
                        continue
                    if buf_len + len(s) + 1 > max_chars:
                        if buf:
                            chunks.append(" ".join(buf))
                        buf, buf_len = [s], len(s)
                    else:
                        buf.append(s)
                        buf_len += len(s) + 1
                if buf:
                    chunks.append(" ".join(buf))
                continue
            # Normal paragraph packing
            if current_len + len(para) + 2 > max_chars:
                if current:  # only append if non-empty
                    chunks.append("\n\n".join(current))
                current, current_len = [para], len(para)
            else:
                current.append(para)
                current_len += len(para) + 2
        if current:
            chunks.append("\n\n".join(current))
        return chunks
    
    # Removed energetic pattern/emphasis injections to avoid gTTS repetition
    
    def create_podcast_metadata(self, outline: Dict, script: str, audio_path: str) -> Dict:
        """Create comprehensive metadata for the podcast"""
        return {
            "title": outline.get("title", "RAG Technology Deep Dive"),
            "description": "A comprehensive 15-minute exploration of Retrieval-Augmented Generation technology",
            "duration": f"{outline.get('target_duration', 15)} minutes",
            "style": outline.get("style", "educational"),
            "sections": len(outline.get("sections", [])),
            "word_count": outline.get("total_words_estimate", 0),
            "script_length": len(script.split()),
            "audio_file": audio_path,
            "generated_at": datetime.now().isoformat(),
            "topics": ["RAG", "AI", "Natural Language Processing", "Information Retrieval", "Machine Learning"],
            "target_audience": "General audience interested in AI technology",
            "difficulty_level": "Intermediate"
        } 

    def list_elevenlabs_voices(self) -> List[Dict[str, str]]:
        """Return available ElevenLabs voices as [{'id': voice_id, 'name': name, 'labels': labels}].
        Returns empty list if API key not set or on error."""
        try:
            if not self.eleven_api_key:
                return []
            headers = {"xi-api-key": self.eleven_api_key}
            resp = requests.get("https://api.elevenlabs.io/v1/voices", headers=headers, timeout=60)
            if resp.status_code != 200:
                logger.error(f"ElevenLabs voices error: {resp.status_code} {resp.text}")
                return []
            data = resp.json()
            voices = []
            for v in data.get('voices', []):
                voices.append({
                    'id': v.get('voice_id'),
                    'name': v.get('name'),
                    'labels': v.get('labels', {})
                })
            return voices
        except Exception as e:
            logger.error(f"ElevenLabs voices exception: {str(e)}")
            return [] 