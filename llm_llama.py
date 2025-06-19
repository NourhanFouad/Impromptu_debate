import requests
import re
import logging
import time
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from debate_move import DebateMove
from strategy_ga import DebateStrategy
import atexit
import sys,os

OLLAMA_API_URL = "http://localhost:11434/api/generate"

# Configure logging to suppress non-critical messages
def setup_logging():
    """Configure logging with file and optional stdout handlers."""
    # إزالة الـ handlers القديمة لتجنب التكرار
    for handler in logging.getLogger().handlers[:]:
        logging.getLogger().removeHandler(handler)
        handler.close()

    # إعداد الـ handlers
    handlers = []
    
    # FileHandler مع معالجة استثناءات وتحديد الترميز
    try:
        file_handler = logging.FileHandler('llm_llama.log', mode='a', encoding='utf-8')
        handlers.append(file_handler)
    except (PermissionError, OSError) as e:
        logging.error(f"Failed to create FileHandler: {e}. Falling back to temporary file.")
        import tempfile
        temp_file = os.path.join(tempfile.gettempdir(), 'llm_llama.log')
        file_handler = logging.FileHandler(temp_file, mode='a', encoding='utf-8')
        handlers.append(file_handler)
        logging.warning(f"Using temporary log file: {temp_file}")

    # StreamHandler إذا كان stdout متاحًا
    try:
        if sys.stdout is not None:
            stream_handler = logging.StreamHandler(sys.stdout)
            handlers.append(stream_handler)
    except Exception as e:
        logging.warning(f"Failed to create StreamHandler: {e}. Continuing without stdout logging.")

    # إعداد logging.basicConfig
    logging.basicConfig(
        level=logging.WARNING,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True  # يضمن إزالة أي إعدادات سابقة
    )

    # إغلاق الـ handlers عند إنهاء البرنامج
    def close_handlers():
        for handler in logging.getLogger().handlers:
            try:
                handler.close()
            except Exception:
                pass
    atexit.register(close_handlers)

# Add filter to block repetitive generation logs
class LlamaLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Generated text:",
            "Generated evaluation text:"
        ])

setup_logging()
logging.getLogger().addFilter(LlamaLogFilter())

class LLaMAInterface:
    """Interface for LLaMA model: generates debate topics, arguments, and evaluates arguments."""
    
    def __init__(self):
        self.model = "llama3.2:3b-instruct-q8_0"
        self.evaluated_arguments: Dict[str, float] = {}  # Cache for evaluated arguments
        self.cache_limit = 100  # Limit cache size
        self.timeout = 600  # Increased from 180 to 600 seconds
        self.max_retries = 3
        
        # Check API availability with retries
        for attempt in range(self.max_retries):
            try:
                response = requests.get("http://localhost:11434", timeout=5)
                response.raise_for_status()
                logging.warning("Ollama API is accessible")
                break
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries - 1:
                    logging.warning("Ollama API check failed, retrying: %s (Attempt %d/%d)", str(e), attempt + 1, self.max_retries)
                    time.sleep(1)
                    continue
                logging.error("Ollama API is not running: %s. Ensure 'ollama run llama3.2:3b-instruct-q8_0' is executed.", str(e))
                raise Exception("Ollama API is not running. Run 'ollama run llama3.2:3b-instruct-q8_0' in terminal.")
        logging.warning("LLaMAInterface initialized with model: %s", self.model)

    def generate_text(self, prompt: str, system: str = "", temperature: float = 0.7, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate text using LLaMA, returning text and response time.
        
        Args:
            prompt (str): The input prompt for text generation.
            system (str, optional): System prompt for context. Defaults to "".
            temperature (float, optional): Sampling temperature. Defaults to 0.7.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Generated text and response time in seconds.
        
        Raises:
            ValueError: If prompt is invalid.
        """
        if not prompt or not isinstance(prompt, str):
            logging.error("Invalid prompt provided: %s", prompt)
            raise ValueError("Prompt must be a non-empty string")
        
        data = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "temperature": temperature,
            "stream": False
        }

        start_time = time.perf_counter()
        for attempt in range(self.max_retries):
            try:
                response = requests.post(OLLAMA_API_URL, json=data, timeout=timeout or self.timeout)
                response.raise_for_status()
                generated_text = self._clean_text(response.json().get('response', ''))
                response_time = time.perf_counter() - start_time
                if not generated_text:
                    generated_text = "No response generated"
                    logging.warning("Empty response from model")
                return generated_text, float(response_time)
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries - 1:
                    logging.warning("Retrying due to error: %s (Attempt %d/%d)", str(e), attempt + 1, self.max_retries)
                    time.sleep(2)
                    continue
                response_time = time.perf_counter() - start_time
                error_msg = f"Error: Failed to generate response after {self.max_retries} attempts due to {str(e)}. Ensure Ollama server is running."
                logging.error(error_msg)
                return error_msg, float(response_time)

    def _clean_text(self, text: str) -> str:
        """
        Clean generated text from unwanted formatting.
        
        Args:
            text (str): Text to clean.
        
        Returns:
            str: Cleaned text.
        """
        if not isinstance(text, str):
            logging.warning("Text to clean is not a string: %s", text)
            return ""
        text = re.sub(r'\{1,2}(.?)\*{1,2}', r'\1', text)  # Remove braces and stars
        text = re.sub(r'^\s*[-\*•]\s+', '', text, flags=re.MULTILINE)  # Remove list markers
        text = re.sub(r'^\s*\d+[\.\)]\s+', '', text, flags=re.MULTILINE)  # Remove numbered lists
        text = re.sub(r'\n\s*\n+', '\n', text)  # Remove excessive newlines
        text = re.sub(r'[^\x00-\x7F]+', '', text)  # Remove non-ASCII characters
        cleaned_text = text.strip()
        if text != cleaned_text:
            logging.debug("Cleaned text from '%s' to '%s'", text[:50], cleaned_text[:50])
        return cleaned_text

    def generate_debate_topics(self, timeout: Optional[int] = None) -> Tuple[List[str], float]:
        """
        Generate debate topics using LLaMA.
        
        Args:
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[List[str], float]: List of topics and response time.
        """
        system = """You are a debate topic generator. Generate exactly 5 concise, trending, 
        and controversial debate topics suitable for a 10-minute debate session. Return only 
        the topics as a numbered list (e.g., 1. Topic name) without any introductory text, 
        explanations, or extra punctuation"""

        response, response_time = self.generate_text("Generate 5 diverse debate topics", system, 0.7, timeout)

        topics = []
        skip_patterns = [
            r'here are.*topics',
            r'below are.*topics',
            r'following are.*topics',
            r'these topics.*',
            r'thought-provoking.*',
            r'^\s*$',
            r'related to.*',
            r'concise.*trending.*topics',
            r'^\s*[\*\-\•]',
            r'argument.*favor.*'
        ]

        for line in response.split('\n'):
            line = line.strip()
            if line and not any(re.search(pattern, line.lower()) for pattern in skip_patterns):
                clean_topic = re.sub(r'^\d+\.?\s*["]*', '', line)
                clean_topic = clean_topic.rstrip('."?!')
                clean_topic = re.sub(r'\s*\(.*\)$', '', clean_topic)  # Remove parenthetical text
                clean_topic = clean_topic.strip()
                if clean_topic and len(clean_topic) > 10 and not clean_topic.startswith(('Argument', 'Reason')):
                    topics.append(clean_topic)

        # Fallback in case fewer than 5 topics are generated
        default_topics = [
            "Should social media platforms be regulated for misinformation?",
            "Is artificial intelligence a threat to human jobs?",
            "Should college education be free for all?",
            "Is climate change action worth the economic cost?",
            "Should privacy laws restrict government surveillance?"
        ]
        while len(topics) < 5:
            topics.append(default_topics[len(topics) % len(default_topics)])

        # Remove duplicates and return exactly 5 topics
        topics = list(dict.fromkeys(topics))[:5]
        logging.warning("Generated debate topics: %s", topics)
        return topics, response_time

    def generate_argument(self, topic: str, position: str, strategy: DebateStrategy, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate argument using LLaMA.
        
        Args:
            topic (str): Debate topic.
            position (str): AI's position ('for' or 'against').
            strategy: Strategy object with ethos, pathos, logos.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Argument text and response time.
        """
        if not topic or not position or not strategy:
            logging.error("Invalid parameters for generate_argument: topic=%s, position=%s, strategy=%s", 
                         topic, position, strategy)
            return "Error: Invalid parameters for argument generation", 0.0
        
        system = f"""You are debating: {topic}. Position: {position}. 
        Provide a clear, structured argument (3-4 sentences) without formatting"""
        
        try:
            ethos = strategy.get_genes().get('ethos', 0.33)
            pathos = strategy.get_genes().get('pathos', 0.33)
            logos = strategy.get_genes().get('logos', 0.33)
            
            if ethos > 0.4: system += " Emphasize credibility and expertise."
            if pathos > 0.4: system += " Include emotional appeals."
            if logos > 0.4: system += " Focus on logical reasoning."
            
            tactics = strategy.get_dominant_tactics(3)
            if tactics:
                system += f" Use these tactics: {', '.join(tactics)}."
        except AttributeError as e:
            logging.warning("Error accessing strategy attributes: %s", str(e))
            ethos, pathos, logos = 0.33, 0.33, 0.33

        prompt = f"Generate an argument for the {position} position on: {topic}"
        text, response_time = self.generate_text(prompt, system, 0.7, timeout)
        return text, response_time

    def evaluate_argument(self, argument: str, topic: str, timeout: Optional[int] = None) -> Tuple[float, float]:
        """
        Evaluate an argument using LLaMA.
        
        Args:
            argument (str): Argument to evaluate.
            topic (str): Debate topic.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[float, float]: Score (0.0 to 1.0) and response time.
        """
        if not argument or not topic:
            logging.error("Invalid argument or topic for evaluation: argument=%s, topic=%s", argument, topic)
            return 0.2, 0.0  # Changed default from 0.6 to 0.2 for invalid inputs
        
        # Check cache using hash for long arguments
        cache_key = hashlib.md5(f"{topic}_{argument}".encode()).hexdigest()
        if cache_key in self.evaluated_arguments:
            score = self.evaluated_arguments[cache_key]
            logging.debug("Retrieved cached evaluation for argument: %s, score: %.2f", argument[:50], score)
            return score, 0.0
        
        # Enforce cache limit
        if len(self.evaluated_arguments) >= self.cache_limit:
            self.evaluated_arguments.pop(next(iter(self.evaluated_arguments)))
            logging.debug("Cleared oldest cache entry to maintain limit")
        
        system = """You are an expert debate judge. Evaluate the argument for the topic 
        on a scale of 0 to 1 based on clarity, persuasiveness, and relevance. Assign a score 
        between 0.6 and 1.0 for well-structured arguments, and lower scores (0.2 to 0.5) only 
        for unclear or irrelevant arguments. Return ONLY a number between 0 and 1 (e.g., 0.7) 
        with no text, spaces, or other characters."""
        prompt = f"Topic: {topic}\nArgument: {argument}\nProvide a score between 0 and 1"
        
        evaluation, response_time = self.generate_text(prompt, system, 0.5, timeout)
        logging.warning("Raw evaluation response: %s", evaluation)
        
        try:
            # Expanded score patterns
            score_patterns = [
                r'(\d*\.?\d+)',  # Matches 0.7, .7, 1.0
                r'Score:?\s*(\d*\.?\d+)',  # Matches "Score: 0.7" or "Score 0.7"
                r'(\d+)/100',  # Matches "70/100"
                r'(\d*\.?\d+)\s*(?:out of|\/)\s*1',  # Matches "0.7 out of 1" or "0.7/1"
                r'(\d+)%',  # Matches "70%"
                r'(\d*\.?\d+)\s*points',  # Matches "0.7 points"
                r'(\d*\.?\d+)\s*/\s*10',  # Matches "7/10" or "7.0/10"
            ]
            
            score = None
            for pattern in score_patterns:
                match = re.search(pattern, evaluation, re.IGNORECASE)
                if match:
                    try:
                        score = float(match.group(1))
                        if pattern in [r'(\d+)/100', r'(\d+)%']:  # Convert percentage to 0-1 scale
                            score = score / 100
                        elif pattern == r'(\d*\.?\d+)\s*/\s*10':  # Convert 7/10 to 0.7
                            score = score / 10
                        elif score > 1:  # Normalize scores greater than 1
                            score = score / 10
                        score = max(0.0, min(1.0, score))
                        break
                    except ValueError as e:
                        logging.warning("Failed to convert score: %s, pattern: %s, error: %s", match.group(1), pattern, str(e))
                        continue
            
            if score is not None:
                self.evaluated_arguments[cache_key] = score
                logging.warning("Evaluated argument for topic '%s'. Score: %.2f", topic, score)
                return score, response_time
            
            # Analyze descriptive text if no numerical score found
            logging.warning("No numerical score found in evaluation: %s. Analyzing text.", evaluation)
            descriptive_score = self._analyze_descriptive_evaluation(evaluation)
            if descriptive_score is not None:
                self.evaluated_arguments[cache_key] = descriptive_score
                logging.warning("Evaluated argument with descriptive analysis for topic '%s'. Score: %.2f", topic, descriptive_score)
                return descriptive_score, response_time
            
            # Retry with stricter prompt
            logging.warning("Descriptive analysis failed. Retrying with stricter prompt.")
            strict_system = """Return ONLY a number between 0.2 and 1.0 (e.g., 0.7). No text, no spaces, no other characters."""
            evaluation, retry_response_time = self.generate_text(prompt, strict_system, 0.5, timeout)
            logging.warning("Retry evaluation response: %s", evaluation)
            response_time += retry_response_time
            
            for pattern in score_patterns:
                match = re.search(pattern, evaluation, re.IGNORECASE)
                if match:
                    try:
                        score = float(match.group(1))
                        if pattern in [r'(\d+)/100', r'(\d+)%']:
                            score = score / 100
                        elif pattern == r'(\d*\.?\d+)\s*/\s*10':
                            score = score / 10
                        elif score > 1:
                            score = score / 10
                        score = max(0.0, min(1.0, score))
                        break
                    except ValueError as e:
                        logging.warning("Failed to convert retry score: %s, pattern: %s, error: %s", match.group(1), pattern, str(e))
                        continue
                
                if score is not None:
                    self.evaluated_arguments[cache_key] = score
                    logging.warning("Evaluated argument after retry for topic '%s'. Score: %.2f", topic, score)
                    return score, response_time
            
            logging.warning("Retry failed. Using default score for argument: %s", argument[:50])
            self.evaluated_arguments[cache_key] = 0.2  # Changed from 0.6 to 0.2
            return 0.2, response_time
                
        except Exception as e:
            logging.error("Unexpected error in evaluate_argument: %s", str(e))
            self.evaluated_arguments[cache_key] = 0.2  # Changed from 0.6 to 0.2
            return 0.2, response_time

    def _analyze_descriptive_evaluation(self, evaluation: str) -> Optional[float]:
        """
        Analyze descriptive evaluation text to assign a score.
        
        Args:
            evaluation (str): Descriptive evaluation text.
        
        Returns:
            Optional[float]: Score between 0.2 and 1.0, or None if analysis fails.
        """
        evaluation = evaluation.lower()
        positive_keywords = ['strong', 'persuasive', 'clear', 'convincing', 'well-structured', 'excellent', 'compelling']
        negative_keywords = ['weak', 'unclear', 'irrelevant', 'confusing', 'poor', 'inconsistent']
        
        score = 0.6  # Base score
        if any(keyword in evaluation for keyword in positive_keywords):
            score = min(score + 0.2, 1.0)
        if any(keyword in evaluation for keyword in negative_keywords):
            score = max(score - 0.2, 0.2)
        
        if score != 0.6:  # Only return if analysis changed the score
            logging.debug("Descriptive analysis assigned score: %.2f for evaluation: %s", score, evaluation[:50])
            return score
        return None

    def get_model_name(self) -> str:
        """Get the name of the LLaMA model."""
        return self.model