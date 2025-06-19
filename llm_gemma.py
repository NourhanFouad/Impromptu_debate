import requests
import re
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from debate_move import DebateMove
from strategy_ga import DebateStrategy

OLLAMA_API_URL = "http://localhost:11434/api/generate"

# Configure logging to suppress non-critical messages
logging.basicConfig(
    level=logging.WARNING,  # Changed from INFO to WARNING
    filename='llm_gemma.log',
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='a'
)

# Add filter to block repetitive generation logs
class GemmaLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Generated text:",
            "Generated evaluation text:"
        ])

logging.getLogger().addFilter(GemmaLogFilter())

class GemmaInterface:
    """Interface for Gemma model to generate AI opponent responses."""
    
    def __init__(self):
        self.model = "gemma2:2b-instruct-q8_0"
        self.evaluated_arguments: Dict[str, float] = {}  # Cache for evaluated arguments
        self.cache_limit = 100  # Limit cache size
        self.timeout = 600  # Increased from 300 to 600 seconds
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
                logging.error("Ollama API is not running: %s", str(e))
                raise Exception("Ollama API is not running")
        logging.warning("GemmaInterface initialized with model: %s", self.model)

    def generate_text(self, prompt: str, system: str = "", temperature: float = 0.7, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate text using Gemma, returning text and response time.
        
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
        
        # Truncate extremely long prompts to avoid timeouts
        if len(prompt) > 8000:
            logging.warning(f"Truncating extremely long prompt from {len(prompt)} to 8000 chars")
            prompt = prompt[:8000]
        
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
                # Use effective timeout with progressive backoff
                effective_timeout = min((timeout or self.timeout) * (1 + attempt * 0.5), 60)  # Max 60 seconds
                logging.debug(f"Request attempt {attempt+1}/{self.max_retries} with timeout {effective_timeout:.1f}s")
                
                response = requests.post(OLLAMA_API_URL, json=data, timeout=effective_timeout)
                response.raise_for_status()
                
                if response.status_code != 200:
                    if attempt < self.max_retries - 1:
                        backoff = 2 ** attempt  # Exponential backoff
                        logging.warning(f"Received status code {response.status_code}, retrying in {backoff}s")
                        time.sleep(backoff)
                        continue
                    else:
                        return f"Error: Received status code {response.status_code}", time.perf_counter() - start_time
                
                response_json = response.json()
                if not response_json or 'response' not in response_json:
                    if attempt < self.max_retries - 1:
                        logging.warning("Invalid JSON response, retrying")
                        time.sleep(2 ** attempt)  # Exponential backoff
                        continue
                    else:
                        return "Error: Invalid response format from API", time.perf_counter() - start_time
                
                generated_text = self._clean_text(response_json.get('response', ''))
                response_time = time.perf_counter() - start_time
                
                # Validate response quality
                if not generated_text or len(generated_text.strip()) < 20:
                    if attempt < self.max_retries - 1:
                        logging.warning(f"Low quality response (length={len(generated_text)}), retrying")
                        time.sleep(2 ** attempt)  # Exponential backoff
                        continue
                    else:
                        generated_text = "I need to address this point more thoroughly. Let me reconsider the evidence."
                
                logging.debug(f"Successfully generated text in {response_time:.2f}s")
                return generated_text, float(response_time)
                
            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    backoff = 2 ** attempt  # Exponential backoff
                    logging.warning(f"Request timed out after {effective_timeout:.1f}s, retrying in {backoff}s (Attempt {attempt+1}/{self.max_retries})")
                    time.sleep(backoff)
                    continue
                response_time = time.perf_counter() - start_time
                logging.error(f"All requests timed out after {self.max_retries} attempts")
                return "I apologize for the delay. Let me address your point with evidence from the debate.", float(response_time)
                
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries - 1:
                    backoff = 2 ** attempt  # Exponential backoff
                    logging.warning(f"Request error: {str(e)}, retrying in {backoff}s (Attempt {attempt+1}/{self.max_retries})")
                    time.sleep(backoff)
                    continue
                response_time = time.perf_counter() - start_time
                logging.error(f"Failed after {self.max_retries} attempts: {str(e)}")
                return "While I'm having technical difficulties, I maintain my position based on the evidence presented earlier.", float(response_time)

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
        original_text = text
        text = re.sub(r'\{1,2}(.?)\*{1,2}', r'\1', text)  # Remove braces and stars
        text = re.sub(r'^\s*[-\*•]\s+', '', text, flags=re.MULTILINE)  # Remove list markers
        text = re.sub(r'^\s*\d+[\.\)]\s+', '', text, flags=re.MULTILINE)  # Remove numbered lists
        text = re.sub(r'\n\s*\n+', '\n', text)  # Remove excessive newlines
        text = re.sub(r'[^\x00-\x7F]+', '', text)  # Remove non-ASCII characters
        cleaned_text = text.strip()
        if original_text != cleaned_text:
            logging.debug("Cleaned text from '%s' to '%s'", original_text[:50], cleaned_text[:50])
        return cleaned_text

    def _get_strategy_values(self, strategy: DebateStrategy) -> Tuple[float, float, float]:
        """
        Extract ethos, pathos, logos from strategy, handling dict or object.
        
        Args:
            strategy: Strategy object or dict with ethos, pathos, logos.
        
        Returns:
            Tuple[float, float, float]: Ethos, pathos, logos values.
        """
        if isinstance(strategy, dict):
            ethos = strategy.get('ethos', 0.33)
            pathos = strategy.get('pathos', 0.33)
            logos = strategy.get('logos', 0.33)
        else:
            ethos = getattr(strategy, 'ethos', 0.33)
            pathos = getattr(strategy, 'pathos', 0.33)
            logos = getattr(strategy, 'logos', 0.33)
        return ethos, pathos, logos

    def generate_opening(self, topic: str, position: str, strategy: DebateStrategy, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate opening statement for AI opponent using Gemma.
        
        Args:
            topic (str): Debate topic.
            position (str): AI's position ('for' or 'against').
            strategy: Strategy object or dict with ethos, pathos, logos.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Opening statement and response time.
        """
        if not topic or not position or not strategy:
            logging.error("Invalid parameters for generate_opening: topic=%s, position=%s, strategy=%s", 
                         topic, position, strategy)
            return "Error: Invalid parameters for opening statement", 0.0
        
        # Enhanced system prompt for more compelling opening statements
        system = f"""You are beginning a debate on '{topic}'. Your position: {position}.
        
        Create a powerful opening statement that:
        1. Clearly states your position and why it matters
        2. Previews 2-3 key arguments you will develop
        3. Establishes the framework for evaluating the debate
        4. Captures attention with a compelling hook
        
        Your opening statement should be concise (3-5 sentences) but impactful, without any formatting markers."""
        
        ethos, pathos, logos = self._get_strategy_values(strategy)
        
        # Add rhetorical strategy guidance based on the debate strategy
        strategy_guidance = []
        if ethos > 0.6:
            strategy_guidance.append("Establish your credibility or cite respected authorities on this topic")
        if pathos > 0.6:
            strategy_guidance.append("Connect the topic to fundamental values or emotional concerns")
        if logos > 0.6:
            strategy_guidance.append("Present a clear logical framework for your position")
        
        if strategy_guidance:
            system += "\n\nRhetorical strategy: " + ". ".join(strategy_guidance) + "."
        
        # Create a more specific prompt that encourages a strong opening
        prompt = f"""Generate a compelling opening statement for the {position} position on '{topic}'.
        
        Your opening should clearly state your position, preview your key arguments, and establish why this position matters.
        Avoid vague generalizations and focus on setting up specific points you will develop later."""
        
        # Use moderate temperature for balanced creativity and clarity
        text, response_time = self.generate_text(prompt, system, 0.7, timeout)
        
        # Validate the response quality
        if len(text.strip()) < 50 or "I apologize" in text or "I cannot" in text:
            logging.warning("Poor quality opening statement generated, retrying with simplified prompt")
            # Fallback to simpler prompt
            simple_prompt = f"Generate a clear opening statement for the {position} position on: {topic}"
            text, response_time = self.generate_text(simple_prompt, system, 0.75, timeout)
        
        return text, response_time

    def generate_argument(self, topic: str, position: str, user_argument: str, strategy: DebateStrategy, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate argument for AI opponent using Gemma.
        
        Args:
            topic (str): Debate topic.
            position (str): AI's position ('for' or 'against').
            user_argument (str): User's argument to respond to.
            strategy: Strategy object or dict with ethos, pathos, logos.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Argument text and response time.
        """
        if not topic or not position or not strategy:
            logging.error("Invalid parameters for generate_argument: topic=%s, position=%s, user_argument=%s, strategy=%s", 
                         topic, position, user_argument, strategy)
            return "Error: Invalid parameters for argument generation", 0.0
        
        # Enhanced system prompt for more specific, evidence-based arguments
        system = f"""You are debating the topic: '{topic}'. Your position: {position}.
        
        Create a compelling argument that:
        1. Makes a clear, specific claim supporting your position
        2. Provides at least one concrete piece of evidence or example
        3. Explains the logical connection between your evidence and claim
        4. Anticipates potential counterarguments
        
        Your argument should be concise (3-5 sentences) but substantive, without any formatting markers."""
        
        ethos, pathos, logos = self._get_strategy_values(strategy)
        
        # Add rhetorical strategy guidance based on the debate strategy
        strategy_guidance = []
        if ethos > 0.6:
            strategy_guidance.append("Cite specific experts, studies, or established principles that support your position")
        if pathos > 0.6:
            strategy_guidance.append("Connect your argument to fundamental values or emotional concerns")
        if logos > 0.6:
            strategy_guidance.append("Present a clear logical structure with premises leading to your conclusion")
        
        if strategy_guidance:
            system += "\n\nRhetorical strategy: " + ". ".join(strategy_guidance) + "."
        
        # Create a more specific prompt that encourages evidence and specificity
        prompt = f"""Generate a strong argument for the {position} position on '{topic}'.
        
        Make sure your argument includes specific evidence or examples that support your position.
        Avoid vague generalizations and focus on concrete, substantive points."""
        
        # If responding to a user argument, include that context
        if user_argument and user_argument.strip():
            prompt += f"\n\nRespond to this user argument: \"{user_argument}\""
            # Analyze the user argument to create a more targeted response
            system += "\n\nAddress the specific points raised by the user, identifying any weaknesses in their reasoning or evidence."
        
        # Use moderate temperature for balanced creativity and precision
        text, response_time = self.generate_text(prompt, system, 0.7, timeout)
        
        # Validate the response quality
        if len(text.strip()) < 50 or "I apologize" in text or "I cannot" in text:
            logging.warning("Poor quality argument generated, retrying with simplified prompt")
            # Fallback to simpler prompt
            simple_prompt = f"Generate an argument with specific evidence for the {position} position on: {topic}"
            text, response_time = self.generate_text(simple_prompt, system, 0.75, timeout)
        
        return text, response_time

    def generate_rebuttal(self, topic: str, user_argument: str, position: str, strategy: DebateStrategy, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate rebuttal for AI opponent using Gemma.
        
        Args:
            topic (str): Debate topic.
            user_argument (str): User's argument to counter.
            position (str): AI's position ('for' or 'against').
            strategy: Strategy object or dict with ethos, pathos, logos.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Rebuttal text and response time.
        """
        if not topic or not user_argument or not position or not strategy:
            logging.error("Invalid parameters for generate_rebuttal: topic=%s, user_argument=%s, position=%s, strategy=%s", 
                         topic, user_argument, position, strategy)
            return "Error: Invalid parameters for rebuttal generation", 0.0
        
        # Enhanced system prompt for more specific, evidence-based rebuttals
        system = f"""You are debating: '{topic}'. Your position: {position}.
        
        Create a powerful rebuttal that directly addresses the opponent's argument. Your rebuttal must:
        1. Specifically identify and target the weakest point in their argument
        2. Provide concrete evidence or examples that support your counter-argument
        3. Maintain logical consistency with your position
        4. Be concise but substantive (3-5 sentences)
        
        Do not use formatting markers or bullet points. Present your rebuttal as a cohesive paragraph."""
        
        ethos, pathos, logos = self._get_strategy_values(strategy)
        
        # Add rhetorical strategy guidance based on the debate strategy
        strategy_guidance = []
        if ethos > 0.6:
            strategy_guidance.append("Cite specific experts, studies, or established principles that contradict their point")
        if pathos > 0.6:
            strategy_guidance.append("Highlight the real-world impact or consequences of their flawed reasoning")
        if logos > 0.6:
            strategy_guidance.append("Identify logical fallacies or inconsistencies in their argument")
        
        if strategy_guidance:
            system += "\n\nRhetorical strategy: " + ". ".join(strategy_guidance) + "."
        
        # More specific prompt that encourages direct engagement with the user's argument
        prompt = f"""The opponent has argued: \"{user_argument}\".
        
        Create a strong rebuttal that defends the {position} position on {topic} by directly addressing their specific claims.
        Include at least one piece of evidence or example that supports your counter-argument."""
        
        # Use slightly higher temperature for more creative rebuttals
        text, response_time = self.generate_text(prompt, system, 0.75, timeout)
        
        # Validate the response quality
        if len(text.strip()) < 50 or "I apologize" in text or "I cannot" in text:
            logging.warning("Poor quality rebuttal generated, retrying with simplified prompt")
            # Fallback to simpler prompt
            simple_prompt = f"Counter this argument for the {position} position on {topic}: {user_argument}"
            text, response_time = self.generate_text(simple_prompt, system, 0.8, timeout)
        
        return text, response_time

    def generate_closing(self, topic: str, position: str, ai_arguments: List[DebateMove], strategy: DebateStrategy, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Generate closing statement for AI opponent using Gemma.
        
        Args:
            topic (str): Debate topic.
            position (str): AI's position ('for' or 'against').
            ai_arguments (List[DebateMove]): List of AI's previous arguments.
            strategy: Strategy object or dict with ethos, pathos, logos.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[str, float]: Closing statement and response time.
        """
        if not topic or not position or not strategy:
            logging.error("Invalid parameters for generate_closing: topic=%s, position=%s, ai_arguments=%s, strategy=%s", 
                         topic, position, ai_arguments, strategy)
            return "Error: Invalid parameters for closing statement", 0.0
        
        # Enhanced system prompt for more effective closing statements
        system = f"""You are concluding a debate on '{topic}'. Your position: {position}.
        
        Create a powerful closing statement that:
        1. Summarizes your strongest arguments and evidence
        2. Addresses key counterpoints from the opposition
        3. Reinforces why your position is more compelling
        4. Ends with a memorable concluding thought
        
        Keep your closing statement concise (4-6 sentences) and impactful without any formatting markers."""
        
        ethos, pathos, logos = self._get_strategy_values(strategy)
        
        # Add rhetorical strategy guidance based on the debate strategy
        strategy_guidance = []
        if ethos > 0.6:
            strategy_guidance.append("Emphasize the credibility of your sources and expertise supporting your position")
        if pathos > 0.6:
            strategy_guidance.append("Appeal to shared values and the emotional impact of your position")
        if logos > 0.6:
            strategy_guidance.append("Highlight the logical consistency and evidence-based nature of your arguments")
        
        if strategy_guidance:
            system += "\n\nRhetorical strategy: " + ". ".join(strategy_guidance) + "."
        
        # Extract key arguments and organize them by type
        arguments = []
        rebuttals = []
        
        for arg in ai_arguments:
            if isinstance(arg, DebateMove):
                content = arg.get_content()
                move_type = arg.get_move_type()
                
                if content and isinstance(content, str):
                    summary = content[:75] + "..." if len(content) > 75 else content
                    if move_type == "argument":
                        arguments.append(summary)
                    elif move_type == "refutation":
                        rebuttals.append(summary)
        
        # Create a more detailed prompt with specific argument summaries
        prompt = f"""Generate a closing statement for the {position} position on '{topic}'.
        
        Your key arguments were:
        {' '.join(['- ' + arg for arg in arguments[:3]]) if arguments else 'Your main points throughout the debate'}
        
        Your key rebuttals were:
        {' '.join(['- ' + reb for reb in rebuttals[:2]]) if rebuttals else 'Your responses to the opponent\'s arguments'}
        
        Create a compelling closing statement that ties these points together and reinforces why the {position} position is stronger.
        End with a memorable concluding thought."""
        
        # Use moderate temperature for balanced creativity and coherence
        text, response_time = self.generate_text(prompt, system, 0.65, timeout)
        
        # Validate the response quality
        if len(text.strip()) < 50 or "I apologize" in text or "I cannot" in text:
            logging.warning("Poor quality closing statement generated, retrying with simplified prompt")
            # Fallback to simpler prompt
            simple_prompt = f"Generate a closing statement for the {position} position on {topic}, summarizing your key arguments and why your position is stronger."
            text, response_time = self.generate_text(simple_prompt, system, 0.7, timeout)
        
        return text, response_time

    def evaluate_argument(self, argument: str, topic: str, timeout: Optional[int] = None) -> Tuple[float, float]:
        """
        Evaluate an argument's effectiveness.
        
        Args:
            argument (str): Argument to evaluate.
            topic (str): Debate topic.
            timeout (int, optional): Request timeout in seconds. Defaults to self.timeout.
        
        Returns:
            Tuple[float, float]: Score (0.0 to 1.0) and response time.
        """
        if not argument or not topic:
            logging.error("Invalid parameters for evaluate_argument: argument=%s, topic=%s", argument, topic)
            return 0.5, 0.0
        
        # Check cache
        cache_key = f"{topic}_{argument[:100]}"  # Limit key length
        if cache_key in self.evaluated_arguments:
            score = self.evaluated_arguments[cache_key]
            logging.debug("Retrieved cached evaluation for argument: %s, score: %.2f", argument[:50], score)
            return score, 0.0
        
        # Enforce cache limit
        if len(self.evaluated_arguments) >= self.cache_limit:
            self.evaluated_arguments.pop(next(iter(self.evaluated_arguments)))
            logging.debug("Cleared oldest cache entry to maintain limit")
        
        system = "You are an expert debate judge. Rate this argument from 0 to 1 based on clarity, relevance, and strength. Return only a number between 0 and 1 (e.g., 0.7)"
        prompt = f"Evaluate this argument for the topic '{topic}': {argument}"
        text, response_time = self.generate_text(prompt, system, 0.7, timeout)
        
        try:
            # Extract number with more robust parsing
            match = re.search(r'(\d*\.?\d+)', text)
            if match:
                score = float(match.group(1))
                score = score / 10 if score > 1 else score
                score = max(0.0, min(1.0, score))
                self.evaluated_arguments[cache_key] = score
                logging.warning("Evaluated argument for topic '%s'. Score: %.2f", topic, score)
                return score, response_time
            else:
                logging.warning("No numerical score found in text: %s", text)
                self.evaluated_arguments[cache_key] = 0.5
                return 0.5, response_time
        except (AttributeError, ValueError) as e:
            logging.warning("Could not parse score from text: %s, error: %s", text, str(e))
            self.evaluated_arguments[cache_key] = 0.5
            return 0.5, response_time

    def get_model_name(self) -> str:
        """Get the name of the Gemma model."""
        return self.model
        
    def generate_opening_statement(self, user_opening: str, topic: str, stance: str, timeout: Optional[int] = None) -> str:
        """
        Generate an opening statement for the AI in a debate without providing feedback.
        
        Args:
            user_opening (str): The user's opening statement
            topic (str): The debate topic
            stance (str): The AI's stance ('for' or 'against')
            timeout (Optional[int], optional): Request timeout in seconds. Defaults to None.
            
        Returns:
            str: The AI's opening statement without feedback
        """
        try:
            logging.info(f"Generating AI opening statement for topic: {topic}, stance: {stance}")
            
            # Create a strategy object with balanced values
            from strategy_ga import DebateStrategy
            strategy = DebateStrategy()
            
            # Generate the opening statement using the existing method
            opening_text, response_time = self.generate_opening(topic, stance, strategy, timeout)
            
            if not opening_text or len(opening_text.strip()) < 50:
                logging.warning(f"Generated opening statement is too short or empty: {opening_text}")
                opening_text = f"As the {stance} side on {topic}, I argue that standardized testing {'is' if stance == 'for' else 'is not'} an effective measure of student intelligence. Research shows that {'these tests provide consistent metrics across diverse populations' if stance == 'for' else 'these tests fail to capture many forms of intelligence and are culturally biased'}. I will elaborate on this position with evidence throughout our debate."
            
            logging.info(f"Successfully generated AI opening statement ({len(opening_text)} chars) in {response_time:.2f}s")
            return opening_text
        except Exception as e:
            logging.error(f"Error generating AI opening statement: {str(e)}", exc_info=True)
            # Return a fallback opening statement
            return f"As the {stance} side on {topic}, I argue that standardized testing {'is' if stance == 'for' else 'is not'} an effective measure of student intelligence. I will provide detailed points throughout the debate."

    def generate_feedback(self, debate_state, move, suppress_questions=False, timeout: Optional[int] = None) -> Tuple[Optional[str], float]:
        """
        Generate feedback for a debate move using Gemma.
        
        Args:
            debate_state: Current debate state.
            move: Move to evaluate.
            suppress_questions: If True, feedback will not include questions.
            timeout: Maximum time for feedback generation.
        
        Returns:
            Tuple[Optional[str], float]: Feedback text and response time.
        """
        if not debate_state or not move:
            logging.error("Invalid debate state or move: state=%s, move=%s", debate_state, move)
            return None, 0.0

        start_time = time.perf_counter()
        try:
            topic = debate_state.get_topic()
            phase = debate_state.get_phase()
            move_content = move.get_content()
            move_type = move.get_move_type()
            source = move.get_source()
            
            # Create phase-specific feedback prompts
            phase_specific_guidance = {
                "OPENING": "Evaluate how well the opening statement establishes the position and previews key arguments.",
                "ARGUMENTS": "Assess the quality of evidence, logical structure, and persuasiveness of the argument.",
                "REFUTATION": "Evaluate how directly the rebuttal addresses the opponent's points and the strength of counter-evidence provided.",
                "CLOSING": "Assess how effectively the closing statement summarizes key points and reinforces the overall position."
            }
            
            # Get specific guidance for this phase
            specific_guidance = phase_specific_guidance.get(phase, "Evaluate the overall quality and persuasiveness of this contribution.")
            
            # Create a more structured system prompt
            system = f"""You are an expert debate coach providing specific, actionable feedback on a {move_type} during the {phase} phase of a debate on '{topic}'.
            
            Your feedback must include:
            1. One specific strength of the {move_type} (be precise about what worked well)
            2. One specific weakness or area for improvement (be precise about what could be better)
            3. One concrete, actionable suggestion for improvement
            
            {specific_guidance}
            
            Keep your feedback concise, specific, and focused on helping the debater improve."""
            
            # Always suppress questions in feedback
            system += "\n\nDO NOT include any questions in your feedback."
                
            # Get previous moves to provide context
            previous_moves = [m for m in debate_state.get_moves() if m != move][-3:] # Last 3 moves for context
            previous_context = ""
            if previous_moves:
                previous_context = "\n\nContext from previous debate moves:\n"
                for i, prev_move in enumerate(previous_moves):
                    previous_context += f"Move {i+1} ({prev_move.get_source()}): {prev_move.get_content()[:100]}...\n"
            
            # Create a more specific prompt
            prompt = f"""Topic: {topic}
            Phase: {phase}
            Move type: {move_type}
            Source: {source}
            Content: {move_content}
            {previous_context}
            
            Provide specific, constructive feedback on this {move_type}'s strengths and weaknesses.
            Focus on evidence quality, reasoning structure, and persuasive techniques.
            Be specific about what worked well and what could be improved."""
            
            # Use a slightly higher temperature for more varied feedback
            feedback, response_time = self.generate_text(prompt, system, 0.75, timeout)
            
            # Validate feedback quality
            if not feedback or len(feedback.strip()) < 50 or "I apologize" in feedback or "I cannot" in feedback:
                logging.warning("Low quality feedback generated, retrying with simplified prompt")
                simple_prompt = f"Evaluate this {move_type} for the topic '{topic}': {move_content}"
                feedback, response_time = self.generate_text(simple_prompt, system, 0.7, timeout)
            
            if feedback:
                logging.warning("Generated feedback: %s...", feedback[:50])
            else:
                logging.warning("No feedback generated for move: %s", move_content[:50])
                feedback = f"Your {move_type} has some strong points, but could be improved with more specific evidence and clearer structure."
                
            return feedback, response_time
        except Exception as e:
            logging.error("Error generating feedback: %s", str(e))
            return f"Your {move_type} makes some valid points. For improvement, consider adding more specific evidence and addressing counter-arguments directly.", time.perf_counter() - start_time