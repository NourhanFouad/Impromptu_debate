import logging
import time
import random
import re
from typing import Dict, Any, List, Optional
import os
import atexit
import logging
import traceback
import time

# Safe import and path handling
try:
    import sys
    base_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
except ImportError as e:
    logging.error(f"Failed to import sys: {e}")
    base_dir = os.getcwd()

from debate_state import DebateState
from debate_move import DebateMove
from strategy_ga import GeneticStrategy, DebateStrategy
from strategy_as import ArgumentationStrategy
from llm_llama import LLaMAInterface
from llm_gemma import GemmaInterface
from llm_phi import PhiInterface

# Configure logging with file and optional stdout handlers
def setup_logging():
    """Configure logging with file and optional stdout handlers."""
    for handler in logging.getLogger().handlers[:]:
        logging.getLogger().removeHandler(handler)
        handler.close()

    handlers = []
    try:
        file_handler = logging.FileHandler('debate_manager.log', mode='a', encoding='utf-8')
        handlers.append(file_handler)
    except (PermissionError, OSError) as e:
        logging.error(f"Failed to create FileHandler: {e}. Falling back to temporary file.")
        import tempfile
        temp_file = os.path.join(tempfile.gettempdir(), 'debate_manager.log')
        file_handler = logging.FileHandler(temp_file, mode='a', encoding='utf-8')
        handlers.append(file_handler)
        logging.warning(f"Using temporary log file: {temp_file}. Please check write permissions for 'debate_manager.log'.")

    try:
        if sys.stdout is not None:
            stream_handler = logging.StreamHandler(sys.stdout)
            handlers.append(stream_handler)
    except Exception as e:
        logging.warning(f"Failed to create StreamHandler: {e}. Continuing without stdout logging.")

    logging.basicConfig(
        level=logging.WARNING,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True
    )

    def close_handlers():
        for handler in logging.getLogger().handlers:
            try:
                handler.close()
            except Exception:
                pass
    atexit.register(close_handlers)

# Add filter to block repetitive phase-related logs
class PhaseLogFilter(logging.Filter):
    def filter(self, record):
        blocked_phrases = [
            "Analyzed argument with phase: ",
            "Generated strategy for phase: ",
            "Phase set to: ",
            "Recorded performance for move: ",
            "Evaluated argument for phase: "
        ]
        return not any(phrase in record.getMessage() for phrase in blocked_phrases)

setup_logging()
logging.getLogger().addFilter(PhaseLogFilter())

class DebateManager:
    """Manages debate sessions, integrating state, strategies, and LLMs."""
    
    def __init__(self):
        self.debate_states: Dict[str, DebateState] = {}
        self.strategy_ga = GeneticStrategy()
        self.strategy_as = ArgumentationStrategy()
        self.models = {
            "gemma2": GemmaInterface(),
            "llama": LLaMAInterface(),  # Kept as fallback but not actively used
            "phi": PhiInterface()       # Kept as fallback but not actively used
        }
        self.processed_moves = set()
        self.response_cache = {}  # Cache for AI responses to similar inputs
        self.max_round_time = 600.0
        self.max_retries = 3  # Reduced retries to improve responsiveness
        self.model_timeouts = {
            "gemma2": 180,  # Increased timeout for Gemma to ensure quality responses
            "llama": 90,   # Kept as fallback but not actively used
            "phi": 60      # Kept as fallback but not actively used
        }
        logging.warning("DebateManager initialized with LLaMA, Gemma2, and Phi models with optimized timeouts")

    def _is_valid_input(self, user_input: str) -> bool:
        """Check if user input is valid (not weak or repetitive)."""
        if not user_input.strip() or len(user_input.strip()) < 5:
            return False
        if user_input.strip().isnumeric():
            return False
        return True

    def _check_input_relevance(self, user_input: str, topic: str) -> bool:
        """Check if user input is relevant to the debate topic using LLaMA."""
        # Preliminary check to reduce reliance on LLaMA
        if topic.lower() in user_input.lower() or len(user_input) > 20:
            logging.info(f"User input deemed relevant based on preliminary check: {user_input[:50]}...")
            return True

        # Prepare prompt for LLaMA
        prompt = (
            f"Topic: {topic}\n"
            f"User Input: {user_input}\n"
            f"Is the user input relevant to the topic? Respond with 'Relevant' or 'Irrelevant'."
        )
        try:
            response, _ = self.models["llama"].generate_text(
                prompt=prompt,
                system="You are a relevance checker for debate topics.",
                temperature=0.5,
                timeout=180
            )
            response = response.strip().lower()
            return response in ["relevant", "yes", "true"]
        except Exception as e:
            logging.error(f"Failed to check input relevance: {str(e)}")
            return topic.lower() in user_input.lower() or len(user_input) > 20

    def _clean_input(self, user_input: str) -> str:
        """Clean user input by removing unwanted characters or prefixes."""
        cleaned_input = user_input.strip()
        if cleaned_input and cleaned_input[0].lower() in ['a', 'b', 'c'] and len(cleaned_input) > 1:
            cleaned_input = cleaned_input[1:].strip()
        cleaned_input = ' '.join(cleaned_input.split())
        cleaned_input = cleaned_input.strip('.,:;!?')
        return cleaned_input

    def _generate_feedback(self, move: DebateMove, debate_state: DebateState, context: Dict[str, Any] = None) -> str:
        """Generate feedback for a debate move using Phi model.
        
        Args:
            move: The debate move to generate feedback for
            debate_state: The current state of the debate
            context: Optional context dictionary with additional parameters like suppress_questions
            
        Returns:
            Feedback string for the move
        """
        try:
            # Always use Phi model for feedback
            model_name = "phi"
            
            # Pass suppress_questions flag to the model if present in context
            kwargs = {
                "debate_state": debate_state,
                "move": move,
                "suppress_questions": context.get("suppress_questions", False) if context else False
            }
            
            feedback, feedback_time = self.models[model_name].generate_feedback(**kwargs)
            logging.warning(f"Generated feedback in {feedback_time:.2f}s")
            
            if isinstance(feedback, tuple):
                feedback = feedback[0]
            if not feedback:
                feedback = "No feedback available"
            return feedback
        except Exception as e:
            logging.error(f"Error generating feedback: {str(e)}")
            return "Feedback unavailable due to error"
            
    def _generate_fallback_response(self, user_move=None, debate_state=None) -> str:
        """Generate a fallback response when AI models fail."""
        try:
            # If we have a user move and debate state, try to generate a contextual fallback
            if user_move and debate_state:
                topic = debate_state.get_topic()
                phase = debate_state.get_phase()
                position = debate_state.get_ai_position()
                
                # Create different fallbacks based on debate phase
                if phase == "opening":
                    return f"I'd like to present my position on {topic}. While I understand there may be different perspectives, I believe that {position} because it aligns with core principles of fairness and practicality. I look forward to a productive debate on this important topic."
                
                elif phase == "argument":
                    return f"Regarding {topic}, I maintain that {position} is the more defensible position. This view is supported by general consensus among experts and practical considerations. I acknowledge there are counterpoints, but the weight of evidence favors this perspective."
                
                elif phase == "refutation":
                    return f"While I understand your perspective on {topic}, I must respectfully disagree. The position that {position} remains stronger when we consider the broader context and long-term implications. Your points have merit but don't fully address the core issues at stake."
                
                elif phase == "closing":
                    return f"In conclusion, I've demonstrated why {position} is the more compelling position on {topic}. The arguments presented support this view from multiple angles - practical implementation, ethical considerations, and long-term outcomes. Thank you for this engaging debate."
                
                else:
                    return f"I believe that {position} regarding {topic} is the more defensible position based on available evidence and reasoning."
            
            # Generic fallback if we don't have context
            return "I apologize, but I'm having trouble formulating a response at the moment. Let's continue our debate with your next point."
            
        except Exception as e:
            logging.error(f"Error generating fallback response: {str(e)}")
            return "I apologize for the technical difficulty. Please continue with your argument, and I'll respond appropriately."
        
        # Analyze content based on move type
        if move_type == "opening_statement":
            if word_count < 30:
                feedback.append("Weakness: Your opening statement is too brief to establish your position clearly.")
                feedback.append("Improvement: Expand your opening with a clear thesis and preview of your main points.")
            else:
                feedback.append("Strength: You've provided an opening statement that establishes your position.")
                if "because" not in content.lower() and "since" not in content.lower():
                    feedback.append("Improvement: Include reasoning that explains WHY you hold this position.")
        
        elif move_type == "argument":
            # More specific feedback for arguments
            if word_count < 20:
                feedback.append("Weakness: Your argument is too brief to be fully developed.")
                feedback.append("Improvement: Expand your point with specific examples or evidence.")
            else:
                feedback.append("Strength: You've presented an argument related to the topic.")
                
            # Check for evidence and examples
            has_evidence = any(term in content.lower() for term in ["study", "research", "according to", "evidence", "data", "statistics", "percent", "%"])
            has_examples = any(term in content.lower() for term in ["example", "instance", "case", "such as", "for instance"])
            
            if not has_evidence:
                feedback.append("Improvement: Support your argument with specific data, research, or expert opinions.")
            if not has_examples:
                feedback.append("Improvement: Include concrete examples that illustrate your point.")
        
        elif move_type == "refutation":
            # Feedback for rebuttals
            if word_count < 20:
                feedback.append("Weakness: Your rebuttal is too brief to effectively counter the opposing argument.")
            
            # Check for counterargument structure
            has_acknowledgment = any(term in content.lower() for term in ["while", "although", "though", "however", "despite", "granted"])
            if not has_acknowledgment:
                feedback.append("Improvement: Start by acknowledging the opponent's point before countering it.")
                feedback.append("Example: 'While X may seem valid, it fails to consider Y...'")
        
        elif move_type == "closing_statement":
            # Feedback for closing statements
            if word_count < 30:
                feedback.append("Weakness: Your closing statement is too brief to effectively summarize your position.")
                feedback.append("Improvement: Summarize your key points and restate why your position is stronger.")
            else:
                feedback.append("Strength: You've provided a closing statement that wraps up your arguments.")
        
        # If no specific feedback was generated, provide general feedback
        if not feedback:
            feedback.append("Strength: Your point addresses the topic.")
            feedback.append("Improvement: Consider adding specific examples or evidence to strengthen your argument.")
            feedback.append("Tip: Connecting your points directly to the topic will make your argument more persuasive.")
            
        return "\n".join(feedback)

    def _clean_topic(self, topic: str) -> str:
        """Clean a debate topic by removing unwanted prefixes, markdown, and explanations."""
        if not topic:
            return ""
        clean = re.sub(r'^\d+\.?\s*[\*\[\]]*', '', topic)
        clean = re.sub(r'\*+', '', clean)
        clean = re.sub(r'[\[\]]+', '', clean)
        clean = clean.rstrip('."')
        clean = re.split(r'\s*[:]+', clean)[0].strip()
        skip_patterns = [
            r'here are.*topics',
            r'below are.*topics',
            r'following are.*topics',
            r'these topics.*',
            r'thought-provoking.*',
            r'related to.*',
            r'concise.*trending.*topics',
            r'topics.*generated',
            r'argument.*favor.*',
            r'argument.*against.*',
        ]
        for pattern in skip_patterns:
            if re.search(pattern, clean.lower(), re.IGNORECASE):
                return ""
        return clean

    def advance_phase(self, debate_id: str, phase: str) -> None:
        """Advance debate to the specified phase."""
        if debate_id not in self.debate_states:
            logging.error(f"Debate ID not found: {debate_id}")
            raise ValueError(f"Debate {debate_id} not found")
        debate_state = self.debate_states[debate_id]
        valid_phases = ["PREPARATION", "OPENING", "ARGUMENTS", "REFUTATION", "CLOSING", "COMPLETED"]
        if phase not in valid_phases:
            logging.error(f"Invalid phase: {phase}")
            raise ValueError(f"Invalid phase: {phase}")
        debate_state.set_phase(phase)
        logging.warning(f"Phase advanced to {phase} for debate {debate_id}")

    def sync_phase(self, debate_id: str) -> Dict[str, Any]:
        """Sync debate phase to ensure timely transitions."""
        start_time = time.perf_counter()
        if debate_id not in self.debate_states:
            logging.error(f"Debate ID not found: {debate_id}")
            return {"error": f"Debate ID not found: {debate_id}"}
        
        debate = self.debate_states[debate_id]
        current_phase = debate.get_phase()
        valid_phases = ["PREPARATION", "OPENING", "ARGUMENTS", "REFUTATION", "CLOSING", "COMPLETED"]
        
        if current_phase not in valid_phases:
            logging.warning(f"Unexpected phase detected: {current_phase}. Resetting to ARGUMENTS")
            debate.set_phase("ARGUMENTS")
        elif current_phase == "OPENING":
            # Check if both user and AI have provided opening statements
            user_opening = False
            ai_opening = False
            for move in debate.get_moves():
                if move.get_move_type() == "opening_statement":
                    if move.get_source() == "user":
                        user_opening = True
                    elif move.get_source() == "ai":
                        ai_opening = True
            
            # If both have provided opening statements, advance to ARGUMENTS phase
            if user_opening and ai_opening:
                logging.warning(f"Both opening statements detected but still in OPENING phase. Advancing to ARGUMENTS.")
                debate.set_phase("ARGUMENTS")
        elif current_phase == "ARGUMENTS":
            # Check if both user and AI have provided enough arguments
            user_arguments = debate.move_counts["user"].get("argument", 0)
            ai_arguments = debate.move_counts["ai"].get("argument", 0)
            
            # Log the current argument counts
            logging.warning(f"Current argument counts - User: {user_arguments}, AI: {ai_arguments}")
            
            # If both have provided enough arguments, advance to REFUTATION phase
            if user_arguments >= 3 and ai_arguments >= 3:
                logging.warning(f"Both sides have completed arguments. Advancing to REFUTATION phase.")
                debate.set_phase("REFUTATION")
        elif current_phase == "REFUTATION":
            # Check if we have enough refutations from both sides
            user_refutations = debate.move_counts["user"].get("refutation", 0)
            ai_refutations = debate.move_counts["ai"].get("refutation", 0)
            
            # Log the current refutation counts
            logging.warning(f"Current refutation counts - User: {user_refutations}, AI: {ai_refutations}")
            
            # Only advance if both sides have completed their refutations or time has expired
            if (user_refutations >= 3 and ai_refutations >= 3) or debate.get_time_remaining() <= 0:
                logging.warning(f"Refutation phase complete with user_refutations={user_refutations}, ai_refutations={ai_refutations}, advancing to CLOSING")
                debate.set_phase("CLOSING")
        
        debate.update_state()
        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Phase synced for debate {debate_id}: {debate.get_phase()}, time={elapsed_time:.2f}s")
        return self.get_debate_state(debate_id)

    def suggest_topics(self, user_suggestion: str) -> List[str]:
        """Suggest 5 clean debate topics based on user suggestion using LLaMA."""
        start_time = time.perf_counter()
        if not user_suggestion:
            return self.get_topics()

        system_prompt = """You are a debate topic generator. Generate exactly 5 concise, trending,
        and controversial debate topics based on the keyword '{keyword}'. Return only the topics as a
        numbered list (e.g., 1. Topic name) without any introductory text, explanations, arguments,
        or additional questions. Each topic should be a single, clear statement."""
        
        prompt = f"Generate 5 debate topics based on the keyword '{user_suggestion}'"
        topics = []
        
        for attempt in range(self.max_retries):
            try:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} to generate topics with LLaMA")
                response, response_time = self.models["llama"].generate_text(
                    prompt=prompt,
                    system=system_prompt.format(keyword=user_suggestion),
                    timeout=180
                )
                
                for line in response.split('\n'):
                    clean_topic = self._clean_topic(line.strip())
                    if clean_topic and clean_topic not in topics:
                        topics.append(clean_topic)
                
                topics = list(dict.fromkeys(topics))
                break
            except Exception as e:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {str(e)}")
                if attempt + 1 == self.max_retries:
                    logging.error(f"Failed to generate topics with LLaMA after {self.max_retries} attempts")
        
        default_topics = [
            f"Should {user_suggestion} be mandatory for all?",
            f"Is {user_suggestion} overhyped in modern society?",
            f"Does {user_suggestion} improve quality of life?",
            f"Should governments regulate {user_suggestion}?",
            f"Is {user_suggestion} a right or a privilege?"
        ]
        
        while len(topics) < 5:
            for default in default_topics:
                if default not in topics:
                    topics.append(default)
                    break
        
        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Topics suggested in {elapsed_time:.2f}s: {topics}")
        return topics[:5]

    def get_topics(self) -> List[str]:
        """Return 5 clean default debate topics using LLaMA."""
        start_time = time.perf_counter()
        system_prompt = """You are a debate topic generator. Generate exactly 5 concise, trending,
        and controversial debate topics. Return only the topics as a numbered list (e.g., 1. Topic name)
        without any introductory text, explanations, arguments, or additional questions. Each topic
        should be a single, clear statement."""
        
        prompt = "Generate 5 diverse debate topics"
        topics = []
        
        for attempt in range(self.max_retries):
            try:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} to get default topics")
                response, response_time = self.models["llama"].generate_text(
                    prompt=prompt,
                    system=system_prompt,
                    timeout=180
                )
                
                for line in response.split('\n'):
                    clean_topic = self._clean_topic(line.strip())
                    if clean_topic and clean_topic not in topics:
                        topics.append(clean_topic)
                
                topics = list(dict.fromkeys(topics))
                break
            except Exception as e:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {str(e)}")
                if attempt + 1 == self.max_retries:
                    logging.error(f"Failed to get default topics after {self.max_retries} attempts")
        
        default_topics = [
            "Should AI replace human judges?",
            "Is social media harmful to society?",
            "Should college education be free?",
            "Is remote work better than office work?",
            "Should animals have the same rights as humans?"
        ]
        
        while len(topics) < 5:
            for default in default_topics:
                if default not in topics:
                    topics.append(default)
                    break

        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Topics suggested in {elapsed_time:.2f}s: {topics}")
        return topics[:5]

    def suggest_topics(self, user_suggestion: str) -> List[str]:
        """Suggest 5 clean debate topics based on user suggestion using LLaMA."""
        start_time = time.perf_counter()
        system_prompt = """You are a debate topic generator. Generate exactly 5 concise, trending,
        and controversial debate topics based on the keyword '{keyword}'. Return only the topics as a
        numbered list (e.g., 1. Topic name) without any introductory text, explanations, arguments,
        or additional questions. Each topic should be a single, clear statement."""
        
        prompt = f"Generate 5 debate topics based on the keyword '{user_suggestion}'"
        topics = []
        
        for attempt in range(self.max_retries):
            try:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} to generate topics with LLaMA")
                response, response_time = self.models["llama"].generate_text(
                    prompt=prompt,
                    system=system_prompt.format(keyword=user_suggestion),
                    timeout=180
                )
                
                for line in response.split('\n'):
                    clean_topic = self._clean_topic(line.strip())
                    if clean_topic and clean_topic not in topics:
                        topics.append(clean_topic)
                
                topics = list(dict.fromkeys(topics))
                break
            except Exception as e:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {str(e)}")
                if attempt + 1 == self.max_retries:
                    logging.error(f"Failed to generate topics with LLaMA after {self.max_retries} attempts")
        
        default_topics = [
            f"Should {user_suggestion} be mandatory for all?",
            f"Is {user_suggestion} overhyped in modern society?",
            f"Does {user_suggestion} improve quality of life?",
            f"Should governments regulate {user_suggestion}?",
            f"Is {user_suggestion} a right or a privilege?"
        ]
        
        while len(topics) < 5:
            for default in default_topics:
                if default not in topics:
                    topics.append(default)
                    break
        
        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Topics suggested in {elapsed_time:.2f}s: {topics}")
        return topics[:5]
    def start_debate(self, debate_id: str = None, user_id: str = None, topic: str = None, user_position: str = None, ai_position: str = None, model_preference: str = None):
        """Start a new debate session with the specified parameters.
        
        Args:
            debate_id: Unique identifier for the debate
            user_id: User identifier
            topic: The debate topic
            user_position: User's position (for/against)
            ai_position: AI's position (for/against), defaults to opposite of user
            model_preference: Preferred model to use for this debate (gemma2, llama, phi)
            
        Returns:
            Dictionary with debate information
        """
        start_time = time.perf_counter()
        
        # Generate debate_id if not provided
        if not debate_id:
            debate_id = f"debate_{int(time.time())}_{random.randint(1000, 9999)}"
        
        if not user_id:
            logging.error("User ID is required")
            raise ValueError("User ID must be provided")
        if not topic:
            topic = random.choice(self.get_topics())
        if not user_position:
            logging.error("User position must be provided")
            raise ValueError("User position must be provided (for/against)")
        if not ai_position:
            ai_position = "against" if user_position.lower() == "for" else "for"

        valid_positions = ["for", "against"]
        if user_position not in valid_positions or ai_position not in valid_positions:
            logging.error(f"Invalid positions: user={user_position}, ai={ai_position}")
            raise ValueError("Positions must be either 'for' or 'against'")
        if user_position == ai_position:
            logging.error(f"User and AI positions must be different: {user_position}")
            raise ValueError("User and AI positions must be different")

        debate_state = DebateState(
            debate_id=debate_id,
            user_id=user_id,
            topic=topic,
            user_position=user_position,
            ai_position=ai_position
        )
        self.debate_states[debate_id] = debate_state

        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Debate started: {debate_id}, topic={topic}, time={elapsed_time:.2f}s")
        return {
            "debate_id": debate_id,
            "topic": topic,
            "user_position": user_position,
            "ai_position": ai_position,
            "phase": debate_state.get_phase(),
            "instructions": "Use the next 30 seconds to prepare your arguments",
            "time_remaining": debate_state.get_time_remaining()
        }

    def get_debate_state(self, debate_id: str) -> Optional[DebateState]:
        """Get the current state of a debate.
        
        Args:
            debate_id: The unique identifier for the debate
            
        Returns:
            The DebateState object if found, or None if not found
        """
        start_time = time.perf_counter()
        if not debate_id or debate_id not in self.debate_states:
            logging.error(f"Debate ID not found: {debate_id}")
            return None
        
        debate_state = self.debate_states[debate_id]
        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Debate state retrieved for {debate_id} in {elapsed_time:.2f}s")
        return debate_state

    def process_opening_statement(self, debate_id: str, user_input: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process opening statements using Gemma for AI response.
        
        Args:
            debate_id: The ID of the debate session
            user_input: The user's opening statement
            context: Optional dictionary with additional context like model_preference
            
        Returns:
            Dictionary with AI response, feedback, and other metadata
        """
        start_time = time.perf_counter()
        if debate_id not in self.debate_states:
            logging.error(f"Debate ID {debate_id} not found")
            return {"error": "Debate not found"}

        debate_state = self.debate_states[debate_id]
        user_input = self._clean_input(user_input)
        
        # Process user input
        if not self._is_valid_input(user_input):
            logging.warning("Invalid user input for opening statement, treating as empty")
            user_input = "No opening statement provided"
            user_confidence = 0.0
        elif not self._check_input_relevance(user_input, debate_state.get_topic()):
            logging.warning("User input is irrelevant to the topic for opening statement")
            user_input = "Input is irrelevant to the topic"
            user_confidence = 0.0
        else:
            user_confidence = 0.5

        # Check for duplicate user input
        move_key = f"{debate_id}_user_opening_{debate_state.get_phase()}_{hash(user_input)}"
        if move_key in self.processed_moves:
            logging.warning(f"Duplicate opening statement detected: {user_input[:50]}...")
            return {"error": "Duplicate opening statement detected"}

        # Add user move to debate state
        try:
            analysis_result = self.strategy_as.analyze_argument(user_input, "opening_statement")
            user_move = DebateMove(
                move_type=analysis_result["type"],
                confidence=user_confidence,
                content=user_input,
                source="user"
            )
            debate_state.add_move(user_move, "user")
            self.processed_moves.add(move_key)
        except Exception as e:
            logging.error(f"Error analyzing user opening: {str(e)}")
            user_move = DebateMove("opening_statement", 0.0, "Default user opening due to error", source="user")
            debate_state.add_move(user_move, "user")
        
        # Get model preference from context if provided
        model_preference = "gemma2"  # Default to Gemma
        if context and "model_preference" in context:
            model_preference = context["model_preference"]
        
        # Generate AI opening statement using Gemma
        ai_response = ""
        response_time = 0.0
        feedback = ""
        
        # Try to generate AI opening statement
        for attempt in range(self.max_retries):
            try:
                # Use Gemma model for response generation
                start_response_time = time.perf_counter()
                logging.info(f"Attempt {attempt+1}/{self.max_retries} to generate AI opening statement")
                
                # Get the topic and AI position
                topic = debate_state.get_topic()
                ai_position = debate_state.get_ai_position()
                
                # Generate the AI opening statement
                ai_response = self.models["gemma2"].generate_opening_statement(
                    user_opening=user_input,
                    topic=topic,
                    stance=ai_position,
                    timeout=180
                )
                response_time = time.perf_counter() - start_response_time
                
                if not ai_response or len(ai_response.strip()) < 50:
                    logging.warning(f"Generated AI opening is too short: {ai_response}")
                    continue
                
                # Evaluate the AI response using LLaMA (for evaluation only)
                eval_result = self.models["llama"].evaluate_argument(
                    argument=ai_response,
                    topic=debate_state.get_topic(),
                    timeout=180
                )
                ai_confidence = 0.5
                if isinstance(eval_result, tuple):
                    ai_confidence, _ = eval_result
                elif isinstance(eval_result, (int, float)):
                    ai_confidence = float(eval_result)
                
                # Create AI move and add to debate state
                ai_move = DebateMove(
                    move_type="opening_statement",
                    confidence=ai_confidence,
                    content=ai_response,
                    source="ai",
                    response_time=response_time
                )
                debate_state.add_move(ai_move, "ai")
                break
            except Exception as e:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {str(e)}")
                if attempt + 1 == self.max_retries:
                    logging.error(f"Failed to generate AI opening after {self.max_retries} attempts")

        # Ensure ai_move is defined in all cases
        if not ai_response:
            logging.error("All models failed to generate AI opening")
            ai_response = "Default AI opening due to error"
            ai_move = DebateMove("opening_statement", 0.0, ai_response, source="ai", response_time=0.0)
            debate_state.add_move(ai_move, "ai")

        # Update strategy if we have a valid AI move
        if 'ai_move' in locals():
            move_key_ai = f"{debate_id}_ai_opening_{debate_state.get_phase()}_{hash(ai_response)}"
            if move_key_ai not in self.processed_moves:
                effectiveness = ai_move.get_confidence()
                self.strategy_ga.update_strategy(ai_move, effectiveness, debate_state)
                self.strategy_as.update_strategy(ai_move, effectiveness, debate_state)
                self.processed_moves.add(move_key_ai)

        # Explicitly advance to ARGUMENTS phase after both opening statements are processed
        if debate_state.get_phase() == "OPENING":
            debate_state.set_phase("ARGUMENTS")
            logging.warning(f"Explicitly advancing debate {debate_id} to ARGUMENTS phase after opening statements")
        
        debate_state.update_state()
        
        elapsed_time = time.perf_counter() - start_time
        if elapsed_time > self.max_round_time:
            logging.warning(f"Opening statement processing exceeded time limit: {elapsed_time:.2f}s")
        
        logging.warning(f"Opening statement processed for {debate_id} in {elapsed_time:.2f}s")
        
        # Check if we should suppress feedback based on context
        suppress_feedback = False
        if context and "suppress_feedback" in context:
            suppress_feedback = context["suppress_feedback"]
        
        # Return the result without feedback if requested
        if suppress_feedback:
            return {
                "ai_opening": ai_response,
                "response_time": response_time,
                "debate_state": self.get_debate_state(debate_id)
            }
        else:
            # Generate feedback for the opening statements
            try:
                feedback_start = time.perf_counter()
                feedback = self.models["llama"].generate_feedback(
                    debate_state=debate_state,
                    move=ai_move,
                    timeout=180
                )[0] or "No feedback available."
                feedback_time = time.perf_counter() - feedback_start
                logging.info(f"Feedback generated in {feedback_time:.2f}s")
            except Exception as e:
                logging.error(f"Error generating feedback: {str(e)}")
                feedback = "Unable to generate feedback due to an error."
            
            return {
                "ai_opening": ai_response,
                "response_time": response_time,
                "feedback": feedback,
                "debate_state": self.get_debate_state(debate_id)
            }

    def process_user_input(self, debate_id: str, user_input: str, feedback_only: bool = False, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process user input using Gemma for AI response and LLaMA for evaluation.
        
        Args:
            debate_id: The ID of the debate session
            user_input: The user's argument or input
            feedback_only: If True, only generate feedback without AI response
            context: Optional dictionary with additional context like model_preference
            
        Returns:
            Dictionary with AI response, feedback, and other metadata
        """
        start_time = time.perf_counter()
        result = {}
        
        # Validate debate_id and user_input
        if not debate_id or debate_id not in self.debate_states:
            logging.error(f"Invalid debate_id: {debate_id}")
            return {"error": "Invalid debate ID"}
            
        if not self._is_valid_input(user_input):
            logging.warning(f"Invalid user input: {user_input}")
            return {"error": "Invalid input", "message": "Please provide a substantive response."}
            
        debate_state = self.debate_states[debate_id]
        user_input = self._clean_input(user_input)
        
        # Handle empty or irrelevant input with appropriate feedback
        if not user_input or not self._is_valid_input(user_input):
            logging.warning("Empty or invalid user input, providing guidance")
            user_input = "No argument provided"
            user_confidence = 0.0
            # Return early with guidance to encourage participation
            return {
                "ai_move": "I'm waiting for your argument. Please provide a point related to the topic.",
                "response_time": 0.0,
                "debate_state": self.get_debate_state(debate_id),
                "feedback": "Please provide an argument related to the debate topic.",
                "fitness": 0.5
            }
        elif not self._check_input_relevance(user_input, debate_state.get_topic()):
            logging.warning("User input is irrelevant to the topic for argument")
            user_input = "Input is irrelevant to the topic"
            user_confidence = 0.0
        else:
            user_confidence = 0.5

        # Create a temporary move for feedback without adding it to the debate state if feedback_only is True
        try:
            analysis_result = self.strategy_as.analyze_argument(user_input, "argument")
            user_move = DebateMove(
                move_type=analysis_result["type"],
                confidence=user_confidence,
                content=user_input,
                source="user"
            )
        except Exception as e:
            logging.error(f"Error analyzing user argument: {str(e)}")
            user_move = DebateMove("argument", 0.0, "Default user argument due to error", source="user")

        # Generate feedback for the user's argument
        feedback = self._generate_feedback(user_move, debate_state, context)
        
        # If feedback_only is True, return just the feedback without processing further
        if feedback_only:
            logging.warning("Feedback-only mode, returning feedback without AI response")
            return {
                "feedback": feedback,
                "debate_state": self.get_debate_state(debate_id),
                "response_time": time.perf_counter() - start_time
            }
            
        # For full processing, check for duplicates and add the move to the debate state
        move_key = f"{debate_id}_user_argument_{debate_state.get_phase()}_{hash(user_input)}"
        if move_key in self.processed_moves:
            logging.warning(f"Duplicate argument detected: {user_input[:50]}...")
            return {"error": "Duplicate argument detected"}
            
        # Add the move to the debate state and processed moves
        debate_state.add_move(user_move, "user")
        self.processed_moves.add(move_key)

        # Start timing the AI response generation specifically
        ai_gen_start_time = time.perf_counter()
        
        # Get the best strategy upfront to avoid redundant calls
        try:
            strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
            strategy, _ = strategy.generate_strategy(debate_state)
        except Exception as e:
            logging.error(f"Error getting strategy: {str(e)}")
            strategy = None  # Will use default strategy in models if None
        
        # Initialize response variables
        ai_response = None
        response_time = 0.0
        ai_confidence = 0.0
        ai_move = None
        
        # Check cache first for similar inputs to reduce latency
        cache_key = f"{debate_state.get_topic()}_{debate_state.get_phase()}_{hash(user_input[:100])}"
        if cache_key in self.response_cache:
            logging.warning("Using cached AI response for similar input")
            cached_data = self.response_cache[cache_key]
            ai_response = cached_data['response']
            ai_confidence = cached_data['confidence']
            response_time = 0.1  # Minimal time for cache retrieval
        else:
            # Try to generate AI response using only Gemma model
            try:
                # Use only Gemma for AI responses
                model_name = "gemma2"
                model_start_time = time.perf_counter()
                logging.warning(f"Generating AI argument with {model_name}")
                
                try:
                    # Use optimized timeouts from self.model_timeouts
                    timeout = self.model_timeouts.get(model_name, 30)  # Default 30s if not specified
                    logging.warning(f"Using timeout of {timeout}s for {model_name}")
                    
                    ai_response, response_time = self.models[model_name].generate_argument(
                        topic=debate_state.get_topic(),
                        position=debate_state.get_ai_position(),
                        user_argument=user_input,
                        strategy=strategy,
                        timeout=timeout
                    )
                    
                    # Only evaluate if we got a response
                    if ai_response and len(ai_response.strip()) > 20:  # Ensure minimum quality
                        try:
                            # Use optimized evaluation timeout
                            eval_timeout = self.model_timeouts.get("llama", 30) // 2  # Half the generation timeout
                            eval_result = self.models["llama"].evaluate_argument(
                                argument=ai_response,
                                topic=debate_state.get_topic(),
                                timeout=eval_timeout
                            )
                            ai_confidence = 0.5  # Default if evaluation fails
                            if isinstance(eval_result, tuple):
                                ai_confidence, _ = eval_result
                            elif isinstance(eval_result, (int, float)):
                                ai_confidence = float(eval_result)
                        
                            # Log success
                            model_elapsed = time.perf_counter() - model_start_time
                            logging.warning(f"Successfully generated AI response with {model_name} in {model_elapsed:.2f}s")
                            
                            # Cache the successful response
                            self.response_cache[cache_key] = {
                                'response': ai_response,
                                'confidence': ai_confidence,
                                'model': model_name,
                                'timestamp': time.time()
                            }
                            
                            # Limit cache size to avoid memory issues
                            if len(self.response_cache) > 100:
                                # Remove oldest entries
                                oldest_keys = sorted(self.response_cache.keys(), 
                                                    key=lambda k: self.response_cache[k]['timestamp'])[:10]
                                for k in oldest_keys:
                                    del self.response_cache[k]
                        except Exception as eval_e:
                            logging.warning(f"Evaluation failed, using default confidence: {str(eval_e)}")
                    
                except Exception as e:
                    logging.warning(f"Gemma model failed: {str(e)}")
                    ai_response = None
                
                # If no model succeeded, use fallback response
                if not ai_response:
                    logging.error("All models failed to generate AI argument, using fallback")
                    ai_response = self._generate_fallback_response(user_move, debate_state)
                    response_time = time.perf_counter() - ai_gen_start_time
                    ai_confidence = 0.3  # Lower confidence for fallback responses
            
            except Exception as e:
                # Final fallback if everything fails
                logging.error(f"Critical error in AI response generation: {str(e)}")
                ai_response = "I apologize, but I'm experiencing technical difficulties. Let's continue the debate with your next point."
                response_time = time.perf_counter() - ai_gen_start_time
                ai_confidence = 0.1
        
        # Create and record the AI move
        ai_move = DebateMove(
            move_type="argument",
            confidence=ai_confidence,
            content=ai_response,
            source="ai",
            response_time=response_time
        )
        debate_state.add_move(ai_move, "ai")
        
        # Log total AI response generation time
        ai_gen_total_time = time.perf_counter() - ai_gen_start_time
        logging.warning(f"Total AI response generation time: {ai_gen_total_time:.2f}s")

        move_key_ai = f"{debate_id}_ai_argument_{debate_state.get_phase()}_{hash(ai_response)}"
        if move_key_ai not in self.processed_moves:
            # Calculate a more dynamic effectiveness score based on multiple factors
            base_confidence = ai_move.get_confidence()
            
            # Factor in response quality metrics
            word_count = len(ai_response.split())
            word_count_factor = min(1.0, word_count / 100)  # Normalize, max at 100 words
            
            # Check for evidence and reasoning markers in the response
            evidence_terms = ["study", "research", "according to", "evidence", "data", "statistics"]
            reasoning_terms = ["because", "therefore", "thus", "consequently", "since", "as a result"]
            
            has_evidence = any(term in ai_response.lower() for term in evidence_terms)
            has_reasoning = any(term in ai_response.lower() for term in reasoning_terms)
            
            # Apply bonuses for good debate techniques
            evidence_bonus = 0.1 if has_evidence else 0.0
            reasoning_bonus = 0.1 if has_reasoning else 0.0
            
            # Calculate final effectiveness with more variance
            effectiveness = (base_confidence * 0.6) + (word_count_factor * 0.2) + evidence_bonus + reasoning_bonus
            
            # Ensure effectiveness is within valid range
            effectiveness = max(0.1, min(1.0, effectiveness))
            
            # Add some randomness to prevent getting stuck in local optima
            random_factor = random.uniform(-0.05, 0.05)
            effectiveness = max(0.1, min(1.0, effectiveness + random_factor))
            
            logging.warning(f"Calculated strategy effectiveness: {effectiveness:.2f} (base: {base_confidence:.2f}, word: {word_count_factor:.2f}, evidence: {evidence_bonus:.2f}, reasoning: {reasoning_bonus:.2f})")
            
            # Update both strategy systems with the enhanced effectiveness value
            self.strategy_ga.update_strategy(ai_move, effectiveness, debate_state)
            
            try:
                self.strategy_as.update_strategy(ai_move, effectiveness, debate_state)
                logging.warning(f"Updated strategy: move_type={ai_move.get_move_type()}, effectiveness={effectiveness:.2f}")
            except Exception as e:
                logging.error(f"Error updating AS strategy: {str(e)}")
                
            self.processed_moves.add(move_key_ai)

        best_strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
        current_fitness = self.strategy_ga.evaluate_fitness(best_strategy, debate_state)

        # Update debate state and calculate performance metrics
        debate_state.update_state()
        elapsed_time = time.perf_counter() - start_time
        
        # Log performance metrics
        if elapsed_time > self.max_round_time:
            logging.warning(f"Argument processing exceeded time limit: {elapsed_time:.2f}s")
        else:
            logging.warning(f"Argument processed for {debate_id} in {elapsed_time:.2f}s (within time limit)")
        
        # Calculate time remaining in this phase
        phase = debate_state.get_phase()
        phase_start_time = debate_state.get_phase_start_time()
        current_time = time.time()
        time_elapsed_in_phase = current_time - phase_start_time if phase_start_time else 0
        time_remaining = max(0, self.max_round_time - time_elapsed_in_phase)
        
        # Return enhanced response with performance metrics and time remaining
        return {
            "ai_move": ai_response,
            "response_time": response_time,
            "total_processing_time": elapsed_time,
            "debate_state": self.get_debate_state(debate_id),
            "feedback": feedback,
            "fitness": current_fitness,
            "phase": phase,
            "time_remaining": time_remaining,
            "status": "success" if ai_response and "Default AI" not in ai_response else "fallback_used"
        }

    def process_refutation(self, debate_id: str, user_argument: str, feedback_only: bool = False) -> Dict[str, Any]:
        """Process a user refutation and generate AI counter-refutation.
        
        This method handles the REFUTATION phase of the debate, ensuring proper tracking of
        refutation moves and phase transitions.
        
        Args:
            debate_id: The unique identifier for the debate session
            user_argument: The user's refutation text
            feedback_only: If True, only provide feedback without processing the move
            
        Returns:
            Dict containing AI response, feedback, and debate state
        """
        start_time = time.perf_counter()
        result = {}
        logging.warning(f"Starting to process user refutation for debate {debate_id}")
        
        # Validate debate exists
        if debate_id not in self.debate_states:
            logging.error(f"Debate ID {debate_id} not found")
            return {"error": "Debate not found"}

        debate_state = self.debate_states[debate_id]
        
        # Validate and clean user input
        if not isinstance(user_argument, str):
            logging.error(f"Invalid input type: {type(user_argument)}, expected string")
            user_argument = ""
            
        user_argument = self._clean_input(user_argument)
        
        # Handle empty or irrelevant input with appropriate feedback
        if not user_argument or not self._is_valid_input(user_argument):
            logging.warning("Empty or invalid user input for refutation, providing guidance")
            user_argument = "No rebuttal provided"
            user_confidence = 0.0
            # Return early with guidance to encourage participation
            return {
                "ai_move": "I'm waiting for your rebuttal. Please provide a counter-argument to my previous point.",
                "response_time": 0.0,
                "debate_state": self.get_debate_state(debate_id),
                "feedback": "Please provide a rebuttal to the AI's argument.",
                "fitness": 0.5,
                "phase": debate_state.get_phase(),
                "time_remaining": self.max_round_time,
                "status": "waiting_for_input"
            }
        elif not self._check_input_relevance(user_argument, debate_state.get_topic()):
            logging.warning("User input is irrelevant to the topic for refutation")
            user_argument = "Input is irrelevant to the topic"
            user_confidence = 0.0
        else:
            user_confidence = 0.5
            
        # Log the current move counts for debugging
        user_moves = [m for m in debate_state.get_moves() if m.get_source() == "user"]
        ai_moves = [m for m in debate_state.get_moves() if m.get_source() == "ai"]
        user_args = len([m for m in user_moves if m.get_move_type() == "argument"])
        user_rebuts = len([m for m in user_moves if m.get_move_type() == "refutation"])
        ai_args = len([m for m in ai_moves if m.get_move_type() == "argument"])
        ai_rebuts = len([m for m in ai_moves if m.get_move_type() == "refutation"])
        logging.warning(f"Current move counts - User args: {user_args}, User rebuttals: {user_rebuts}, AI args: {ai_args}, AI rebuttals: {ai_rebuts}")

        # Create a temporary move for feedback without adding it to the debate state if feedback_only is True
        try:
            analysis_result = self.strategy_as.analyze_argument(user_argument, "refutation")
            # Force move_type to be "refutation" regardless of what the analyzer returns
            # This ensures proper phase tracking and move counting
            user_move = DebateMove(
                move_type="refutation",  # Always use "refutation" type in this phase
                confidence=user_confidence,
                content=user_argument,
                source="user"
            )
            logging.warning(f"Created user refutation move with content: {user_argument[:50]}...")
        except Exception as e:
            logging.error(f"Error analyzing user refutation: {str(e)}")
            user_move = DebateMove("refutation", 0.0, "Default user refutation due to error", source="user")

        # Generate feedback for the user's rebuttal
        feedback = self._generate_feedback(user_move, debate_state)
        
        # If feedback_only is True, return just the feedback without processing further
        if feedback_only:
            logging.warning("Feedback-only mode for refutation, returning feedback without AI response")
            return {
                "feedback": feedback,
                "debate_state": self.get_debate_state(debate_id),
                "response_time": time.perf_counter() - start_time
            }
            
        # For full processing, check for duplicates and add the move to the debate state
        move_key = f"{debate_id}_user_refutation_{debate_state.get_phase()}_{hash(user_argument)}"
        if move_key in self.processed_moves:
            logging.warning(f"Duplicate refutation detected: {user_argument[:50]}...")
            return {"error": "Duplicate refutation detected"}
            
        # Add the move to the debate state and processed moves
        debate_state.add_move(user_move, "user")
        self.processed_moves.add(move_key)

        # Start timing the AI response generation specifically
        ai_gen_start_time = time.perf_counter()
        
        # Get the best strategy upfront to avoid redundant calls
        try:
            strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
            strategy, _ = strategy.generate_strategy(debate_state)
        except Exception as e:
            logging.error(f"Error getting strategy for refutation: {str(e)}")
            strategy = None  # Will use default strategy in models if None
        
        # Get previous AI arguments to reference
        ai_moves = [move for move in debate_state.get_moves() 
                   if move.get_source() == "ai" and 
                   move.get_move_type() == "argument" and 
                   move.get_content() != "Default AI argument due to error"]
        target_argument = ai_moves[-1].get_content() if ai_moves else "No valid AI arguments to refute"
        
        # Initialize response variables
        ai_response = None
        response_time = 0.0
        ai_confidence = 0.0
        
        # Check cache first for similar inputs to reduce latency
        cache_key = f"{debate_state.get_topic()}_{debate_state.get_phase()}_refutation_{hash(user_argument[:100])}"
        if cache_key in self.response_cache:
            logging.warning("Using cached AI refutation for similar input")
            cached_data = self.response_cache[cache_key]
            ai_response = cached_data['response']
            ai_confidence = cached_data['confidence']
            response_time = 0.1  # Minimal time for cache retrieval
        else:
            # Try to generate AI response with fallback mechanisms
            try:
                # Try models in order of preference with optimized timeouts
                for model_name in ["gemma2", "llama", "phi"]:
                    model_start_time = time.perf_counter()
                    logging.warning(f"Attempting to generate AI refutation with {model_name}")
                    
                    try:
                        # Use optimized timeouts from self.model_timeouts
                        timeout = self.model_timeouts.get(model_name, 30)  # Default 30s if not specified
                        logging.warning(f"Using timeout of {timeout}s for {model_name}")
                        
                        ai_response, response_time = self.models[model_name].generate_rebuttal(
                            topic=debate_state.get_topic(),
                            user_argument=user_argument,
                            position=debate_state.get_ai_position(),
                            strategy=strategy,
                            timeout=timeout
                        )
                    
                        # Only evaluate if we got a response
                        if ai_response and len(ai_response.strip()) > 20:  # Ensure minimum quality
                            try:
                                # Use optimized evaluation timeout
                                eval_timeout = self.model_timeouts.get("llama", 30) // 2  # Half the generation timeout
                                eval_result = self.models["llama"].evaluate_argument(
                                    argument=ai_response,
                                    topic=debate_state.get_topic(),
                                    timeout=eval_timeout
                                )
                                ai_confidence = 0.5  # Default if evaluation fails
                                if isinstance(eval_result, tuple):
                                    ai_confidence, _ = eval_result
                                elif isinstance(eval_result, (int, float)):
                                    ai_confidence = float(eval_result)
                            
                                # Log success and break out of the loop
                                model_elapsed = time.perf_counter() - model_start_time
                                logging.warning(f"Successfully generated AI refutation with {model_name} in {model_elapsed:.2f}s")
                            
                                # Cache the successful response
                                self.response_cache[cache_key] = {
                                    'response': ai_response,
                                    'confidence': ai_confidence,
                                    'model': model_name,
                                    'timestamp': time.time()
                                }
                                
                                # Limit cache size to avoid memory issues
                                if len(self.response_cache) > 100:
                                    # Remove oldest entries
                                    oldest_keys = sorted(self.response_cache.keys(), 
                                                        key=lambda k: self.response_cache[k]['timestamp'])[:10]
                                    for k in oldest_keys:
                                        del self.response_cache[k]
                                        
                                break
                            except Exception as eval_e:
                                logging.warning(f"Evaluation failed, using default confidence: {str(eval_e)}")
                    
                    except Exception as e:
                        logging.warning(f"Model {model_name} failed: {str(e)}")
                        continue  # Try next model
                
                # If no model succeeded, use fallback response
                if not ai_response:
                    logging.error("All models failed to generate AI refutation, using fallback")
                    ai_response = self._generate_fallback_response(user_move, debate_state)
                    response_time = time.perf_counter() - ai_gen_start_time
                    ai_confidence = 0.3  # Lower confidence for fallback responses
            except Exception as e:
                # Final fallback if everything fails
                logging.error(f"Critical error in AI refutation generation: {str(e)}")
                ai_response = "I acknowledge your points, but I maintain my position based on the evidence presented earlier."
                response_time = time.perf_counter() - ai_gen_start_time
                ai_confidence = 0.1
        
        # Create and record the AI move
        ai_move = DebateMove(
            move_type="refutation",
            confidence=ai_confidence,
            content=ai_response,
            source="ai",
            response_time=response_time
        )
        debate_state.add_move(ai_move, "ai")
        
        # Log the updated move counts after adding the AI move
        user_rebuts = len([m for m in debate_state.get_moves() if m.get_source() == "user" and m.get_move_type() == "refutation"])
        ai_rebuts = len([m for m in debate_state.get_moves() if m.get_source() == "ai" and m.get_move_type() == "refutation"])
        logging.warning(f"After adding AI refutation - User rebuttals: {user_rebuts}, AI rebuttals: {ai_rebuts}")
        
        # Force update the move counts in debate state to ensure proper tracking
        debate_state.move_counts["user"]["refutation"] = user_rebuts
        debate_state.move_counts["ai"]["refutation"] = ai_rebuts
        
        # Log total AI response generation time
        ai_gen_total_time = time.perf_counter() - ai_gen_start_time
        logging.warning(f"Total AI refutation generation time: {ai_gen_total_time:.2f}s")

        move_key_ai = f"{debate_id}_ai_refutation_{debate_state.get_phase()}_{hash(ai_response)}"
        if move_key_ai not in self.processed_moves:
            effectiveness = ai_move.get_confidence()
            # Only update the primary strategy system (GA) to prevent duplicate effectiveness values
            self.strategy_ga.update_strategy(ai_move, effectiveness, debate_state)
            # Update the secondary strategy with the same effectiveness but without logging
            try:
                self.strategy_as.update_strategy(ai_move, effectiveness, debate_state)
            except Exception as e:
                logging.error(f"Error updating AS strategy: {str(e)}")
            self.processed_moves.add(move_key_ai)

        best_strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
        current_fitness = self.strategy_ga.evaluate_fitness(best_strategy, debate_state)

        # Update debate state and calculate performance metrics
        debate_state.update_state()
        elapsed_time = time.perf_counter() - start_time
        
        # Log performance metrics
        if elapsed_time > self.max_round_time:
            logging.warning(f"Refutation processing exceeded time limit: {elapsed_time:.2f}s")
        else:
            logging.warning(f"Refutation processed for {debate_id} in {elapsed_time:.2f}s (within time limit)")
        
        # Calculate time remaining in this phase
        phase = debate_state.get_phase()
        phase_start_time = debate_state.get_phase_start_time()
        current_time = time.time()
        time_elapsed_in_phase = current_time - phase_start_time if phase_start_time else 0
        time_remaining = max(0, self.max_round_time - time_elapsed_in_phase)
        
        # Return enhanced response with performance metrics and time remaining
        return {
            "ai_move": ai_response,
            "response_time": response_time,
            "total_processing_time": elapsed_time,
            "debate_state": self.get_debate_state(debate_id),
            "feedback": feedback,
            "fitness": current_fitness,
            "phase": phase,
            "time_remaining": time_remaining,
            "status": "success" if ai_response and "Default AI" not in ai_response else "fallback_used"
        }

    def process_closing_statement(self, debate_id: str, user_input: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process closing statements using Gemma for AI and Phi for feedback."""
        start_time = time.perf_counter()
        if debate_id not in self.debate_states:
            logging.error(f"Debate ID {debate_id} not found")
            return {"error": "Debate not found"}

        debate_state = self.debate_states[debate_id]
        user_input = self._clean_input(user_input)
        
        if not self._is_valid_input(user_input):
            logging.warning("Invalid user input for closing statement, treating as empty")
            user_input = "No closing statement provided"
            user_confidence = 0.0
        elif not self._check_input_relevance(user_input, debate_state.get_topic()):
            logging.warning("User input is irrelevant to the topic for closing statement")
            user_input = "Input is irrelevant to the topic"
            user_confidence = 0.0
        else:
            user_confidence = 0.5

        move_key = f"{debate_id}_user_closing_{debate_state.get_phase()}_{hash(user_input)}"
        if move_key in self.processed_moves:
            logging.warning(f"Duplicate closing statement detected: {user_input[:50]}...")
            return {"error": "Duplicate closing statement detected"}

        try:
            analysis_result = self.strategy_as.analyze_argument(user_input, "closing_statement")
            user_move = DebateMove(
                move_type=analysis_result["type"],
                confidence=user_confidence,
                content=user_input,
                source="user"
            )
            debate_state.add_move(user_move, "user")
            self.processed_moves.add(move_key)
        except Exception as e:
            logging.error(f"Error analyzing user closing: {str(e)}")
            user_move = DebateMove("closing_statement", 0.0, "Default user closing due to error", source="user")
            debate_state.add_move(user_move, "user")
            self.processed_moves.add(move_key)

        feedback = self._generate_feedback(user_move, debate_state)

        ai_response = None
        response_time = 0.0
        # Use only Gemma for AI responses
        model_name = "gemma2"
        for attempt in range(self.max_retries):
            try:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} to generate AI closing with {model_name}")
                strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
                strategy, _ = strategy.generate_strategy(debate_state)
                ai_arguments = [move for move in debate_state.get_moves() if move.get_source() == "ai" and move.get_move_type() in ["argument", "opening_statement"] and move.get_content() != "Default AI argument due to error"]
                
                ai_response, response_time = self.models[model_name].generate_closing(
                    topic=debate_state.get_topic(),
                    position=debate_state.get_ai_position(),
                    ai_arguments=ai_arguments,
                    strategy=strategy,
                    timeout=180
                )
                # Only pass parameters that LLaMA interface accepts
                eval_result = self.models["llama"].evaluate_argument(
                    argument=ai_response,
                    topic=debate_state.get_topic(),
                    timeout=180
                )
                ai_confidence = 0.5
                if isinstance(eval_result, tuple):
                    ai_confidence, _ = eval_result
                elif isinstance(eval_result, (int, float)):
                    ai_confidence = float(eval_result)
                
                ai_move = DebateMove(
                    move_type="closing_statement",
                    confidence=ai_confidence,
                    content=ai_response,
                    source="ai",
                    response_time=response_time
                )
                debate_state.add_move(ai_move, "ai")
                break
            except Exception as e:
                logging.warning(f"Attempt {attempt + 1}/{self.max_retries} with {model_name} failed: {str(e)}")
                if attempt + 1 == self.max_retries:
                    logging.error(f"Failed to generate AI closing with {model_name} after {self.max_retries} attempts")
            if ai_response:
                break

        if not ai_response:
            logging.error("All models failed to generate AI closing")
            ai_response = "Default AI closing due to error"
            ai_move = DebateMove("closing_statement", 0.0, ai_response, source="ai", response_time=0.0)
            debate_state.add_move(ai_move, "ai")

        move_key_ai = f"{debate_id}_ai_closing_{debate_state.get_phase()}_{hash(ai_response)}"
        if move_key_ai not in self.processed_moves:
            effectiveness = ai_move.get_confidence()
            # Only update the primary strategy system (GA) to prevent duplicate effectiveness values
            self.strategy_ga.update_strategy(ai_move, effectiveness, debate_state)
            # Update the secondary strategy with the same effectiveness but without logging
            try:
                self.strategy_as.update_strategy(ai_move, effectiveness, debate_state)
            except Exception as e:
                logging.error(f"Error updating AS strategy: {str(e)}")
            self.processed_moves.add(move_key_ai)

        best_strategy = self.strategy_ga.get_best_strategy(user_move.get_move_type())
        current_fitness = self.strategy_ga.evaluate_fitness(best_strategy, debate_state)

        debate_state.update_state()
        elapsed_time = time.perf_counter() - start_time
        if elapsed_time > self.max_round_time:
            logging.warning(f"Closing statement processing exceeded time limit: {elapsed_time:.2f}s")
        
        logging.warning(f"Closing statement processed for {debate_id} in {elapsed_time:.2f}s")
        
        # Return the response with the AI content using the consistent key 'ai_move'
        return {
            "ai_move": ai_response,
            "feedback": feedback,
            "fitness": current_fitness,
            "response_time": response_time,
            "debate_state": self.get_debate_state(debate_id)
        }
    def end_debate(self, debate_id: str):
        """End the debate using Phi for feedback."""
        start_time = time.perf_counter()
        debate_state = self.get_debate_state(debate_id)
        if not debate_state:
            logging.error(f"Debate {debate_id} not found")
            return {"error": "Debate not found"}

        # Initialize variables
        feedback = ""
        phase_feedback = {}
        result = {
            "user_score": 0.0,
            "ai_score": 0.0,
            "user_opening_count": 0,
            "ai_opening_count": 0,
            "user_arguments_count": 0,
            "ai_arguments_count": 0,
            "user_rebuttals_count": 0,
            "ai_rebuttals_count": 0,
            "user_closing_count": 0,
            "ai_closing_count": 0,
            "winner": "tie",
            "feedback": "",
            "phase_feedback": {}
        }

        try:
            debate_state.set_phase("COMPLETED")
            logging.warning(f"Ending debate {debate_id}, phase set to COMPLETED")

            # Validate debate state
            if not all([debate_state.get_topic(), debate_state.get_user_position(), debate_state.get_ai_position()]):
                logging.error("Invalid debate state: missing topic, user_position, or ai_position")
                feedback += "Error: Debate is missing required information (topic, user position, or AI position).\n"
                result["feedback"] = feedback
                return result

            # Process moves
            all_moves = debate_state.get_moves()
            logging.info(f"Processing {len(all_moves)} moves for debate {debate_id}")
            
            # Process each move
            for move in all_moves:
                if not hasattr(move, 'to_dict'):
                    continue
                
                move_dict = move.to_dict()
                source = move_dict.get('source')
                content = move_dict.get('content')
                phase = move_dict.get('phase')
                
                if not source or not content or not phase:
                    continue
                    
                # Generate phase-specific feedback
                phase_feedback[phase] = phase_feedback.get(phase, [])
                phase_feedback[phase].append(self._generate_feedback(move, debate_state))
                
            # Generate comprehensive feedback using Phi
            try:
                feedback = self.models["phi"].generate_final_feedback(
                    debate_state=debate_state,
                    moves=all_moves
                )
            except Exception as e:
                logging.error(f"Error generating final feedback: {str(e)}")
                feedback = "Final feedback unavailable due to error"
                
            result["feedback"] = feedback
            result["phase_feedback"] = phase_feedback
            
            return result
            
        except Exception as e:
            logging.error(f"Error ending debate: {str(e)}")
            result["error"] = f"Error ending debate: {str(e)}"
            return result

            default_contents = [
                "No argument provided", "No rebuttal provided", "No closing statement provided",
                "Default user argument due to error", "Default user refutation due to error",
                "Default user closing due to error", "Input is irrelevant to the topic",
                "Default AI argument due to error", "Default AI rebuttal due to error",
                "Default AI closing due to error"
            ]

            valid_moves = False
            for move in all_moves:
                # Convert move to dict
                if hasattr(move, 'to_dict'):
                    move_dict = move.to_dict()
                elif isinstance(move, dict):
                    move_dict = move
                else:
                    logging.warning(f"Invalid move format: {move}")
                    continue
                moves_dict.append(move_dict)

                # Extract move properties
                source = move_dict.get('source')
                move_type = move_dict.get('move_type', '').lower()  # Default to empty string and lowercase
                content = move_dict.get('content')
                phase = move_dict.get('phase')

                if not source or not content:
                    logging.warning(f"Skipping move with missing fields: source={source}, content={content}")
                    continue

                # Map phase first if available
                if phase and phase in phase_scores:
                    pass  # Use the provided phase if valid
                else:
                    # Try to map from move_type if phase is not valid
                    phase = {
                        "opening": "OPENING",
                        "opening_statement": "OPENING",
                        "argument": "ARGUMENTS",
                        "arguments": "ARGUMENTS",
                        "refutation": "REFUTATION",
                        "rebuttal": "REFUTATION",
                        "closing": "CLOSING",
                        "closing_statement": "CLOSING"
                    }.get(move_type, None)
                    
                    # If still no valid phase, try to infer from content
                    if not phase:
                        if "opening" in move_type or "start" in move_type:
                            phase = "OPENING"
                        elif "argument" in move_type or "point" in move_type:
                            phase = "ARGUMENTS"
                        elif "refutation" in move_type or "rebuttal" in move_type:
                            phase = "REFUTATION"
                        elif "closing" in move_type or "conclusion" in move_type:
                            phase = "CLOSING"
                        else:
                            # If all else fails, try to infer from content
                            if "opening" in content.lower() or "start" in content.lower():
                                phase = "OPENING"
                            elif "argument" in content.lower() or "point" in content.lower():
                                phase = "ARGUMENTS"
                            elif "refutation" in content.lower() or "rebuttal" in content.lower():
                                phase = "REFUTATION"
                            elif "closing" in content.lower() or "conclusion" in content.lower():
                                phase = "CLOSING"
                            else:
                                logging.warning(f"Could not determine phase for move: {move_type}, content: {content[:50]}...")
                                continue

                # Validate phase
                if phase not in phase_scores:
                    logging.warning(f"Invalid phase: {phase}")
                    continue

                # Skip default content moves
                if content in default_contents:
                    logging.info(f"Skipping default content move: {content}")
                    continue

                valid_moves = True

                # Map move_type to phase if needed
                if not phase or phase not in phase_scores:
                    phase = {
                        "opening_statement": "OPENING",
                        "argument": "ARGUMENTS",
                        "refutation": "REFUTATION",
                        "closing_statement": "CLOSING"
                    }.get(move_type, None)
                    if not phase:
                        logging.warning(f"Invalid move_type: {move_type}")
                        continue

                if content in default_contents:
                    logging.info(f"Skipping default content move: {content}")
                    continue

                valid_moves = True
                # Evaluate move with LLaMA
                score = 0.5  # Default score to avoid zeros
                for attempt in range(self.max_retries):
                    try:
                        logging.warning(f"Attempt {attempt + 1}/{self.max_retries} to evaluate {source} move")
                        eval_result = self.models["llama"].evaluate_argument(
                            argument=content,
                            topic=debate_state.get_topic(),
                            timeout=180
                        )
                        score = float(eval_result) if isinstance(eval_result, (int, float)) else eval_result[0]
                        if score < 0 or score > max_possible_score:
                            logging.warning(f"Invalid score {score} for {source} move, using default 0.5")
                            score = 0.5
                        break
                    except Exception as e:
                        logging.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {str(e)}")
                        if attempt + 1 == self.max_retries:
                            score = 0.5  # Use non-zero default score
                            logging.error(f"Failed to evaluate {source} move after {self.max_retries} attempts")

                # Update scores and counts
                if source == "user":
                    user_scores.append(score)
                    phase_scores[phase]["user"] += score
                    phase_scores[phase]["user_count"] += 1
                    if move_type == "opening_statement":
                        result["user_opening_count"] = 1
                    elif move_type == "argument":
                        result["user_arguments_count"] += 1
                    elif move_type == "refutation":
                        result["user_rebuttals_count"] += 1
                    elif move_type == "closing_statement":
                        result["user_closing_count"] = 1
                elif source == "ai":
                    ai_scores.append(score)
                    phase_scores[phase]["ai"] += score
                    phase_scores[phase]["ai_count"] += 1
                    if move_type == "opening_statement":
                        result["ai_opening_count"] = 1
                    elif move_type == "argument":
                        result["ai_arguments_count"] += 1
                    elif move_type == "refutation":
                        result["ai_rebuttals_count"] += 1
                    elif move_type == "closing_statement":
                        result["ai_closing_count"] = 1

            # Handle case with no valid moves
            if not valid_moves:
                logging.warning(f"No valid moves found for debate {debate_id}")
                feedback += "Warning: No valid moves were found in the debate. Assigning default scores.\n"
                # Assign default scores to all phases
                for phase in phase_scores:
                    phase_scores[phase]["user"] = 0.5
                    phase_scores[phase]["user_count"] = 1
                    phase_scores[phase]["ai"] = 0.5
                    phase_scores[phase]["ai_count"] = 1
                    user_scores.append(0.5)
                    ai_scores.append(0.5)
            
            # If we have moves but no scores, use default scores
            if user_scores and not any(user_scores):
                user_scores = [0.5] * len(user_scores)
            if ai_scores and not any(ai_scores):
                ai_scores = [0.5] * len(ai_scores)

            # Generate phase-specific feedback with Phi
            for phase in phase_scores:
                if phase_scores[phase]["user_count"] > 0 or phase_scores[phase]["ai_count"] > 0:
                    phase_moves = [m for m in moves_dict if m.get('phase') == phase]
                    user_phase_score = phase_scores[phase]["user"] / max(phase_scores[phase]["user_count"], 1)
                    ai_phase_score = phase_scores[phase]["ai"] / max(phase_scores[phase]["ai_count"], 1)
                    try:
                        phase_feedback[phase] = self.models["phi"].generate_phase_feedback(
                            topic=debate_state.get_topic(),
                            phase=phase,
                            phase_moves=phase_moves,
                            user_phase_score=user_phase_score,
                            ai_phase_score=ai_phase_score
                        )
                    except Exception as e:
                        logging.error(f"Failed to generate feedback for {phase} phase: {str(e)}")
                        phase_feedback[phase] = f"Could not generate specific feedback for {phase.lower()} phase."

            # Calculate weighted scores
            user_weighted_score = 0.0
            ai_weighted_score = 0.0
            total_weight_applied = 0.0
            phase_results = []

            for phase, weight in phase_weights.items():
                user_phase_score = (phase_scores[phase]["user"] / max(phase_scores[phase]["user_count"], 1)) / max_possible_score * 100
                ai_phase_score = (phase_scores[phase]["ai"] / max(phase_scores[phase]["ai_count"], 1)) / max_possible_score * 100
                phase_results.append({
                    "phase": phase,
                    "user_score": f"{user_phase_score:.2f}%",
                    "ai_score": f"{ai_phase_score:.2f}%"
                })
                if phase_scores[phase]["user_count"] > 0:
                    user_weighted_score += (phase_scores[phase]["user"] / max(phase_scores[phase]["user_count"], 1)) * weight
                if phase_scores[phase]["ai_count"] > 0:
                    ai_weighted_score += (phase_scores[phase]["ai"] / max(phase_scores[phase]["ai_count"], 1)) * weight
                total_weight_applied += weight

            # Normalize scores
            if total_weight_applied > 0:
                user_weighted_score = (user_weighted_score / total_weight_applied) / max_possible_score * 100
                ai_weighted_score = (ai_weighted_score / total_weight_applied) / max_possible_score * 100
            else:
                user_weighted_score = (sum(user_scores) / max(len(user_scores), 1)) / max_possible_score * 100
                ai_weighted_score = (sum(ai_scores) / max(len(ai_scores), 1)) / max_possible_score * 100

            # Build feedback
            feedback += "\n=== Phase Scores ===\n"
            for result in phase_results:
                feedback += f"\n{result['phase'].capitalize()}:\n"
                feedback += f"  Your Score: {result['user_score']}\n"
                feedback += f"  AI Score: {result['ai_score']}\n"

            feedback += "\n=== Overall Scores ===\n"
            feedback += f"  Your Total Score: {user_weighted_score:.2f}%\n"
            feedback += f"  AI Total Score: {ai_weighted_score:.2f}%\n"

            # Determine winner
            result["winner"] = "user" if user_weighted_score > ai_weighted_score else "ai" if ai_weighted_score > user_weighted_score else "tie"
            feedback += "\n=== Debate Results ===\n"
            feedback += f"  Winner: {result['winner'].upper()}\n"

            # Add phase-by-phase analysis
            feedback += "\n\n=== Phase-by-Phase Analysis ===\n"
            for phase, feedback_text in phase_feedback.items():
                feedback += f"\n\n{phase.capitalize()} Phase:\n{feedback_text}\n"

            # Generate final evaluation
            try:
                feedback += "\n\n=== Final Evaluation ===\n"
                # Create a mock move class for final evaluation
                class MockMove:
                    def __init__(self, user_score, ai_score):
                        self._user_score = user_score
                        self._ai_score = ai_score
                        self._content = f"Final evaluation - User score: {user_score:.2f}%, AI score: {ai_score:.2f}%"

                    def to_dict(self):
                        return {
                            'source': 'system',
                            'move_type': 'final_evaluation',
                            'content': self._content,
                            'phase': 'COMPLETED'
                        }

                    def get_move_type(self):
                        return 'final_evaluation'

                    def get_source(self):
                        return 'system'

                    def get_content(self):
                        return self._content

                    def get_phase(self):
                        return 'COMPLETED'

                # Create the mock move instance
                mock_move = MockMove(user_weighted_score, ai_weighted_score)
                
                feedback += self._generate_feedback(
                    move=mock_move,
                    debate_state=debate_state,
                    context={
                        "user_position": debate_state.get_user_position(),
                        "ai_position": debate_state.get_ai_position(),
                        "winner": result["winner"],
                        "user_score": user_weighted_score,
                        "ai_score": ai_weighted_score,
                        "final_content": mock_move.get_content()
                    }
                )
            except Exception as e:
                logging.error(f"Error generating final feedback: {str(e)}")
                feedback += f"\nError generating final evaluation feedback: {str(e)}\n"

            # Generate comprehensive feedback with Phi
            try:
                if self.models.get("phi"):
                    comprehensive_feedback = self.models["phi"].generate_debate_feedback(
                        topic=debate_state.get_topic(),
                        moves=moves_dict,
                        user_score=user_weighted_score,
                        ai_score=ai_weighted_score,
                        phase_feedback=phase_feedback,
                        user_position=debate_state.get_user_position(),
                        ai_position=debate_state.get_ai_position(),
                        winner=result["winner"]
                    ) 
                    if self.models.get("phi"):
                        comprehensive_feedback = self.models["phi"].generate_debate_feedback(
                        topic=debate_state.get_topic(),
                        moves=moves_dict,
                        user_score=user_weighted_score,
                        ai_score=ai_weighted_score,
                        phase_feedback=phase_feedback,
                        user_position=debate_state.get_user_position(),
                        ai_position=debate_state.get_ai_position(),
                        winner=result["winner"]
                    )
                    if comprehensive_feedback:
                        feedback = comprehensive_feedback
            except Exception as e:
                logging.error(f"Failed to generate comprehensive feedback: {str(e)}")

            # Remove duplicate lines in feedback
            lines = feedback.split('\n')
            cleaned_lines = []
            seen_content = []
            for line in lines:
                line_clean = line.strip().lower()
                if len(line_clean) > 10 and line_clean not in seen_content:
                    cleaned_lines.append(line)
                    seen_content.append(line_clean)
                elif len(line_clean) <= 10:
                    cleaned_lines.append(line)
            feedback = '\n'.join(cleaned_lines)

            # Update result
            result["user_score"] = float(user_weighted_score)
            result["ai_score"] = float(ai_weighted_score)
            result["feedback"] = feedback
            result["phase_scores"] = {
                phase: {
                    "user": phase_scores[phase]["user"] / max(phase_scores[phase]["user_count"], 1) * 100 / max_possible_score if phase_scores[phase]["user_count"] > 0 else 0,
                    "ai": phase_scores[phase]["ai"] / max(phase_scores[phase]["ai_count"], 1) * 100 / max_possible_score if phase_scores[phase]["ai_count"] > 0 else 0,
                    "weight": phase_weights[phase]
                } for phase in phase_weights
            }

        except Exception as e:
            logging.error(f"Error in end_debate: {str(e)}")
            logging.error(f"Traceback: {traceback.format_exc()}")
            result["feedback"] = f"Error evaluating debate: {str(e)}\n"

        elapsed_time = time.perf_counter() - start_time
        logging.warning(f"Debate {debate_id} evaluation completed in {elapsed_time:.2f} seconds")
        return result