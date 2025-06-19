import logging
import time
from typing import Dict, List, Optional, Tuple
from ollama import Client
from debate_move import DebateMove
from debate_state import DebateState

# Configure logging to suppress non-critical messages
logging.basicConfig(
    level=logging.WARNING,
    filename='llm_phi.log',
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='a'
)

# Add filter to block repetitive logs
class PhiLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Generated text",
            "Generated feedback",
            "Prompt created",
            "Generated feedback:"
        ])

logging.getLogger().addFilter(PhiLogFilter())

class PhiInterface:
    """Interface for Phi model via Ollama."""
    
    def __init__(self, host: str = 'http://localhost:11434', model: str = 'phi:latest'):
        self.client = Client(host=host)
        self.model = model
        self.max_retries = 2  # Reduced retries for faster failure handling
        self.timeout = 600.0  # Kept at 600 seconds for robustness
        logging.warning("LLMPhi initialized with model: %s, host: %s", model, host)

    def generate_text(self, prompt: str, max_tokens: int = 300) -> Tuple[Optional[str], float]:
        """
        Generate text using the Phi model.
        
        Args:
            prompt (str): Input prompt.
            max_tokens (int): Maximum tokens to generate.
        
        Returns:
            Tuple[Optional[str], float]: Generated text and response time.
        """
        if not prompt or not isinstance(prompt, str):
            logging.error("Invalid prompt: %s", prompt)
            return None, 0.0

        start_time = time.perf_counter()
        for attempt in range(self.max_retries):
            try:
                response = self.client.generate(
                    model=self.model,
                    prompt=prompt,
                    options={'num_predict': max_tokens, 'temperature': 0.7}
                )
                response_time = time.perf_counter() - start_time
                text = response.get('response', '').strip()
                if not text:
                    logging.warning("Empty response from Phi on attempt %d", attempt + 1)
                    continue
                logging.warning("Generated text: %s...", text[:50])
                return text, response_time
            except Exception as e:
                logging.error("Ollama error on attempt %d: %s", attempt + 1, str(e))
                if attempt == self.max_retries - 1:
                    logging.error("Max retries reached for text generation")
                    return None, time.perf_counter() - start_time
                time.sleep(1)

        return None, time.perf_counter() - start_time

    def generate_feedback(self, debate_state: DebateState, move: DebateMove, timeout: float = 60.0) -> Tuple[Optional[str], float]:
        """
        Generate feedback for a debate move.
        
        Args:
            debate_state (DebateState): Current debate state.
            move (DebateMove): Move to evaluate.
            timeout (float): Maximum time for feedback generation.
        
        Returns:
            Tuple[Optional[str], float]: Feedback text and response time.
        """
        if not debate_state or not move:
            logging.error("Invalid debate state or move: state=%s, move=%s", debate_state, move)
            return None, 0.0

        start_time = time.perf_counter()
        try:
            if time.perf_counter() - start_time > timeout:
                logging.error("Feedback generation timed out")
                return None, time.perf_counter() - start_time

            prompt = self._create_feedback_prompt(debate_state, move)
            feedback, response_time = self.generate_text(prompt, max_tokens=300)
            if feedback:
                logging.warning("Generated feedback: %s...", feedback[:50])
            else:
                logging.warning("No feedback generated for move: %s", move.get_content()[:50])
                feedback = "No feedback generated due to model response issues."
            return feedback, response_time
        except Exception as e:
            logging.error("Error generating feedback: %s", str(e))
            return "Error: Unable to generate feedback", time.perf_counter() - start_time

    def _create_feedback_prompt(self, debate_state: DebateState, move: DebateMove) -> str:
        """
        Create a prompt for feedback generation.
        
        Args:
            debate_state (DebateState): Current debate state.
            move (DebateMove): Move to evaluate.
        
        Returns:
            str: Feedback prompt.
        """
        try:
            topic = debate_state.get_topic()
            phase = debate_state.get_phase()
            move_type = move.get_move_type() or "unknown"
            move_content = move.get_content() or "No content provided"
            source = move.get_source() or "unknown"

            prompt = (
                f"You are an expert debate coach. Evaluate the following debate move with specific feedback:\n\n"
                f"Debate Topic: {topic}\n"
                f"Phase: {phase}\n"
                f"Move Type: {move_type}\n"
                f"Move Content: {move_content}\n"
                f"Source: {source}\n\n"
                "Your evaluation must include:\n"
                "1. One specific strength of the argument\n"
                "2. One specific weakness or area for improvement\n\n"
                "Format your response as:\n"
                "Strength: [specific strength]\n"
                "Weakness: [specific weakness]\n"
                "Keep your feedback concise, clear, and actionable. Focus on logical structure, evidence use, and persuasiveness.\n"
                "DO NOT include any numerical scores or ratings in your feedback."
            )
            return prompt
        except AttributeError as e:
            logging.error("Invalid DebateMove attributes: %s", str(e))
            return "Error: Invalid move attributes"
        except Exception as e:
            logging.error("Error creating feedback prompt: %s", str(e))
            return "Error: Unable to create feedback prompt"

    def generate_phase_feedback(self, topic: str, phase: str, phase_moves: list, user_phase_score: float, ai_phase_score: float) -> str:
        """
        Generate feedback specific to a debate phase.
        
        Args:
            topic (str): The debate topic
            phase (str): The debate phase (OPENING, ARGUMENTS, REFUTATION, CLOSING)
            phase_moves (list): List of moves in this phase
            user_phase_score (float): User's score for this phase
            ai_phase_score (float): AI's score for this phase
            
        Returns:
            str: Phase-specific feedback
        """
        try:
            # Count user and AI moves in this phase
            user_moves = [m for m in phase_moves if 
                         (isinstance(m, dict) and m.get('source') == "user") or 
                         (hasattr(m, 'get_source') and m.get_source() == "user")]
            
            ai_moves = [m for m in phase_moves if 
                       (isinstance(m, dict) and m.get('source') == "ai") or 
                       (hasattr(m, 'get_source') and m.get_source() == "ai")]
            
            # Get phase-specific guidance
            phase_guidance = {
                "OPENING": "opening statements should clearly establish positions and preview key arguments",
                "ARGUMENTS": "arguments should be well-structured with clear claims, evidence, and reasoning",
                "REFUTATION": "rebuttals should directly address opponent's arguments and expose weaknesses",
                "CLOSING": "closing statements should summarize key points and reinforce the strongest arguments"
            }
            
            # Create a phase-specific prompt
            prompt = (
                f"As a debate coach, provide specific feedback on the {phase.lower()} phase of this debate:\n\n"
                f"Topic: {topic}\n"
                f"Phase: {phase}\n"
                f"User Moves: {len(user_moves)}\n"
                f"AI Moves: {len(ai_moves)}\n"
                f"User Score: {user_phase_score:.2f}\n"
                f"AI Score: {ai_phase_score:.2f}\n\n"
                f"In this phase, {phase_guidance.get(phase, 'participants should present their ideas clearly')}. "
                f"Provide 2-3 sentences of specific feedback on the user's performance in this phase, highlighting:\n"
                f"1. What the user did well\n"
                f"2. One specific technique to improve for this phase\n"
                f"Keep your feedback constructive, specific to this phase, and actionable."
            )
            
            # Generate feedback
            feedback, _ = self.generate_text(prompt, max_tokens=200)
            if not feedback:
                return f"In the {phase.lower()} phase, focus on {phase_guidance.get(phase.lower(), 'clear communication')}."
            
            # Clean up repetitive text in feedback
            cleaned_feedback = self._clean_repetitive_text(feedback)
            return cleaned_feedback
            
        except Exception as e:
            logging.error(f"Error generating {phase} feedback: {str(e)}")
            return f"For the {phase.lower()} phase, focus on clarity and addressing the key requirements of this stage."
    
    def generate_debate_feedback(self, topic: str, user_position: str, ai_position: str, moves: list, user_score: float, ai_score: float, winner: str, phase_feedback: dict = None) -> str:
        """
        Generate overall feedback for an entire debate session.
        
        Args:
            topic (str): The debate topic
            user_position (str): User's position in the debate
            ai_position (str): AI's position in the debate
            moves (list): List of debate moves
            user_score (float): User's final score
            ai_score (float): AI's final score
            winner (str): The winner of the debate ('user', 'ai', or 'tie')
            
        Returns:
            str: Comprehensive feedback on the debate performance
        """
        try:
            # Count moves by type and participant
            user_moves = [m for m in moves if 
                         (isinstance(m, dict) and m.get('source') == "user") or 
                         (hasattr(m, 'get_source') and m.get_source() == "user")]
            
            ai_moves = [m for m in moves if 
                       (isinstance(m, dict) and m.get('source') == "ai") or 
                       (hasattr(m, 'get_source') and m.get_source() == "ai")]
            
            # Count by move type, handling both object and dict formats
            user_args = len([m for m in user_moves if 
                            (isinstance(m, dict) and m.get('move_type') == "argument") or 
                            (hasattr(m, 'get_move_type') and m.get_move_type() == "argument")])
            
            user_rebuts = len([m for m in user_moves if 
                              (isinstance(m, dict) and m.get('move_type') == "refutation") or 
                              (hasattr(m, 'get_move_type') and m.get_move_type() == "refutation")])
            
            user_opening = len([m for m in user_moves if 
                               (isinstance(m, dict) and m.get('move_type') == "opening_statement") or 
                               (hasattr(m, 'get_move_type') and m.get_move_type() == "opening_statement")])
            
            user_closing = len([m for m in user_moves if 
                               (isinstance(m, dict) and m.get('move_type') == "closing_statement") or 
                               (hasattr(m, 'get_move_type') and m.get_move_type() == "closing_statement")])
            
            # Include phase-specific feedback if available
            phase_feedback_text = ""
            if phase_feedback and isinstance(phase_feedback, dict):
                for phase_name, feedback_content in phase_feedback.items():
                    if feedback_content:
                        phase_feedback_text += f"\n\n{phase_name} PHASE FEEDBACK:\n{feedback_content}"
            
            # Create a comprehensive prompt
            prompt = (
                f"As a debate coach, provide constructive feedback on this completed debate:\n\n"
                f"Topic: {topic}\n"
                f"User Position: {user_position}\n"
                f"AI Position: {ai_position}\n\n"
                f"Statistics:\n"
                f"- User Opening Statement: {user_opening}\n"
                f"- User Arguments: {user_args}\n"
                f"- User Rebuttals: {user_rebuts}\n"
                f"- User Closing Statement: {user_closing}\n"
                f"- User Score: {user_score:.2f}\n"
                f"- AI Score: {ai_score:.2f}\n"
                f"- Winner: {winner}\n"
            )
            
            # Add phase-specific feedback if available
            if phase_feedback_text:
                prompt += f"\nPhase-specific feedback:{phase_feedback_text}\n\n"
            
            prompt += (
                "\nProvide a comprehensive analysis of the debate, highlighting:\n"
                "1. The strongest arguments from both sides\n"
                "2. Areas where the user could improve in each phase\n"
                "3. Specific techniques that would strengthen the user's position\n"
                "Keep your feedback constructive, specific, and actionable. Mention all debate phases."
            )
            
            # Generate feedback
            feedback, _ = self.generate_text(prompt, max_tokens=400)
            if not feedback:
                return "The debate showed good engagement from both sides. To improve, focus on providing more specific evidence and addressing counterarguments directly. Practice concise rebuttals that target the core of opposing arguments."
            
            # Clean up repetitive text in feedback
            cleaned_feedback = self._clean_repetitive_text(feedback)
            return cleaned_feedback
            
        except Exception as e:
            logging.error(f"Error generating debate feedback: {str(e)}")
            return "Feedback unavailable. For future debates, focus on evidence-based arguments and clear rebuttals to opposing points."
    
    def _clean_repetitive_text(self, text):
        """
        Clean up repetitive text in feedback.
        
        Args:
            text (str): The text to clean
            
        Returns:
            str: Cleaned text without repetitions
        """
        try:
            if not text:
                return text
                
            # Split into lines for processing
            lines = text.split('\n')
            cleaned_lines = []
            seen_lines = set()
            
            for line in lines:
                # Skip empty lines or very short lines
                if len(line.strip()) < 5:
                    cleaned_lines.append(line)
                    continue
                    
                # Check if this line or a very similar one has been seen before
                line_lower = line.lower().strip()
                
                # Check for exact duplicates or near duplicates
                is_duplicate = False
                for seen_line in seen_lines:
                    # If lines are identical or one contains the other and they're at least 70% similar
                    if (line_lower == seen_line or 
                        (line_lower in seen_line or seen_line in line_lower) and 
                        len(set(line_lower.split()) & set(seen_line.split())) / max(len(line_lower.split()), len(seen_line.split())) > 0.7):
                        is_duplicate = True
                        break
                        
                if not is_duplicate:
                    cleaned_lines.append(line)
                    seen_lines.add(line_lower)
            
            # Join the cleaned lines back together
            return '\n'.join(cleaned_lines)
            
        except Exception as e:
            logging.error(f"Error cleaning repetitive text: {str(e)}")
            return text  # Return original text if cleaning fails