import sys
import os
import time
from enum import Enum, auto
import numpy as np
import logging
from typing import List, Dict, Any, Optional

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from debate_move import DebateMove

# Configure logging to suppress unwanted messages
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debate_state.log'),
        logging.StreamHandler()
    ]
)

# Add filter to block repetitive performance logs
class PerformanceLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Recorded performance for",
            "score="
        ])

logging.getLogger().addFilter(PerformanceLogFilter())

class DebatePhase(Enum):
    PREPARATION = auto()
    OPENING = auto()
    ARGUMENTS = auto()
    REFUTATION = auto()
    CLOSING = auto()
    COMPLETED = auto()

class DebateState:
    """Manages the state of a debate, including phases, moves, and evaluation."""

    def __init__(
        self,
        debate_id: str,
        user_id: str,
        topic: str,
        user_position: str,
        ai_position: str,
        phase: str = "PREPARATION",
        time_remaining: int = 30
    ):
        if not debate_id or not user_id or not topic:
            logging.error("Debate ID, user ID, or topic is empty")
            raise ValueError("Debate ID, user ID, and topic cannot be empty")

        valid_positions = ["for", "against"]
        if user_position not in valid_positions or ai_position not in valid_positions:
            logging.error(f"Invalid position: user={user_position}, ai={ai_position}")
            raise ValueError("User position and AI position must be either 'for' or 'against'")
        if user_position == ai_position:
            logging.error(f"User and AI positions are the same: {user_position}")
            raise ValueError("User position and AI position must be different")

        self.debate_id = debate_id
        self.user_id = user_id
        self.topic = topic
        self.user_position = user_position
        self.ai_position = ai_position
        try:
            self.phase = DebatePhase[phase]
        except KeyError:
            logging.warning(f"Invalid phase provided: {phase}. Defaulting to PREPARATION")
            self.phase = DebatePhase.PREPARATION
        self.time_remaining = time_remaining
        self.user_arguments: List[DebateMove] = []
        self.ai_arguments: List[DebateMove] = []
        self.user_rebuttals: List[tuple[int, DebateMove]] = []
        self.ai_rebuttals: List[tuple[int, DebateMove]] = []
        self.move_history: List[DebateMove] = []
        self.processed_moves: set = set()
        self.phase_start = time.perf_counter()
        self.user_turn = True
        self.move_counts = {
            "user": {"argument": 0, "opening_statement": 0, "refutation": 0, "closing_statement": 0},
            "ai": {"argument": 0, "opening_statement": 0, "refutation": 0, "closing_statement": 0}
        }
        self.phase_timings = {
            DebatePhase.PREPARATION: 30,
            DebatePhase.OPENING: 120,
            DebatePhase.ARGUMENTS: 180,
            DebatePhase.REFUTATION: 90,
            DebatePhase.CLOSING: 45
        }
        self.ai_response_times: List[float] = []
        self.user_performance: Dict[DebatePhase, Dict[str, Any]] = {
            phase: {"scores": [], "move_ids": set()} for phase in DebatePhase
        }
        self.ai_performance: Dict[DebatePhase, Dict[str, Any]] = {
            phase: {"scores": [], "move_ids": set()} for phase in DebatePhase
        }
        logging.warning(f"DebateState initialized: {debate_id}, topic={topic}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert the debate state to a dictionary."""
        return {
            "debate_id": self.debate_id,
            "user_id": self.user_id,
            "topic": self.topic,
            "user_position": self.user_position,
            "ai_position": self.ai_position,
            "phase": self.phase.name,
            "time_remaining": self.get_time_remaining(),
            "user_arguments": [move.to_dict() for move in self.user_arguments],
            "ai_arguments": [move.to_dict() for move in self.ai_arguments],
            "user_rebuttals": [{"index": idx, "move": move.to_dict()} for idx, move in self.user_rebuttals],
            "ai_rebuttals": [{"index": idx, "move": move.to_dict()} for idx, move in self.ai_rebuttals],
            "move_history": [move.to_dict() for move in self.move_history],
            "ai_response_times": self.ai_response_times
        }

    def add_move(self, move: DebateMove, player: str):
        """Record a move in the debate history for a player."""
        if not move or not player:
            logging.error(f"Invalid move or player: move={move}, player={player}")
            raise ValueError("Move and player cannot be empty")
        if player not in ["user", "ai"]:
            logging.error(f"Invalid player: {player}")
            raise ValueError("Player must be either 'user' or 'ai'")

        try:
            move_type = move.move_type or "unknown"
            content = move.content or ""
            if not content.strip():
                logging.warning(f"Empty move content for {player}: {move_type}")
                raise ValueError("Move content cannot be empty")
            source = move.source or "unknown"
            confidence = move.confidence if move.confidence is not None else 0.5  # Reverted to 0.5
            if move.confidence is None:
                logging.warning(f"Move confidence is None for {player}: {move_type}. Using default 0.5")
            response_time = move.response_time if move.response_time is not None else 0.0
            move_id = move.id if hasattr(move, 'id') else f"{player}_{move_type}_{hash(content)}"
        except AttributeError as e:
            logging.error(f"Invalid DebateMove attributes: {str(e)}")
            raise ValueError(f"DebateMove missing required attributes: {str(e)}")

        # Validate move type against current phase
        valid_moves = {
            DebatePhase.OPENING: ["opening_statement"],
            DebatePhase.ARGUMENTS: ["argument"],
            DebatePhase.REFUTATION: ["refutation"],
            DebatePhase.CLOSING: ["closing_statement"]
        }
        if self.phase in valid_moves and move_type not in valid_moves[self.phase]:
            logging.error(f"Invalid move type {move_type} for phase {self.phase.name}")
            raise ValueError(f"Move type {move_type} is not allowed in phase {self.phase.name}")

        if move_id in self.processed_moves:
            logging.warning(f"Duplicate move detected: {move_id}, skipping")
            return
        self.processed_moves.add(move_id)

        # Set the phase attribute on the move
        move.phase = self.phase

        self.move_history.append(move)
        self.move_counts[player][move_type] = self.move_counts[player].get(move_type, 0) + 1
        logging.warning(f"Added move by {player} in phase {self.phase.name}: {content[:50]} "
                       f"(Type: {move_type}, Source: {source}, Response Time: {response_time or 'N/A'})")

        if player == "ai" and response_time > 0:
            if response_time < 0 or response_time > 600:
                logging.warning(f"Invalid AI response time: {response_time}. Ignoring.")
            else:
                self.ai_response_times.append(response_time)

        if move_type == "opening_statement" and self.phase == DebatePhase.OPENING:
            if player == "user":
                self.user_arguments.append(move)
            else:
                self.ai_arguments.append(move)
        elif move_type == "argument" and self.phase == DebatePhase.ARGUMENTS:
            if player == "user":
                self.user_arguments.append(move)
            else:
                self.ai_arguments.append(move)
        elif move_type == "refutation" and self.phase == DebatePhase.REFUTATION:
            if player == "user":
                self.user_rebuttals.append((len(self.user_rebuttals), move))
            else:
                self.ai_rebuttals.append((len(self.ai_rebuttals), move))
        elif move_type == "closing_statement" and self.phase == DebatePhase.CLOSING:
            if player == "user":
                self.user_arguments.append(move)
            else:
                self.ai_arguments.append(move)

        self.record_performance(player, move, confidence)
        self.user_turn = not self.user_turn
        self.update_state()

    def record_performance(self, player: str, move: DebateMove, score: float):
        """Record performance for a move, ensuring no duplicates."""
        if player not in ["user", "ai"]:
            logging.error(f"Invalid player for performance: {player}")
            return
        performance_dict = self.user_performance if player == "user" else self.ai_performance
        move_id = move.id if hasattr(move, 'id') else f"{player}_{move.move_type}_{hash(move.content)}"

        if move_id not in performance_dict[self.phase]["move_ids"]:
            performance_dict[self.phase]["scores"].append(min(1.0, max(0.0, score)))
            performance_dict[self.phase]["move_ids"].add(move_id)
        else:
            logging.warning(f"Attempted to record duplicate performance for move {move_id}")

    def update_state(self):
        """Progress through debate phases with adaptive timing."""
        phase_complete = False
        elapsed = time.perf_counter() - self.phase_start
        phase_duration = self.phase_timings.get(self.phase, 0)

        # Adjust phase duration with a maximum cap of 300 seconds
        if self.ai_response_times:
            max_ai_time = max(self.ai_response_times)
            if max_ai_time > phase_duration:
                adjusted_duration = min(max_ai_time, 300)  # Cap at 300 seconds
                phase_duration = max(phase_duration, adjusted_duration)
                logging.warning(f"Adjusted phase {self.phase.name} duration to {phase_duration}s due to AI response time {max_ai_time:.2f}s")

        if self.phase == DebatePhase.PREPARATION:
            phase_complete = elapsed >= phase_duration
            if phase_complete:
                logging.warning("Preparation phase complete, advancing to OPENING")
        elif self.phase == DebatePhase.OPENING:
            phase_complete = (self.move_counts["user"].get("opening_statement", 0) >= 1 and
                              self.move_counts["ai"].get("opening_statement", 0) >= 1)
            if phase_complete:
                logging.warning("Opening phase complete, advancing to ARGUMENTS")
        elif self.phase == DebatePhase.ARGUMENTS:
            phase_complete = (self.move_counts["user"].get("argument", 0) >= 3 and
                              self.move_counts["ai"].get("argument", 0) >= 3)
            if phase_complete:
                logging.warning("Arguments phase complete, advancing to REFUTATION")
        elif self.phase == DebatePhase.REFUTATION:
            user_refutations = self.move_counts["user"].get("refutation", 0)
            ai_refutations = self.move_counts["ai"].get("refutation", 0)
            phase_complete = (user_refutations >= 3 and ai_refutations >= 3)
            if phase_complete:
                logging.warning(f"Refutation phase complete with user_refutations={user_refutations}, ai_refutations={ai_refutations}, advancing to CLOSING")
            else:
                logging.debug(f"Refutation phase continues: user_refutations={user_refutations}, ai_refutations={ai_refutations}")
        elif self.phase == DebatePhase.CLOSING:
            phase_complete = (self.move_counts["user"].get("closing_statement", 0) >= 1 and
                              self.move_counts["ai"].get("closing_statement", 0) >= 1)
            if phase_complete:
                logging.warning("Closing phase complete, advancing to COMPLETED")
        elif self.phase == DebatePhase.COMPLETED:
            logging.debug("Debate already completed, no state update needed")
            return

        if phase_complete:
            self.advance_phase()
        else:
            logging.debug(f"Phase {self.phase.name} continues: user_moves={self.move_counts['user']}, "
                          f"ai_moves={self.move_counts['ai']}, elapsed={elapsed:.1f}s")

    def advance_phase(self):
        """Move to the next debate phase after verifying current phase completion."""
        phases = list(DebatePhase)
        current_idx = phases.index(self.phase)

        required_moves = {
            DebatePhase.OPENING: ("opening_statement", 1),
            DebatePhase.ARGUMENTS: ("argument", 3),
            DebatePhase.REFUTATION: ("refutation", 3),
            DebatePhase.CLOSING: ("closing_statement", 1)
        }

        if self.phase in required_moves:
            move_type, required_count = required_moves[self.phase]
            user_count = self.move_counts["user"].get(move_type, 0)
            ai_count = self.move_counts["ai"].get(move_type, 0)
            if user_count < required_count or ai_count < required_count:
                logging.warning(f"Cannot advance from {self.phase.name}: "
                               f"User {move_type}={user_count}, AI {move_type}={ai_count}, "
                               f"Required={required_count}")
                return

        if current_idx < len(phases) - 1:
            self.phase = phases[current_idx + 1]
            self.phase_start = time.perf_counter()
            self.user_turn = True
            self.time_remaining = self.phase_timings.get(self.phase, 0)
            logging.warning(f"Advanced to phase: {self.phase.name}")
        else:
            self.phase = DebatePhase.COMPLETED
            self.time_remaining = 0
            logging.warning("Debate completed")

    def get_time_remaining(self) -> int:
        """Get remaining time in the current phase in seconds, adjusted for AI delays."""
        elapsed = time.perf_counter() - self.phase_start
        base_duration = self.phase_timings.get(self.phase, 0)
        if self.ai_response_times:
            max_ai_time = max(self.ai_response_times)
            if max_ai_time > base_duration:
                adjusted_duration = min(max_ai_time, 300)  # Cap at 300 seconds
                logging.warning(f"Adjusted time remaining for {self.phase.name} to account for AI response time {max_ai_time:.2f}s")
                return max(0, int(adjusted_duration - elapsed))
        return max(0, base_duration - int(elapsed))

    def _reset_debate_state(self):
        """Reset all debate state variables to initial values."""
        self.user_arguments = []
        self.ai_arguments = []
        self.user_rebuttals = []
        self.ai_rebuttals = []
        self.move_history = []
        self.processed_moves = set()
        self.ai_response_times = []
        self.move_counts = {
            "user": {"argument": 0, "opening_statement": 0, "refutation": 0, "closing_statement": 0},
            "ai": {"argument": 0, "opening_statement": 0, "refutation": 0, "closing_statement": 0}
        }
        self.user_performance = {phase: {"scores": [], "move_ids": set()} for phase in DebatePhase}
        self.ai_performance = {phase: {"scores": [], "move_ids": set()} for phase in DebatePhase}


    def _generate_feedback(self, user_won: Optional[bool]) -> str:
        """Generate detailed performance feedback for the user."""
        feedback = []

        arg_count = self.move_counts["user"].get("argument", 0)
        if arg_count >= 3:
            feedback.append("Excellent job presenting multiple arguments")
        elif arg_count >= 2:
            feedback.append("Good number of arguments, but you could add more")
        else:
            feedback.append("Try to present more arguments next time")

        if self.user_rebuttals:
            rebuttal_strength = np.mean([m.confidence for _, m in self.user_rebuttals]) if self.user_rebuttals else 0.5
            if rebuttal_strength > 0.8:
                feedback.append("Your rebuttals were very effective")
            elif rebuttal_strength > 0.6:
                feedback.append("Your rebuttals were decent but could be stronger")
            else:
                feedback.append("Work on strengthening your counter-arguments")

        if self.phase == DebatePhase.COMPLETED:
            if user_won is True:
                feedback.append("Your closing statement effectively summarized your strong points")
            elif user_won is False:
                feedback.append("Your closing could have better highlighted your key arguments")
            else:
                feedback.append("The debate was close; refine your strategy for next time")

        return " ".join(feedback) if feedback else "No feedback available"

    def get_phase_duration(self, phase: DebatePhase) -> int:
        """Get the duration of a specific phase in seconds."""
        return self.phase_timings.get(phase, 0)

    def get_total_moves(self) -> int:
        """Get the total number of moves in the debate."""
        return len(self.move_history)

    def get_player_moves(self, player: str) -> List[Dict[str, Any]]:
        """Get all moves made by a specific player."""
        if player not in ["user", "ai"]:
            logging.error(f"Invalid player: {player}")
            raise ValueError("Player must be either 'user' or 'ai'")
        return [move.to_dict() for move in self.move_history if move.source == player]

    def get_debate_id(self) -> str:
        return self.debate_id

    def get_user_id(self) -> str:
        return self.user_id

    def get_topic(self) -> str:
        return self.topic

    def get_user_position(self) -> str:
        return self.user_position

    def get_ai_position(self) -> str:
        return self.ai_position

    def get_phase(self) -> str:
        return self.phase.name

    def set_phase(self, phase: str):
        """Set the debate phase and reset timing."""
        try:
            self.phase = DebatePhase[phase]
            self.phase_start = time.perf_counter()
            self.user_turn = True
            self.time_remaining = self.phase_timings.get(self.phase, 0)
            logging.warning(f"Phase set to: {self.phase.name}")
        except KeyError:
            logging.error(f"Invalid phase: {phase}")
            raise ValueError(f"Invalid phase: {phase}")

    def set_time_remaining(self, time_remaining: int):
        """Set the remaining time for the current phase."""
        self.time_remaining = max(0, time_remaining)
        logging.debug(f"Time remaining set to: {self.time_remaining}s")

    def get_moves(self) -> List[DebateMove]:
        """Get all moves in the debate history."""
        return self.move_history

    def get_last_moves(self, count: int = 1) -> List[DebateMove]:
        """Get the last N moves from the debate history.
        
        Args:
            count (int): Number of most recent moves to return
            
        Returns:
            List of the most recent DebateMove objects, ordered from oldest to newest
        """
        return self.move_history[-count:] if len(self.move_history) >= count else self.move_history.copy()

    def get_phase_start_time(self) -> float:
        """Get the start time of the current phase."""
        return self.phase_start
        
    def get_moves_by_phase(self, phase_name: str) -> List[DebateMove]:
        """Get all moves that occurred during a specific phase.
        
        Args:
            phase_name: The name of the phase to filter moves by
            
        Returns:
            List of DebateMove objects that occurred during the specified phase
        """
        if not phase_name:
            return []
            
        # Convert string phase_name to enum if needed
        phase = None
        if isinstance(phase_name, str):
            try:
                phase = DebatePhase[phase_name]
            except KeyError:
                logging.warning(f"Invalid phase name: {phase_name}")
                return []
        else:
            phase = phase_name
            
        # Filter moves by phase
        return [move for move in self.move_history if move.phase == phase]