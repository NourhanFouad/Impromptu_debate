import time
import logging
from typing import Dict, Optional

# Configure logging to suppress non-critical messages
logging.basicConfig(
    level=logging.WARNING,  # Changed from INFO to WARNING
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

# Add filter to block repetitive creation logs
class MoveCreationFilter(logging.Filter):
    def filter(self, record):
        return not ("DebateMove created" in record.getMessage())

logging.getLogger().addFilter(MoveCreationFilter())

class DebateMove:
    """Represents a single move in the debate with type, confidence, content, source, and response time."""
    
    def __init__(self, move_type: str, confidence: float, content: str = "", source: Optional[str] = None, response_time: Optional[float] = None, phase=None):
        """
        Initialize a DebateMove with validation.
        
        Args:
            move_type (str): Type of move (e.g., 'argument', 'refutation').
            confidence (float): Confidence score (0.0 to 1.0).
            content (str, optional): Content of the move. Defaults to "".
            source (str, optional): Source of the move ('user' or 'ai'). Defaults to None.
            response_time (float, optional): Time taken to generate the move (seconds). Defaults to None.
            phase (DebatePhase, optional): The debate phase when this move was made. Defaults to None.
        
        Raises:
            ValueError: If inputs are invalid.
        """
        try:
            if not move_type or not isinstance(move_type, str):
                raise ValueError("Move type must be a non-empty string")
            if not isinstance(confidence, (int, float)):
                raise ValueError("Confidence must be a number")
            if not isinstance(content, str):
                raise ValueError("Content must be a string")
            if source is not None and source not in ["user", "ai"]:
                raise ValueError("Source must be 'user', 'ai', or None")
            if response_time is not None and (not isinstance(response_time, (int, float)) or response_time < 0):
                raise ValueError("Response time must be a non-negative number or None")

            self.move_type = move_type
            self.confidence = min(max(float(confidence), 0.0), 1.0)  # Clamped between 0 and 1
            self.content = content
            self.source = source
            self.timestamp = time.perf_counter()  # Creation time
            self.response_time = float(response_time) if response_time is not None else None
            self.phase = phase  # Store the debate phase
            # Creation log suppressed by MoveCreationFilter
        except Exception as e:
            logging.error(f"Error initializing DebateMove: {str(e)}")
            raise

    def __str__(self) -> str:
        """Return a string representation of the debate move."""
        content_snippet = self.content[:50] + "..." if len(self.content) > 50 else self.content
        source_str = f" [{self.source}]" if self.source else ""
        response_str = f" (Response Time: {self.response_time:.2f}s)" if self.response_time else ""
        return f"{self.move_type} (Confidence: {self.confidence:.2f}){source_str}: {content_snippet}{response_str}"

    def __iter__(self):
        """Prevent unpacking of DebateMove objects."""
        raise TypeError(f"'{self.__class__.__name__}' object is not iterable. Use to_dict() or getter methods instead")

    def to_dict(self) -> Dict:
        """Convert the debate move to a dictionary."""
        phase_name = self.phase.name if self.phase and hasattr(self.phase, 'name') else None
        return {
            "type": self.move_type,
            "confidence": self.confidence,
            "content": self.content,
            "source": self.source,
            "timestamp": self.timestamp,
            "response_time": self.response_time,
            "phase": phase_name
        }

    def get_move_type(self) -> str:
        """Get the type of the move."""
        return self.move_type

    def get_confidence(self) -> float:
        """Get the confidence score of the move."""
        return self.confidence

    def get_content(self) -> str:
        """Get the content of the move."""
        return self.content

    def get_source(self) -> Optional[str]:
        """Get the source of the move ('user' or 'ai')."""
        return self.source

    def get_timestamp(self) -> float:
        """Get the timestamp of when the move was created."""
        return self.timestamp

    def get_response_time(self) -> Optional[float]:
        """Get the response time of the move."""
        return self.response_time
        
    def get_phase(self):
        """Get the debate phase when this move was made."""
        return self.phase

    def set_response_time(self, response_time: float) -> None:
        """
        Set the response time of the move.
        
        Args:
            response_time (float): Time taken to generate the move (seconds).
        
        Raises:
            ValueError: If response_time is invalid.
        """
        if not isinstance(response_time, (int, float)) or response_time < 0:
            raise ValueError("Response time must be a non-negative number")
        self.response_time = float(response_time)
        logging.warning(f"Response time set for {self.move_type} from {self.source or 'unknown'}: {response_time:.2f}s")
        
    def set_confidence(self, confidence: float) -> None:
        """
        Set the confidence score of the move.
        
        Args:
            confidence (float): New confidence score (0.0 to 1.0).
        
        Raises:
            ValueError: If confidence is invalid.
        """
        if not isinstance(confidence, (int, float)):
            raise ValueError("Confidence must be a number")
        self.confidence = min(max(float(confidence), 0.0), 1.0)  # Clamped between 0 and 1
        logging.warning(f"Confidence updated for {self.move_type} from {self.source or 'unknown'}: {self.confidence:.2f}")