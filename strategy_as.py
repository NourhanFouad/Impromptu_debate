import logging
import time
import math
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict, Counter
import numpy as np
import os

# Check module imports
try:
    import sys
    import random
except ImportError as e:
    logging.error(f"Failed to import sys or random: {e}")
    raise

# Add current path to ensure local module imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from debate_move import DebateMove
from debate_state import DebateState

# Configure logging to suppress non-critical messages
logging.basicConfig(
    level=logging.WARNING,
    filename='strategy_as.log',
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='a'
)

# Add filter to block repetitive logs
class StrategyLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Analyzed argument with phase",
            "Analyzed argument without phase",
            "Predicted move type",
            "Calculated confidence"
        ])

logging.getLogger().addFilter(StrategyLogFilter())

class MCTSNode:
    """Node for Monte Carlo Tree Search used in Adversarial Search."""
    def __init__(self, state: DebateState, move: Optional[DebateMove] = None, parent: Optional['MCTSNode'] = None):
        if not state:
            logging.error("State cannot be empty")
            raise ValueError("State cannot be empty")
        self.state = state
        self.move = move
        self.parent = parent
        self.children: List[MCTSNode] = []
        self.visits = 0
        self.total_value = 0.0

    def is_leaf(self) -> bool:
        """Check if the node is a leaf node."""
        return len(self.children) == 0

    def select_child(self, exploration_weight: float = 1.0) -> 'MCTSNode':
        """Select child using UCB1 formula."""
        if not self.children:
            logging.error("Cannot select child from a leaf node")
            raise ValueError("Cannot select child from a leaf node")
        return max(self.children, key=lambda c: c.ucb_score(exploration_weight))

    def ucb_score(self, exploration_weight: float) -> float:
        """Calculate UCB1 score for node selection."""
        if self.visits == 0:
            return float('inf')
        exploitation = self.total_value / self.visits
        exploration = exploration_weight * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration

    def add_child(self, state: DebateState, move: DebateMove) -> 'MCTSNode':
        """Add a new child node."""
        child = MCTSNode(state, move, self)
        self.children.append(child)
        return child

    def backpropagate(self, result: float):
        """Backpropagate simulation results up the tree."""
        self.visits += 1
        self.total_value += result
        if self.parent:
            self.parent.backpropagate(result)

    def get_children(self) -> List['MCTSNode']:
        """Get the list of child nodes."""
        return self.children

    def get_visits(self) -> int:
        """Get the number of visits to this node."""
        return self.visits

    def get_total_value(self) -> float:
        """Get the total value accumulated at this node."""
        return self.total_value

class ArgumentationStrategy:
    """Adversarial Search engine for debate strategies using MCTS."""
    def __init__(self):
        self.move_types = [
            "present_evidence", "logical_reasoning", "counter_argument",
            "emotional_appeal", "example", "analogy", "expert_opinion",
            "consequence", "reframing", "rhetorical_question",
            "credibility", "storytelling", "concession", "common_ground",
            "opening_statement", "argument", "refutation", "closing_statement"
        ]

        self.move_patterns = defaultdict(Counter)
        self.counter_strategy_matrix = self._init_counter_matrix()
        self.move_effectiveness = {move: 0.5 for move in self.move_types}
        self.move_transitions = self._init_transition_matrix()

        self.exploration_factor = 0.7
        self.simulation_depth = 5  # Increase depth for better exploration
        self.simulation_count = 200  # Increase simulation count for better performance

        self.keyword_patterns = self._init_keyword_patterns()
        self.linguistic_patterns = self._init_linguistic_patterns()

        self.confidence_history: List[float] = []
        self.confidence_history_limit = 100
        self.adaptation_rate = 0.3  # Increase adaptation rate for faster updates
        self.move_history: List[DebateMove] = []
        self.move_history_limit = 200
        self.processed_moves = set()
        logging.warning("ArgumentationStrategy initialized successfully")

    def _init_counter_matrix(self) -> Dict[str, Dict[str, float]]:
        """Initialize counter-strategy effectiveness matrix."""
        matrix = {m: {m2: 0.5 for m2 in self.move_types} for m in self.move_types}
        matrix["unknown"] = {m2: 0.5 for m2 in self.move_types}

        strong_counters = {
            "present_evidence": ["counter_argument", "reframing"],
            "logical_reasoning": ["example", "analogy"],
            "emotional_appeal": ["logical_reasoning", "present_evidence"],
            "expert_opinion": ["counter_argument", "reframing"],
            "storytelling": ["logical_reasoning", "present_evidence"],
            "rhetorical_question": ["logical_reasoning", "present_evidence"],
            "opening_statement": ["counter_argument", "logical_reasoning"],
            "argument": ["counter_argument", "present_evidence"],
            "refutation": ["logical_reasoning", "example"],
            "closing_statement": ["reframing", "emotional_appeal"],
            "unknown": ["logical_reasoning", "present_evidence"]
        }

        for move, counters in strong_counters.items():
            for counter in counters:
                if counter in self.move_types:
                    matrix[move][counter] = 0.8

        logging.debug("Counter matrix initialized")
        return matrix

    def _init_transition_matrix(self) -> Dict[str, Dict[str, float]]:
        """Initialize Markov transition matrix for move sequences."""
        matrix = {m: {m2: 1/len(self.move_types) for m2 in self.move_types} 
                 for m in self.move_types}
        matrix["unknown"] = {m2: 1/len(self.move_types) for m2 in self.move_types}
        return matrix

    def _init_keyword_patterns(self) -> Dict[str, List[str]]:
        """Initialize keyword patterns for move classification."""
        return {
            "present_evidence": ["study", "data", "research", "statistics", "evidence"],
            "logical_reasoning": ["therefore", "thus", "because", "reason", "logic"],
            "emotional_appeal": ["feel", "pain", "suffering", "hope", "fear"],
            "example": ["example", "instance", "case in point", "for instance"],
            "analogy": ["like", "similar to", "just as", "comparable to"],
            "expert_opinion": ["professor", "study", "research shows", "experts"],
            "consequence": ["lead to", "result in", "outcome will", "consequence"],
            "opening_statement": ["stand before you", "argue against", "argue for"],
            "argument": ["point", "reason", "support", "claim"],
            "refutation": ["however", "contradict", "disagree", "counter"],
            "closing_statement": ["in conclusion", "finally", "to summarize"],
            "unknown": []
        }

    def _init_linguistic_patterns(self) -> Dict[str, Dict[str, float]]:
        """Initialize linguistic patterns for move classification."""
        return {
            "rhetorical_question": {"?": 1.0, "how can": 0.8, "why would": 0.8},
            "storytelling": {"story": 1.0, "once upon": 0.9, "narrative": 0.7},
            "credibility": {"experience": 0.9, "qualification": 0.8, "expertise": 0.8},
            "opening_statement": {"ladies and gentlemen": 0.9, "i stand": 0.8},
            "closing_statement": {"in conclusion": 0.9, "to summarize": 0.8},
            "unknown": {}
        }

    def initialize_strategy(self) -> Dict:
        """Initialize a new strategy for the debate."""
        strategy = {"exploration_factor": self.exploration_factor}
        logging.warning("Initialized adversarial strategy: %s", strategy)
        return strategy

    def analyze_argument(self, argument: str, phase: str = None) -> Dict[str, Any]:
        """Analyze an argument and classify its move type with confidence."""
        if not argument or not isinstance(argument, str):
            logging.error("Invalid argument provided for analysis: argument=%s", argument)
            return {"type": "unknown", "confidence": 0.5}

        try:
            if phase:
                move_type = phase.lower()
                if move_type not in self.move_types:
                    logging.warning("Phase %s not in move_types, defaulting to 'argument'", phase)
                    move_type = "argument"
                confidence = 0.9
            else:
                features = self._extract_features(argument)
                move_type = self._predict_move_type(features)
                confidence = self._calculate_confidence(features, move_type)
            
            logging.debug(f"Analyzed argument: type={move_type}, confidence={confidence:.2f}")
            return {
                "type": move_type,
                "confidence": confidence
            }
        except Exception as e:
            logging.error("Error analyzing argument: %s", str(e))
            return {"type": "unknown", "confidence": 0.5}

    def _extract_features(self, text: str) -> Dict[str, float]:
        """Extract linguistic features from argument text."""
        try:
            text = text.lower()
            features = defaultdict(float)

            for move_type, keywords in self.keyword_patterns.items():
                matches = sum(1 for kw in keywords if kw in text)
                features[move_type] = min(1.0, matches / (len(keywords) or 1))

            for move_type, patterns in self.linguistic_patterns.items():
                for pattern, weight in patterns.items():
                    if pattern in text:
                        features[move_type] = max(features[move_type], weight)

            sentences = text.split(".")
            if len(sentences) > 3:
                features["storytelling"] = max(features["storytelling"], 0.7)
            if "?" in text:
                features["rhetorical_question"] = max(features["rhetorical_question"], 1.0)

            positive_words = ["benefit", "advantage", "improve", "better"]
            negative_words = ["problem", "danger", "worse", "harm"]
            pos_score = sum(1 for w in positive_words if w in text) / (len(positive_words) or 1)
            neg_score = sum(1 for w in negative_words if w in text) / (len(negative_words) or 1)
            if pos_score > 0.3:
                features["positive_appeal"] = pos_score
            if neg_score > 0.3:
                features["negative_appeal"] = neg_score

            return features
        except Exception as e:
            logging.error("Error extracting features: %s", str(e))
            return defaultdict(float)

    def _predict_move_type(self, features: Dict[str, float]) -> str:
        """Predict the most likely move type using weighted features."""
        try:
            if not features or not self.move_types:
                logging.warning("No features or move types, selecting default move")
                return "argument" if self.move_types else "unknown"

            scored_moves = []
            for move in self.move_types:
                feature_score = features.get(move, 0)
                effectiveness = self.move_effectiveness.get(move, 0.5)
                weight = 0.6 * feature_score + 0.4 * effectiveness
                scored_moves.append((move, weight))

            predicted_move = max(scored_moves, key=lambda x: x[1])[0]
            logging.debug(f"Predicted move type: {predicted_move}")
            return predicted_move
        except Exception as e:
            logging.error("Error predicting move type: %s", str(e))
            return "unknown"

    def _calculate_confidence(self, features: Dict[str, float], move_type: str) -> float:
        """Calculate confidence score for move prediction."""
        try:
            feature_score = features.get(move_type, 0.0)
            effectiveness = self.move_effectiveness.get(move_type, 0.5)
            confidence = min(1.0, (0.7 * feature_score + 0.3 * effectiveness))
            logging.debug(f"Calculated confidence: move_type={move_type}, confidence={confidence:.2f}")
            return confidence
        except Exception as e:
            logging.error("Error calculating confidence: %s", str(e))
            return 0.5

    def generate_counter_move(self, opponent_move: DebateMove, state: DebateState) -> Tuple[DebateMove, float]:
        """Generate optimal counter move using MCTS."""
        if not opponent_move or not state:
            logging.error("Invalid opponent move or state: move=%s, state=%s", opponent_move, state)
            random_move = self._generate_random_move(state.get_topic() if state else None)
            return random_move, 0.0
        
        start_time = time.perf_counter()
        try:
            # التحقق من خصائص DebateMove
            move_type = getattr(opponent_move, 'move_type', "unknown") or "unknown"
            content = getattr(opponent_move, 'content', "") or ""
            if move_type not in self.move_types and move_type != "unknown":
                logging.warning("Unknown opponent move type: %s, defaulting to 'unknown'", move_type)
                move_type = "unknown"

            root = MCTSNode(state, opponent_move)
            for _ in range(self.simulation_count):
                node = self._select_node(root)
                new_state = self._simulate_state(node.state, node.move)
                result = self._simulate_debate(new_state)
                node.backpropagate(result)

            best_child = max(root.get_children(), key=lambda c: c.get_visits(), default=None)
            response_time = time.perf_counter() - start_time
            if not best_child:
                logging.warning("No valid counter moves found, using matrix fallback")
                counter_move = self._matrix_counter_move(move_type, content, state.get_topic())
                return counter_move, response_time

            selected_move = best_child.move
            logging.warning("Generated MCTS counter move: type=%s, content=%s", 
                           selected_move.move_type, selected_move.content[:50])
            return selected_move, response_time
        except AttributeError as e:
            logging.error("Invalid DebateMove attributes: %s", str(e))
            counter_move = self._matrix_counter_move("unknown", content, state.get_topic())
            response_time = time.perf_counter() - start_time
            return counter_move, response_time
        except Exception as e:
            logging.error("Error generating counter move: %s", str(e))
            counter_move = self._matrix_counter_move("unknown", content, state.get_topic())
            response_time = time.perf_counter() - start_time
            return counter_move, response_time

    def _select_node(self, node: MCTSNode) -> MCTSNode:
        """Select a node for expansion using UCB1."""
        try:
            while not node.is_leaf():
                node = node.select_child(self.exploration_factor)
            if node.get_visits() == 0:
                return node
            self._expand_node(node)
            children = node.get_children()
            if not children:
                logging.warning("No children to select after expansion")
                return node
            return random.choice(children)
        except Exception as e:
            logging.error("Error selecting MCTS node: %s", str(e))
            return node

    def _expand_node(self, node: MCTSNode):
        """Expand the node with possible counter moves."""
        try:
            topic = node.state.get_topic()
            opponent_content = node.move.content if node.move and hasattr(node.move, 'content') else ""
            for move_type in self.move_types:
                content = self._generate_counter_content(move_type, opponent_content, topic)
                confidence = self.move_effectiveness.get(move_type, 0.5)
                counter_move = DebateMove(move_type, confidence, content)
                new_state = self._simulate_state(node.state, counter_move)
                node.add_child(new_state, counter_move)
        except AttributeError as e:
            logging.error("Invalid DebateMove attributes in expand_node: %s", str(e))
        except Exception as e:
            logging.error("Error expanding MCTS node: %s", str(e))

    def _simulate_state(self, state: DebateState, move: DebateMove) -> DebateState:
        """Simulate a new debate state after a move."""
        try:
            if not hasattr(move, 'move_type') or not hasattr(move, 'content'):
                logging.error("Invalid DebateMove in simulate_state")
                return state

            new_state = DebateState(
                debate_id=state.get_debate_id(),
                user_id=state.get_user_id(),
                topic=state.get_topic(),
                user_position=state.get_user_position(),
                ai_position=state.get_ai_position(),
                phase=state.get_phase(),
                time_remaining=state.get_time_remaining()
            )
            new_state.add_move(move, move.source or "ai")
            return new_state
        except AttributeError as e:
            logging.error("Invalid attributes in simulate_state: %s", str(e))
            return state
        except Exception as e:
            logging.error("Error simulating state: %s", str(e))
            return state

    def _simulate_debate(self, state: DebateState) -> float:
        """Simulate a debate to evaluate a move."""
        try:
            depth = self.simulation_depth
            current_state = state
            score = 0.5
            topic = state.get_topic()
            for _ in range(depth):
                move_type = random.choices(
                    self.move_types, 
                    weights=[self.move_effectiveness.get(mt, 0.5) for mt in self.move_types],
                    k=1
                )[0]
                content = self._generate_counter_content(move_type, "", topic)
                move = DebateMove(move_type, self.move_effectiveness.get(move_type, 0.5), content)
                current_state.add_move(move, "ai")
                # إضافة وزن لصلة الموضوع
                relevance = 1.0 if topic and any(kw in content.lower() for kw in topic.lower().split()) else 0.7
                score = 0.6 * self.move_effectiveness.get(move_type, 0.5) + 0.4 * relevance
            logging.debug(f"Simulated debate: score={score:.2f}, topic={topic}")
            return score
        except Exception as e:
            logging.error("Error simulating debate: %s", str(e))
            return 0.5

    def _matrix_counter_move(self, opponent_move_type: str, opponent_content: str, topic: str) -> DebateMove:
        """Fallback to matrix-based counter move selection."""
        try:
            counters = self.counter_strategy_matrix.get(opponent_move_type, {})
            best_counters = sorted(counters.items(), key=lambda x: x[1], reverse=True)[:3]
            if not best_counters:
                logging.warning("No counters for move type: %s", opponent_move_type)
                return self._generate_random_move(topic)

            moves, weights = zip(*best_counters)
            selected_move = random.choices(moves, weights=weights, k=1)[0]
            content = self._generate_counter_content(selected_move, opponent_content, topic)
            confidence = counters.get(selected_move, 0.5)

            counter_move = DebateMove(selected_move, confidence, content)
            logging.warning("Generated matrix counter move: type=%s, confidence=%.2f", selected_move, confidence)
            return counter_move
        except Exception as e:
            logging.error("Error in matrix counter move: %s", str(e))
            return self._generate_random_move(topic)

    def _generate_counter_content(self, move_type: str, opponent_content: str, topic: str = None) -> str:
        """Generate content for a counter move."""
        try:
            templates = {
                "present_evidence": "Evidence suggests that in the context of {}, {} is more accurate.",
                "logical_reasoning": "Logically, {} implies {}, which counters your point.",
                "counter_argument": "You claim {}, but evidence on {} shows otherwise.",
                "emotional_appeal": "Consider the emotional impact of {} on {}.",
                "example": "For example, in {}, we see {} refuting your point.",
                "analogy": "It's like {}, where {} demonstrates a different perspective.",
                "expert_opinion": "Experts on {} agree that {}.",
                "consequence": "This approach to {} would lead to {}.",
                "reframing": "Let's view {} as {}, which changes the perspective.",
                "rhetorical_question": "How can {} justify {} in this context?",
                "credibility": "Based on established research on {}, {}.",
                "storytelling": "A story about {} illustrates why {}.",
                "concession": "While {} is valid, {} provides a stronger case.",
                "common_ground": "We both value {}, but {} offers a better solution.",
                "opening_statement": "On the topic of {}, let's consider {}.",
                "argument": "The argument for {} is supported by {}.",
                "refutation": "Your point on {} is countered by {}.",
                "closing_statement": "In summary, {} underscores the importance of {}.",
                "unknown": "Considering {}, a balanced perspective is {}."
            }

            base_template = templates.get(move_type, "The counterpoint on {} is {}.")
            topic_filler = topic or "this topic"
            content_filler = opponent_content[:30] + "..." if opponent_content else "a relevant perspective"
            content = base_template.format(topic_filler, content_filler)
            return content
        except Exception as e:
            logging.error("Error generating counter content: %s", str(e))
            return f"Counterpoint on {topic or 'topic'}: a relevant perspective."

    def _generate_random_move(self, topic: str = None) -> DebateMove:
        """Generate a random move with medium confidence."""
        try:
            if not self.move_types:
                logging.error("Move types list is empty")
                return DebateMove("unknown", 0.5, "Default random move")
            move_type = random.choice(self.move_types)
            content = self._generate_counter_content(move_type, "", topic)
            random_move = DebateMove(move_type, 0.5, content)
            logging.warning("Generated random move: type=%s", move_type)
            return random_move
        except Exception as e:
            logging.error("Error generating random move: %s", str(e))
            return DebateMove("unknown", 0.5, "Default random move")

    def update_strategy(self, move: DebateMove, effectiveness: float, debate_state: Optional[DebateState] = None):
        """Update strategy based on move effectiveness and debate state."""
        if not move or not isinstance(effectiveness, (int, float)) or not 0 <= effectiveness <= 1:
            logging.error("Invalid move or effectiveness: move=%s, effectiveness=%s", move, effectiveness)
            return
        
        try:
            # Get move properties with robust fallbacks
            move_type = getattr(move, 'move_type', "unknown") or "unknown"
            confidence = getattr(move, 'confidence', 0.5) or 0.5
            content = getattr(move, 'content', "") or ""
            source = getattr(move, 'source', "unknown") or "unknown"
            
            if move_type not in self.move_types:
                logging.warning("Unknown move type: %s", move_type)
                move_type = "unknown"

            # Prevent duplicate processing
            move_id = f"{move_type}_{effectiveness}_{id(move)}"
            if move_id in self.processed_moves:
                logging.debug(f"Duplicate move update skipped: {move_id}")
                return
            self.processed_moves.add(move_id)

            # Update move history with limit management
            self.move_history.append(move)
            if len(self.move_history) > self.move_history_limit:
                self.move_history.pop(0)
                logging.debug("Cleared oldest move history entry to maintain limit")

            # Calculate enhanced effectiveness based on content analysis
            enhanced_effectiveness = effectiveness
            
            # Factor 1: Content length (reward substantive responses)
            word_count = len(content.split())
            word_count_factor = min(1.0, word_count / 100)  # Normalize to 0-1
            
            # Factor 2: Evidence presence
            evidence_markers = ["research", "study", "evidence", "according to", "data", "statistics", "expert"]
            has_evidence = any(marker in content.lower() for marker in evidence_markers)
            evidence_factor = 0.2 if has_evidence else 0.0
            
            # Factor 3: Reasoning markers
            reasoning_markers = ["because", "therefore", "thus", "consequently", "as a result", "since", "given that"]
            has_reasoning = any(marker in content.lower() for marker in reasoning_markers)
            reasoning_factor = 0.15 if has_reasoning else 0.0
            
            # Add small random factor to prevent local optima stagnation
            random_factor = random.uniform(-0.05, 0.05)
            
            # Calculate enhanced effectiveness with all factors
            enhanced_effectiveness = (
                0.5 * effectiveness +  # Base effectiveness from evaluation
                0.2 * word_count_factor +  # Reward substantive content
                0.15 * evidence_factor +  # Reward evidence use
                0.1 * reasoning_factor +  # Reward logical reasoning
                0.05 * random_factor  # Prevent stagnation
            )
            
            # Ensure value is in valid range
            enhanced_effectiveness = max(0.1, min(0.99, enhanced_effectiveness))
            
            # Log detailed effectiveness calculation
            logging.warning(f"Enhanced effectiveness calculation: base={effectiveness:.2f}, words={word_count_factor:.2f}, "
                          f"evidence={evidence_factor:.2f}, reasoning={reasoning_factor:.2f}, "
                          f"random={random_factor:.2f}, final={enhanced_effectiveness:.2f}")

            # Update move effectiveness with enhanced value
            current = self.move_effectiveness.get(move_type, 0.5)
            self.move_effectiveness[move_type] = (1 - self.adaptation_rate) * current + self.adaptation_rate * enhanced_effectiveness
            logging.debug(f"Updated move_effectiveness: {move_type} = {self.move_effectiveness[move_type]:.2f}")

            # Update counter strategy matrix based on opponent's last move
            if len(self.move_history) >= 2:
                last_opponent_move = self.move_history[-2]
                opponent_move_type = getattr(last_opponent_move, 'move_type', "unknown") or "unknown"
                current = self.counter_strategy_matrix[opponent_move_type].get(move_type, 0.5)
                self.counter_strategy_matrix[opponent_move_type][move_type] = (
                    (1 - self.adaptation_rate) * current + self.adaptation_rate * enhanced_effectiveness
                )
                logging.debug(f"Updated counter_strategy_matrix: {opponent_move_type} -> {move_type} = {self.counter_strategy_matrix[opponent_move_type][move_type]:.2f}")

            # Update transition matrix for move sequence modeling
            if len(self.move_history) >= 2:
                prev_move = self.move_history[-2]
                prev_move_type = getattr(prev_move, 'move_type', "unknown") or "unknown"
                self._update_transition_matrix(prev_move_type, move_type)

            # Add topic relevance weighting if debate state available
            if debate_state:
                topic = debate_state.get_topic()
                if topic and content:
                    topic_keywords = set(topic.lower().split())
                    content_words = set(content.lower().split())
                    # Calculate overlap between topic keywords and content
                    overlap = len(topic_keywords.intersection(content_words))
                    relevance = min(1.0, overlap / max(1, len(topic_keywords) / 2))
                    enhanced_effectiveness = 0.8 * enhanced_effectiveness + 0.2 * relevance
                    logging.debug(f"Adjusted effectiveness with topic relevance: {enhanced_effectiveness:.2f}, topic={topic}")

            # Update confidence history with limit management
            self.confidence_history.append(confidence)
            if len(self.confidence_history) > self.confidence_history_limit:
                self.confidence_history.pop(0)
                logging.debug("Cleared oldest confidence history entry to maintain limit")

            # Dynamically adapt exploration factor based on recent performance
            self._adapt_exploration()
            
            logging.warning(f"Updated strategy: move_type={move_type}, source={source}, effectiveness={enhanced_effectiveness:.2f}")
            return enhanced_effectiveness
        except AttributeError as e:
            logging.error("Invalid DebateMove attributes in update_strategy: %s", str(e))
            return effectiveness
        except Exception as e:
            logging.error("Error updating strategy: %s", str(e))
            return effectiveness

    def _update_transition_matrix(self, from_move: str, to_move: str):
        """Update Markov transition probabilities."""
        try:
            if from_move in self.move_transitions and to_move in self.move_transitions[from_move]:
                self.move_transitions[from_move][to_move] += self.adaptation_rate
                total = sum(self.move_transitions[from_move].values())
                if total > 0:
                    for move in self.move_transitions[from_move]:
                        self.move_transitions[from_move][move] /= total
        except Exception as e:
            logging.error("Error updating transition matrix: %s", str(e))

    def _adapt_exploration(self):
        """Adjust exploration factor based on confidence history and move effectiveness."""
        try:
            # Early return if we don't have enough history
            if len(self.confidence_history) < 3:
                return

            # Calculate recent confidence trend
            recent_confidence = np.mean(self.confidence_history[-3:])
            
            # Calculate effectiveness trend from move history
            recent_effectiveness = []
            for move in self.move_history[-5:]:
                move_type = getattr(move, 'move_type', "unknown")
                if move_type in self.move_effectiveness:
                    recent_effectiveness.append(self.move_effectiveness[move_type])
            
            # If we have recent effectiveness data, use it
            if recent_effectiveness:
                avg_effectiveness = np.mean(recent_effectiveness)
                
                # Dynamic adaptation based on both confidence and effectiveness
                if recent_confidence > 0.7 and avg_effectiveness > 0.7:
                    # High confidence and effectiveness - exploit more
                    self.exploration_factor = max(0.2, self.exploration_factor - 0.08)
                    logging.debug("Decreasing exploration - high confidence and effectiveness")
                elif recent_confidence < 0.5 or avg_effectiveness < 0.5:
                    # Low confidence or effectiveness - explore more
                    self.exploration_factor = min(1.0, self.exploration_factor + 0.08)
                    logging.debug("Increasing exploration - low confidence or effectiveness")
                else:
                    # Balanced state - minor adjustment
                    variance = np.var(recent_effectiveness) if len(recent_effectiveness) > 1 else 0
                    # Higher variance suggests uncertain environment - explore more
                    if variance > 0.1:
                        self.exploration_factor = min(0.9, self.exploration_factor + 0.03)
                    else:
                        # Stable environment - slight exploitation increase
                        self.exploration_factor = max(0.3, self.exploration_factor - 0.02)
            else:
                # Fallback to simple confidence-based adjustment
                if recent_confidence > 0.7:
                    self.exploration_factor = max(0.3, self.exploration_factor - 0.05)
                elif recent_confidence < 0.5:
                    self.exploration_factor = min(1.0, self.exploration_factor + 0.05)
            
            # Add small random factor to prevent getting stuck
            self.exploration_factor += random.uniform(-0.02, 0.02)
            # Ensure value stays in valid range
            self.exploration_factor = max(0.1, min(1.0, self.exploration_factor))
            
            logging.warning(f"Adapted exploration_factor: {self.exploration_factor:.2f}, confidence={recent_confidence:.2f}")
        except Exception as e:
            logging.error("Error adapting exploration: %s", str(e))

    def get_move_types(self) -> List[str]:
        """Get the list of possible move types."""
        return self.move_types.copy()

    def get_exploration_factor(self) -> float:
        """Get the current exploration factor."""
        return self.exploration_factor

    def get_move_history(self) -> List[DebateMove]:
        """Get the history of moves."""
        return self.move_history.copy()

    def __str__(self) -> str:
        """String representation of the Argumentation Strategy."""
        return f"ArgumentationStrategy(exploration_factor={self.exploration_factor:.2f})"