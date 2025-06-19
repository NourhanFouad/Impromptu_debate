import logging
import time
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np

try:
    import random
except ImportError as e:
    logging.error(f"Failed to import random: {e}")
    raise

from debate_move import DebateMove
from debate_state import DebateState

# Configure logging to suppress non-critical messages
logging.basicConfig(
    level=logging.WARNING,
    filename='strategy_ga.log',
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='a'
)

# Add filter to block repetitive logs
class StrategyGALogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Recorded performance for move",
            "Generated strategy for phase",
            "Set fitness to",
            "Evaluated argument"
        ])

logging.getLogger().addFilter(StrategyGALogFilter())

class DebateStrategy:
    """Genetic representation of a debate strategy with performance tracking."""
    
    def __init__(self, genes: Dict[str, float] = None, tactics: List[str] = None):
        self.genes = genes or {
            "ethos": 0.33,
            "pathos": 0.33,
            "logos": 0.34
        }
        self.tactics = tactics or []
        self.fitness = 0.0
        self.effectiveness = defaultdict(list)
        self.effectiveness_limit = 50
        self.usage_count = 0
        self.recorded_moves = set()
        self.recorded_moves_limit = 100
        self.normalize_genes()

    def normalize_genes(self):
        """Ensure rhetorical elements sum to 1.0."""
        total = sum(self.genes.values())
        if total > 0:
            self.genes = {k: v / total for k, v in self.genes.items()}
        else:
            logging.warning("Sum of genes is zero, resetting to default")
            self.genes = {"ethos": 0.33, "pathos": 0.33, "logos": 0.34}
        self.ethos = self.genes.get("ethos", 0.33)
        self.pathos = self.genes.get("pathos", 0.33)
        self.logos = self.genes.get("logos", 0.34)

    def record_performance(self, opponent_move: str, score: float):
        """Track effectiveness against specific move types."""
        if not opponent_move or not isinstance(score, (int, float)) or score < 0 or score > 1:
            logging.error("Invalid opponent_move or score: move=%s, score=%s", opponent_move, score)
            return

        if opponent_move == "unknown" or opponent_move.lower() == "no rebuttal provided":
            logging.warning("Missing or empty move detected: %s", opponent_move)
            score = 0.3

        move_key = f"{opponent_move}_{score}_{id(self)}"
        if move_key in self.recorded_moves:
            logging.debug(f"Duplicate performance record skipped for move {opponent_move}")
            return

        self.effectiveness[opponent_move].append(score)
        if len(self.effectiveness[opponent_move]) > self.effectiveness_limit:
            self.effectiveness[opponent_move].pop(0)
            logging.debug(f"Cleared oldest effectiveness entry for {opponent_move} to maintain limit")
        
        self.usage_count += 1
        self.recorded_moves.add(move_key)
        if len(self.recorded_moves) > self.recorded_moves_limit:
            oldest_move = next(iter(self.recorded_moves))
            self.recorded_moves.remove(oldest_move)
            logging.debug("Cleared oldest recorded move to maintain limit")

    def get_effectiveness(self, move_type: str) -> float:
        """Get average effectiveness against a move type."""
        if move_type in self.effectiveness and self.effectiveness[move_type]:
            return np.mean(self.effectiveness[move_type])
        return sum(self.genes.values()) / len(self.genes)

    def get_dominant_element(self) -> str:
        """Get the dominant rhetorical element."""
        return max(self.genes.items(), key=lambda x: x[1])[0]

    def get_dominant_tactics(self, n: int) -> List[str]:
        """Get the top N tactics."""
        return self.tactics[:min(n, len(self.tactics))]

    def get_genes(self) -> Dict[str, float]:
        """Get the genes of the strategy."""
        return self.genes.copy()

    def get_tactics(self) -> List[str]:
        """Get the tactics of the strategy."""
        return self.tactics.copy()

    def set_fitness(self, fitness: float):
        """Set the fitness score of the strategy."""
        self.fitness = max(0.0, min(1.0, fitness))
        logging.info(f"Set fitness to {self.fitness:.2f}")

    def get_fitness(self) -> float:
        """Get the fitness score of the strategy."""
        return self.fitness

    def generate_strategy(self, debate_state: DebateState) -> Tuple['DebateStrategy', float]:
        """Generate a strategy based on the current debate state."""
        start_time = time.perf_counter()
        if not debate_state:
            logging.error("Debate state cannot be empty")
            raise ValueError("Debate state cannot be empty")

        phase = debate_state.get_phase()
        moves = debate_state.get_moves() or []
        ai_position = debate_state.get_ai_position()

        phase_genes = {
            "OPENING": {"ethos": 0.5, "pathos": 0.3, "logos": 0.2},
            "ARGUMENTS": {"ethos": 0.2, "pathos": 0.3, "logos": 0.5},
            "REFUTATION": {"ethos": 0.2, "pathos": 0.4, "logos": 0.4},
            "CLOSING": {"ethos": 0.3, "pathos": 0.5, "logos": 0.2}
        }
        self.genes = phase_genes.get(phase, {"ethos": 0.33, "pathos": 0.33, "logos": 0.34})

        if moves:
            last_opponent_move = None
            for move in reversed(moves):
                if move.get_source() == "user":
                    last_opponent_move = move
                    break

            if last_opponent_move:
                move_type = last_opponent_move.get_move_type() or "unknown"
                if not last_opponent_move.get_content():
                    move_type = "unknown"
                counter_tactics = {
                    "opening_statement": ["establish_credibility", "build_common_ground"],
                    "argument": ["address_counterarguments", "present_evidence"],
                    "refutation": ["logical_reasoning", "reframe_issue"],
                    "closing_statement": ["summarize_points", "appeal_to_emotion"],
                    "present_evidence": ["address_counterarguments", "reframe_issue"],
                    "logical_reasoning": ["appeal_to_emotion", "use_analogy"],
                    "emotional_appeal": ["logical_reasoning", "present_evidence"],
                    "example": ["logical_reasoning", "address_counterarguments"],
                    "analogy": ["present_evidence", "logical_reasoning"],
                    "expert_opinion": ["question_authority", "present_evidence"],
                    "consequence": ["reframe_issue", "logical_reasoning"],
                    "rhetorical_question": ["logical_reasoning", "present_evidence"],
                    "storytelling": ["logical_reasoning", "present_evidence"],
                    "unknown": ["logical_reasoning", "present_evidence"]
                }.get(move_type, ["logical_reasoning", "present_evidence"])

                new_tactics = counter_tactics[:]
                for tactic in self.tactics:
                    if tactic not in new_tactics and len(new_tactics) < 5:
                        new_tactics.append(tactic)
                self.tactics = new_tactics[:5]

        position_tactics = {
            "for": ["highlight_consequences", "build_common_ground"],
            "against": ["address_counterarguments", "reframe_issue"]
        }
        current_tactics = set(self.tactics)
        current_tactics.update(position_tactics.get(ai_position, []))
        self.tactics = list(current_tactics)[:5]

        if not self.tactics:
            self.tactics = ["logical_reasoning", "present_evidence", "appeal_to_emotion"]

        self.normalize_genes()
        response_time = time.perf_counter() - start_time
        logging.warning(f"Generated strategy for phase {phase}: genes={self.genes}, tactics={self.tactics[:3]}...")
        return self, response_time

    def __str__(self) -> str:
        """String representation of the strategy."""
        elements = ", ".join([f"{k}={v:.2f}" for k, v in self.genes.items()])
        tactics = f", tactics: {self.tactics[:3]}" if self.tactics else ""
        return f"Strategy({elements}{tactics}, fitness={self.fitness:.2f})"

class GeneticStrategy:
    """Genetic Algorithm optimizer for debate strategies."""
    
    def __init__(self, population_size: int = 50):
        self.population_size = population_size
        self.mutation_rate = 0.15
        self.crossover_rate = 0.7
        self.elite_count = max(1, int(population_size * 0.1))
        self.current_generation = 0
        self.max_strategy_time = 120.0
        self.processed_moves_limit = 500

        self.available_tactics = [
            "present_evidence",
            "appeal_to_emotion",
            "logical_reasoning",
            "address_counterarguments",
            "provide_examples",
            "use_analogy",
            "cite_expert_opinion",
            "highlight_consequences",
            "reframe_issue",
            "ask_rhetorical_questions",
            "establish_credibility",
            "tell_story",
            "concede_points",
            "build_common_ground",
            "use_statistics",
            "summarize_points",
            "question_authority"
        ]

        self.counter_matrix = {
            "opening_statement": ["establish_credibility", "build_common_ground"],
            "argument": ["address_counterarguments", "present_evidence"],
            "refutation": ["logical_reasoning", "reframe_issue"],
            "closing_statement": ["summarize_points", "appeal_to_emotion"],
            "present_evidence": ["address_counterarguments", "reframe_issue"],
            "appeal_to_emotion": ["logical_reasoning", "present_evidence"],
            "logical_reasoning": ["appeal_to_emotion", "use_analogy"],
            "cite_expert_opinion": ["question_authority", "present_evidence"],
            "tell_story": ["logical_reasoning", "present_evidence"],
            "use_statistics": ["challenge_methodology", "provide_context"],
            "unknown": ["logical_reasoning", "present_evidence"]
        }

        self.element_counters = {
            "ethos": "logos",
            "pathos": "logos",
            "logos": "pathos"
        }

        self.population = self._initialize_population()
        self.processed_moves = set()
        logging.warning("GeneticStrategy initialized with population size: %d", population_size)

    def evaluate_fitness(self, strategy: DebateStrategy, debate_state: DebateState) -> float:
        """Evaluate strategy fitness based on debate performance and state."""
        if not strategy or not debate_state:
            logging.warning("Strategy or debate state is empty, using default fitness")
            return 0.5  

        try:
            # Initialize default values for all variables used in fitness calculation
            base_fitness = 0.5
            phase_adjustment = 0.5
            move_success = 0.5
            effectiveness = 0.5
            context_relevance = 0.5
            
            # Get current phase
            phase = debate_state.get_phase()
            if not phase:
                return 0.5  # Default for no phase

            # Base fitness from effectiveness history
            phase_moves = debate_state.get_moves_by_phase(phase) if hasattr(debate_state, 'get_moves_by_phase') else []
            if not phase_moves:
                logging.debug("No moves in current phase, using default fitness")
                return 0.5  # Default for new phases

            # Get last opponent move for targeted counter-strategy
            opponent_move_type = "unknown"
            opponent_content = ""
            try:
                last_moves = debate_state.get_last_moves(2) if hasattr(debate_state, 'get_last_moves') else []
                if len(last_moves) >= 2:
                    opponent_move = last_moves[0] if last_moves[0].get_source() != "ai" else last_moves[1]
                    opponent_move_type = getattr(opponent_move, 'get_move_type', lambda: "unknown")()
                    opponent_content = getattr(opponent_move, 'get_content', lambda: "")() or ""
            except Exception as e:
                logging.warning(f"Error getting opponent move: {str(e)}")

            # Calculate fitness components
            base_fitness = strategy.get_effectiveness(opponent_move_type)
            phase_adjustment = self._calculate_phase_alignment(strategy, phase)
            move_success = self._calculate_adaptation_score(strategy)
            diversity_bonus = self._calculate_diversity_bonus(strategy)
            
            # Add content-based analysis for more dynamic adaptation
            content_score = 0.5
            if opponent_content:
                # Analyze content length (reward strategies that work against substantive arguments)
                word_count = len(opponent_content.split())
                content_length_factor = min(1.0, word_count / 100)  # Normalize to 0-1 range
                
                # Check for evidence markers in opponent content
                evidence_markers = ["research", "study", "evidence", "according to", "data", "statistics"]
                has_evidence = any(marker in opponent_content.lower() for marker in evidence_markers)
                evidence_factor = 0.2 if has_evidence else 0.0
                
                # Calculate content-based score
                content_score = 0.6 * content_length_factor + 0.4 * evidence_factor
            
            # Add small random factor to prevent local optima stagnation
            random_factor = random.uniform(-0.05, 0.05)
            
            # Find the last user move to evaluate effectiveness against
            effectiveness = 0.5  # Default effectiveness
            try:
                moves = debate_state.get_moves() if hasattr(debate_state, 'get_moves') else []
                last_move = None
                for move in reversed(moves):
                    if getattr(move, 'get_source', lambda: "")() == "user":
                        last_move = move
                        break
                        
                # Calculate effectiveness against last user move
                if last_move:
                    move_type = getattr(last_move, 'get_move_type', lambda: "unknown")()
                    effectiveness = strategy.get_effectiveness(move_type)
            except Exception as e:
                logging.warning(f"Error calculating effectiveness: {str(e)}")
            logging.debug(f"Effectiveness: last_move_type={last_move.get_move_type() if last_move else 'none'}, effectiveness={effectiveness:.2f}")
            
            
            context_relevance = 1.0 if getattr(strategy, 'tactics', []) else 0.5
            logging.debug(f"Context relevance: tactics={strategy.tactics}, relevance={context_relevance:.2f}")


            fitness = (
                0.3 * base_fitness +
                0.2 * phase_adjustment +
                0.3 * move_success +
                0.1 * effectiveness +
                0.1 * context_relevance
            )
            fitness = max(0.0, min(1.0, fitness)) + random_factor
            fitness = max(0.1, min(0.9, fitness))  # Ensure fitness stays within reasonable bounds
            
            logging.info(f"Fitness calculated for strategy {strategy}: base={base_fitness:.2f}, phase={phase_adjustment:.2f}, moves={move_success:.2f}, effectiveness={effectiveness:.2f}, relevance={context_relevance:.2f}, total={fitness:.2f}")
            return fitness
            
        except Exception as e:
            logging.error(f"Error evaluating fitness: {str(e)}")
            return 0.5  # Default fitness on error

    def _initialize_population(self) -> List[DebateStrategy]:
        """Create diverse initial population of strategies."""
        population = []

        for _ in range(self.population_size // 3):
            strategy = DebateStrategy()
            strategy.set_fitness(0.5)
            population.append(strategy)

        for element in ["ethos", "pathos", "logos"]:
            genes = {e: 0.1 for e in ["ethos", "pathos", "logos"]}
            genes[element] = 0.8
            tactics = random.sample(self.available_tactics, random.randint(3, 5))
            strategy = DebateStrategy(genes, tactics)
            strategy.set_fitness(0.5)
            population.append(strategy)

        for target, counter in self.element_counters.items():
            genes = {e: 0.1 for e in ["ethos", "pathos", "logos"]}
            genes[counter] = 0.7
            counter_tactics = [
                t for t in self.available_tactics
                if any(t in counters for counters in self.counter_matrix.values())
            ]
            tactics = random.sample(
                counter_tactics if counter_tactics else self.available_tactics,
                random.randint(3, 5)
            )
            strategy = DebateStrategy(genes, tactics)
            strategy.set_fitness(0.5)
            population.append(strategy)

        while len(population) < self.population_size:
            genes = {
                "ethos": random.random(),
                "pathos": random.random(),
                "logos": random.random()
            }
            tactics = random.sample(self.available_tactics, random.randint(3, 5))
            strategy = DebateStrategy(genes, tactics)
            strategy.set_fitness(0.5)
            population.append(strategy)

        return population

    def initialize_strategy(self) -> DebateStrategy:
        """Initialize a new strategy for the debate."""
        strategy = self.get_best_strategy()
        logging.warning("Initialized strategy: %s", strategy)
        return strategy

    def update_strategy(self, move: DebateMove, effectiveness: float, debate_state: DebateState):
        """Update strategy based on move effectiveness."""
        start_time = time.perf_counter()
        if not move or not isinstance(effectiveness, (int, float)) or effectiveness < 0 or effectiveness > 1:
            logging.error("Invalid move or effectiveness: move=%s, effectiveness=%s", move, effectiveness)
            return
        if not debate_state:
            logging.error("Debate state cannot be empty")
            return

        move_type = move.get_move_type() or "unknown"
        if not move.get_content():
            logging.warning("Empty move detected, assigning effectiveness=0.3")
            effectiveness = 0.3
            move_type = "unknown"

        move_id = f"{move_type}_{effectiveness}_{id(move)}_{self.current_generation}"
        if move_id in self.processed_moves:
            logging.debug(f"Duplicate move update skipped: {move_id}")
            return
        self.processed_moves.add(move_id)
        if len(self.processed_moves) > self.processed_moves_limit:
            oldest_move = next(iter(self.processed_moves))
            self.processed_moves.remove(oldest_move)
            logging.debug("Cleared oldest processed move to maintain limit")

        fitness_scores = []
        for strategy in self.population:
            strategy.record_performance(move_type, effectiveness)
            fitness = self.evaluate_fitness(strategy, debate_state)
            fitness_scores.append(fitness)
            strategy.set_fitness(fitness)
            logging.debug(f"Strategy update: move_type={move_type}, fitness={fitness:.2f}")

            elapsed_time = time.perf_counter() - start_time
            if elapsed_time > self.max_strategy_time:
                logging.warning("Strategy update exceeded time limit: %.2fs", elapsed_time)
                break

        try:
            self.evolve(fitness_scores, move_type)
            elapsed_time = time.perf_counter() - start_time
            logging.warning(f"Updated strategy for move {move_type} with effectiveness {effectiveness}")
        except Exception as e:
            elapsed_time = time.perf_counter() - start_time
            logging.error(f"Failed to evolve strategy for move {move_type}: {str(e)}")
            logging.warning(f"Strategy update completed with errors in {elapsed_time:.2f}s")

    def evolve(self, fitness_scores: List[float], opponent_move: str = None) -> DebateStrategy:
        """Evolve population based on performance."""
        start_time = time.perf_counter()
        if len(fitness_scores) != len(self.population):
            logging.error(
                "Fitness scores length does not match population size: %d vs %d",
                len(fitness_scores), len(self.population)
            )
            raise ValueError("Fitness scores must match population size")

        for i, strategy in enumerate(self.population):
            strategy.set_fitness(fitness_scores[i])

        self.population.sort(key=lambda x: x.get_fitness(), reverse=True)

        new_population = []
        new_population.extend([self._clone_strategy(s) for s in self.population[:self.elite_count]])

        while len(new_population) < self.population_size:
            parent1 = self._select_parent(opponent_move)
            parent2 = self._select_parent(opponent_move)

            if random.random() < self.crossover_rate:
                child = self._crossover(parent1, parent2)
            else:
                child = self._clone_strategy(parent1)

            child = self._mutate(child, opponent_move)
            new_population.append(child)

            elapsed_time = time.perf_counter() - start_time
            if elapsed_time > self.max_strategy_time:
                logging.warning("Evolution exceeded time limit: %.2fs", elapsed_time)
                break

        self.population = new_population[:self.population_size]
        self.current_generation += 1
        best_strategy = self.get_best_strategy(opponent_move)
        return best_strategy

    def _select_parent(self, opponent_move: str = None) -> DebateStrategy:
        """Tournament selection with move-specific effectiveness."""
        tournament = random.sample(self.population, min(3, len(self.population)))

        if opponent_move:
            for s in tournament:
                effectiveness = s.get_effectiveness(opponent_move)
                s.set_fitness(s.get_fitness() * (1.0 + effectiveness))

        return max(tournament, key=lambda x: x.get_fitness())

    def _crossover(self, parent1: DebateStrategy, parent2: DebateStrategy) -> DebateStrategy:
        """Two-point crossover for genes and tactics."""
        child_genes = {}
        keys = list(parent1.get_genes().keys())
        points = sorted(random.sample(range(1, len(keys)), min(2, len(keys) - 1)))

        for i, key in enumerate(keys):
            if i < points[0] or i >= points[1]:
                child_genes[key] = parent1.get_genes()[key]
            else:
                child_genes[key] = parent2.get_genes()[key]

        all_tactics = list(dict.fromkeys(parent1.get_tactics() + parent2.get_tactics()))
        child_tactics = (
            random.sample(all_tactics, min(random.randint(3, 5), len(all_tactics)))
            if all_tactics
            else []
        )

        child = DebateStrategy(child_genes, child_tactics)
        child.normalize_genes()
        return child

    def _mutate(self, strategy: DebateStrategy, opponent_move: str = None) -> DebateStrategy:
        """Mutate strategy with targeted adaptations."""
        mutated = self._clone_strategy(strategy)

        if opponent_move:
            opponent_element = self._get_move_element(opponent_move)
            if opponent_element in self.element_counters:
                counter_element = self.element_counters[opponent_element]
                mutated_genes = mutated.get_genes()
                mutated_genes[counter_element] = min(
                    0.9, mutated_genes[counter_element] + random.uniform(0.1, 0.3)
                )
                mutated = DebateStrategy(mutated_genes, mutated.get_tactics())

            counter_tactics = self.counter_matrix.get(opponent_move, [])
            mutated_tactics = mutated.get_tactics()
            for tactic in counter_tactics:
                if (
                    tactic not in mutated_tactics
                    and random.random() < 0.5
                    and len(mutated_tactics) < 5
                ):
                    mutated_tactics.append(tactic)
            mutated = DebateStrategy(mutated.get_genes(), mutated_tactics)

        mutated_genes = mutated.get_genes()
        for gene in mutated_genes:
            if random.random() < self.mutation_rate:
                mutated_genes[gene] = max(0.1, min(0.9, mutated_genes[gene] + random.uniform(-0.2, 0.2)))

        mutated = DebateStrategy(mutated_genes, mutated.get_tactics())
        mutated.normalize_genes()

        mutated_tactics = mutated.get_tactics()
        if mutated_tactics and random.random() < self.mutation_rate:
            mutated_tactics.pop(random.randrange(len(mutated_tactics)))

        if random.random() < self.mutation_rate and len(mutated_tactics) < 5:
            available = [t for t in self.available_tactics if t not in mutated_tactics]
            if available:
                mutated_tactics.append(random.choice(available))

        return DebateStrategy(mutated.get_genes(), mutated_tactics)

    def get_best_strategy(self, opponent_move: str = None) -> DebateStrategy:
        """Get the best strategy considering the current opponent."""
        if not self.population:
            logging.warning("Population is empty, returning default strategy")
            return DebateStrategy()

        if opponent_move:
            best_strategy = None
            best_score = -1

            for strategy in self.population:
                effectiveness = strategy.get_effectiveness(opponent_move)
                score = (0.7 * strategy.get_fitness()) + (0.3 * effectiveness)

                if score > best_score:
                    best_score = score
                    best_strategy = strategy

            return best_strategy if best_strategy else self.population[0]
        return max(self.population, key=lambda x: x.get_fitness())

    def _calculate_phase_alignment(self, strategy: DebateStrategy, phase: str) -> float:
        """Calculate how well the strategy aligns with the current debate phase."""
        if not strategy or not phase:
            return 0.5
            
        # Define optimal rhetorical elements for each phase
        phase_elements = {
            "PREPARATION": {"ethos": 0.5, "pathos": 0.2, "logos": 0.3},
            "OPENING": {"ethos": 0.6, "pathos": 0.3, "logos": 0.1},
            "ARGUMENTS": {"ethos": 0.2, "pathos": 0.2, "logos": 0.6},
            "REFUTATION": {"ethos": 0.1, "pathos": 0.3, "logos": 0.6},
            "CLOSING": {"ethos": 0.3, "pathos": 0.5, "logos": 0.2},
            "COMPLETED": {"ethos": 0.33, "pathos": 0.33, "logos": 0.34}
        }
        
        # Default to ARGUMENTS if phase not found
        optimal_elements = phase_elements.get(phase, phase_elements["ARGUMENTS"])
        strategy_genes = strategy.get_genes()
        
        # Calculate similarity between strategy genes and optimal elements for this phase
        similarity = 0.0
        for element, optimal_value in optimal_elements.items():
            if element in strategy_genes:
                # Lower difference means higher similarity
                difference = abs(strategy_genes[element] - optimal_value)
                similarity += 1.0 - difference
                
        # Normalize similarity score
        similarity = similarity / len(optimal_elements) if optimal_elements else 0.5
        return max(0.1, min(0.9, similarity))
        
    def _calculate_adaptation_score(self, strategy: DebateStrategy) -> float:
        """Calculate how well the strategy has adapted to previous moves."""
        if not strategy:
            return 0.5
            
        # If strategy has no recorded effectiveness, return default score
        if not strategy.effectiveness or sum(len(scores) for scores in strategy.effectiveness.values()) == 0:
            return 0.5
            
        # Calculate average effectiveness across all move types
        total_score = 0.0
        total_moves = 0
        
        for move_type, scores in strategy.effectiveness.items():
            if scores:
                # Weight recent performances more heavily
                weighted_scores = [scores[i] * (i + 1) for i in range(len(scores))]  
                move_score = sum(weighted_scores) / sum(range(1, len(scores) + 1))
                total_score += move_score
                total_moves += 1
                
        return total_score / total_moves if total_moves > 0 else 0.5
    
    def _calculate_diversity_bonus(self, strategy: DebateStrategy) -> float:
        """Calculate bonus for tactical diversity in the strategy."""
        if not strategy or not strategy.tactics:
            return 0.0
            
        # More diverse tactics (up to an optimal number) get a higher score
        tactic_count = len(strategy.tactics)
        optimal_count = 3  # Optimal number of tactics
        
        if tactic_count == 0:
            return 0.0
        elif tactic_count <= optimal_count:
            return 0.1 * tactic_count / optimal_count
        else:
            # Penalty for too many tactics (diminishing returns)
            return 0.1 - (0.02 * (tactic_count - optimal_count))
    
    def _get_move_element(self, move_type: str) -> str:
        """Determine dominant rhetorical element for a move type."""
        element_map = {
            "opening_statement": "ethos",
            "argument": "logos",
            "refutation": "logos",
            "closing_statement": "pathos",
            "present_evidence": "logos",
            "appeal_to_emotion": "pathos",
            "logical_reasoning": "logos",
            "cite_expert_opinion": "ethos",
            "tell_story": "pathos",
            "ask_rhetorical_questions": "pathos",
            "establish_credibility": "ethos",
            "unknown": "logos"
        }
        return element_map.get(move_type, "logos")

    def _clone_strategy(self, strategy: DebateStrategy) -> DebateStrategy:
        """Create a deep copy of a strategy."""
        return DebateStrategy(
            genes=strategy.get_genes(),
            tactics=strategy.get_tactics()
        )

    def get_population_size(self) -> int:
        """Get the size of the population."""
        return self.population_size

    def get_current_generation(self) -> int:
        """Get the current generation number."""
        return self.current_generation