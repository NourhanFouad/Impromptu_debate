import sys
import os
import time
import threading
import logging
import re
import random
from colorama import init, Fore, Style
from debate_state import DebateState

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from debate_manager import DebateManager

init()

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debate_terminal.log', mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

class PhaseLogFilter(logging.Filter):
    def filter(self, record):
        return not any(phrase in record.getMessage() for phrase in [
            "Analyzed argument with phase",
            "Generated strategy for phase",
            "Phase set to",
            "Recorded performance for move"
        ])

logging.getLogger().addFilter(PhaseLogFilter())

class TerminalDebateRunner:
    def __init__(self, model_preference="gemma2"):
        self.manager = DebateManager()
        self.model_preference = model_preference
        self.debate_id = None
        self.user_id = None
        self.user_position = None
        self.ai_position = None 
        self.user_opening = []
        self.user_closing = []
        self.user_arguments = []
        self.ai_arguments = []
        self.user_rebuttals = []
        self.ai_rebuttals = []
        self.ai_opening = []
        self.ai_closing = []
        self.user_response_times = []
        self.processed_inputs = set()
        self.last_ai_response_time = None
        logging.warning("TerminalDebateRunner initialized")

    def _clean_topic(self, topic: str) -> str:
        if not topic:
            return topic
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

    def start(self):
        try:
            print("\n=== Debate System ===")
            self._get_user_id()
            self._select_topic()
            self._start_debate()
            self._preparation_phase()
            self._opening_statements()
            self._arguments_round()
            self._rebuttal_round()
            self._closing_statements()
            self._evaluate_and_end_debate()
        except KeyboardInterrupt:
            print("\nProgram stopped by user")
            logging.warning("Program terminated by user")
            sys.exit(0)
        except Exception as e:
            logging.error(f"Error in start: {str(e)}", exc_info=True)
            print(f"System error: {str(e)}")
            sys.exit(1)

    def _get_user_id(self):
        while True:
            self.user_id = input("\nEnter user ID: ").strip()
            if self.user_id:
                logging.warning(f"User ID set: {self.user_id}")
                break
            print("User ID cannot be empty")
            logging.warning("Empty user ID entered")

    def _select_topic(self):
        suggestion = input("\nSuggest a debate topic (or press Enter for suggestions): ").strip()
        try:
            topics = self.manager.suggest_topics(suggestion)
            if not topics:
                raise ValueError("No topics available")
            
            cleaned_topics = []
            for topic in topics:
                clean_topic = self._clean_topic(topic)
                if clean_topic and clean_topic not in cleaned_topics:
                    cleaned_topics.append(clean_topic)
            
            default_topics = [
                "Should Standardized Testing Be Abolished in Schools?",
                "Is Online Learning Superior to Traditional Classroom Education?",
                "Should College Education Be Free for All Students?",
                "Does Technology Enhance or Hinder Educational Outcomes?",
                "Should Schools Prioritize STEM Over Humanities?"
            ]
            while len(cleaned_topics) < 5:
                for default in default_topics:
                    if default not in cleaned_topics:
                        cleaned_topics.append(default)
                        break
            cleaned_topics = cleaned_topics[:5]
            
            if not cleaned_topics:
                logging.error("No valid topics after cleaning")
                cleaned_topics = default_topics[:5]
        
        except Exception as e:
            logging.error(f"Error fetching topics: {str(e)}")
            cleaned_topics = default_topics[:5]
        
        print("\nAvailable Topics:")
        for idx, topic in enumerate(cleaned_topics, 1):
            print(f"{idx}. {topic}")
        
        while True:
            choice = input("\nChoose topic number (or Enter for random): ").strip()
            if not choice:
                self.topic = random.choice(cleaned_topics)
                logging.warning(f"Random topic selected: {self.topic}")
                break
            try:
                topic_idx = int(choice) - 1
                if 0 <= topic_idx < len(cleaned_topics):
                    self.topic = cleaned_topics[topic_idx]
                    logging.warning(f"Topic selected: {self.topic}")
                    break
                print("Invalid topic number")
                logging.warning(f"Invalid topic choice: {choice}")
            except ValueError:
                print("Invalid input")
                logging.warning(f"Non-numeric topic choice: {choice}")

        print(f"\nSelected Topic: {self.topic}")
        while True:
            self.user_position = input("Choose position (for/against): ").strip().lower()
            if self.user_position in ["for", "against"]:
                self.ai_position = "against" if self.user_position == "for" else "for"
                logging.warning(f"User position: {self.user_position}, AI position: {self.ai_position}")
                break
            print("Invalid position")
            logging.warning(f"Invalid position entered: {self.user_position}")

    def _start_debate(self):
        try:
            # Explicitly set the model to Phi
            self.model_preference = "phi"
            
            debate_info = self.manager.start_debate(
                user_id=self.user_id,
                topic=self.topic,
                user_position=self.user_position,
                model_preference=self.model_preference
            )
            self.debate_id = debate_info["debate_id"]
            
            # Set model used in debate state
            debate_state = self.manager.get_debate_state(self.debate_id)
            if hasattr(debate_state, 'set_model_used'):
                debate_state.set_model_used(self.model_preference)
            
            print("\n=== Debate Started ===")
            print(f"Debate ID: {self.debate_id}")
            print(f"Topic: {self.topic}")
            print(f"Your Position: {self.user_position}")
            print(f"AI Position: {self.ai_position}")
            logging.warning(f"Debate started: ID={self.debate_id}, Topic={self.topic}")
            
        except Exception as e:
            logging.error(f"Error starting debate: {str(e)}", exc_info=True)
            print(f"Error starting debate: {str(e)}")
            sys.exit(1)

    def _preparation_phase(self):
        print("\n=== Preparation Phase ===")
        print("You have 30 seconds to prepare...")
        
        try:
            start_time = time.time()
            end_time = start_time + 30
            
            while time.time() < end_time:
                remaining = int(end_time - time.time())
                print(f"Time remaining: {remaining} seconds", end="\r")
                time.sleep(1)
            
            print("Time remaining: 0 seconds")
            print("Preparation time ended")
            logging.warning("Preparation phase completed")
            
            self.manager.advance_phase(self.debate_id, "OPENING")
            logging.warning(f"Phase advanced to OPENING for debate {self.debate_id}")
        except Exception as e:
            logging.error(f"Error in preparation phase: {str(e)}", exc_info=True)
            print(f"Error in preparation: {str(e)}")

    def _get_user_input_with_timer(self, time_limit: int, prompt: str) -> str:
        print(f"\n{prompt}")
        print(f"You have {time_limit} seconds...")
        
        if self.last_ai_response_time and self.last_ai_response_time > 10:
            bonus_time = min(10, int(self.last_ai_response_time / 2))
            time_limit += bonus_time
            logging.warning(f"Added {bonus_time}s bonus time due to AI response delay")
        
        user_input = ["No input provided"]
        input_received = threading.Event()
        timer_active = [True]
        
        def get_input():
            try:
                text = input()
                if text.strip():
                    user_input[0] = text
                    logging.warning(f"Raw input received: '{text[:20]}...' ({len(text)} chars)")
                else:
                    logging.warning("Empty input received")
                    user_input[0] = "No input provided"
            except Exception as e:
                logging.error(f"Error getting input: {str(e)}", exc_info=True)
                user_input[0] = "Error getting input"
            finally:
                if timer_active[0]:
                    input_received.set()
        
        input_thread = threading.Thread(target=get_input)
        input_thread.daemon = True
        input_thread.start()
        
        start_time = time.time()
        
        try:
            input_received.wait(timeout=time_limit)
            response_time = time.time() - start_time
            self.user_response_times.append(response_time)
            
            if input_received.is_set():
                logging.warning(f"User input received: {user_input[0][:30]}... (Response time: {response_time:.2f}s)")
            else:
                logging.warning(f"Input timeout after {time_limit}s")
                print("\nTime's up! Moving on...")
            
            timer_active[0] = False
            return user_input[0]
            
        except Exception as e:
            logging.error(f"Error in timed input: {str(e)}", exc_info=True)
            return "Error in input system"

    def _handle_ai_response(self, response: dict) -> str:
        if not response:
            logging.error("Empty response received from debate manager")
            return "AI response unavailable. Please continue with the debate."
        
        if not isinstance(response, dict):
            logging.error(f"Invalid response type: {type(response)}")
            return "AI response unavailable due to invalid format."
        
        try:
            if 'error' in response:
                logging.error(f"Error in AI response: {response['error']}")
                return f"AI couldn't generate a response: {response['error']}."
            
            if 'response_time' in response:
                try:
                    self.last_ai_response_time = float(response['response_time'])
                    logging.warning(f"AI response time: {self.last_ai_response_time:.2f}s")
                except (ValueError, TypeError):
                    self.last_ai_response_time = 5.0
            
            content = None
            for key in ['ai_move', 'content', 'response', 'text', 'ai_response', 'ai_content', 'ai_argument', 'ai_opening', 'ai_rebuttal', 'ai_closing']:
                if key in response and response[key]:
                    content = response[key]
                    logging.warning(f"Found AI content in key: {key}")
                    break
            
            if content is None:
                logging.error("No valid AI content found in response")
                return "AI response unavailable."
            
            if not isinstance(content, str):
                logging.error(f"AI content is not a string: {type(content)}")
                return "AI response format error."
            
            content = content.strip()
            if len(content) < 10:
                logging.error(f"AI content too short: '{content}'")
                return "AI response too short."
            
            logging.warning(f"AI response received: {content[:30]}... (Source: {response.get('source', 'unknown')}, Response Time: {response.get('response_time', 'N/A')}s)")
            return content
            
        except Exception as e:
            logging.error(f"Error processing AI response: {str(e)}", exc_info=True)
            return "AI response processing error."

    def _ensure_gemma_context(self, context=None):
        if context is None:
            context = {}
        context['model_preference'] = self.model_preference
        context['require_evidence'] = True
        context['avoid_repetition'] = True
        return context

    def _display_debate_status(self):
        try:
            debate_state = self.manager.get_debate_state(self.debate_id)
            if not debate_state:
                logging.error("Failed to retrieve debate state")
                print("\n=== Debate Status Unavailable ===")
                return

            # Get move counts directly from move_counts
            user_moves = debate_state.move_counts["user"]
            ai_moves = debate_state.move_counts["ai"]
            
            print(f"\n=== Debate Status ===")
            print(f"User moves: {sum(user_moves.values())}")
            print(f"AI moves: {sum(ai_moves.values())}")
            
        except Exception as e:
            logging.error(f"Error displaying debate status: {str(e)}", exc_info=True)
            print("\n=== Debate Status Error ===")

    def _opening_statements(self):
        print(f"\n{Fore.YELLOW}=== Opening Statements ==={Style.RESET_ALL}")
        print(f"{Fore.CYAN}An effective opening statement should:{Style.RESET_ALL}")
        print(f"{Fore.GREEN}1. Clearly state your position on the topic{Style.RESET_ALL}")
        print(f"{Fore.GREEN}2. Outline 2-3 key points you will develop{Style.RESET_ALL}")
        print(f"{Fore.GREEN}3. Include at least one specific fact or evidence{Style.RESET_ALL}")
        print(f"{Fore.GREEN}4. Address potential counterarguments briefly{Style.RESET_ALL}")
        print(f"{Fore.GREEN}5. End with a compelling thesis statement{Style.RESET_ALL}")
        
        try:
            debate_state = self.manager.get_debate_state(self.debate_id)
            topic = debate_state.get_topic()
            user_position = debate_state.get_user_position()
            ai_position = debate_state.get_ai_position()
            print(f"\n{Fore.YELLOW}Topic:{Style.RESET_ALL} {topic}")
            print(f"{Fore.YELLOW}Your Position:{Style.RESET_ALL} {user_position}")
            print(f"{Fore.YELLOW}AI Position:{Style.RESET_ALL} {ai_position}\n")
        except Exception as e:
            logging.error(f"Error retrieving debate topic/positions: {str(e)}", exc_info=True)
            print("\nDebate topic and positions unavailable.\n")
        
        try:
            opening = self._get_user_input_with_timer(180, "Enter your opening statement:")
            if not opening or opening == "No input provided" or len(opening.strip()) < 30:
                print(f"\n{Fore.RED}Your opening statement is too brief.{Style.RESET_ALL}")
                opening = self._get_user_input_with_timer(120, "Please provide a more substantial opening statement:")
                if not opening or opening == "No input provided" or len(opening.strip()) < 30:
                    opening = "The user did not provide a substantive opening statement."
                    logging.warning("No substantive opening statement provided.")
            
            evidence_indicators = ['research', 'study', 'evidence', 'data', 'statistics', 'according to', 'shows that', 
                                  'demonstrates', 'report', 'survey', 'analysis', 'expert', 'found that']
            has_evidence = any(indicator in opening.lower() for indicator in evidence_indicators)
            if not has_evidence:
                print(f"\n{Fore.YELLOW}Tip: Including specific evidence strengthens your opening statement.{Style.RESET_ALL}")
            
            self.user_opening.append(opening)
            print(f"\n{Fore.GREEN}Your Opening Statement:{Style.RESET_ALL}\n{opening}")
            
            print("\nAI is preparing opening statement...")
            try:
                context = {"suppress_feedback": True}
                response = self.manager.process_opening_statement(self.debate_id, opening, context)
                ai_opening = self._handle_ai_response(response)
                if not ai_opening or len(ai_opening.strip()) < 50:
                    logging.error(f"AI opening too short or empty: {ai_opening}")
                    ai_opening = f"As the {ai_position} side on {topic}, I argue that evidence, such as recent studies, supports my position. I will provide detailed points throughout the debate."
                
                self.ai_arguments.append(ai_opening)
                print(f"\n{Fore.GREEN}AI Opening Statement:{Style.RESET_ALL}\n{ai_opening}")
                
                logging.warning("Successfully displayed AI opening statement")
            except Exception as e:
                logging.error(f"Error processing AI opening: {str(e)}", exc_info=True)
                ai_opening = f"As the {ai_position} side on {topic}, I argue that evidence supports my position. I will provide details in the debate."
                self.ai_arguments.append(ai_opening)
                print(f"\n{Fore.GREEN}AI Opening Statement:{Style.RESET_ALL}\n{ai_opening}")
            
            self._display_debate_status()
            self.manager.advance_phase(self.debate_id, "ARGUMENTS")
            logging.warning("Phase advanced to ARGUMENTS")
        except Exception as e:
            logging.error(f"Error in opening statements: {str(e)}", exc_info=True)
            print(f"Error in opening statements: {str(e)}")

    def _arguments_round(self):
        print(f"\n{Fore.YELLOW}=== Arguments Round ==={Style.RESET_ALL}")
        print(f"{Fore.CYAN}A strong argument should include:{Style.RESET_ALL}")
        print(f"{Fore.GREEN}1. A clear claim that supports your position{Style.RESET_ALL}")
        print(f"{Fore.GREEN}2. Specific evidence (studies, statistics, examples){Style.RESET_ALL}")
        print(f"{Fore.GREEN}3. Reasoning that connects evidence to your claim{Style.RESET_ALL}")
        print(f"{Fore.GREEN}4. Consideration of potential counterpoints{Style.RESET_ALL}")
        
        try:
            debate_state = self.manager.get_debate_state(self.debate_id)
            topic = debate_state.get_topic()
            user_position = debate_state.get_user_position()
            print(f"\n{Fore.YELLOW}Topic:{Style.RESET_ALL} {topic}")
            print(f"{Fore.YELLOW}Your Position:{Style.RESET_ALL} {user_position}\n")
        except Exception as e:
            logging.error(f"Error retrieving debate topic/positions: {str(e)}", exc_info=True)
        
        processed_arguments = set()
        evidence_indicators = ['research', 'study', 'evidence', 'data', 'statistics', 'according to', 'shows that', 
                              'demonstrates', 'report', 'survey', 'analysis', 'expert', 'found that']
        
        for i in range(1, 4):
            print(f"\n{Fore.GREEN}Your Argument {i}/3{Style.RESET_ALL}")
            valid_argument = False
            while not valid_argument:
                argument = self._get_user_input_with_timer(120, f"Enter argument {i} (include specific evidence):")
                if not argument or argument == "No input provided" or len(argument.strip()) < 30:
                    print(f"\n{Fore.YELLOW}Your argument is too brief.{Style.RESET_ALL}")
                    argument = self._get_user_input_with_timer(60, f"Please provide a more substantial argument {i}:")
                    if not argument or argument == "No input provided" or len(argument.strip()) < 30:
                        print(f"\n{Fore.YELLOW}Skipping this argument round.{Style.RESET_ALL}")
                        # Add a placeholder to ensure fitness score is 0
                        self.user_arguments.append("No argument provided")
                        logging.warning(f"No substantive argument {i} provided - fitness will be 0.")
                        continue
                
                arg_hash = hash(argument)
                if arg_hash in processed_arguments:
                    print(f"\n{Fore.YELLOW}This appears to be a duplicate argument.{Style.RESET_ALL}")
                    continue
                
                processed_arguments.add(arg_hash)
                self.user_arguments.append(argument)
                print(f"\n{Fore.GREEN}Your Argument {i}:{Style.RESET_ALL}\n{argument}")
                
                has_evidence = any(indicator in argument.lower() for indicator in evidence_indicators)
                if not has_evidence:
                    print(f"\n{Fore.YELLOW}Tip: Including specific evidence would strengthen your argument.{Style.RESET_ALL}")
                
                valid_argument = True
                
                print(f"\n{Fore.BLUE}Evaluating your argument...{Style.RESET_ALL}")
                try:
                    context = self._ensure_gemma_context({
                        'argument_number': i,
                        'feedback_only': True,
                        'require_evidence': True,
                        'avoid_repetition': True
                    })
                    response = self.manager.process_user_input(self.debate_id, argument, context=context)
                    ai_response = self._handle_ai_response(response)
                    if not ai_response or len(ai_response.strip()) < 30:
                        logging.error(f"AI response too short or empty: {ai_response}")
                        ai_response = f"Your argument is noted, but evidence supporting my position on {topic} suggests otherwise, as demonstrated by relevant data."
                    
                    self.ai_arguments.append(ai_response)
                    print(f"\n{Fore.GREEN}AI Response:{Style.RESET_ALL}\n{ai_response}")
                    logging.warning(f"Successfully displayed AI response for argument")
                    
                    self._display_debate_status()
                except Exception as e:
                    logging.error(f"Error processing AI response: {str(e)}", exc_info=True)
                    ai_response = f"Your argument is noted, but evidence supporting my position on {topic} suggests otherwise."
                    self.ai_arguments.append(ai_response)
                    print(f"\n{Fore.GREEN}AI Response:{Style.RESET_ALL}\n{ai_response}")
                    self._display_debate_status()
        
        try:
            self.manager.advance_phase(self.debate_id, "REFUTATION")
            logging.warning("Phase advanced to REFUTATION")
        except Exception as e:
            logging.error(f"Error advancing to REFUTATION phase: {str(e)}", exc_info=True)
            print(f"Error advancing phase: {str(e)}")

    def _rebuttal_round(self):
        print(f"\n{Fore.YELLOW}=== Rebuttal Round ==={Style.RESET_ALL}")
        print(f"{Fore.CYAN}A strong rebuttal should:{Style.RESET_ALL}")
        print(f"{Fore.GREEN}1. Challenge the evidence or reasoning{Style.RESET_ALL}")
        print(f"{Fore.GREEN}2. Provide counter-evidence{Style.RESET_ALL}")
        print(f"{Fore.GREEN}3. Explain why your position is stronger{Style.RESET_ALL}")
        
        if not self.ai_arguments:
            logging.error("No AI arguments available for rebuttal.")
            print(f"\n{Fore.RED}Error: No AI arguments to rebut.{Style.RESET_ALL}")
            self.manager.advance_phase(self.debate_id, "CLOSING")
            return
        
        processed_rebuttals = set()
        for i in range(1, 4):
            print(f"\n{Fore.GREEN}Your Rebuttal {i}/3{Style.RESET_ALL}")
            rebuttal = self._get_user_input_with_timer(120, "Enter your rebuttal:")
            if not rebuttal or len(rebuttal.strip()) < 10:
                print(f"\n{Fore.RED}Your rebuttal is too short, skipping this rebuttal.{Style.RESET_ALL}")
                # Add a placeholder to ensure fitness score is 0
                self.user_rebuttals.append("No rebuttal provided")
                logging.warning("No substantive rebuttal provided - fitness will be 0.")
                continue
            
            rebuttal_hash = hash(rebuttal.lower())
            if rebuttal_hash in processed_rebuttals:
                print(f"\n{Fore.RED}You've already made a similar rebuttal, moving to next rebuttal.{Style.RESET_ALL}")
                continue
            
            processed_rebuttals.add(rebuttal_hash)
            self.user_rebuttals.append(rebuttal)
            print(f"\n{Fore.GREEN}Your Rebuttal:{Style.RESET_ALL}\n{rebuttal}")

            
            print("\nAI is preparing counter-rebuttal...")
            try:
                context = self._ensure_gemma_context({
                    'rebuttal_number': i,
                    'require_evidence': True,
                    'avoid_repetition': True,
                    'move_type': 'refutation'
                })
                response = self.manager.process_refutation(self.debate_id, rebuttal, feedback_only=False)
                ai_rebuttal = self._handle_ai_response(response)
                if not ai_rebuttal or len(ai_rebuttal.strip()) < 30:
                    ai_rebuttal = f"Your rebuttal is noted, but my position remains supported by evidence on {self.topic}."
                
                self.ai_rebuttals.append(ai_rebuttal)
                print(f"\n{Fore.GREEN}AI Response:{Style.RESET_ALL}\n{ai_rebuttal}")
                self._display_debate_status()
            except Exception as e:
                logging.error(f"Error generating AI response: {str(e)}", exc_info=True)
                ai_rebuttal = f"Your rebuttal is noted, but my position on {self.topic} is supported by evidence."
                self.ai_rebuttals.append(ai_rebuttal)
                print(f"\n{Fore.GREEN}AI Response:{Style.RESET_ALL}\n{ai_rebuttal}")
                self._display_debate_status()
        
        try:
            self.manager.advance_phase(self.debate_id, "CLOSING")
            logging.warning("Advanced to CLOSING phase")
        except Exception as e:
            logging.error(f"Error advancing to CLOSING: {str(e)}", exc_info=True)
            print(f"Error advancing phase: {str(e)}")

    def _closing_statements(self):
        print("\n=== Closing Statements ===")
        print(f"{Fore.CYAN}Your closing statement should:{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}1. Summarize your strongest arguments{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}2. Address AI's arguments{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}3. Reinforce why your position is stronger{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}4. End with a compelling conclusion{Style.RESET_ALL}")
        
        try:
            closing = self._get_user_input_with_timer(120, "Enter your closing statement:")
            if not closing or len(closing.strip()) < 20:
                print(f"{Fore.RED}Your closing is too brief.{Style.RESET_ALL}")
                closing = self._get_user_input_with_timer(60, "Please provide a closing statement:")
                if not closing or len(closing.strip()) < 20:
                    print(f"{Fore.RED}Skipping closing statement evaluation.{Style.RESET_ALL}")
                    logging.warning("Insufficient closing statement - fitness will be 0.")
                    # Add a placeholder to ensure fitness score is 0
                    self.user_closing = "No closing statement provided"
                    print("\nAI is preparing closing statement...")
                    return
            
            print(f"\n{Fore.GREEN}Your Closing Statement:{Style.RESET_ALL}\n{closing}")
            
            print(f"\n{Fore.BLUE}Evaluating your closing...{Style.RESET_ALL}")
            try:
                context = self._ensure_gemma_context({
                    'phase': 'CLOSING',
                    'feedback_only': True,
                    'require_evidence': True
                })
                feedback_response = self.manager.process_user_input(self.debate_id, closing, feedback_only=True, context=context)
                if feedback_response and 'feedback' in feedback_response:
                    # Assessment removed as requested
                    pass  # Placeholder for removed assessment
                else:
                    print(f"{Fore.BLUE}No specific feedback available.{Style.RESET_ALL}")
            except Exception as e:
                logging.error(f"Error getting feedback for closing: {str(e)}", exc_info=True)
                print(f"{Fore.BLUE}Feedback unavailable.{Style.RESET_ALL}")
            
            print("\nAI is preparing closing statement...")
            try:
                context = self._ensure_gemma_context({
                    'user_closing': closing,
                    'require_evidence': True,
                    'avoid_repetition': True
                })
                response = self.manager.process_closing_statement(self.debate_id, closing, context=context)
                ai_closing = self._handle_ai_response(response)
                if not ai_closing or len(ai_closing.strip()) < 30:
                    ai_closing = f"Thank you for the debate. My arguments demonstrate that {self.ai_position} on {self.topic} is supported by evidence."
                
                self.ai_closing = ai_closing
                print(f"\n{Fore.GREEN}AI Closing Statement:{Style.RESET_ALL}\n{ai_closing}")
                logging.warning("Successfully displayed AI closing statement")
            except Exception as e:
                logging.error(f"Error processing AI closing: {str(e)}", exc_info=True)
                ai_closing = f"Thank you for the debate. My arguments support {self.ai_position} on {self.topic}."
                self.ai_closing = ai_closing
                print(f"\n{Fore.GREEN}AI Closing Statement:{Style.RESET_ALL}\n{ai_closing}")
            
            self._display_debate_status()
        except Exception as e:
            logging.error(f"Critical error in closing statements: {str(e)}", exc_info=True)
            print(f"Error in closing statements: {str(e)}")
            self.ai_closing = f"Thank you for the debate. My arguments support {self.ai_position} on {self.topic}."
            print(f"\n{Fore.GREEN}AI Closing Statement:{Style.RESET_ALL}\n{self.ai_closing}")
            self._display_debate_status()

    def _evaluate_and_end_debate(self):
        try:
            print(f"\n=== Debate Evaluation ===")
            debate_state = self.manager.get_debate_state(self.debate_id)
            if not debate_state:
                print("\nError: Debate state not found")
                return

            # Get evaluation results from debate manager
            result = self.manager.end_debate(self.debate_id)
            phi_feedback = result.get('feedback', '')
            
            # Display final scores from debate manager
            print(f"\nFinal Scores:")
            print(f"User: {result['user_score']:.2f}")
            print(f"AI: {result['ai_score']:.2f}")

                            # Determine and display winner
            if result['user_score'] > result['ai_score'] :
                print(f"\nCongratulations! You won the debate!")
            elif result['ai_score'] > result['user_score'] :
                print(f"\nAI won the debate.")
            else:
                print(f"\nThe debate ended in a tie.")

            # Display combined feedback
            print(f"\n=== Feedback ===")
            feedback_parts = []
        
            # Add Phi model feedback if available and meaningful
            if phi_feedback and len(phi_feedback.strip()) > 10:
                feedback_parts.append(phi_feedback)
            
            # Combine and display feedback
            if feedback_parts:
                print("\n".join(feedback_parts))
            else:
                print("No feedback available.\n")
                print("The debate showed good engagement from both sides. To improve, focus on providing more specific evidence and addressing counterarguments directly. Practice concise rebuttals that target the core of opposing arguments.")
        
            print(f"\n=== Thank You for Participating! ===")
        
        except Exception as e:
            logging.error(f"Error in debate evaluation: {str(e)}", exc_info=True)
            print(f"\nError evaluating debate: {str(e)}")
            
if __name__ == "__main__":
    try:
        runner = TerminalDebateRunner()
        runner.start()
    except KeyboardInterrupt:
        print("\nProgram stopped by user")
        logging.warning("Program terminated by user")
        sys.exit(0)
    except Exception as e:
        logging.critical(f"Critical error: {str(e)}", exc_info=True)
        print(f"Critical error: {str(e)}")
        sys.exit(1)