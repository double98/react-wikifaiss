"""
AI Agent Implementation: Baseline, Chain-of-Thought, and ReAct
"""

import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class AgentResponse:
    """Standardized response format for all agent types"""
    answer: str
    reasoning_steps: List[str]
    tool_calls: int
    success: bool
    error_message: Optional[str] = None


class BaseAgent:
    """Base class for all agent implementations"""
    
    def __init__(self, model_client, max_steps: int = 5):

        self.model = model_client
        self.max_steps = max_steps
    
    def solve(self, question: str) -> AgentResponse:

        raise NotImplementedError


class BaselineAgent(BaseAgent):
    """Zero-shot prompting - direct question answering"""
    
    def solve(self, question: str) -> AgentResponse:
        """Direct answer without reasoning"""
        prompt = self._build_prompt(question)
        response = self.model.generate(prompt)
        answer = self._extract_answer(response)
        return AgentResponse(
            answer=answer,
            reasoning_steps=[response],
            tool_calls=0,
            success=True,
        )
    
    def _build_prompt(self, question: str) -> str:
        """Simple direct prompting"""
        return f"""Answer the following question directly.

Question: {question}
Answer:"""
    
    def _extract_answer(self, response: str) -> str:
        """Extract final answer from response"""
        # Simple extraction - customize based on your needs
        return response.strip()


class CoTAgent(BaseAgent):
    """Chain-of-Thought prompting with reasoning steps"""
    
    def solve(self, question: str) -> AgentResponse:
        """Generate answer with explicit reasoning"""
        prompt = self._build_prompt(question)
        response = self.model.generate(prompt)
        reasoning_steps = self._parse_reasoning(response)
        answer = self._extract_answer(response)
        return AgentResponse(
            answer=answer,
            reasoning_steps=reasoning_steps,
            tool_calls=0,
            success=True,
        )
    
    def _build_prompt(self, question: str) -> str:
        """CoT prompt with few-shot examples"""
        return f"""Answer the following question by thinking step by step.

Example 1:
Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?
Reasoning: Let's think step by step.
1. The eastern sector of the Colorado orogeny extends into the High Plains.
2. The High Plains have an elevation range.
3. The High Plains rise from around 1,800 to 7,000 ft (550 to 2,130 m).
Answer: 1,800 to 7,000 ft

Example 2:
Question: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who was named after whom?
Reasoning: Let's think step by step.
1. Milhouse is a character in The Simpsons.
2. Milhouse was named after a real person.
3. Milhouse was named after U.S. president Richard Nixon, whose middle name was Milhous.
Answer: Richard Nixon

Now answer this question:
Question: {question}
Reasoning: Let's think step by step."""
    
    def _parse_reasoning(self, response: str) -> List[str]:
        """Extract individual reasoning steps"""
        # Split by numbered steps or newlines
        steps = []
        for line in response.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                steps.append(line)
        return steps if steps else [response]
    
    def _extract_answer(self, response: str) -> str:
        """Extract final answer from CoT response"""
        # Look for "Answer:" pattern
        if "Answer:" in response:
            answer = response.split("Answer:")[-1].strip()
            # Take first line after "Answer:"
            answer = answer.split('\n')[0].strip()
            return answer
        return response.strip()


class ReActAgent(BaseAgent):
    """ReAct: Reasoning and Acting with tool use"""
    
    def __init__(self, model_client, tools: Dict, max_steps: int = 15):
        """
        Args:
            model_client: Your LLM client
            tools: Dictionary mapping tool names to callable functions
            max_steps: Maximum reasoning/action iterations
        """
        super().__init__(model_client, max_steps)
        self.tools = tools
    
    def solve(self, question: str) -> AgentResponse:
        """Iterative reasoning and acting loop"""
        prompt = self._build_initial_prompt(question)
        trajectory = []  # Store full reasoning trajectory
        tool_calls = 0
        
        for step in range(self.max_steps):
            try:
                # Generate thought and action
                response = self.model.generate(prompt)
                trajectory.append(response)
                
                # Parse the response
                thought, action, action_input = self._parse_response(response)
                
                # Check if we have a final answer
                if action.lower() == "finish":
                    return AgentResponse(
                        answer=action_input,
                        reasoning_steps=trajectory,
                        tool_calls=tool_calls,
                        success=True
                    )
                
                # Execute tool
                if action in self.tools:
                    observation = self.tools[action](action_input)
                    tool_calls += 1
                else:
                    observation = f"Error: Tool '{action}' not found. Available tools: {list(self.tools.keys())}"
                
                # Add observation to prompt for next iteration
                prompt = self._update_prompt(prompt, thought, action, action_input, observation)
                
            except Exception as e:
                return AgentResponse(
                    answer="",
                    reasoning_steps=trajectory,
                    tool_calls=tool_calls,
                    success=False,
                    error_message=f"Step {step + 1}: {str(e)}"
                )
        
        # Max steps reached without finish
        return AgentResponse(
            answer="Max steps reached without answer",
            reasoning_steps=trajectory,
            tool_calls=tool_calls,
            success=False,
            error_message="Exceeded maximum steps"
        )
    
    def _build_initial_prompt(self, question: str) -> str:
        """Initial ReAct prompt with examples"""
        tools_desc = "\n".join([f"- {name}" for name in self.tools.keys()])
        
        return f"""Solve a question answering task with interleaving Thought, Action, Observation steps.
use the less thought, and actions possible to solve the questions
Thought: reasoning about the current situation
Action: the action to take, should be one of [{", ".join(self.tools.keys())}]
Action Input: the input to the action
Observation: the result of the action

Available tools:
{tools_desc}

Example:
Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?
Thought 1: I need to search for information about the Colorado orogeny and its eastern sector.
Action 1: Search[Colorado orogeny]
Observation 1: The Colorado orogeny was an episode of mountain building in Colorado and surrounding areas.
Thought 2: The eastern sector extends into the High Plains. I need to find the elevation range of the High Plains.
Action 2: Search[High Plains]
Observation 2: The High Plains are a subregion of the Great Plains. They rise from around 1,800 to 7,000 ft.
Thought 3: The elevation range is 1,800 to 7,000 ft.
Action 3: Finish[1,800 to 7,000 ft]

Now solve this question:
Question: {question}
Thought 1:"""
    
    def _parse_response(self, response: str) -> Tuple[str, str, str]:
        """Parse Thought, Action, Action Input from model response"""
        thought = ""
        action = ""
        action_input = ""
        
        # Extract thought (supports numbered or unnumbered)
        thought_match = re.search(r'Thought\s*\d*:\s*(.+?)(?=Action\s*\d*:|Action\s*:|$)', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Extract action and input. Support multiple common formats:
        # - Action 1: Search[query]
        # - Action: Search[query]
        # - Action 1: Search\nAction Input 1: query
        # - Finish[answer] or Final Answer: answer
        # Try bracketed form first (most structured)
        action_match = re.search(r'Action\s*\d*:\s*([A-Za-z0-9_+-]+)\s*\[(.*?)\]', response, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
            action_input = action_match.group(2).strip()
        else:
            # Try separate Action / Action Input fields
            action_match = re.search(r'Action\s*\d*:\s*([A-Za-z0-9_+-]+)', response)
            input_match = re.search(r'Action Input\s*\d*:\s*(.+?)(?=Observation|$)', response, re.DOTALL)
            if action_match:
                action = action_match.group(1).strip()
            if input_match:
                action_input = input_match.group(1).strip()

        # If still no action found, detect common finish/final-answer patterns
        if not action:
            finish_match = re.search(r'Finish\s*\[(.*?)\]', response, re.DOTALL)
            if finish_match:
                action = 'Finish'
                action_input = finish_match.group(1).strip()
            else:
                final_match = re.search(r'(?:Final Answer|Answer)\s*[:\-]\s*(.+)', response, re.DOTALL | re.IGNORECASE)
                if final_match:
                    action = 'Finish'
                    action_input = final_match.group(1).strip().split('\n')[0]
        
        return thought, action, action_input
    
    def _update_prompt(self, prompt: str, thought: str, action: str, 
                       action_input: str, observation: str) -> str:
        """Add the latest step to the prompt"""
        step_num = prompt.count("Thought") + 1
        
        new_step = f"""
Observation {step_num - 1}: {observation}
Thought {step_num}:"""
        
        return prompt + new_step
    
    def _extract_answer(self, response: str) -> str:
        """Extract final answer from Finish action"""
        finish_match = re.search(r'Finish\[(.+?)\]', response)
        if finish_match:
            return finish_match.group(1).strip()
        return response.strip()
