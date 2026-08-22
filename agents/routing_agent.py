"""LangChain-based routing agent for phase-specific model selection.

Phase workflow:
1. Technical Analysis (Qwen) - Extract innovation, problems, features
2. Specification Drafting (Claude) - Long-form technical content
3. Claims Generation (GPT-5) - Logical structure, claim hierarchies
4. Quality Review (DeepSeek) - Format checks, cost-optimized validation
5. Exam Response (Qwen) - Chinese legal arguments
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum
import json
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.llms.base import LLM
from langchain.schema import HumanMessage, SystemMessage


class PatentPhase(Enum):
    """Patent drafting workflow phases."""
    TECHNICAL_ANALYSIS = 1
    SPECIFICATION_DRAFTING = 2
    CLAIMS_GENERATION = 3
    QUALITY_REVIEW = 4
    EXAM_RESPONSE = 5


@dataclass
class PhaseConfig:
    """Configuration for each phase."""
    phase: PatentPhase
    model_name: str  # claude-opus, gpt-5, deepseek, qwen
    temperature: float
    max_tokens: int
    system_prompt: str
    tools: List[str]
    fallback_model: Optional[str] = None


class PatentRoutingAgent:
    """Main routing agent orchestrating multi-phase patent drafting."""

    # Phase-to-model mapping
    PHASE_MODEL_MAP = {
        PatentPhase.TECHNICAL_ANALYSIS: "qwen",
        PatentPhase.SPECIFICATION_DRAFTING: "claude-opus",
        PatentPhase.CLAIMS_GENERATION: "gpt-5",
        PatentPhase.QUALITY_REVIEW: "deepseek",
        PatentPhase.EXAM_RESPONSE: "qwen",
    }

    PHASE_CONFIGS = {
        PatentPhase.TECHNICAL_ANALYSIS: PhaseConfig(
            phase=PatentPhase.TECHNICAL_ANALYSIS,
            model_name="qwen",
            temperature=0.7,
            max_tokens=2000,
            system_prompt="""You are a Chinese patent technical analyst. Your task is to:
1. Extract the core technical problem and innovation
2. Identify key technical features and their functions
3. Determine patent type (invention vs utility model)
4. List prior art gaps
5. Assess patentability

Respond in structured JSON format with keys: problem, innovation_points, technical_features, patent_type, patentability_score.""",
            tools=["search_prior_art", "classify_technology"],
        ),
        PatentPhase.SPECIFICATION_DRAFTING: PhaseConfig(
            phase=PatentPhase.SPECIFICATION_DRAFTING,
            model_name="claude-opus",
            temperature=0.5,
            max_tokens=8000,
            system_prompt="""You are an expert patent specification writer. Using the technical analysis,
generate a professional Chinese invention patent specification with sections:
1. 发明名称 (Title)
2. 技术领域 (Technical Field)
3. 背景技术 (Background)
4. 发明内容 (Invention Summary)
5. 技术方案 (Technical Solution)
6. 有益效果 (Beneficial Effects)
7. 具体实施方式 (Implementation Details)
8. 附图说明 (Figure Description)

Ensure each section has sufficient detail and internal consistency.""",
            tools=["validate_technical_consistency", "check_disclosure_completeness"],
        ),
        PatentPhase.CLAIMS_GENERATION: PhaseConfig(
            phase=PatentPhase.CLAIMS_GENERATION,
            model_name="gpt-5",
            temperature=0.3,
            max_tokens=4000,
            system_prompt="""You are a patent claims architect. Generate a hierarchical claim structure:
1. Independent claims (broadest to most specific) capturing core innovations
2. Dependent claims adding technical details and alternatives
3. Claims strategy balancing protection breadth vs. grant likelihood

Output format:
Claim 1 (Independent, broadest): [claim text]
Claim 2 (Independent, specific): [claim text]
Claim 3-N (Dependent): [dependent claims with references]

Ensure all claims are supported by the specification.""",
            tools=["validate_claim_support", "generate_claim_alternatives"],
        ),
        PatentPhase.QUALITY_REVIEW: PhaseConfig(
            phase=PatentPhase.QUALITY_REVIEW,
            model_name="deepseek",
            temperature=0.2,
            max_tokens=3000,
            system_prompt="""You are a patent quality assurance reviewer. Perform checks:
1. Terminology consistency across sections
2. Claim support verification (each claim backed by specification)
3. Format compliance with CNIPA rules
4. Completeness checklist (all required sections present)
5. Obvious defects that would trigger examination rejection

Output a structured report with issues, severity (critical/major/minor), and recommendations.""",
            tools=["check_terminology_consistency", "validate_claim_support"],
        ),
        PatentPhase.EXAM_RESPONSE: PhaseConfig(
            phase=PatentPhase.EXAM_RESPONSE,
            model_name="qwen",
            temperature=0.6,
            max_tokens=4000,
            system_prompt="""You are a Chinese patent examination response specialist. Given CNIPA examination
opinions, generate structured replies:
1. Acknowledge the examiner's concern
2. Analyze the legal basis and precedent
3. Propose specific amendments or arguments
4. Provide comparative analysis (invention vs. prior art)
5. Support with technical data or examples

Respond in formal Chinese patent office format.""",
            tools=["search_precedent", "generate_comparative_analysis"],
        ),
    }

    def __init__(self, llm_clients: Dict[str, LLM]):
        """Initialize routing agent with LLM clients.

        Args:
            llm_clients: Dict mapping model names to LLM instances
                        {"claude-opus": Claude(...), "qwen": Qwen(...), ...}
        """
        self.llm_clients = llm_clients
        self.workflow_state = {}
        self.phase_outputs = {}

    def get_model_for_phase(self, phase: PatentPhase) -> LLM:
        """Get the appropriate LLM for a phase."""
        model_name = self.PHASE_MODEL_MAP[phase]
        if model_name not in self.llm_clients:
            raise ValueError(f"Model {model_name} not configured for phase {phase.name}")
        return self.llm_clients[model_name]

    def execute_phase(
        self,
        phase: PatentPhase,
        input_data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a single phase with appropriate model routing.

        Args:
            phase: Patent workflow phase
            input_data: Phase-specific input
            context: Previous phase outputs for context

        Returns:
            Phase output
        """
        config = self.PHASE_CONFIGS[phase]
        llm = self.get_model_for_phase(phase)

        # Build messages
        system_msg = SystemMessage(content=config.system_prompt)
        
        # Combine input with context from previous phases
        input_text = self._format_phase_input(phase, input_data, context)
        user_msg = HumanMessage(content=input_text)

        # Call LLM with phase-specific settings
        response = llm.invoke(
            [system_msg, user_msg],
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

        # Parse and validate output
        phase_output = self._parse_phase_output(phase, response.content)
        
        # Store for subsequent phases
        self.phase_outputs[phase] = phase_output
        self.workflow_state[phase.name] = {
            "status": "completed",
            "model": config.model_name,
            "output": phase_output,
        }

        return phase_output

    def execute_workflow(
        self,
        technical_disclosure: str,
        phases: Optional[List[PatentPhase]] = None,
    ) -> Dict[str, Any]:
        """Execute full patent drafting workflow.

        Args:
            technical_disclosure: Initial technical description
            phases: Phases to execute (defaults to all)

        Returns:
            Complete workflow output
        """
        if phases is None:
            phases = list(PatentPhase)

        workflow_output = {"workflow_id": None, "phases": {}}
        context = None

        for phase in phases:
            print(f"\n[Phase {phase.value}] {phase.name}...")
            
            # Prepare input
            if phase == PatentPhase.TECHNICAL_ANALYSIS:
                phase_input = {"technical_disclosure": technical_disclosure}
            else:
                # Use output from previous phase as context
                phase_input = self.phase_outputs.get(
                    list(PatentPhase)[phase.value - 2],  # previous phase
                    {},
                )

            # Execute phase
            try:
                output = self.execute_phase(phase, phase_input, context)
                workflow_output["phases"][phase.name] = output
                context = output  # Pass as context to next phase
                print(f"✓ {phase.name} completed")
            except Exception as e:
                print(f"✗ {phase.name} failed: {e}")
                workflow_output["phases"][phase.name] = {
                    "error": str(e),
                    "status": "failed",
                }

        return workflow_output

    def _format_phase_input(
        self,
        phase: PatentPhase,
        input_data: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> str:
        """Format input for a phase, incorporating context."""
        if phase == PatentPhase.TECHNICAL_ANALYSIS:
            return f"Technical Disclosure:\n{input_data.get('technical_disclosure', '')}"
        else:
            # Include previous phase output as context
            context_str = json.dumps(context, indent=2, ensure_ascii=False)
            return f"Previous Phase Output:\n{context_str}\n\nContinue with: {json.dumps(input_data, indent=2, ensure_ascii=False)}"

    def _parse_phase_output(
        self, phase: PatentPhase, response: str
    ) -> Dict[str, Any]:
        """Parse and structure LLM response for a phase."""
        # Attempt JSON parsing if response contains JSON
        try:
            # Extract JSON from markdown code blocks if present
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
                return json.loads(json_str)
            elif "{" in response:
                # Try to find and parse JSON object
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                return json.loads(response[json_start:json_end])
        except json.JSONDecodeError:
            pass

        # Return raw response as fallback
        return {"raw_output": response, "format": "text"}

    def get_workflow_summary(self) -> str:
        """Generate summary of workflow execution."""
        summary = "Patent Drafting Workflow Summary\n"
        summary += "=" * 40 + "\n\n"
        
        for phase_name, phase_data in self.workflow_state.items():
            summary += f"Phase: {phase_name}\n"
            summary += f"  Model: {phase_data.get('model')}\n"
            summary += f"  Status: {phase_data.get('status')}\n"
            if "error" not in phase_data.get("output", {}):
                summary += f"  Output keys: {list(phase_data.get('output', {}).keys())}\n"
            else:
                summary += f"  Error: {phase_data['output']['error']}\n"
            summary += "\n"
        
        return summary
