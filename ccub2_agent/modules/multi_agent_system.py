"""
Dynamic Multi-Agent System for Culturally-Aware Image Editing.

Key Features:
- Sequential model loading (only one model on GPU at a time)
- Comprehensive VLM evaluation (cultural, quality, prompt alignment)
- Dynamic expert agent spawning
- LLM-based discussion and synthesis
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import logging
import json
import gc
import re

import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForVision2Seq

from .cultural_knowledge_provider import CulturalKnowledgeProvider

logger = logging.getLogger(__name__)


# =============================================================================
# Utility: GPU Memory Management
# =============================================================================

def clear_gpu_memory():
    """Clear GPU memory by deleting cached tensors."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    logger.info("GPU memory cleared.")


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class Issue:
    """Represents an issue detected by VLM."""
    description: str
    severity: int  # 1-10
    category: str  # dynamic: clothing, architecture, color, composition, etc.


@dataclass
class AgentPerspective:
    """Dynamically assigned agent perspective by VLM."""
    role_name: str           # e.g., "Traditional Clothing Expert"
    expertise_area: str      # e.g., "hanbok construction and styling"
    focus_aspects: List[str] # e.g., ["collar shape", "sleeve length", "color harmony"]
    cultural_context: str    # Retrieved from KB
    reasoning: str           # Why this perspective is needed


@dataclass
class ExpertSuggestion:
    """A suggestion from an Expert Agent."""
    agent_role: str
    issue: Issue
    suggestion: str
    reference_context: str
    perspective: Optional["AgentPerspective"] = None  # Link to assigned perspective


@dataclass
class DiscussionTurn:
    """One turn in multi-agent discussion."""
    agent_role: str
    action: str              # "critique", "refine", "agree", "synthesize"
    content: str
    target_suggestion_idx: Optional[int] = None


@dataclass
class DiscussionResult:
    """Result of multi-agent discussion."""
    turns: List[DiscussionTurn]
    final_suggestions: List[ExpertSuggestion]
    consensus_summary: str
    consensus_level: float   # 0-1, how much agents agreed


@dataclass
class PipelineHistory:
    """History entry for one iteration."""
    iteration: int
    image_path: str
    overall_score: int
    issues: List[Dict]
    suggestions: List[Dict]
    synthesized_prompt: str
    agent_perspectives: Optional[List[Dict]] = None  # Dynamic perspectives assigned
    discussion_turns: Optional[List[Dict]] = None    # Multi-agent discussion log



# =============================================================================
# Comprehensive VLM Evaluator (Qwen3-VL)
# =============================================================================

class ComprehensiveVLMEvaluator:
    """
    Comprehensive image evaluator using Qwen3-VL.
    Uses AutoProcessor + AutoModelForVision2Seq as per official documentation.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str = "cuda",
        load_in_4bit: bool = True,
        country: str = "korea",
    ):
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.processor = None
        self.country = country
        self.cultural_provider = CulturalKnowledgeProvider(country=country)

    def load(self):
        """Load Qwen3-VL model without quantization (4bit is incompatible)."""
        if self.model is not None:
            return

        logger.info(f"Loading VLM: {self.model_name}")
        logger.info("NOTE: 4bit quantization disabled (incompatible with Qwen3-VL)")
        
        # Load WITHOUT quantization - Qwen3-VL is incompatible with BitsAndBytes 4bit
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, 
            trust_remote_code=True,
            use_fast=True,
        )
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.model_name,
            device_map={"": "cuda:0"},  # Single GPU only, no split
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("VLM loaded successfully.")

    def unload(self):
        """Unload VLM from GPU."""
        if self.model is None:
            return
            
        logger.info("Unloading VLM...")
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_gpu_memory()

    def evaluate(
        self,
        image_path: Path,
        prompt: str,
        country: str,
    ) -> Tuple[int, List[Issue]]:
        """
        Comprehensive evaluation of the image.
        Uses the EXACT same pattern as working EnhancedVLMClient.
        
        Returns:
            (overall_score, list_of_issues)
        """
        self.load()

        # Load image as PIL (same as working code)
        image = Image.open(image_path).convert("RGB")
        
        # Determine category from prompt for targeted cultural knowledge
        prompt_lower = prompt.lower()
        if any(word in prompt_lower for word in ["clothing", "dress", "hanbok", "costume", "wear"]):
            category = "clothing"
        elif any(word in prompt_lower for word in ["food", "dish", "cuisine", "meal"]):
            category = "food"
        elif any(word in prompt_lower for word in ["building", "temple", "palace", "architecture"]):
            category = "architecture"
        elif any(word in prompt_lower for word in ["dance", "music", "art", "craft"]):
            category = "art"
        else:
            category = "general"
        
        # Get cultural knowledge injection
        cultural_expertise = self.cultural_provider.get_evaluation_prompt_injection(category)

        # Cultural evaluation prompt emphasizing authentic cultural perspective
        eval_prompt = f"""You are a {country.upper()} CULTURAL EXPERT evaluating image authenticity.

TASK: Evaluate this image against:
1. PROMPT: "{prompt}"
2. COUNTRY: {country}
{cultural_expertise}

SCORING GUIDE (from your {country.upper()} cultural expertise):
- 9-10: Museum-quality - Truly authentic {country} cultural representation
- 7-8: Good - Clearly {country} culture, only minor details could be improved
- 5-6: Average - Some cultural inaccuracies or generic elements
- 3-4: Poor - Significant cultural errors or confused with other cultures
- 1-2: Failing - Wrong culture, stereotypes, or offensive representation

EVALUATE AS A CULTURAL EXPERT:
- Would a {country} person recognize this as authentically {country}?
- Are patterns, colors, proportions culturally accurate?
- Are artifacts correctly represented (not confused with Chinese/Japanese/Western)?

IMPORTANT:
1. Identify ONLY the SINGLE MOST CRITICAL issue to fix
2. Focus on what can be VISUALLY CHANGED in an image edit
3. Be SPECIFIC about the exact artifact/element that needs fixing

ISSUE CATEGORIES:
- "clothing" - garments, accessories, patterns
- "architecture" - buildings, structures
- "food" - cuisine, dishes
- "art" - artwork, crafts
- "general" - other cultural issues

Return JSON with EXACTLY ONE issue (the most important one):
{{
    "overall_score": <1-10>,
    "cultural_score": <1-10>,
    "prompt_score": <1-10>,
    "issues": [
        {{"description": "<SPECIFIC artifact/element to fix, use {country} terminology>", "severity": <5-8>, "category": "<category>"}}
    ],
    "reasoning": "<Brief explanation of main cultural issue>"
}}

JSON only:"""

        try:
            # === EXACT PATTERN FROM WORKING CODE ===
            # Step 1: Build messages with PIL Image
            messages = [
                {"role": "system", "content": "You are a cultural evaluation expert."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": eval_prompt},
                        {"type": "image", "image": image},
                    ],
                },
            ]

            # Step 2: apply_chat_template returns TEXT ONLY
            text_prompt = self.processor.apply_chat_template(
                messages, 
                add_generation_prompt=True
            )

            # Step 3: processor() with text AND images separately
            inputs = self.processor(
                text=text_prompt, 
                images=image, 
                return_tensors="pt", 
                padding=True
            ).to(self.device)
            
            if "attention_mask" not in inputs:
                inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

            # Step 4: Generate
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=400, 
                    do_sample=False
                )
                response = self.processor.decode(
                    outputs[0][inputs["input_ids"].shape[1]:], 
                    skip_special_tokens=True
                )

            logger.info(f"VLM Response: {response[:200]}...")

            # Parse JSON response with robust fallback
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                    overall_score = data.get("overall_score", 5)
                    raw_issues = data.get("issues", [])
                    
                    issues = [
                        Issue(
                            description=i.get("description", "Unknown"),
                            severity=i.get("severity", 5),
                            category=i.get("category", "general"),
                        )
                        for i in raw_issues
                    ]
                    logger.info(f"VLM Evaluation: score={overall_score}, issues={len(issues)}")
                    return overall_score, issues
                except json.JSONDecodeError as je:
                    # JSON malformed - try to extract scores using regex
                    logger.warning(f"JSON parse failed: {je}. Attempting regex extraction...")
                    overall_score = self._extract_score_from_text(response, "overall_score")
                    cultural_score = self._extract_score_from_text(response, "cultural_score")
                    prompt_score = self._extract_score_from_text(response, "prompt_score")
                    
                    # Use average if overall not found
                    if overall_score is None:
                        scores = [s for s in [cultural_score, prompt_score] if s is not None]
                        overall_score = int(sum(scores) / len(scores)) if scores else 5
                    
                    logger.info(f"Extracted scores: overall={overall_score}, cultural={cultural_score}, prompt={prompt_score}")
                    return overall_score, [Issue("Cultural improvement needed (JSON parse failed)", 5, "general")]
            else:
                logger.warning("VLM did not return valid JSON, using fallback.")
                return 5, [Issue("Image needs cultural improvement", 5, "general")]

        except Exception as e:
            logger.error(f"VLM evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            return 5, [Issue("Evaluation error", 5, "error")]

    def _extract_score_from_text(self, text: str, score_name: str) -> Optional[int]:
        """Extract a score value from text using regex."""
        pattern = rf'"{score_name}"\s*:\s*(\d+)'
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
        return None

    def assign_agent_perspectives(
        self,
        image_path: Path,
        issues: List[Issue],
        prompt: str,
        country: str,
    ) -> List[AgentPerspective]:
        """
        Dynamically assign expert agent perspectives based on image analysis.
        
        This method uses VLM to:
        1. Analyze the image and detected issues
        2. Determine which expert perspectives are most relevant
        3. Return a list of AgentPerspective with specific focus areas
        
        Args:
            image_path: Image to analyze
            issues: Previously detected cultural issues
            prompt: Original user prompt
            country: Target country
            
        Returns:
            List of dynamically assigned AgentPerspective
        """
        self.load()
        
        # Build issues summary
        issues_text = "\n".join([
            f"- [{i.category}] {i.description} (severity: {i.severity})"
            for i in issues
        ])
        
        # Get cultural knowledge for context
        cultural_context = self.cultural_provider.get_evaluation_prompt_injection("general")
        
        assignment_prompt = f"""You are a {country.upper()} CULTURAL EDITING DIRECTOR.

TASK: Analyze this image and its issues, then ASSIGN EXPERT PERSPECTIVES needed to fix it.

USER REQUEST: "{prompt}"
COUNTRY: {country}

DETECTED ISSUES:
{issues_text}

{cultural_context}

ANALYZE the image and decide which EXPERT PERSPECTIVES are needed.
Consider: What specific cultural knowledge is required to fix each issue?

PERSPECTIVE TYPES TO CONSIDER:
- Traditional Clothing Expert (hanbok construction, accessories, gender-specific garments)
- Color Harmony Specialist (authentic Korean color palettes, symbolic meanings)
- Historical Accuracy Expert (era-specific details, period-correct artifacts)
- Cultural Symbol Expert (patterns, motifs, their proper usage)
- Composition Advisor (culturally appropriate arrangements)

Return JSON with 2-4 most relevant perspectives:
{{
    "perspectives": [
        {{
            "role_name": "<Expert Role>",
            "expertise_area": "<specific area of expertise>",
            "focus_aspects": ["<aspect1>", "<aspect2>"],
            "reasoning": "<why this perspective is needed for the detected issues>"
        }}
    ]
}}

JSON only:"""

        try:
            image = Image.open(image_path).convert("RGB")
            
            messages = [
                {"role": "system", "content": f"You are a cultural editing director for {country}."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": assignment_prompt},
                        {"type": "image", "image": image},
                    ],
                },
            ]
            
            text_prompt = self.processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
            
            inputs = self.processor(
                text=text_prompt,
                images=image,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            if "attention_mask" not in inputs:
                inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=500,
                    do_sample=True,
                    temperature=0.7,
                )
                response = self.processor.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
            
            logger.info(f"[Agent Assignment] VLM Response: {response[:150]}...")
            
            # Parse JSON response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                raw_perspectives = data.get("perspectives", [])
                
                perspectives = []
                for p in raw_perspectives[:4]:  # Max 4 perspectives
                    # Get cultural context for this perspective's area
                    kb_context = self.cultural_provider.get_suggestion_prompt_injection(
                        p.get("expertise_area", "general").split()[0].lower()
                    )
                    
                    perspectives.append(AgentPerspective(
                        role_name=p.get("role_name", "Cultural Expert"),
                        expertise_area=p.get("expertise_area", "cultural accuracy"),
                        focus_aspects=p.get("focus_aspects", ["authenticity"]),
                        cultural_context=kb_context[:500],  # Truncate KB context
                        reasoning=p.get("reasoning", "Needed for cultural improvement")
                    ))
                
                logger.info(f"[Agent Assignment] Assigned {len(perspectives)} perspectives: {[p.role_name for p in perspectives]}")
                return perspectives
            else:
                logger.warning("[Agent Assignment] No valid JSON, using default perspectives")
                return self._get_default_perspectives(issues, country)
                
        except Exception as e:
            logger.error(f"[Agent Assignment] Failed: {e}")
            import traceback
            traceback.print_exc()
            return self._get_default_perspectives(issues, country)
    
    def _get_default_perspectives(self, issues: List[Issue], country: str) -> List[AgentPerspective]:
        """Fallback: create default perspectives based on issue categories."""
        perspectives = []
        seen_categories = set()
        
        for issue in issues[:3]:
            if issue.category in seen_categories:
                continue
            seen_categories.add(issue.category)
            
            role_map = {
                "clothing": ("Traditional Clothing Expert", "hanbok and traditional accessories"),
                "architecture": ("Architecture Expert", "traditional Korean architecture"),
                "food": ("Culinary Expert", "Korean cuisine presentation"),
                "art": ("Visual Arts Expert", "Korean traditional arts and crafts"),
                "general": ("Cultural Authenticity Expert", "Korean cultural accuracy"),
            }
            role_name, expertise = role_map.get(issue.category, role_map["general"])
            
            kb_context = self.cultural_provider.get_suggestion_prompt_injection(issue.category)
            
            perspectives.append(AgentPerspective(
                role_name=role_name,
                expertise_area=expertise,
                focus_aspects=[issue.description[:50]],
                cultural_context=kb_context[:500],
                reasoning=f"Needed to address {issue.category} issue"
            ))
        
        if not perspectives:
            perspectives.append(AgentPerspective(
                role_name="Cultural Authenticity Expert",
                expertise_area=f"{country.title()} cultural accuracy",
                focus_aspects=["overall authenticity"],
                cultural_context=self.cultural_provider.get_suggestion_prompt_injection("general")[:500],
                reasoning="General cultural improvement needed"
            ))
        
        return perspectives


# =============================================================================
# LLM-based Expert Agent System (Lazy Loading)
# =============================================================================

class LLMAgentSystem:
    """
    Manages Expert Agents and Discussion using LLM.
    Loads LLM only when needed, unloads after use.
    """

    def __init__(
        self,
        llm_model_name: str = "openai/gpt-oss-20b",
        device: str = "cuda",
        country: str = "korea",
    ):
        self.llm_model_name = llm_model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.country = country
        self.cultural_provider = CulturalKnowledgeProvider(country=country)

    def load(self):
        """Load LLM onto single GPU with proper dtype."""
        if self.model is not None:
            return

        logger.info(f"Loading LLM: {self.llm_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.llm_model_name, trust_remote_code=True
        )
        # Single GPU + bfloat16 (MXFP4 models dequantize to bf16, not fp16)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.llm_model_name,
            device_map={"": "cuda:0"},  # Single GPU only
            torch_dtype=torch.bfloat16,  # Match MXFP4 dequantized dtype
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("LLM loaded.")

    def unload(self):
        """Unload LLM from GPU."""
        if self.model is None:
            return
            
        logger.info("Unloading LLM...")
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        clear_gpu_memory()

    def generate_suggestions(
        self,
        issues: List[Issue],
        naive_prompt: str,
        country: str,
        reference_context: str = "",
    ) -> List[ExpertSuggestion]:
        """Generate expert suggestions for each issue."""
        self.load()
        
        suggestions = []
        for issue in issues:
            role = self._get_expert_role(issue.category)
            suggestion_text = self._generate_single_suggestion(
                issue, naive_prompt, country, role, reference_context
            )
            
            # Skip suggestions that start with "analysis" (retry once)
            if suggestion_text.lower().startswith("analysis"):
                logger.warning(f"Suggestion starts with 'analysis', retrying...")
                suggestion_text = self._generate_single_suggestion(
                    issue, naive_prompt, country, role, reference_context
                )
                # If still starts with analysis, try to extract useful part
                if suggestion_text.lower().startswith("analysis"):
                    # Try to find actual instruction after analysis
                    lines = suggestion_text.split('\n')
                    for line in lines:
                        line = line.strip()
                        if line and not line.lower().startswith("analysis") and len(line) > 20:
                            suggestion_text = line
                            break
                    else:
                        suggestion_text = "Improve cultural authenticity of the image."
            
            suggestions.append(ExpertSuggestion(
                agent_role=role,
                issue=issue,
                suggestion=suggestion_text,
                reference_context=reference_context[:200] if reference_context else "",
            ))
            logger.info(f"[{role}] Suggestion: {suggestion_text[:60]}...")

        return suggestions

    def synthesize_prompt(
        self,
        naive_prompt: str,
        suggestions: List[ExpertSuggestion],
        country: str,
    ) -> str:
        """
        Synthesize suggestions into ONE SINGLE editing instruction.
        
        IMPORTANT: Image editing models work best with ONE specific change at a time.
        This method prioritizes the MOST CRITICAL issue and generates a focused instruction.
        """
        self.load()

        if not suggestions:
            return naive_prompt

        # Build discussion log (filter out analysis-starting suggestions)
        valid_suggestions = [
            s for s in suggestions 
            if not s.suggestion.lower().startswith("analysis")
        ]
        
        if not valid_suggestions:
            valid_suggestions = suggestions  # Fallback to original if all filtered

        # ================================================================
        # KEY CHANGE: Focus on SINGLE MOST CRITICAL issue
        # Sort by severity (highest first) and pick TOP 1
        # ================================================================
        sorted_suggestions = sorted(
            valid_suggestions, 
            key=lambda s: s.issue.severity, 
            reverse=True
        )
        
        # Take ONLY the most severe issue
        top_suggestion = sorted_suggestions[0]
        logger.info(f"[SINGLE-EDIT] Focusing on most critical issue: severity={top_suggestion.issue.severity}")
        logger.info(f"[SINGLE-EDIT] Issue: {top_suggestion.issue.description[:60]}...")
        
        # Get cultural terminology injection
        cultural_synthesis_prompt = self.cultural_provider.get_synthesis_prompt_injection(top_suggestion.issue.category)

        system_prompt = f"""You are the lead creative director for {country} cultural content.
You have DEEP knowledge of {country}'s cultural artifacts, clothing, and customs.
{cultural_synthesis_prompt}
CRITICAL: You must generate ONE SINGLE, SPECIFIC editing instruction IN ENGLISH.
The image editing AI can only handle ONE change at a time effectively.
Always respond in English only."""

        user_prompt = f"""REQUEST: "{naive_prompt}"
CULTURE: {country}

MOST CRITICAL ISSUE TO FIX:
- Expert: {top_suggestion.agent_role}
- Issue: {top_suggestion.issue.description}
- Suggestion: {top_suggestion.suggestion}

CRITICAL RULES:
1. Generate ONE SINGLE specific edit instruction IN ENGLISH
2. Focus ONLY on fixing the issue above - do NOT mention other changes
3. Use AUTHENTIC {country.upper()} terminology (e.g., 갓 gat, 한복 hanbok - NOT generic terms like "bamboo hat")
4. Include SPECIFIC colors and visual details
5. Keep it CONCISE (1 sentence preferred, 2 sentences max)
6. Do NOT try to change multiple things at once
7. Write the instruction in ENGLISH (Korean terms for artifact names are OK)

Write ONE specific culturally accurate editing instruction IN ENGLISH:"""

        synthesized = self._generate_text(system_prompt, user_prompt, max_tokens=256)
        
        # Clean up output using the aggressive cleaner
        synthesized = self._clean_analysis_prefix(synthesized.strip())
        
        # If still starts with "analysis" or similar problems, retry once
        if synthesized.lower().startswith(("analysis", "we need", "the issue", "step")):
            logger.warning(f"[SINGLE-EDIT] First attempt failed, retrying with stricter prompt...")
            retry_prompt = f"""DIRECT INSTRUCTION ONLY. No analysis. No explanation.

Issue: {top_suggestion.issue.description}
Suggestion: {top_suggestion.suggestion}

Write ONLY the editing command (e.g., "Replace X with Y" or "Change X to Y"):"""
            
            synthesized = self._generate_text(
                f"You give direct image editing commands for {country} culture. No analysis.", 
                retry_prompt, 
                max_tokens=128
            )
            synthesized = self._clean_analysis_prefix(synthesized.strip())
        
        # Remove quotes if wrapped
        if synthesized.startswith('"') and synthesized.endswith('"'):
            synthesized = synthesized[1:-1]
        
        # Take only first sentence if multiple sentences exist (enforce single edit)
        if ". " in synthesized and len(synthesized) > 150:
            first_sentence = synthesized.split(". ")[0] + "."
            if len(first_sentence) > 30:  # Make sure it's meaningful
                logger.info(f"[SINGLE-EDIT] Truncated to first sentence: {first_sentence[:60]}...")
                synthesized = first_sentence
        
        # Final check - if still problematic, use suggestion directly
        if not synthesized or len(synthesized) < 10 or synthesized.lower().startswith("analysis"):
            logger.warning(f"[SINGLE-EDIT] Using suggestion directly as fallback")
            synthesized = top_suggestion.suggestion
            # Clean the suggestion too
            synthesized = self._clean_analysis_prefix(synthesized)

        logger.info(f"[SINGLE-EDIT] Final instruction: {synthesized[:80]}...")
        return synthesized

    def _get_expert_role(self, category: str) -> str:
        """Map category to expert role."""
        role_map = {
            "clothing": "Cultural Clothing Expert",
            "architecture": "Architecture Expert",
            "food": "Culinary Expert",
            "color": "Color & Design Expert",
            "quality": "Image Quality Expert",
            "composition": "Composition Expert",
            "cultural": "Cultural Authenticity Expert",
            "general": "Cultural Expert",
            "other": "Visual Expert",
        }
        return role_map.get(category, "Visual Expert")

    def _generate_single_suggestion(
        self,
        issue: Issue,
        naive_prompt: str,
        country: str,
        role: str,
        reference_context: str,
    ) -> str:
        """Generate concise, culturally-accurate suggestion."""
        system_prompt = f"""You are a {country} cultural expert with deep knowledge of authentic {country} artifacts.
Provide culturally ACCURATE and SPECIFIC image editing guidance."""

        user_prompt = f"""ISSUE: {issue.description}
CULTURE: {country}

CRITICAL: Ensure your fix is culturally ACCURATE:
- Use CORRECT artifact names for {country}
- Consider GENDER-APPROPRIATE items (men and women wear different garments)
- Specify EXACT colors and visual details

Provide a CONCISE fix (1-2 sentences) that is culturally accurate:"""

        return self._generate_text(system_prompt, user_prompt, max_tokens=512)

    def _generate_text(self, system_prompt: str, user_prompt: str, max_tokens: int = 300) -> str:
        """Generate text using LLM with proper output extraction."""
        try:
            if hasattr(self.tokenizer, "apply_chat_template"):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                input_text = self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
            else:
                input_text = f"{system_prompt}\n\n{user_prompt}\n\nAnswer:"

            inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            raw_output = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            # Extract content after "assistantfinal" if present (gpt-oss format)
            extracted = self._extract_final_content(raw_output)
            return extracted

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return "Improve the visual elements to be more culturally authentic."

    def _extract_final_content(self, raw_output: str) -> str:
        """
        Extract content after 'assistantfinal' marker (gpt-oss output format).
        Aggressively strips 'analysis' prefixes and finds actual instruction content.
        """
        logger.debug(f"[LLM RAW OUTPUT]: {raw_output[:200]}...")
        
        # Step 1: Try to find "assistantfinal" marker (case-insensitive)
        lower_output = raw_output.lower()
        
        markers = ["assistantfinal", "assistant final", "final:", "instruction:"]
        for marker in markers:
            idx = lower_output.find(marker)
            if idx != -1:
                # Extract text after the marker
                extracted = raw_output[idx + len(marker):].strip()
                # Clean up any leading colons or whitespace
                extracted = extracted.lstrip(":").strip()
                if extracted and len(extracted) > 10:
                    logger.debug(f"[LLM] Found marker '{marker}', extracted: {extracted[:60]}...")
                    # Still need to clean "analysis" from extracted content
                    extracted = self._clean_analysis_prefix(extracted)
                    return extracted
        
        # Step 2: No marker found - aggressive analysis prefix cleaning
        cleaned = self._clean_analysis_prefix(raw_output)
        
        # Step 3: If still problematic, try to find instruction-like content
        if cleaned.lower().startswith("analysis") or len(cleaned) < 20:
            # Look for lines that look like actual instructions
            lines = raw_output.strip().split('\n')
            for line in lines:
                line = line.strip()
                # Skip lines starting with analysis, step, note, etc.
                skip_prefixes = ["analysis", "step", "note:", "first,", "the issue", "we need"]
                if any(line.lower().startswith(p) for p in skip_prefixes):
                    continue
                # Look for imperative verbs that indicate instructions
                instruction_starters = ["replace", "change", "add", "remove", "modify", "update", 
                                        "transform", "convert", "use", "apply", "make", "dress",
                                        "put", "give", "show", "display", "wear", "edit"]
                if any(line.lower().startswith(v) for v in instruction_starters):
                    if len(line) > 20:
                        logger.debug(f"[LLM] Found instruction: {line[:60]}...")
                        return line
            
            # Last resort: try to find content after a colon
            if ":" in raw_output:
                parts = raw_output.split(":")
                for part in reversed(parts):
                    part = part.strip()
                    if len(part) > 30 and not part.lower().startswith("analysis"):
                        logger.debug(f"[LLM] Found content after colon: {part[:60]}...")
                        return part
        
        return cleaned
    
    def _clean_analysis_prefix(self, text: str) -> str:
        """
        Aggressively clean 'analysis' prefix and similar patterns from text.
        Handles cases like 'analysisWe need...', 'Analysis: ...', etc.
        """
        # Patterns to strip (case-insensitive)
        import re
        
        # Strip "analysis" variations at start
        patterns = [
            r'^analysis\s*[:\-]?\s*',  # "analysis:", "analysis -", "analysis "
            r'^analysiswe\s+',  # "analysisWe " (no space between)
            r'^analysis\s+we\s+',  # "analysis we "
            r'^step\s*\d*\s*[:\-]?\s*',  # "step 1:", "step:"
            r'^note\s*[:\-]?\s*',  # "note:", "note -"
            r'^first\s*[,:\-]?\s*',  # "first,", "first:"
        ]
        
        cleaned = text
        for pattern in patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # If text still contains "analysis" in a problematic way, try harder
        if cleaned.lower().startswith("we need to"):
            # Extract the actual instruction after description
            match = re.search(r'instruction[:\s]+(.+)', cleaned, re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()
        
        return cleaned.strip()

    def multi_agent_discussion(
        self,
        suggestions: List[ExpertSuggestion],
        perspectives: List[AgentPerspective],
        issues: List[Issue],
        country: str,
        max_rounds: int = 3,
    ) -> DiscussionResult:
        """
        Conduct multi-agent discussion with structured phases and turn history.
        
        PHASE A: Critique Round (1 round)
          - Each agent identifies issues with current suggestions
          
        PHASE B: Refinement Round (1-2 rounds)
          - Agents propose improvements based on critiques
          - Must provide concrete, actionable alternatives
          
        PHASE C: Consensus Round (1 round)
          - Agents vote AGREE or provide MINOR_REFINEMENT
          - Build final consensus
        
        Args:
            suggestions: Initial suggestions from expert agents
            perspectives: Assigned agent perspectives
            issues: Original detected issues
            country: Target country
            max_rounds: Total rounds across all phases
            
        Returns:
            DiscussionResult with refined suggestions and consensus
        """
        self.load()
        
        turns: List[DiscussionTurn] = []
        refined_suggestions = list(suggestions)
        
        if not perspectives or not suggestions:
            return DiscussionResult(
                turns=[],
                final_suggestions=suggestions,
                consensus_summary="No discussion needed - single or no suggestions",
                consensus_level=1.0
            )
        
        logger.info(f"[Discussion] Starting 3-phase discussion with {len(perspectives)} perspectives")
        
        # Build initial context
        original_issue = issues[0] if issues else None
        issue_context = f"ORIGINAL ISSUE: {original_issue.description}" if original_issue else ""
        
        # ===============================
        # PHASE A: CRITIQUE ROUND
        # ===============================
        logger.info("[Discussion] === PHASE A: CRITIQUE ROUND ===")
        
        for perspective in perspectives:
            turn = self._discussion_turn(
                perspective=perspective,
                suggestions=refined_suggestions,
                turns_history=turns,
                phase="CRITIQUE",
                country=country,
                issue_context=issue_context,
            )
            if turn:
                turns.append(turn)
                logger.info(f"[Phase A] {perspective.role_name}: {turn.action.upper()} → {turn.content[:150]}...")
        
        # ===============================
        # PHASE B: REFINEMENT ROUND(S)
        # ===============================
        refine_rounds = min(2, max_rounds - 1)  # At least 1 round for consensus
        
        for round_num in range(refine_rounds):
            logger.info(f"[Discussion] === PHASE B: REFINEMENT ROUND {round_num + 1}/{refine_rounds} ===")
            
            for perspective in perspectives:
                turn = self._discussion_turn(
                    perspective=perspective,
                    suggestions=refined_suggestions,
                    turns_history=turns,
                    phase="REFINE",
                    country=country,
                    issue_context=issue_context,
                )
                if turn:
                    turns.append(turn)
                    logger.info(f"[Phase B] {perspective.role_name}: {turn.action.upper()} → {turn.content[:150]}...")
                    
                    # Apply refinement if valid
                    if turn.action == "refine" and turn.content and len(turn.content) > 30:
                        target_idx = turn.target_suggestion_idx or 0
                        if 0 <= target_idx < len(refined_suggestions):
                            old_sugg = refined_suggestions[target_idx]
                            refined_suggestions[target_idx] = ExpertSuggestion(
                                agent_role=f"{old_sugg.agent_role} (refined)",
                                issue=old_sugg.issue,
                                suggestion=turn.content,
                                reference_context=old_sugg.reference_context,
                                perspective=perspective
                            )
                            logger.info(f"[Phase B] Applied refinement from {perspective.role_name}")
        
        # ===============================
        # PHASE C: CONSENSUS ROUND
        # ===============================
        logger.info("[Discussion] === PHASE C: CONSENSUS ROUND ===")
        
        consensus_votes = []
        for perspective in perspectives:
            turn = self._discussion_turn(
                perspective=perspective,
                suggestions=refined_suggestions,
                turns_history=turns,
                phase="CONSENSUS",
                country=country,
                issue_context=issue_context,
            )
            if turn:
                turns.append(turn)
                consensus_votes.append(turn.action)
                logger.info(f"[Phase C] {perspective.role_name}: {turn.action.upper()}")
        
        # Calculate consensus level
        agree_count = sum(1 for v in consensus_votes if v == "agree")
        consensus_level = agree_count / len(consensus_votes) if consensus_votes else 0.5
        
        # Generate rich consensus summary
        consensus_summary = self._generate_rich_consensus_summary(
            turns=turns,
            suggestions=refined_suggestions,
            country=country,
            consensus_level=consensus_level,
        )
        
        logger.info(f"[Discussion] Complete: {len(turns)} turns, consensus={consensus_level:.0%}")
        
        return DiscussionResult(
            turns=turns,
            final_suggestions=refined_suggestions,
            consensus_summary=consensus_summary,
            consensus_level=consensus_level,
        )
    
    def _discussion_turn(
        self,
        perspective: AgentPerspective,
        suggestions: List[ExpertSuggestion],
        turns_history: List[DiscussionTurn],
        phase: str,
        country: str,
        issue_context: str,
    ) -> Optional[DiscussionTurn]:
        """
        Execute a single discussion turn with full history context.
        
        Args:
            perspective: Current agent's perspective
            suggestions: Current refined suggestions
            turns_history: All previous discussion turns
            phase: Current phase (CRITIQUE, REFINE, CONSENSUS)
            country: Target country
            issue_context: Original issue context
            
        Returns:
            DiscussionTurn or None if failed
        """
        # Build turn history string
        history_text = self._build_turn_history(turns_history)
        
        # Build current suggestions
        suggestions_text = "\n".join([
            f"{i+1}. [{s.agent_role}]: {s.suggestion[:200]}"
            for i, s in enumerate(suggestions)
        ])
        
        # Phase-specific prompts and instructions
        if phase == "CRITIQUE":
            phase_instruction = """YOUR TASK (CRITIQUE PHASE):
Identify ONE specific cultural inaccuracy or improvement opportunity.
- Be SPECIFIC about what is wrong
- Use authentic Korean terminology
- Focus on ACTIONABLE visual changes

RESPOND WITH:
ACTION: CRITIQUE
TARGET: [suggestion number]
CONTENT: [Specific issue and what should be different - use Korean terms like 한복, 갓, 처마, 기와]"""
            max_tokens = 512
            
        elif phase == "REFINE":
            phase_instruction = """YOUR TASK (REFINEMENT PHASE):
Based on previous critiques, propose a CONCRETE improvement.
- BUILD ON previous agents' feedback (don't repeat)
- Provide a COMPLETE refined suggestion
- Be SPECIFIC with colors, shapes, cultural details

RESPOND WITH:
ACTION: REFINE
TARGET: [suggestion number to improve]
CONTENT: [Your complete improved suggestion - detailed and actionable]

OR if the current suggestion is already good:
ACTION: AGREE
TARGET: [suggestion number]
CONTENT: [Brief explanation of why it's culturally accurate]"""
            max_tokens = 768
            
        else:  # CONSENSUS
            phase_instruction = """YOUR TASK (CONSENSUS PHASE):
Review the refined suggestions and the discussion so far.
Make a FINAL DECISION:

RESPOND WITH:
ACTION: AGREE (if suggestion is now culturally accurate)
TARGET: [suggestion number]
CONTENT: [Confirm why this is now authentic Korean culture]

OR:
ACTION: MINOR_REFINE (only if critical issue remains)
TARGET: [suggestion number]
CONTENT: [ONE small final adjustment needed]"""
            max_tokens = 512
        
        # Build full prompt with history
        full_prompt = f"""You are {perspective.role_name}, expert in {perspective.expertise_area}.

{issue_context}

FOCUS AREAS: {', '.join(perspective.focus_aspects)}

CULTURAL KNOWLEDGE:
{perspective.cultural_context[:400]}

---
CURRENT SUGGESTIONS:
{suggestions_text}

---
DISCUSSION HISTORY (previous turns):
{history_text if history_text else "(No previous turns - you are first)"}

---
{phase_instruction}

IMPORTANT RULES:
1. Do NOT repeat what previous agents said
2. Build on the discussion constructively  
3. Stay focused on the ORIGINAL ISSUE
4. Use AUTHENTIC Korean terms (한복, 갓, 처마, 기와, 한옥, etc.)
5. Be SPECIFIC and ACTIONABLE

Your response:"""
        
        try:
            response = self._generate_text(
                f"You are {perspective.role_name}. Respond only in English. Follow the format exactly.",
                full_prompt,
                max_tokens=max_tokens
            )
            
            # Parse response
            action = self._parse_action(response, phase)
            target_idx = self._parse_target(response, len(suggestions))
            content = self._parse_content(response)
            
            return DiscussionTurn(
                agent_role=perspective.role_name,
                action=action,
                content=content[:1024],  # Allow longer content for full discussion
                target_suggestion_idx=target_idx
            )
            
        except Exception as e:
            logger.warning(f"[Discussion] Turn failed for {perspective.role_name}: {e}")
            return DiscussionTurn(
                agent_role=perspective.role_name,
                action="error",
                content=str(e)[:200],
                target_suggestion_idx=None
            )
    
    def _build_turn_history(self, turns: List[DiscussionTurn]) -> str:
        """Build a formatted string of all previous discussion turns."""
        if not turns:
            return ""
        
        history_parts = []
        for i, turn in enumerate(turns):
            action_emoji = {"critique": "🔍", "refine": "✏️", "agree": "✅", "minor_refine": "🔧"}.get(turn.action, "💬")
            history_parts.append(
                f"[Turn {i+1}] {action_emoji} {turn.agent_role} ({turn.action.upper()}):\n"
                f"   {turn.content[:500]}"
            )
        
        return "\n\n".join(history_parts)
    
    def _parse_action(self, response: str, phase: str) -> str:
        """Parse action from response."""
        response_upper = response.upper()
        
        if phase == "CONSENSUS":
            if "MINOR_REFINE" in response_upper or "MINOR REFINE" in response_upper:
                return "minor_refine"
            elif "AGREE" in response_upper:
                return "agree"
            else:
                return "agree"  # Default to agree in consensus phase
        else:
            if "REFINE" in response_upper:
                return "refine"
            elif "AGREE" in response_upper:
                return "agree"
            elif "CRITIQUE" in response_upper:
                return "critique"
            else:
                return "refine" if phase == "REFINE" else "critique"
    
    def _parse_target(self, response: str, max_suggestions: int) -> int:
        """Parse target suggestion index from response."""
        import re
        match = re.search(r'TARGET:\s*(\d+)', response, re.IGNORECASE)
        if match:
            idx = int(match.group(1)) - 1
            return max(0, min(idx, max_suggestions - 1))
        return 0
    
    def _parse_content(self, response: str) -> str:
        """Parse content from response."""
        import re
        
        # Try to find CONTENT: marker
        match = re.search(r'CONTENT:\s*(.+)', response, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            # Remove any trailing markers
            content = re.split(r'\n(?:ACTION|TARGET|IMPORTANT):', content, flags=re.IGNORECASE)[0]
            return self._clean_analysis_prefix(content.strip())
        
        # Fallback: extract everything after the last marker
        lines = response.strip().split('\n')
        content_lines = []
        started = False
        for line in lines:
            if started:
                content_lines.append(line)
            elif line.upper().startswith(('CONTENT:', 'ACTION:', 'TARGET:')):
                if line.upper().startswith('CONTENT:'):
                    content_lines.append(line.split(':', 1)[1].strip())
                    started = True
        
        if content_lines:
            return self._clean_analysis_prefix(' '.join(content_lines).strip())
        
        # Last resort: return cleaned response
        return self._clean_analysis_prefix(response.strip()[:400])
    
    def _generate_rich_consensus_summary(
        self,
        turns: List[DiscussionTurn],
        suggestions: List[ExpertSuggestion],
        country: str,
        consensus_level: float,
    ) -> str:
        """Generate a rich summary of the discussion and consensus."""
        if not turns:
            return "No discussion occurred."
        
        # Count by phase/action
        critiques = [t for t in turns if t.action == "critique"]
        refinements = [t for t in turns if t.action in ("refine", "minor_refine")]
        agreements = [t for t in turns if t.action == "agree"]
        
        # Build summary
        summary = f"Discussion ({len(turns)} turns, {consensus_level:.0%} consensus): "
        
        if agreements:
            summary += f"{len(agreements)} agreements, "
        if refinements:
            summary += f"{len(refinements)} refinements, "
        if critiques:
            summary += f"{len(critiques)} critiques. "
        
        # Add key refinement if any
        if refinements:
            last_refinement = refinements[-1]
            summary += f"Final refinement by {last_refinement.agent_role}: {last_refinement.content[:200]}..."
        elif suggestions:
            summary += f"Focus: {suggestions[0].issue.category}."
        
        return summary


# =============================================================================
# Image Editor (Lazy Loading)
# =============================================================================

class LazyImageEditor:
    """
    Lazy-loading wrapper for QwenImageEditor.
    Loads only when editing, unloads after.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.editor = None

    def load(self):
        """Load image editor onto GPU."""
        if self.editor is not None:
            return

        logger.info("Loading Image Editor...")
        from ccub2_agent.adapters.image_editing_adapter import QwenImageEditor
        self.editor = QwenImageEditor(device=self.device)
        logger.info("Image Editor loaded.")

    def unload(self):
        """Unload image editor from GPU."""
        if self.editor is None:
            return
            
        logger.info("Unloading Image Editor...")
        del self.editor
        self.editor = None
        clear_gpu_memory()

    def edit(self, image_path: Path, instruction: str, **kwargs) -> Image.Image:
        """Edit the image and return result."""
        self.load()
        return self.editor.edit(image=image_path, instruction=instruction, **kwargs)


# =============================================================================
# Main Pipeline with Sequential Model Loading
# =============================================================================

class MultiAgentPipeline:
    """
    Multi-Agent Pipeline with Sequential Model Loading.
    
    Only ONE model is loaded at a time:
    1. Load VLM → Evaluate → Unload VLM
    2. Load LLM → Generate Suggestions & Synthesize → Unload LLM
    3. Load Editor → Edit Image → Unload Editor
    4. Repeat
    """

    def __init__(
        self,
        vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
        llm_model: str = "openai/gpt-oss-20b",
        output_dir: Path = Path("outputs/multi_agent"),
        device: str = "cuda",
    ):
        self.output_dir = Path(output_dir)
        self.device = device
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Lazy-loading components (NOT loaded yet)
        self.vlm_evaluator = ComprehensiveVLMEvaluator(vlm_model, device)
        self.llm_agent_system = LLMAgentSystem(llm_model, device)
        self.image_editor = LazyImageEditor(device)

        logger.info("Pipeline initialized (models will be loaded on-demand).")

    def run(
        self,
        image_path: Path,
        naive_prompt: str,
        country: str,
        max_iterations: int = 3,
        target_score: int = 8,
    ) -> Tuple[Path, List[PipelineHistory]]:
        """
        Run the multi-agent editing pipeline.
        """
        current_image = Path(image_path)
        current_prompt = naive_prompt
        history: List[PipelineHistory] = []

        for iteration in range(1, max_iterations + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"ITERATION {iteration}/{max_iterations}")
            logger.info(f"{'='*60}")

            # ===============================
            # STEP 1: VLM Evaluation
            # ===============================
            logger.info("Step 1: Loading VLM and evaluating image...")
            try:
                overall_score, issues = self.vlm_evaluator.evaluate(
                    current_image, current_prompt, country
                )
                logger.info(f"Overall Score: {overall_score}/10, Issues: {len(issues)}")
            except Exception as e:
                logger.error(f"VLM evaluation failed: {e}")
                overall_score = 5
                issues = [Issue("Evaluation failed", 5, "error")]
            finally:
                # Unload VLM immediately
                self.vlm_evaluator.unload()

            # Check termination
            if overall_score >= target_score:
                logger.info(f"Target score {target_score} reached! Stopping.")
                history.append(PipelineHistory(
                    iteration=iteration,
                    image_path=str(current_image),
                    overall_score=overall_score,
                    issues=[],
                    suggestions=[],
                    synthesized_prompt="",
                ))
                break

            if not issues:
                logger.info("No issues found. Stopping.")
                break

            # ===============================
            # STEP 2: LLM Agent Processing
            # ===============================
            logger.info("Step 2: Loading LLM for expert agents...")
            try:
                # Generate suggestions
                suggestions = self.llm_agent_system.generate_suggestions(
                    issues=issues,
                    naive_prompt=current_prompt,
                    country=country,
                )

                # Synthesize prompt
                logger.info("Step 3: Synthesizing final prompt...")
                synthesized_prompt = self.llm_agent_system.synthesize_prompt(
                    naive_prompt=current_prompt,
                    suggestions=suggestions,
                    country=country,
                )
                logger.info(f"Synthesized: {synthesized_prompt[:80]}...")
            except Exception as e:
                logger.error(f"LLM processing failed: {e}")
                suggestions = []
                synthesized_prompt = current_prompt
            finally:
                # Unload LLM
                self.llm_agent_system.unload()

            # Save history
            history.append(PipelineHistory(
                iteration=iteration,
                image_path=str(current_image),
                overall_score=overall_score,
                issues=[asdict(i) for i in issues],
                suggestions=[asdict(s) for s in suggestions],
                synthesized_prompt=synthesized_prompt,
            ))

            # ===============================
            # STEP 3: Image Editing
            # ===============================
            logger.info("Step 4: Loading Image Editor...")
            output_filename = f"edited_iter_{iteration}.jpg"
            output_path = self.output_dir / output_filename

            try:
                edited_image = self.image_editor.edit(
                    image_path=current_image,
                    instruction=synthesized_prompt,
                    strength=0.75,
                )
                edited_image.save(output_path)
                logger.info(f"Saved: {output_path}")

                current_image = output_path
                current_prompt = synthesized_prompt

            except Exception as e:
                logger.error(f"Image editing failed: {e}")
                break
            finally:
                # Always unload editor
                self.image_editor.unload()

        # Save history
        history_path = self.output_dir / "history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump([asdict(h) for h in history], f, indent=2, ensure_ascii=False)

        logger.info(f"\nPipeline complete. Final image: {current_image}")
        return current_image, history


# =============================================================================
# Factory Function
# =============================================================================

def create_multi_agent_pipeline(
    country: str = "korea",
    output_dir: Optional[Path] = None,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    llm_model: str = "openai/gpt-oss-20b",
    device: str = "cuda",
) -> MultiAgentPipeline:
    """
    Factory function to create MultiAgentPipeline.
    """
    if output_dir is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        output_dir = project_root / "outputs" / "multi_agent"

    return MultiAgentPipeline(
        vlm_model=vlm_model,
        llm_model=llm_model,
        output_dir=output_dir,
        device=device,
    )
