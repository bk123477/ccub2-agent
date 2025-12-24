"""
RAG-Enhanced Multi-Agent System with VLM-based Expert Agents.

Key Features (v2 - Knowledge-Based with Dynamic Agents):
- VLM evaluates image and detects issues
- VLM dynamically assigns expert agent perspectives
- VLM-based expert agents generate suggestions with KB context
- Multi-agent discussion refines suggestions
- LLM synthesizes final editing prompt
- Image editor uses ONLY text prompt (no reference images)
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import asdict
import logging
import re

from .multi_agent_system import (
    MultiAgentPipeline,
    PipelineHistory,
    Issue,
    ExpertSuggestion,
    AgentPerspective,
    DiscussionTurn,
    DiscussionResult,
    clear_gpu_memory,
)
from .clip_image_rag import CLIPImageRAG
from .cultural_knowledge_provider import CulturalKnowledgeProvider

logger = logging.getLogger(__name__)


class RAGEnhancedPipeline(MultiAgentPipeline):
    """
    Multi-Agent Pipeline with RAG-based Reference Image Retrieval.
    
    Extends the base pipeline by:
    1. Retrieving similar cultural reference images using CLIP
    2. Passing reference images to the image editor for visual guidance
    """

    def __init__(
        self,
        vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
        llm_model: str = "openai/gpt-oss-20b",
        output_dir: Path = Path("outputs/multi_agent_rag"),
        device: str = "cuda",
        clip_index_dir: Optional[Path] = None,
    ):
        super().__init__(vlm_model, llm_model, output_dir, device)
        
        self.clip_index_dir = clip_index_dir
        self.clip_rag: Optional[CLIPImageRAG] = None
        self.cultural_provider = CulturalKnowledgeProvider(country="korea")  # Will be updated per-run
        
        logger.info(f"RAG-Enhanced Pipeline initialized. CLIP index: {clip_index_dir}")

    def _load_clip_rag(self):
        """Lazy load CLIP RAG (lightweight, can coexist with other models)."""
        if self.clip_rag is not None:
            return
            
        if self.clip_index_dir and self.clip_index_dir.exists():
            logger.info(f"Loading CLIP RAG from {self.clip_index_dir}")
            self.clip_rag = CLIPImageRAG(
                model_name="openai/clip-vit-base-patch32",
                index_dir=self.clip_index_dir,
                device=self.device,
            )
        else:
            logger.warning(f"CLIP index not found: {self.clip_index_dir}")

    def _unload_clip_rag(self):
        """Unload CLIP RAG to free memory."""
        if self.clip_rag is None:
            return
        logger.info("Unloading CLIP RAG...")
        del self.clip_rag
        self.clip_rag = None
        clear_gpu_memory()

    def retrieve_reference(
        self, 
        image_path: Path, 
        issues: List[Issue],
        top_k: int = 1,
    ) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
        """
        Retrieve the most relevant cultural reference image.
        
        Args:
            image_path: Current image being edited
            issues: Detected cultural issues
            top_k: Number of references to retrieve
            
        Returns:
            (reference_image_path, reference_metadata) or (None, None)
        """
        logger.info(f"[RAG] Starting reference retrieval for: {image_path.name}")
        logger.info(f"[RAG] Issues to consider: {[i.category for i in issues]}")
        
        self._load_clip_rag()
        
        if self.clip_rag is None:
            logger.warning("[RAG] CLIP RAG not loaded - no index available")
            return None, None
        
        # Check if index is loaded
        if self.clip_rag.index is None:
            logger.warning("[RAG] CLIP index is None - index file may be missing or corrupted")
            return None, None
            
        logger.info(f"[RAG] CLIP index loaded with {len(self.clip_rag.metadata)} entries")
        
        try:
            # Determine category from issues if possible
            category = None
            for issue in issues:
                if issue.category in ["clothing", "food", "architecture", "traditional_clothing", "art", "dance", "arts"]:
                    category = issue.category
                    break
            
            # Map VLM output categories to CLIP index categories
            # CLIP index uses: architecture, arts, food, traditional_clothing, people, nature, urban, festivals
            category_mapping = {
                "clothing": "traditional_clothing",
                "art": "arts",
                "dance": "arts",  # dance is under arts in CLIP index
            }
            mapped_category = category_mapping.get(category, category) if category else None
            
            logger.info(f"[RAG] Searching with category filter: {category} (mapped: {mapped_category})")
            
            # Retrieve similar images
            results = self.clip_rag.retrieve_similar_images(
                image_path=image_path,
                k=top_k,
                category=mapped_category,
            )
            
            # Fallback: if no results with category filter, try without filter
            if not results and mapped_category:
                logger.warning(f"[RAG] No results with category '{mapped_category}', trying without filter...")
                results = self.clip_rag.retrieve_similar_images(
                    image_path=image_path,
                    k=top_k,
                    category=None,  # No category filter
                )
            
            logger.info(f"[RAG] CLIP search returned {len(results)} results")
            
            if results:
                best_match = results[0]
                ref_path_str = best_match["image_path"]
                ref_metadata = best_match["metadata"]
                similarity = best_match["similarity"]
                
                logger.info(f"[RAG] Best match: {ref_path_str} (similarity: {similarity:.2%})")
                
                # Fix path if it contains wrong base directory
                # CLIP metadata may have been built with different user home
                ref_path = Path(ref_path_str)
                project_root = Path(__file__).resolve().parent.parent.parent
                
                if not ref_path.exists():
                    logger.info(f"[RAG] Original path not found, attempting fixes...")
                    
                    # Try multiple path fix strategies
                    fixed_paths = []
                    
                    # Strategy 0: Replace home directory prefix
                    # Handle cases like /home/chans/... -> /home/gpu_02/...
                    import re
                    home_pattern = r'^/home/[^/]+/'
                    current_home = str(Path.home()) + "/"
                    if re.match(home_pattern, ref_path_str):
                        fixed_path_str = re.sub(home_pattern, current_home, ref_path_str)
                        fixed_paths.append(Path(fixed_path_str))
                        logger.debug(f"[RAG] Strategy 0: {fixed_path_str}")
                    
                    # Strategy 1: Extract from data/country_packs
                    if "data/country_packs" in ref_path_str:
                        rel_part = ref_path_str.split("data/country_packs")[-1]
                        fixed_paths.append(project_root / "data" / "country_packs" / rel_part.lstrip("/"))
                    
                    # Strategy 2: Extract from data/ in general
                    if "/data/" in ref_path_str:
                        rel_part = ref_path_str.split("/data/")[-1]
                        fixed_paths.append(project_root / "data" / rel_part)
                    
                    # Strategy 3: Use just the filename and search in country_packs
                    filename = Path(ref_path_str).name
                    for search_path in (project_root / "data" / "country_packs").rglob(filename):
                        fixed_paths.append(search_path)
                        break  # Take first match
                    
                    for fp in fixed_paths:
                        if fp.exists():
                            ref_path = fp
                            logger.info(f"[RAG] Fixed reference path: {ref_path}")
                            break
                
                if ref_path.exists():
                    logger.info(f"[RAG] ✓ Retrieved reference: {ref_path.name} (similarity: {similarity:.2%})")
                    # Add similarity to metadata for history
                    ref_metadata["similarity"] = similarity
                    return ref_path, ref_metadata
                else:
                    logger.warning(f"[RAG] ✗ Reference image not found after all fixes: {ref_path}")
                    logger.warning(f"[RAG]   Original path was: {ref_path_str}")
                    return None, None
            else:
                logger.warning("[RAG] No reference images found from CLIP search")
                return None, None
                
        except Exception as e:
            logger.error(f"[RAG] Reference retrieval failed with exception: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None, None

    def generate_vlm_suggestions(
        self,
        image_path: Path,
        issues: List[Issue],
        country: str,
        naive_prompt: str = "",
        reference_image: Optional[Path] = None,
        reference_metadata: Optional[Dict] = None,
    ) -> List[ExpertSuggestion]:
        """
        Generate suggestions using VLM that can SEE the actual image.
        
        Args:
            image_path: Current image to analyze
            issues: Detected issues
            country: Target country for cultural context
            naive_prompt: Original user prompt (to keep focus on intended changes)
            reference_image: Optional reference image path
            reference_metadata: Optional reference metadata
            
        Returns:
            List of ExpertSuggestion from VLM
        """
        import torch
        
        suggestions = []
        
        for issue in issues:
            try:
                # Build prompt for VLM expert with cultural knowledge injection
                ref_context = ""
                if reference_metadata:
                    ref_desc = reference_metadata.get("description_enhanced") or reference_metadata.get("description", "")
                    if ref_desc:
                        ref_context = f"\nReference: {ref_desc[:200]}"
                
                # Get cultural knowledge injection for this issue's category
                cultural_suggestion_prompt = self.cultural_provider.get_suggestion_prompt_injection(issue.category)
                
                expert_prompt = f"""You are a {country} cultural expert. Look at this image and provide a specific fix.
{cultural_suggestion_prompt}

ORIGINAL USER REQUEST: {naive_prompt}
ISSUE DETECTED: {issue.description}
CULTURE: {country}{ref_context}

IMPORTANT: 
- RESPOND IN ENGLISH ONLY (use Korean terms like 갓 gat, 한복 hanbok for artifact names, but write sentences in English)
- Focus ONLY on fixing the specific issue above
- Use AUTHENTIC {country.upper()} terminology (e.g., 갓 gat, 한복 hanbok, NOT generic terms)
- Be SPECIFIC about colors, patterns, and visual details
- Do NOT change unrelated elements like background, pose, or composition

Provide a SPECIFIC, CONCISE fix instruction IN ENGLISH (1-2 sentences) using proper {country} cultural terms:

Your fix instruction:"""

                # Prepare messages for VLM
                messages = [
                    {"role": "system", "content": f"You are a {country} cultural expert providing image editing guidance. Always respond in English."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": expert_prompt},
                            {"type": "image", "image": str(image_path)},
                        ],
                    },
                ]

                # Process with VLM
                text_prompt = self.vlm_evaluator.processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
                
                from PIL import Image as PILImage
                img = PILImage.open(image_path).convert("RGB")
                
                inputs = self.vlm_evaluator.processor(
                    text=text_prompt,
                    images=img,
                    return_tensors="pt",
                    padding=True,
                ).to(self.vlm_evaluator.device)

                with torch.inference_mode():
                    outputs = self.vlm_evaluator.model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                    )

                suggestion_text = self.vlm_evaluator.processor.batch_decode(
                    outputs[:, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )[0].strip()
                
                # Clean up suggestion
                suggestion_text = suggestion_text.split('\n')[0].strip()  # Take first line
                if len(suggestion_text) < 10:
                    suggestion_text = f"Improve {issue.category} to be culturally accurate for {country}."
                
                suggestions.append(ExpertSuggestion(
                    agent_role=f"{country.title()} Cultural Expert (VLM)",
                    issue=issue,
                    suggestion=suggestion_text,
                    reference_context=ref_context[:200] if ref_context else "",
                ))
                logger.info(f"[VLM Expert] Suggestion: {suggestion_text[:60]}...")
                
            except Exception as e:
                logger.error(f"VLM suggestion failed for issue: {e}")
                suggestions.append(ExpertSuggestion(
                    agent_role=f"{country.title()} Cultural Expert (VLM)",
                    issue=issue,
                    suggestion=f"Improve {issue.category} cultural authenticity.",
                    reference_context="",
                ))
        
        return suggestions

    def run(
        self,
        image_path: Path,
        naive_prompt: str,
        country: str,
        max_iterations: int = 3,
        target_score: int = 8,
    ) -> Tuple[Path, List[PipelineHistory], int]:
        """
        Run the Dynamic Multi-Agent Editing Pipeline (v2).
        
        This research-quality pipeline:
        1. VLM detects cultural issues
        2. VLM dynamically assigns expert agent perspectives
        3. VLM experts generate suggestions (with image + KB)
        4. Multi-agent discussion refines suggestions
        5. LLM synthesizes final prompt
        6. Image editor uses ONLY text prompt (no reference images)
        
        Features:
        - Tracks addressed issues to avoid repetition
        - Detects score drops and rolls back to best image
        - Prevents duplicate prompts
        
        Returns:
            (final_image_path, history, initial_score)
        """
        current_image = Path(image_path)
        current_prompt = naive_prompt
        history: List[PipelineHistory] = []
        history_entries: List[Dict] = []
        initial_score: int = 0
        
        # NEW: Track state for smart iteration
        addressed_issues: List[str] = []  # Issue descriptions already addressed
        previous_prompts: List[str] = []  # Prompts already used
        previous_score: int = 0
        best_image: Path = current_image
        best_score: int = 0
        
        # Update cultural provider for this run
        self.cultural_provider = CulturalKnowledgeProvider(country=country)
        self.vlm_evaluator.cultural_provider = self.cultural_provider
        self.llm_agent_system.cultural_provider = self.cultural_provider

        for iteration in range(1, max_iterations + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"ITERATION {iteration}/{max_iterations} (Dynamic Multi-Agent)")
            logger.info(f"{'='*60}")
            
            perspectives: List[AgentPerspective] = []
            discussion_result: Optional[DiscussionResult] = None

            # ===============================
            # PHASE 1: VLM Issue Detection
            # ===============================
            logger.info("Phase 1: VLM evaluating image for cultural issues...")
            try:
                overall_score, issues = self.vlm_evaluator.evaluate(
                    current_image, current_prompt, country
                )
                logger.info(f"Overall Score: {overall_score}/10, Issues: {len(issues)}")
                
                if iteration == 1:
                    initial_score = overall_score
                    previous_score = overall_score
                    best_score = overall_score
                    best_image = current_image
                    logger.info(f"Initial Score recorded: {initial_score}/10")
                else:
                    # NEW: Check for score degradation
                    if overall_score < previous_score - 1:  # Allow 1 point tolerance
                        logger.warning(f"⚠️ SCORE DROPPED: {previous_score} → {overall_score}")
                        logger.warning(f"Rolling back to best image (score {best_score})")
                        current_image = best_image
                        # Don't break, but use best image for next iteration
                    
                    # Track best result
                    if overall_score > best_score:
                        best_score = overall_score
                        best_image = current_image
                        logger.info(f"🏆 New best score: {best_score}/10")
                    
                    previous_score = overall_score
                    
            except Exception as e:
                logger.error(f"VLM evaluation failed: {e}")
                overall_score = 5
                issues = [Issue("Evaluation failed", 5, "error")]
                if iteration == 1:
                    initial_score = overall_score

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
                self.vlm_evaluator.unload()
                break

            if not issues:
                logger.info("No issues found. Stopping.")
                self.vlm_evaluator.unload()
                break

            # ===============================
            # NEW: Filter out already-addressed issues
            # ===============================
            if addressed_issues:
                original_count = len(issues)
                issues = [
                    issue for issue in issues
                    if not any(
                        self._is_similar_issue(issue.description, addr)
                        for addr in addressed_issues
                    )
                ]
                if len(issues) < original_count:
                    logger.info(f"Filtered {original_count - len(issues)} already-addressed issues, {len(issues)} remaining")
                
                if not issues:
                    logger.info("All detected issues have been addressed. Stopping.")
                    self.vlm_evaluator.unload()
                    break

            # ===============================
            # PHASE 2: Dynamic Agent Assignment
            # ===============================
            logger.info("Phase 2: VLM assigning expert agent perspectives...")
            try:
                perspectives = self.vlm_evaluator.assign_agent_perspectives(
                    image_path=current_image,
                    issues=issues,
                    prompt=current_prompt,
                    country=country,
                )
                logger.info(f"Assigned {len(perspectives)} perspectives: {[p.role_name for p in perspectives]}")
            except Exception as e:
                logger.error(f"Agent assignment failed: {e}")
                perspectives = []

            # ===============================
            # PHASE 3: VLM Expert Suggestions (with image + KB)
            # ===============================
            logger.info("Phase 3: VLM experts generating suggestions...")
            try:
                suggestions = self.generate_vlm_suggestions(
                    image_path=current_image,
                    issues=issues,
                    country=country,
                    naive_prompt=current_prompt,
                    reference_image=None,  # No reference image
                    reference_metadata=None,
                )
                
                # Link suggestions to perspectives if available
                for i, sugg in enumerate(suggestions):
                    if i < len(perspectives):
                        sugg.perspective = perspectives[i]
                        
                logger.info(f"Generated {len(suggestions)} VLM suggestions.")
            except Exception as e:
                logger.error(f"VLM suggestion generation failed: {e}")
                suggestions = [
                    ExpertSuggestion(
                        agent_role=f"{country.title()} Expert",
                        issue=issue,
                        suggestion=f"Improve {issue.category} cultural authenticity.",
                        reference_context="",
                    )
                    for issue in issues
                ]
            finally:
                self.vlm_evaluator.unload()

            # ===============================
            # PHASE 4: Multi-Agent Discussion
            # ===============================
            logger.info("Phase 4: Multi-agent discussion...")
            try:
                if perspectives and len(suggestions) > 0:
                    discussion_result = self.llm_agent_system.multi_agent_discussion(
                        suggestions=suggestions,
                        perspectives=perspectives,
                        issues=issues,
                        country=country,
                        max_rounds=2,
                    )
                    suggestions = discussion_result.final_suggestions
                    logger.info(f"Discussion complete: {discussion_result.consensus_summary}")
                else:
                    logger.info("Skipping discussion (no perspectives or suggestions)")
                    discussion_result = None
            except Exception as e:
                logger.error(f"Multi-agent discussion failed: {e}")
                discussion_result = None

            # ===============================
            # PHASE 5: LLM Prompt Synthesis
            # ===============================
            logger.info("Phase 5: LLM synthesizing final prompt...")
            try:
                synthesized_prompt = self.llm_agent_system.synthesize_prompt(
                    naive_prompt=current_prompt,
                    suggestions=suggestions,
                    country=country,
                )
                logger.info(f"Synthesized: {synthesized_prompt[:80]}...")
            except Exception as e:
                logger.error(f"LLM synthesis failed: {e}")
                synthesized_prompt = suggestions[0].suggestion if suggestions else current_prompt
            finally:
                self.llm_agent_system.unload()

            # Save history with agent perspectives and discussion
            history_entry = {
                "iteration": iteration,
                "image_path": str(current_image),
                "overall_score": overall_score,
                "issues": [asdict(i) for i in issues],
                "suggestions": [
                    {
                        "agent_role": s.agent_role,
                        "issue": asdict(s.issue),
                        "suggestion": s.suggestion,
                        "reference_context": s.reference_context,
                        "perspective": asdict(s.perspective) if s.perspective else None,
                    }
                    for s in suggestions
                ],
                "synthesized_prompt": synthesized_prompt,
                "agent_perspectives": [asdict(p) for p in perspectives] if perspectives else [],
                "discussion_turns": [asdict(t) for t in discussion_result.turns] if discussion_result else [],
                "discussion_consensus": discussion_result.consensus_level if discussion_result else None,
                "discussion_summary": discussion_result.consensus_summary if discussion_result else None,
            }
            history_entries.append(history_entry)
            
            history.append(PipelineHistory(
                iteration=iteration,
                image_path=str(current_image),
                overall_score=overall_score,
                issues=[asdict(i) for i in issues],
                suggestions=[asdict(s) for s in suggestions],
                synthesized_prompt=synthesized_prompt,
                agent_perspectives=[asdict(p) for p in perspectives] if perspectives else None,
                discussion_turns=[asdict(t) for t in discussion_result.turns] if discussion_result else None,
            ))

            # ===============================
            # PHASE 6: Image Editing (NO Reference Image)
            # ===============================
            logger.info("Phase 6: Image editing (text prompt only, no reference)...")
            output_filename = f"edited_iter_{iteration}.jpg"
            output_path = self.output_dir / output_filename

            try:
                # Edit WITHOUT reference image - only use synthesized prompt
                edited_image = self.image_editor.edit(
                    image_path=current_image,
                    instruction=synthesized_prompt,
                    # reference_image removed
                    # reference_metadata removed
                    strength=0.75,
                )
                edited_image.save(output_path)
                logger.info(f"Saved: {output_path} (text prompt only)")

                current_image = output_path
                current_prompt = synthesized_prompt
                
                # NEW: Track addressed issues and prompts
                for issue in issues:
                    addressed_issues.append(issue.description)
                previous_prompts.append(synthesized_prompt)
                logger.info(f"Tracked {len(addressed_issues)} addressed issues for next iteration")

            except Exception as e:
                logger.error(f"Image editing failed: {e}")
                break
            finally:
                self.image_editor.unload()

        # Save history with full details
        history_path = self.output_dir / "history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            import json
            json.dump(history_entries, f, indent=2, ensure_ascii=False)

        logger.info(f"\nPipeline complete. Final image: {best_image}")
        logger.info(f"Initial score: {initial_score}, Best score: {best_score}, Final: {history[-1].overall_score if history else initial_score}")
        
        # Return best image (not necessarily last)
        return best_image, history, initial_score
    
    def _is_similar_issue(self, issue1: str, issue2: str, threshold: float = 0.5) -> bool:
        """
        Check if two issue descriptions are similar enough to be considered the same.
        Uses simple word overlap ratio.
        """
        # Normalize and tokenize
        words1 = set(issue1.lower().split())
        words2 = set(issue2.lower().split())
        
        # Remove common stopwords
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'with', 'and', 'or', 'to', 'of', 'in', 'on', 'for'}
        words1 -= stopwords
        words2 -= stopwords
        
        if not words1 or not words2:
            return False
        
        # Calculate Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        similarity = intersection / union if union > 0 else 0
        
        return similarity >= threshold
    
    def _is_duplicate_prompt(self, prompt: str, previous_prompts: List[str], threshold: float = 0.6) -> bool:
        """
        Check if a prompt is too similar to previously used prompts.
        """
        for prev in previous_prompts:
            if self._is_similar_issue(prompt, prev, threshold):
                return True
        return False


def create_rag_enhanced_pipeline(
    country: str = "korea",
    output_dir: Optional[Path] = None,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    llm_model: str = "openai/gpt-oss-20b",
    device: str = "cuda",
) -> RAGEnhancedPipeline:
    """
    Factory function to create RAGEnhancedPipeline.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    
    if output_dir is None:
        output_dir = project_root / "outputs" / "multi_agent_rag"
    
    clip_index_dir = project_root / "data" / "clip_index" / country

    return RAGEnhancedPipeline(
        vlm_model=vlm_model,
        llm_model=llm_model,
        output_dir=output_dir,
        device=device,
        clip_index_dir=clip_index_dir,
    )
