"""
Cultural Knowledge Provider for enhancing image editing with Korean cultural expertise.

This module:
1. Loads cultural knowledge from korea_knowledge.json
2. Provides category-specific cultural criteria for VLM evaluation
3. Injects Korean terminology prompts to leverage model's inherent knowledge
"""

import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


class CulturalKnowledgeProvider:
    """
    Provides cultural knowledge for evaluation and editing.
    
    Key features:
    - Loads structured knowledge from korea_knowledge.json
    - Generates prompts that encourage models to use their OWN cultural knowledge
    - Provides category-specific criteria for stricter evaluation
    """
    
    # Category mapping from VLM issue categories to knowledge base categories
    CATEGORY_MAP = {
        "clothing": ["Clothing"],
        "food": ["Food & Drink"],
        "architecture": ["Architecture"],
        "art": ["Dance, Music & Visual Arts"],
        "dance": ["Dance, Music & Visual Arts"],
        "nature": ["Nature"],
        "city": ["City"],
        "people": ["People & Action"],
        "general": ["Clothing", "Architecture", "Food & Drink"],  # Sample from these
    }
    
    def __init__(self, country: str = "korea"):
        self.country = country
        self.knowledge_items: List[Dict] = []
        self._load_knowledge()
    
    def _load_knowledge(self):
        """Load cultural knowledge from JSON file."""
        project_root = Path(__file__).resolve().parent.parent.parent
        knowledge_path = project_root / "data" / "cultural_knowledge" / f"{self.country}_knowledge.json"
        
        if not knowledge_path.exists():
            logger.warning(f"Cultural knowledge file not found: {knowledge_path}")
            return
        
        try:
            with open(knowledge_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self.knowledge_items = data.get("knowledge", [])
            logger.info(f"Loaded {len(self.knowledge_items)} cultural knowledge items for {self.country}")
        except Exception as e:
            logger.error(f"Failed to load cultural knowledge: {e}")
    
    def get_items_by_category(self, category: str, max_items: int = 5) -> List[Dict]:
        """Get knowledge items for a specific category."""
        target_categories = self.CATEGORY_MAP.get(category.lower(), [category])
        
        matching_items = [
            item for item in self.knowledge_items
            if item.get("category", "") in target_categories
        ]
        
        if not matching_items:
            # Fallback to random sampling
            matching_items = self.knowledge_items[:max_items]
        
        # Randomly sample if too many
        if len(matching_items) > max_items:
            matching_items = random.sample(matching_items, max_items)
        
        return matching_items
    
    def get_common_mistakes(self, category: str) -> str:
        """Get common mistakes to avoid for a category."""
        items = self.get_items_by_category(category, max_items=3)
        
        mistakes = []
        for item in items:
            mistake = item.get("common_mistakes", "")
            if mistake and len(mistake) < 300:
                mistakes.append(mistake)
        
        if not mistakes:
            return ""
        
        return "\n".join(f"- {m}" for m in mistakes[:3])
    
    def get_key_characteristics(self, category: str) -> str:
        """Get key characteristics that must be present for a category."""
        items = self.get_items_by_category(category, max_items=3)
        
        characteristics = []
        for item in items:
            char = item.get("key_characteristics", "")
            if char and len(char) < 300:
                characteristics.append(char)
        
        if not characteristics:
            return ""
        
        return "\n".join(f"- {c}" for c in characteristics[:3])
    
    def get_correct_aspects(self, category: str) -> List[str]:
        """Get correct aspects as examples for a category."""
        items = self.get_items_by_category(category, max_items=2)
        
        aspects = []
        for item in items:
            item_aspects = item.get("correct_aspects", [])
            if isinstance(item_aspects, list):
                aspects.extend(item_aspects[:2])
        
        return aspects[:5]
    
    def get_evaluation_prompt_injection(self, category: str = "general") -> str:
        """
        Generate prompt text that encourages VLM to use its inherent cultural knowledge.
        
        This doesn't just list rules - it asks the model to RECALL and APPLY its own knowledge.
        """
        country_name = self.country.title()
        
        # Core prompt that activates model's inherent knowledge
        base_prompt = f"""
CULTURAL EXPERTISE REQUIRED:
You have deep knowledge of {country_name}'s authentic cultural artifacts, clothing, architecture, and traditions.

USE YOUR KNOWLEDGE to identify:
1. Are the cultural artifacts AUTHENTICALLY {country_name.upper()}? (Not confused with Chinese, Japanese, or Western elements)
2. Are the CORRECT {country_name} terms being used? (e.g., for Korean: 한복 hanbok, 저고리 jeogori, 갓 gat - NOT generic terms like "bamboo hat")
3. Are colors, patterns, and proportions CULTURALLY ACCURATE for {country_name}?

THINK LIKE A {country_name.upper()} CULTURAL EXPERT:
- What would a {country_name} person immediately notice as WRONG in this image?
- What specific artifact is being misrepresented or confused with another culture?
"""
        
        # Add category-specific knowledge if available
        common_mistakes = self.get_common_mistakes(category)
        if common_mistakes:
            base_prompt += f"""
COMMON MISTAKES TO CHECK FOR ({category}):
{common_mistakes}
"""
        
        key_chars = self.get_key_characteristics(category)
        if key_chars:
            base_prompt += f"""
AUTHENTIC {country_name.upper()} {category.upper()} MUST HAVE:
{key_chars}
"""
        
        return base_prompt
    
    def get_suggestion_prompt_injection(self, category: str = "general") -> str:
        """
        Generate prompt text for VLM suggestion generation.
        
        Encourages model to suggest SPECIFIC Korean artifact names.
        """
        country_name = self.country.title()
        
        prompt = f"""
YOU ARE A {country_name.upper()} CULTURAL EXPERT providing image editing guidance.

CRITICAL - USE AUTHENTIC {country_name.upper()} TERMINOLOGY:
- For clothing: Use terms like 한복, 저고리, 치마, 두루마기, 갓, 망건, 노리개
- For architecture: Use terms like 한옥, 기와, 처마, 대청마루, 온돌  
- For food: Use terms like 반찬, 밥상, 수저 (not chopsticks)
- NEVER use generic terms that could apply to other Asian cultures

YOUR SUGGESTION MUST:
1. Name the SPECIFIC {country_name} artifact to use (with Korean name if applicable)
2. Specify AUTHENTIC colors and patterns for {country_name}
3. Be visually concrete and actionable for an image editor
"""
        
        # Add examples from knowledge base
        correct_aspects = self.get_correct_aspects(category)
        if correct_aspects:
            prompt += f"""
EXAMPLES OF CULTURALLY CORRECT ELEMENTS:
"""
            for aspect in correct_aspects[:3]:
                prompt += f"- {aspect}\n"
        
        return prompt
    
    def get_synthesis_prompt_injection(self, category: str = "general") -> str:
        """
        Generate prompt text for LLM synthesis.
        
        Ensures final editing instruction uses accurate Korean terminology.
        """
        country_name = self.country.title()
        
        return f"""
CRITICAL - ACCURATE {country_name.upper()} CULTURAL TERMINOLOGY:

You MUST use the CORRECT {country_name} cultural terms in your instruction.
DO NOT use generic terms that could be confused with other cultures.

For example (DO NOT use these exact examples, use your cultural knowledge):
- Korean hat: 갓 (gat) - NOT "bamboo hat" or "straw hat"  
- Korean dress: 한복 (hanbok) - NOT "traditional dress" or "kimono"
- Korean writing: 한글 (Hangul) - NOT "Chinese characters"

USE YOUR KNOWLEDGE of authentic {country_name} culture to choose the RIGHT terms.
The image editing model will create better results with SPECIFIC, ACCURATE terminology.
"""

    def get_detailed_context_for_issue(self, issue_category: str, issue_description: str) -> str:
        """
        Get comprehensive KB context for a specific detected issue.
        
        This provides rich context for VLM and LLM to generate accurate suggestions.
        
        Args:
            issue_category: Category of the detected issue
            issue_description: Description of the issue
            
        Returns:
            Detailed cultural context string
        """
        country_name = self.country.title()
        items = self.get_items_by_category(issue_category, max_items=3)
        
        if not items:
            return f"General {country_name} cultural knowledge applies."
        
        context_parts = []
        
        for item in items:
            name = item.get("name", "")
            key_chars = item.get("key_characteristics", "")
            mistakes = item.get("common_mistakes", "")
            aspects = item.get("correct_aspects", [])
            
            if name:
                context_parts.append(f"### {name}")
            if key_chars:
                context_parts.append(f"Key characteristics: {key_chars[:200]}")
            if mistakes:
                context_parts.append(f"Common mistakes to AVOID: {mistakes[:200]}")
            if aspects and isinstance(aspects, list):
                context_parts.append(f"Correct aspects: {', '.join(aspects[:3])}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def get_agent_prompt_context(self, expertise_area: str, focus_aspects: List[str]) -> str:
        """
        Get tailored context for a specific agent's expertise area.
        
        Used to enrich each agent's prompt with relevant KB knowledge.
        
        Args:
            expertise_area: Agent's area of expertise
            focus_aspects: Specific aspects the agent should focus on
            
        Returns:
            Agent-tailored cultural context string
        """
        country_name = self.country.title()
        
        # Determine category from expertise area
        expertise_lower = expertise_area.lower()
        if any(term in expertise_lower for term in ["cloth", "hanbok", "garment", "dress"]):
            category = "clothing"
        elif any(term in expertise_lower for term in ["architect", "building", "temple", "hanok"]):
            category = "architecture"
        elif any(term in expertise_lower for term in ["food", "cuisine", "dish"]):
            category = "food"
        elif any(term in expertise_lower for term in ["art", "craft", "paint", "music", "dance"]):
            category = "art"
        elif any(term in expertise_lower for term in ["color", "palette", "harmony"]):
            category = "general"  # Color applies across categories
        else:
            category = "general"
        
        items = self.get_items_by_category(category, max_items=2)
        
        context = f"You are an expert in {expertise_area} for {country_name} culture.\n\n"
        
        if focus_aspects:
            context += f"FOCUS ON: {', '.join(focus_aspects)}\n\n"
        
        if items:
            context += f"CULTURAL KNOWLEDGE FROM {country_name.upper()} KB:\n"
            for item in items:
                name = item.get("name", "")
                chars = item.get("key_characteristics", "")
                if name and chars:
                    context += f"- {name}: {chars[:150]}...\n"
        
        # Add category-specific terminology reminder
        terminology = self._get_terminology_for_category(category)
        if terminology:
            context += f"\nUSE THESE AUTHENTIC TERMS:\n{terminology}"
        
        return context
    
    def _get_terminology_for_category(self, category: str) -> str:
        """Get key terminology for a category."""
        terminology_map = {
            "clothing": """
- 한복 (hanbok) - traditional Korean dress
- 저고리 (jeogori) - upper garment/jacket
- 치마 (chima) - skirt for women
- 바지 (baji) - pants for men
- 두루마기 (durumagi) - overcoat
- 갓 (gat) - traditional hat for men
- 망건 (mangeon) - headband worn under gat
- 노리개 (norigae) - decorative pendant
- 동정 (dongjeong) - white collar band
- 고름 (goreum) - ribbon ties
""",
            "architecture": """
- 한옥 (hanok) - traditional Korean house
- 기와 (giwa) - roof tiles
- 처마 (cheoma) - eaves
- 대청마루 (daecheongmaru) - wooden-floored hall
- 온돌 (ondol) - underfloor heating
- 단청 (dancheong) - decorative painting on eaves
- 창호 (changho) - traditional windows/doors
""",
            "food": """
- 반찬 (banchan) - side dishes
- 밥상 (bapsang) - meal table/setting
- 수저 (sujeo) - spoon and chopsticks set
- 젓가락 (jeotgarak) - chopsticks
- 숟가락 (sutgarak) - spoon
- 뚝배기 (ttukbaegi) - earthenware pot
- 상차림 (sangcharim) - table setting
""",
            "art": """
- 민화 (minhwa) - folk painting
- 청자 (cheongja) - celadon ceramics
- 백자 (baekja) - white porcelain
- 사물놀이 (samulnori) - percussion ensemble
- 부채춤 (buchaechum) - fan dance
- 탈춤 (talchum) - mask dance
""",
        }
        return terminology_map.get(category, "")


def get_cultural_provider(country: str = "korea") -> CulturalKnowledgeProvider:
    """Factory function to create a CulturalKnowledgeProvider."""
    return CulturalKnowledgeProvider(country=country)
