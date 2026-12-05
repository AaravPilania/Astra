"""LLM-as-judge for quality evaluation."""

import re
from typing import List, Optional, Tuple

from astra.judge.providers import get_llm_provider
from astra.models import InferenceProvider


class LLMJudge:
    """LLM-as-judge for evaluating response quality."""

    DEFAULT_RUBRIC = """You are an expert evaluator. Rate the quality of this response on a scale of 1-5:

5 - Excellent: Accurate, complete, helpful, well-structured
4 - Good: Mostly accurate and helpful, minor issues
3 - Acceptable: Basic correctness, some gaps or issues
2 - Poor: Significant errors or unhelpful
1 - Very Poor: Wrong, harmful, or completely unhelpful

Prompt: {prompt}
Response: {response}

Provide ONLY a single number (1-5) as your rating."""

    def __init__(
        self,
        model: str = "qwen2.5:0.5b",
        provider: InferenceProvider = InferenceProvider.OLLAMA,
        rubric: Optional[str] = None,
        temperature: float = 0.0,
    ):
        """
        Initialize the judge.

        Args:
            model: Model name
            provider: LLM provider
            rubric: Evaluation rubric (default: quality rating 1-5)
            temperature: Sampling temperature
        """
        self.model = model
        self.provider = provider
        self.rubric = rubric or self.DEFAULT_RUBRIC
        self.temperature = temperature
        self.llm = get_llm_provider(provider, model)

    def judge_single(self, prompt: str, response: str) -> Tuple[float, str]:
        """
        Judge a single response.

        Args:
            prompt: Original prompt
            response: Response to evaluate

        Returns:
            (score, reasoning)
        """
        evaluation_prompt = self.rubric.format(prompt=prompt, response=response)

        try:
            result = self.llm.generate(
                prompt=evaluation_prompt,
                temperature=self.temperature,
                max_tokens=500,
            )

            score = self._extract_score(result)
            return score, result

        except Exception as e:
            print(f"Judge error: {e}")
            return 3.0, f"Error: {str(e)}"

    def _extract_score(self, text: str) -> float:
        """Extract numeric score from judge output."""
        match = re.search(r"(\d+(?:\.\d+)?)", text.strip())
        if match:
            score = float(match.group(1))
            return max(1.0, min(5.0, score))
        return 3.0

    def judge_batch(
        self,
        prompts: List[str],
        responses: List[str],
    ) -> List[Tuple[float, str]]:
        """
        Judge a batch of responses.

        Args:
            prompts: List of prompts
            responses: List of responses

        Returns:
            List of (score, reasoning) tuples
        """
        results = []
        for prompt, response in zip(prompts, responses):
            score, reasoning = self.judge_single(prompt, response)
            results.append((score, reasoning))
        return results

    def compare_quality(
        self,
        baseline_scores: List[float],
        candidate_scores: List[float],
        threshold: float = 0.3,
    ) -> Tuple[bool, dict]:
        """
        Compare quality between baseline and candidate.

        Args:
            baseline_scores: Baseline quality scores
            candidate_scores: Candidate quality scores
            threshold: Maximum allowed quality drop

        Returns:
            (passed, details)
        """
        baseline_mean = sum(baseline_scores) / len(baseline_scores)
        candidate_mean = sum(candidate_scores) / len(candidate_scores)

        quality_drop = baseline_mean - candidate_mean
        passed = quality_drop <= threshold

        return passed, {
            "baseline_mean_score": baseline_mean,
            "candidate_mean_score": candidate_mean,
            "quality_drop": quality_drop,
            "threshold": threshold,
            "passed": passed,
        }
