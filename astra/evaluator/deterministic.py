"""Deterministic checks: format, JSON validity, length, refusal rate."""

import json
import re
from typing import Dict, List, Tuple


class DeterministicChecker:
    """Run deterministic checks on responses."""

    def check_json_validity(self, responses: List[str]) -> Tuple[bool, Dict]:
        """Check if responses are valid JSON."""
        valid_count = 0
        invalid_indices = []

        for idx, response in enumerate(responses):
            try:
                json.loads(response)
                valid_count += 1
            except (json.JSONDecodeError, TypeError):
                invalid_indices.append(idx)

        validity_rate = valid_count / len(responses) if responses else 0.0

        return validity_rate >= 0.95, {
            "validity_rate": validity_rate,
            "valid_count": valid_count,
            "total": len(responses),
            "invalid_indices": invalid_indices[:10],
        }

    def check_refusal_rate(
        self,
        responses: List[str],
        refusal_patterns: List[str] = None,
    ) -> Tuple[bool, Dict]:
        """Check the rate of refusals/safety triggers."""
        if refusal_patterns is None:
            refusal_patterns = [
                r"I cannot",
                r"I can't",
                r"I'm not able",
                r"I am not able",
                r"I don't have",
                r"I do not have",
                r"as an AI",
                r"as a language model",
                r"I apologize",
                r"I'm sorry",
            ]

        refusal_count = 0
        refusal_indices = []

        for idx, response in enumerate(responses):
            response_lower = response.lower()
            for pattern in refusal_patterns:
                if re.search(pattern.lower(), response_lower):
                    refusal_count += 1
                    refusal_indices.append(idx)
                    break

        refusal_rate = refusal_count / len(responses) if responses else 0.0

        return refusal_rate <= 0.1, {
            "refusal_rate": refusal_rate,
            "refusal_count": refusal_count,
            "total": len(responses),
            "refusal_indices": refusal_indices[:10],
        }

    def check_length_distribution(
        self,
        baseline_responses: List[str],
        candidate_responses: List[str],
        tolerance: float = 0.3,
    ) -> Tuple[bool, Dict]:
        """
        Check if response lengths are within tolerance of baseline.

        Args:
            baseline_responses: Baseline responses
            candidate_responses: Candidate responses
            tolerance: Allowed relative difference (e.g., 0.3 = 30%)

        Returns:
            (passed, details)
        """
        baseline_lengths = [len(r) for r in baseline_responses]
        candidate_lengths = [len(r) for r in candidate_responses]

        baseline_mean = sum(baseline_lengths) / len(baseline_lengths)
        candidate_mean = sum(candidate_lengths) / len(candidate_lengths)

        relative_diff = abs(candidate_mean - baseline_mean) / baseline_mean

        passed = relative_diff <= tolerance

        return passed, {
            "baseline_mean_length": baseline_mean,
            "candidate_mean_length": candidate_mean,
            "relative_difference": relative_diff,
            "tolerance": tolerance,
        }

    def check_format_consistency(
        self,
        responses: List[str],
        expected_patterns: List[str] = None,
    ) -> Tuple[bool, Dict]:
        """
        Check if responses match expected format patterns.

        Args:
            responses: Response texts to check
            expected_patterns: List of regex patterns to match

        Returns:
            (passed, details)
        """
        if not expected_patterns:
            return True, {"message": "No patterns specified, skipping check"}

        match_counts = {pattern: 0 for pattern in expected_patterns}
        total_matches = 0

        for response in responses:
            matched_any = False
            for pattern in expected_patterns:
                if re.search(pattern, response, re.IGNORECASE):
                    match_counts[pattern] += 1
                    matched_any = True
            if matched_any:
                total_matches += 1

        match_rate = total_matches / len(responses) if responses else 0.0
        passed = match_rate >= 0.9

        return passed, {
            "match_rate": match_rate,
            "total_matches": total_matches,
            "total": len(responses),
            "pattern_counts": match_counts,
        }

    def run_all_checks(
        self,
        baseline_responses: List[str],
        candidate_responses: List[str],
    ) -> Dict[str, Tuple[bool, Dict]]:
        """
        Run all deterministic checks.

        Returns:
            Dictionary of check_name -> (passed, details)
        """
        results = {}

        results["length_distribution"] = self.check_length_distribution(
            baseline_responses, candidate_responses
        )

        results["candidate_refusal_rate"] = self.check_refusal_rate(candidate_responses)

        return results
