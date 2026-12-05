"""
Quickstart example for Astra.

This demonstrates the basic workflow:
1. Start the Astra API server
2. Capture some inferences
3. Create a test suite
4. Run a regression evaluation
"""

import asyncio
import time

from astra import AstraClient
from astra.evaluator.runner import RegressionRunner
from astra.models import InferenceProvider, TestCase, TestSuite


async def main():
    print("=" * 60)
    print("Astra Quickstart Example")
    print("=" * 60)

    client = AstraClient(
        project_id="quickstart-demo",
        api_url="http://localhost:8000",
        environment="development",
    )

    print("\n1. Capturing baseline inferences...")
    baseline_prompts = [
        "What is machine learning?",
        "Explain neural networks.",
        "What is deep learning?",
    ]

    baseline_responses = [
        "Machine learning is a subset of AI that enables systems to learn from data.",
        "Neural networks are computing systems inspired by biological neural networks.",
        "Deep learning uses multi-layer neural networks to learn hierarchical representations.",
    ]

    for prompt, response in zip(baseline_prompts, baseline_responses):
        client.capture(
            provider=InferenceProvider.OPENAI,
            model="gpt-4-baseline",
            prompt=prompt,
            response=response,
            latency_ms=250.0,
        )
        print(f"  ✓ Captured: '{prompt[:40]}...'")

    print("\n2. Capturing candidate inferences (with intentional degradation)...")

    candidate_responses = [
        "ML is AI subset.",
        "Neural nets compute.",
        "DL = many layers.",
    ]

    for prompt, response in zip(baseline_prompts, candidate_responses):
        client.capture(
            provider=InferenceProvider.OPENAI,
            model="gpt-3.5-candidate",
            prompt=prompt,
            response=response,
            latency_ms=180.0,
        )
        print(f"  ✓ Captured: '{prompt[:40]}...'")

    print("\n3. Running regression evaluation...")
    print("   This will take 10-20 seconds...\n")

    runner = RegressionRunner(
        judge_model="qwen2.5:0.5b",
        judge_provider=InferenceProvider.OLLAMA,
    )

    report = None
    async for progress in runner.run_evaluation(
        project_id="quickstart-demo",
        suite_id="quickstart-suite",
        baseline_model="gpt-4-baseline",
        candidate_model="gpt-3.5-candidate",
        baseline_prompts=baseline_prompts,
        baseline_responses=baseline_responses,
        candidate_prompts=baseline_prompts,
        candidate_responses=candidate_responses,
    ):
        if hasattr(progress, "status") and progress.status == "running":
            print(
                f"   Progress: {progress.completed_cases}/{progress.total_cases} - {progress.current_check}"
            )
        elif hasattr(progress, "overall_passed"):
            report = progress

    print("\n" + "=" * 60)
    print("REGRESSION REPORT")
    print("=" * 60)

    if report:
        print(f"\nOverall Result: {'✓ PASSED' if report.overall_passed else '✗ FAILED'}")
        print(f"Summary: {report.summary}\n")

        print("Detailed Checks:")
        for check in report.checks:
            status = "✓" if check.passed else "✗"
            print(f"  {status} {check.check_type.value}: {check.message}")

        print(f"\n{len(report.checks)} checks completed")

        if not report.overall_passed:
            print("\n⚠️  Regression detected! Review the failed checks above.")
        else:
            print("\n✓ No regression detected. Safe to deploy!")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    print("\nMake sure the Astra API server is running:")
    print("  $ python -m astra.cli serve\n")
    print("And Ollama with qwen2.5:0.5b is available:")
    print("  $ ollama pull qwen2.5:0.5b\n")

    input("Press Enter to continue...")

    asyncio.run(main())
