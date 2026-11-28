import json
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from car.bench.whowhen import LogStep, WhoWhenInstance

import run_experiment as study


class IntegrationTest(unittest.TestCase):

    def test_pipeline_and_resume(self):

        # Synthetic failure, outside the evaluation sample.
        instance = WhoWhenInstance(
            instance_id="synthetic/1",
            subset="Algorithm-Generated",
            question="What is six multiplied by seven?",
            ground_truth="42",
            mistake_agent="Verifier",
            mistake_step=2,
            history=[
                LogStep(
                    index=0,
                    agent="Calculator",
                    content="Let me calculate the answer.",
                    is_env=False,
                ),
                LogStep(
                    index=1,
                    agent="Computer_terminal",
                    content="Output: 41",
                    is_env=True,
                ),
                LogStep(
                    index=2,
                    agent="Verifier",
                    content="The final answer is 41.",
                    is_env=False,
                ),
            ],
        )

        runner = study.load_upstream_runner()

        calls = {
            "surrogate": 0,
            "judge": 0,
        }

        def fake_chat(model, *, temperature=0.9, max_tokens=700):

            async def chat(system, user):

                if temperature == 0.0:
                    calls["judge"] += 1

                    if "RESCUED_42" in user:
                        return "42"

                    return "41"

                calls["surrogate"] += 1

                if "Your next message as Verifier:" in user:
                    return "RESCUED_42: Final answer is 42."

                return "Simulated intermediate message."

            return chat

        metadata = {
            "model_digest": "synthetic-test-only",
        }

        with tempfile.TemporaryDirectory() as directory:

            output_dir = Path(directory)

            with (
                patch.object(
                    study,
                    "OUTPUT_DIR",
                    output_dir,
                ),
                patch.object(
                    study,
                    "load_trajectories",
                    return_value=[instance],
                ),
                patch.object(
                    study,
                    "load_upstream_runner",
                    return_value=runner,
                ),
                patch.object(
                    study,
                    "get_run_metadata",
                    return_value=metadata,
                ),
                patch.object(
                    runner,
                    "ollama_chat",
                    side_effect=fake_chat,
                ),
                patch.object(
                    sys,
                    "argv",
                    ["run_experiment.py", "--model", "gemma"],
                ),
            ):

                study.main()

                result_path = output_dir / "gemma" / "results.jsonl"

                self.assertTrue(result_path.exists())

                rows = [
                    json.loads(line)
                    for line in result_path.read_text().splitlines()
                    if line.strip()
                ]

                self.assertEqual(len(rows), 1)

                row = rows[0]

                self.assertNotIn("error", row)
                self.assertEqual(row["instance_id"], "synthetic/1")
                self.assertEqual(row["predicted_step"], 2)
                self.assertEqual(row["predicted_agent"], "Verifier")
                self.assertTrue(row["factual_still_fails"])
                self.assertTrue(row["confident"])
                self.assertEqual(len(row["per_step"]), 3)

                self.assertGreater(calls["surrogate"], 0)
                self.assertGreater(calls["judge"], 0)

                print("\nPrediction and serialization: OK")

                # Running again should resume, not repeat.
                previous_calls = calls.copy()
                previous_results = result_path.read_bytes()

                study.main()

                self.assertEqual(calls, previous_calls)
                self.assertEqual(result_path.read_bytes(), previous_results)

                print("Resume behavior: OK")

                # Reject incompatible run metadata.
                with self.assertRaises(RuntimeError):

                    study.prepare_output(
                        "gemma",
                        {"model_digest": "different-model"},
                    )

                print("Metadata protection: OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)