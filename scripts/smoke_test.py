import argparse
import asyncio
import os
import time

from car.bench.whowhen import LogStep, WhoWhenInstance
from car.bench.surrogate import LLMWorldModel, ollama_chat
from car.bench.attribute_log import attribute_log

from run_experiment import load_config


async def smoke_test(model_key: str) -> None:

    config = load_config()
    model = config["models"][model_key]["tag"]

    os.environ["OPENAI_BASE_URL"] = config["ollama_url"] + "/v1"
    os.environ["OPENAI_API_KEY"] = "ollama"

    instance = WhoWhenInstance(
        instance_id="synthetic/smoke",
        subset="Algorithm-Generated",
        question="What is six multiplied by seven?",
        ground_truth="42",
        mistake_agent="Verifier",
        mistake_step=2,
        history=[
            LogStep(
                index=0,
                agent="Calculator",
                content="I will calculate 6 * 7.",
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

    world = LLMWorldModel(
        ollama_chat(
            model,
            temperature=0.9,
            max_tokens=250,
        ),
        judge_chat=ollama_chat(
            model,
            temperature=0.0,
            max_tokens=80,
        ),
    )

    print("===== REAL MODEL SMOKE TEST =====")
    print("Model:", model)

    started = time.perf_counter()

    # 1. Agent surrogate
    agent_message = await world.next_message(
        instance,
        instance.history[:2],
        "Verifier",
    )

    print("\nAGENT RESPONSE:")
    print(agent_message)

    # 2. Environment simulator
    env_message = await world.env_message(
        instance,
        instance.history[:1],
        "Computer_terminal",
    )

    print("\nENVIRONMENT RESPONSE:")
    print(env_message)

    # 3. Outcome judge: known incorrect answer
    factual_fails = await world.still_fails(
        instance,
        instance.history,
    )

    print("\nFactual failure detected:", factual_fails)

    # 4. Outcome judge: known correct answer
    rescued_history = [
        *instance.history[:2],
        LogStep(
            index=2,
            agent="Verifier",
            content="The final answer is 42.",
            is_env=False,
        ),
    ]

    rescued_fails = await world.still_fails(
        instance,
        rescued_history,
    )

    print("Correct answer marked as failure:", rescued_fails)

    # 5. Complete CAR attribution
    result = await attribute_log(
        instance,
        world,
        k_max=4,
        chunk=4,
        horizon=5,
        max_concurrency=4,
    )

    print("\nATTRIBUTION RESULT:")
    print(result.model_dump_json(indent=2))

    elapsed = time.perf_counter() - started

    print(f"\nSmoke-test runtime: {elapsed:.2f} seconds")

    if not agent_message or not env_message:
        raise RuntimeError("Empty surrogate response")

    print("\n===== TECHNICAL SMOKE TEST COMPLETE =====")

    if not factual_fails or rescued_fails:
        print("WARNING: Outcome judge sanity check failed.")
    else:
        print("Outcome judge sanity checks passed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["gemma", "llama"],
    )

    args = parser.parse_args()

    asyncio.run(smoke_test(args.model))