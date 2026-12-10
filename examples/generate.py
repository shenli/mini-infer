from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


def main():
    engine = Engine(
        EngineConfig(device="cpu")
    )

    prompt = "The capital of France is"

    output = engine.generate(
        prompt,
        SamplingParams(
            temperature=0,
            max_new_tokens=32,
        ),
    )

    print("Prompt:", prompt)
    print("Output:", output)


if __name__ == "__main__":
    main()