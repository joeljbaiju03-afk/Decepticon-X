
"""
Decepticon-X | Module 01
First Vision-Language Model experiment.
"""

from pathlib import Path

from models.vlm_loader import DecepticonVLM


def main():
    # Locate the project directory
    project_root = Path(__file__).resolve().parent.parent

    # Test image location
    image_path = project_root / "examples" / "test_image.jpg"

    # Input prompt
    prompt = "What is the man doing?"

    # Load the vision-language model
    model = DecepticonVLM(max_new_tokens=128)

    try:
        print("\n[Decepticon-X] Running inference...")

        # Run image + text inference
        response = model.infer(
            image=image_path,
            prompt=prompt,
        )

        # Display result
        print("\n" + "=" * 60)
        print("DECEPTICON-X | INFERENCE RESULT")
        print("=" * 60)
        print(f"Prompt: {prompt}")
        print(f"Response: {response}")
        print("=" * 60)

    finally:
        model.unload()


if __name__ == "__main__":
    main()
