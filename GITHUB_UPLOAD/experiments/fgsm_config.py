
"""
DECEPTICON-X | MODULE 02
FGSM Evaluation Configuration

Defines reproducible evaluation settings.
Does not generate adversarial perturbations.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FGSMConfig:

    epsilon_values: tuple[float, ...] = (
        1 / 255,
        2 / 255,
        4 / 255,
        8 / 255,
    )

    random_seed: int = 42

    image_min: float = 0.0
    image_max: float = 1.0

    questions: tuple[str, ...] = (
        "What is the main subject of this image?",
        "What is happening in this image?",
        "What objects are visible in this image?",
    )

    def validate(self):

        if not self.epsilon_values:
            raise ValueError("At least one epsilon value is required.")

        if any(e <= 0 or e > 1 for e in self.epsilon_values):
            raise ValueError("Epsilon values must be in (0, 1].")

        if self.image_min >= self.image_max:
            raise ValueError("Invalid image range.")

        if not self.questions:
            raise ValueError("At least one evaluation question is required.")


if __name__ == "__main__":

    config = FGSMConfig()
    config.validate()

    print("DECEPTICON-X | FGSM CONFIGURATION")
    print("Configuration valid:", True)
    print("Epsilon values:", config.epsilon_values)
    print("Random seed:", config.random_seed)
    print("Questions:", len(config.questions))

