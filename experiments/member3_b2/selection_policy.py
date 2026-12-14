"""Shared validation-based selection helpers for Member 3 B2 experiments."""


SELECTION_POLICY = (
    "Highest validation accuracy; lowest validation loss breaks ties"
)


def select_best_epoch(history: dict[str, list[float]]) -> dict[str, float | int]:
    """Select the epoch with highest validation accuracy, then lowest loss."""

    accuracies = history.get("val_accuracy")
    losses = history.get("val_loss")

    if not isinstance(accuracies, list) or not isinstance(losses, list):
        raise ValueError("History must contain validation accuracy and loss lists.")

    if not accuracies or len(accuracies) != len(losses):
        raise ValueError("Validation accuracy and loss must have equal non-zero lengths.")

    best_index = 0
    for index in range(1, len(accuracies)):
        if accuracies[index] > accuracies[best_index]:
            best_index = index
        elif (
            accuracies[index] == accuracies[best_index]
            and losses[index] < losses[best_index]
        ):
            best_index = index

    return {
        "best_validation_epoch": best_index + 1,
        "best_validation_accuracy": float(accuracies[best_index]),
        "best_validation_loss": float(losses[best_index]),
    }


def select_best_configuration(
    configurations: list[dict],
    accuracy_key: str = "best_validation_accuracy",
    loss_key: str = "best_validation_loss",
) -> dict:
    """Select the configuration by accuracy, then by validation loss."""

    if not configurations:
        raise ValueError("At least one configuration is required.")

    best = configurations[0]
    for candidate in configurations[1:]:
        candidate_accuracy = float(candidate[accuracy_key])
        best_accuracy = float(best[accuracy_key])

        if candidate_accuracy > best_accuracy:
            best = candidate
        elif candidate_accuracy == best_accuracy:
            if float(candidate[loss_key]) < float(best[loss_key]):
                best = candidate

    return best
