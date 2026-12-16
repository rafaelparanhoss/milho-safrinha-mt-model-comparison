from dataclasses import dataclass

def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def metrics(self) -> dict[str, float | int]:
        valid = self.tp + self.fp + self.tn + self.fn
        precision = safe_div(self.tp, self.tp + self.fp)
        recall = safe_div(self.tp, self.tp + self.fn)
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": safe_div(self.tp, self.tp + self.fp + self.fn),
            "accuracy": safe_div(self.tp + self.tn, valid),
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "valid_pixels": valid,
            "true_positive_pixels": self.tp + self.fn,
            "predicted_positive_pixels": self.tp + self.fp,
        }
