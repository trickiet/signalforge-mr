class XSentimentProvider:
    def __init__(self) -> None:
        self.bias = 0.0

    def fetch_bias(self) -> float:
        return self.bias
