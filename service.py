import numpy as np
import bentoml
import bentoml.sklearn

@bentoml.service(name="iris_classifier")
class IrisService:

    def __init__(self):
        self.model = bentoml.sklearn.load_model("iris_clf:latest")

    @bentoml.api
    def classify(self, input_series: list[list[float]]) -> list:
        return self.model.predict(np.array(input_series)).tolist()