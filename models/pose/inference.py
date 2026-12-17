import logging

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ViTPoseInference:
    def __init__(
        self,
        model_path: str,
        intra_threads: int = 4,
        inter_threads: int = 1,
    ):
        session_options = ort.SessionOptions()

        session_options.intra_op_num_threads = intra_threads
        session_options.inter_op_num_threads = inter_threads

        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        logger.debug(
            "Input: %s | Output: %s | Providers: %s",
            self.input_name,
            self.output_name,
            self.session.get_providers(),
        )

    def predict(
        self,
        input_tensor: np.ndarray,
    ) -> np.ndarray:

        outputs = self.session.run(
            [self.output_name],
            {
                self.input_name: input_tensor,
            },
        )

        return outputs[0]