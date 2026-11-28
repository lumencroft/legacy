import cv2
import numpy as np
import openvino.runtime as ov

OPENVINO_MODEL_XML_PATH = "depth.xml" 
MODEL_INPUT_SHAPE = (518, 518)
PREPROCESS_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
PREPROCESS_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class DepthEstimator:
    def __init__(self, model_xml_path):
        core = ov.Core()
        model = core.read_model(model=model_xml_path)
        self.compiled_model = core.compile_model(model=model, device_name="AUTO")
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)

    def run_inference(self, image_bgr):
        tensor = self._preprocess_image(image_bgr)
        results = self.compiled_model([tensor])
        depth_map = results[self.output_layer]
        return np.squeeze(depth_map)

    def _preprocess_image(self, image_bgr):
        resized = cv2.resize(image_bgr, (MODEL_INPUT_SHAPE[1], MODEL_INPUT_SHAPE[0]))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = (rgb.astype(np.float32) / 255.0 - PREPROCESS_MEAN) / PREPROCESS_STD
        tensor = np.expand_dims(normalized.transpose(2, 0, 1), 0)
        return tensor