"""Fire and smoke detection: colour+flicker today, a trained YOLO model when you have one.

    from fire.onnx_detector import build_detector
    from fire.confirm import Confirmer
    from fire.pipeline import FirePipeline

    FirePipeline(0, build_detector("auto"), Confirmer()).run()
"""
