from app.analysis.person_detector import describe_ort_providers


def test_cuda_provider_is_reported_without_warning():
    lines = describe_ort_providers(["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda")
    assert "CUDAExecutionProvider" in lines[0]
    assert not any("CẢNH BÁO" in s for s in lines)


def test_warns_when_cuda_requested_but_onnxruntime_falls_back_to_cpu():
    lines = describe_ort_providers(["CPUExecutionProvider"], "cuda")
    assert any("CẢNH BÁO" in s and "CPU" in s and "onnxruntime-gpu" in s for s in lines)
