import io

from onnx.reference import ReferenceEvaluator

from operator_test_context import *
from nn.Operators import ImageDecoder


def _encoded_png():
    import PIL.Image

    image = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[16, 32, 48], [64, 80, 96], [112, 128, 144]],
        ],
        dtype=np.uint8,
    )
    with io.BytesIO() as buffer:
        PIL.Image.fromarray(image, mode="RGB").save(buffer, format="PNG")
        return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def _uint8_tensor(data):
    data = np.asarray(data, dtype=np.uint8)
    return Tensor(*data.shape, dtype="uint8", data=data)


def _onnx_image_decoder_reference(encoded, pixel_format="RGB"):
    graph = helper.make_graph(
        [helper.make_node("ImageDecoder", ["encoded"], ["image"], pixel_format=pixel_format)],
        "image_decoder_reference",
        [helper.make_tensor_value_info("encoded", TensorProto.UINT8, list(encoded.shape))],
        [helper.make_tensor_value_info("image", TensorProto.UINT8, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    return ReferenceEvaluator(model).run(None, {"encoded": encoded})[0]


def test_image_decoder_rgb_matches_onnx_reference():
    encoded = _encoded_png()
    expected = _onnx_image_decoder_reference(encoded, "RGB")
    actual = ImageDecoder(["encoded"], ["image"], pixel_format="RGB").forward(_uint8_tensor(encoded))["tensor"]
    np.testing.assert_array_equal(actual.data, expected)
    assert actual.dtype == "uint8"


def test_image_decoder_bgr_matches_onnx_reference():
    encoded = _encoded_png()
    expected = _onnx_image_decoder_reference(encoded, "BGR")
    actual = ImageDecoder(["encoded"], ["image"], pixel_format="BGR").forward(_uint8_tensor(encoded))["tensor"]
    np.testing.assert_array_equal(actual.data, expected)


def test_image_decoder_grayscale_matches_onnx_reference():
    encoded = _encoded_png()
    expected = _onnx_image_decoder_reference(encoded, "Grayscale")
    actual = ImageDecoder(["encoded"], ["image"], pixel_format="Grayscale").forward(_uint8_tensor(encoded))["tensor"]
    np.testing.assert_array_equal(actual.data, expected)
    assert actual.size[-1] == 1


def test_image_decoder_invalid_stream_returns_empty_matrix():
    encoded = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    actual = ImageDecoder(["encoded"], ["image"]).forward(_uint8_tensor(encoded))["tensor"]
    assert actual.dtype == "uint8"
    assert actual.size == (0, 0, 0)
    assert actual.data.size == 0


def test_onnx_import_image_decoder_preserves_pixel_format(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("ImageDecoder", ["encoded"], ["image"], pixel_format="BGR")],
        "image_decoder_import",
        [helper.make_tensor_value_info("encoded", TensorProto.UINT8, [None])],
        [helper.make_tensor_value_info("image", TensorProto.UINT8, [None, None, None])],
    )
    model_path = tmp_path / "image_decoder.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)]), model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, ImageDecoder)]
    assert len(imported) == 1
    assert imported[0].pixel_format == "BGR"
    assert imported[0].version == "20"
