from .common import *
import io


class ImageDecoder(Ops):
    def __init__(self, inputs, outputs, pixel_format="RGB", version="20"):
        super().__init__(inputs, outputs)
        self.pixel_format = pixel_format or "RGB"
        self.dtype = "uint8"
        self.version = version

    def forward(self, encoded_stream):
        try:
            import PIL.Image
        except ImportError as exc:
            raise ImportError("Pillow must be installed to use ImageDecoder") from exc

        encoded = np.asarray(encoded_stream.data, dtype=np.uint8)
        try:
            image = PIL.Image.open(io.BytesIO(encoded.tobytes()))
            if self.pixel_format == "BGR":
                decoded = np.asarray(image, dtype=np.uint8)[:, :, ::-1]
            elif self.pixel_format == "RGB":
                decoded = np.asarray(image, dtype=np.uint8)
            elif self.pixel_format == "Grayscale":
                decoded = np.asarray(image.convert("L"), dtype=np.uint8)
                decoded = np.expand_dims(decoded, axis=2)
            else:
                raise ValueError(f"Unsupported ImageDecoder pixel_format {self.pixel_format!r}")
        except ValueError:
            raise
        except Exception:
            decoded = np.empty((0, 0, 0), dtype=np.uint8)

        return {"tensor": Tensor(*decoded.shape, dtype="uint8", data=decoded), "parameters": None, "graph": None}

    def forward_(self, encoded_stream):
        if isinstance(encoded_stream, Tensor):
            result = self.forward(encoded_stream)["tensor"]
            return {"tensor": Tensor_(*result.size, dtype="uint8"), "parameters": None, "graph": None}
        return {"tensor": Tensor_(0, 0, 0, dtype="uint8"), "parameters": None, "graph": None}
