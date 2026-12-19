from .common import *

class RELU(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(RELU, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> Tensor:
        out_tensor = self._execute_unary(input, "relu_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, input: Tensor_) -> Tensor_:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class COS(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(COS, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> Tensor:
        out_tensor = self._execute_unary(input, "cos_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, input: Tensor_) -> Tensor_:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class ABS(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(ABS, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> Tensor:
        out_tensor = self._execute_unary(input, "abs_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, input: Tensor_) -> Tensor_:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class ADD(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(ADD, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs) -> Tensor:
        if len(inputs) != 2:
            raise ValueError(f"ADD operator expects 2 inputs, but got {len(inputs)}")

        out_tensor = self._execute_binary(inputs[0], inputs[1], "add_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, *inputs) -> Tensor_:
        if len(inputs) != 2:
            raise ValueError(f"ADD operator expects 2 inputs (Tensor_), but got {len(inputs)}")

        a = inputs[0]
        b = inputs[1]

        output_shape = np.broadcast_shapes(tuple(a.size), tuple(b.size))

        if self.dtype:
            output_dtype_str = self.dtype
        elif a.dtype == b.dtype:
            output_dtype_str = a.dtype
        else:
            dtype_a = nn.DTYPE_TO_NUMPY[a.dtype]
            dtype_b = nn.DTYPE_TO_NUMPY[b.dtype]
            output_dtype_np = np.result_type(dtype_a, dtype_b)
            output_dtype_str = nn.NUMPY_TO_DTYPE.get(output_dtype_np.type, "float32")

        output_tensor = Tensor_(*output_shape, dtype=output_dtype_str)

        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class SUB(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(SUB, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs) -> Tensor:
        if len(inputs) != 2:
            raise ValueError(f"SUB operator expects 2 inputs, but got {len(inputs)}")

        out_tensor = self._execute_binary(inputs[0], inputs[1], "sub_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, *inputs) -> Tensor_:
        if len(inputs) != 2:
            raise ValueError(f"SUB operator expects 2 inputs (Tensor_), but got {len(inputs)}")

        a = inputs[0]
        b = inputs[1]

        output_shape = np.broadcast_shapes(tuple(a.size), tuple(b.size))

        if self.dtype:
            output_dtype_str = self.dtype
        elif a.dtype == b.dtype:
            output_dtype_str = a.dtype
        else:
            dtype_a = nn.DTYPE_TO_NUMPY[a.dtype]
            dtype_b = nn.DTYPE_TO_NUMPY[b.dtype]
            output_dtype_np = np.result_type(dtype_a, dtype_b)
            output_dtype_str = nn.NUMPY_TO_DTYPE.get(output_dtype_np.type, "float32")

        output_tensor = Tensor_(*output_shape, dtype=output_dtype_str)

        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class MUL(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(MUL, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs) -> Tensor:
        if len(inputs) != 2:
            raise ValueError(f"MUL operator expects 2 inputs, but got {len(inputs)}")

        out_tensor = self._execute_binary(inputs[0], inputs[1], "mul_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, *inputs) -> Tensor_:
        if len(inputs) != 2:
            raise ValueError(f"MUL operator expects 2 inputs (Tensor_), but got {len(inputs)}")

        a = inputs[0]
        b = inputs[1]

        output_shape = np.broadcast_shapes(tuple(a.size), tuple(b.size))

        if self.dtype:
            output_dtype_str = self.dtype
        elif a.dtype == b.dtype:
            output_dtype_str = a.dtype
        else:
            dtype_a = nn.DTYPE_TO_NUMPY[a.dtype]
            dtype_b = nn.DTYPE_TO_NUMPY[b.dtype]
            output_dtype_np = np.result_type(dtype_a, dtype_b)
            output_dtype_str = nn.NUMPY_TO_DTYPE.get(output_dtype_np.type, "float32")

        output_tensor = Tensor_(*output_shape, dtype=output_dtype_str)

        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class DIV(Ops):

    def __init__(self, inputs, outputs, dtype, version="17"):
        super(DIV, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs) -> Tensor:
        if len(inputs) != 2:
            raise ValueError(f"DIV operator expects 2 inputs, but got {len(inputs)}")

        out_tensor = self._execute_binary(inputs[0], inputs[1], "div_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, *inputs) -> Tensor_:
        if len(inputs) != 2:
            raise ValueError(f"DIV operator expects 2 inputs (Tensor_), but got {len(inputs)}")

        a = inputs[0]
        b = inputs[1]

        output_shape = np.broadcast_shapes(tuple(a.size), tuple(b.size))

        if self.dtype:
            output_dtype_str = self.dtype
        elif a.dtype == b.dtype:
            output_dtype_str = a.dtype
        else:
            dtype_a = nn.DTYPE_TO_NUMPY[a.dtype]
            dtype_b = nn.DTYPE_TO_NUMPY[b.dtype]
            output_dtype_np = np.result_type(dtype_a, dtype_b)
            output_dtype_str = nn.NUMPY_TO_DTYPE.get(output_dtype_np.type, "float32")

        output_tensor = Tensor_(*output_shape, dtype=output_dtype_str)

        values = {"tensor": output_tensor,
                  "parameters": None,
                  "graph": None}
        self.parameters = {"values": values}
        return values


class EXP(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(EXP, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "exp_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class LOG(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(LOG, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "log_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class SQRT(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(SQRT, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "sqrt_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class SIGMOID(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(SIGMOID, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "sigmoid_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class TANH(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(TANH, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "tanh_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Pow(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Pow, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, input_a: Tensor, input_b: Tensor) -> dict:
        integer_dtypes = {"int2", "uint2", "int4", "uint4", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}
        signed_integer_dtypes = {"int2", "int4", "int8", "int16", "int32", "int64"}
        if input_a.dtype in integer_dtypes and input_b.dtype in signed_integer_dtypes:
            if np.any(np.asarray(input_b.data) < 0):
                raise ValueError("Integers to negative integer powers are not allowed.")
        out_tensor = self._execute_binary(input_a, input_b, "pow_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input_a: Tensor_, input_b: Tensor_) -> dict:
        try:
            bcast = np.broadcast_shapes(input_a.size, input_b.size)
        except:
            bcast = input_a.size
        output_tensor = Tensor_(*bcast, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Max(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Max, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs: Tensor) -> dict:
        if not inputs:
            raise ValueError("Max requires at least one input")
        if self.lib is None:
            arrays = np.broadcast_arrays(*(_tensor_data_as_numeric(x) for x in inputs))
            out_data = arrays[0]
            for arr in arrays[1:]:
                out_data = np.maximum(out_data, arr)
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
            return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}
        out_tensor = inputs[0]
        for next_tensor in inputs[1:]:
            out_tensor = self._execute_binary(out_tensor, next_tensor, "max_forward")
        if self.dtype and out_tensor.dtype != self.dtype:
            out_data = _cast_numeric_to_dtype(_tensor_data_as_numeric(out_tensor), self.dtype)
            out_tensor = Tensor(*out_data.shape, dtype=self.dtype, data=out_data)
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, *inputs: Tensor_) -> dict:
        if not inputs:
            raise ValueError("Max requires at least one input")
        bcast = np.broadcast_shapes(*(x.size for x in inputs))
        output_tensor = Tensor_(*bcast, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Min(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Min, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

    def forward(self, *inputs: Tensor) -> dict:
        if not inputs:
            raise ValueError("Min requires at least one input")
        if self.lib is None:
            arrays = np.broadcast_arrays(*(_tensor_data_as_numeric(x) for x in inputs))
            out_data = arrays[0]
            for arr in arrays[1:]:
                out_data = np.minimum(out_data, arr)
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
            return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}
        out_tensor = inputs[0]
        for next_tensor in inputs[1:]:
            out_tensor = self._execute_binary(out_tensor, next_tensor, "min_forward")
        if self.dtype and out_tensor.dtype != self.dtype:
            out_data = _cast_numeric_to_dtype(_tensor_data_as_numeric(out_tensor), self.dtype)
            out_tensor = Tensor(*out_data.shape, dtype=self.dtype, data=out_data)
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, *inputs: Tensor_) -> dict:
        if not inputs:
            raise ValueError("Min requires at least one input")
        bcast = np.broadcast_shapes(*(x.size for x in inputs))
        output_tensor = Tensor_(*bcast, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Neg(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Neg, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "neg_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}
    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Reciprocal(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Reciprocal, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "reciprocal_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}
    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Ceil(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Ceil, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "ceil_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}
    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Floor(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super(Floor, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, input: Tensor) -> dict:
        out_tensor = self._execute_unary(input, "floor_forward")
        return {"tensor": out_tensor, "parameters": None, "graph": None}
    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}
