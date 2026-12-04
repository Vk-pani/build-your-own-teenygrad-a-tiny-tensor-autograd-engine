"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    result = 1
    for dim in shape:
        result *= dim
    
    return result

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return sorted(range(len(values)), key = lambda i: values[i])

# Step 3 - make_op_enums
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    UnaryOps = enum.Enum('UnaryOps', ['NEG','RELU','LOG','EXP','SQRT','SIGMOID'])
    BinaryOps = enum.Enum('BinaryOps', ['ADD','SUB','MUL','DIV','CMPLT','MAX'])
    ReduceOps = enum.Enum('ReduceOps', ['SUM','MAX'])
    MovementOps = enum.Enum('MovementOps', ['RESHAPE','EXPAND','PERMUTE'])

    return UnaryOps, BinaryOps, ReduceOps, MovementOps

def get_unary_op(name):
    return make_op_enums()[0][name]

def get_binary_op(name):
    return make_op_enums()[1][name]

def get_reduce_op(name):
    return make_op_enums()[2][name]

def get_movement_op(name):
    return make_op_enums()[3][name]

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.asarray(np_array)
        self.shape = tuple( int(d) for d in self._np.shape)
        self.dtype = self._np.dtype
    
    def __array__(self, dtype=None):
        return np.asarray(self._np, dtype=dtype)
    
    def __float__(self):
        return float(self._np)
    
    def __repr__(self):
        return repr(self._np)
    
    def __str__(self):
        return str(self._np)

# Step 5 - lazybuffer_const
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
    arr = np.full(shape, value, dtype=np.float32)
    return LazyBuffer(arr)
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.RandomState(seed)
    arr = rng.random(shape).astype(np.float32)
    return LazyBuffer(arr)

# Step 7 - lazybuffer_unary_e
import enum
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    name = op.name
    x = self._np
    if name == 'NEG':
        out = -x
    elif name == 'RELU':
        out = np.maximum(x,0)
    elif name == 'LOG':
        out = np.log(x)
    elif name == 'EXP':
        out = np.exp(x)
    elif name == 'SQRT':
        out = np.sqrt(x)
    elif name == 'SIGMOID':
        out = 1.0 / (1.0 + np.exp(-x))
    else:
        raise ValueError(f"Unknown Operation: {name}")
    
    return LazyBuffer(out)

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    a = self._np
    b = other._np
    if op.name == 'ADD':
        out = a + b
    elif op.name == 'SUB':
        out = a - b
    elif op.name == 'MUL':
        out = a * b
    elif op.name == 'DIV':
        out = a * b ** -1
    elif op.name == 'CMPLT':
        out = (a<b).astype(a.dtype)
    elif op.name == 'MAX':
        out = np.maximum(a,b)
    else:
        raise ValueError(f"Unknown Operation: {op.name}")
    
    return LazyBuffer(out)

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    name = getattr(op, 'name', None)
    if name == 'SUM':
        out = self._np.sum(axis=axis, keepdims=True)
    elif name == 'MAX':
        out = self._np.max(axis=axis, keepdims=True)
    else:
        raise ValueError(f"Unknown Operation: {name}")
    
    return LazyBuffer(out)

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    return LazyBuffer(self._np.reshape(new_shape))

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    arr = self._np
    view = np.broadcast_to(arr, new_shape)
    new_arr = np.array(view)
    return LazyBuffer(new_arr)

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    return LazyBuffer(self._np.transpose(order))

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        self.needs_input_grad = [t.requires_grad for t in tensors]
        if any(self.needs_input_grad):
            self.requires_grad = True
        elif None in self.needs_input_grad:
            self.requires_grad = None
        else:
            self.requires_grad = False
        

        if self.requires_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    
    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"backward not implemented for {type(self).__name__}")

    Function.forward = forward
    Function.backward = backward

    return Function

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    bufs = [t.lazydata for t in tensors]
    out_buf = ctx.forward(*bufs, **kwargs)
    result = Tensor(out_buf, requires_grad=ctx.requires_grad)

    if ctx.requires_grad:
        result._ctx = ctx
    
    return result


# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
import numpy as np
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)

    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        self.ret = x.e(get_unary_op('RELU'))
        return self.ret
        
    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        zero = LazyBuffer.const(0, self.ret._np.shape)
        mask = lazybuffer_binary_e(zero, get_binary_op('CMPLT'), self.ret)
        return lazybuffer_binary_e(mask, get_binary_op('MUL'), grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        self.x = x
        return x.e(get_unary_op('LOG'))

    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        return lazybuffer_binary_e(grad_output, get_binary_op('DIV'), self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        self.ret = x.e(get_unary_op('EXP'))
        return self.ret

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        return lazybuffer_binary_e(self.ret, get_binary_op('MUL'), grad_output)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        self.ret = x.e(get_unary_op('SQRT'))
        return self.ret

    def backward(self, grad_output):
        deno = 2*self.ret._np
        out = grad_output._np/deno
        return LazyBuffer(out)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        self.ret = x.e(get_unary_op('SIGMOID'))
        return self.ret

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        ones = LazyBuffer.const(1,self.ret.shape)
        x = lazybuffer_binary_e(ones, get_binary_op('SUB'), self.ret)
        grad = lazybuffer_binary_e(self.ret, get_binary_op('MUL'), x)
        out = lazybuffer_binary_e(grad_output, get_binary_op('MUL'), grad)
        return out

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        return lazybuffer_binary_e(x, get_binary_op('ADD'), y)

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        return tuple(grad_output if r else None for r in self.needs_input_grad)

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        return lazybuffer_binary_e(x, get_binary_op('SUB'), y)

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        out = (grad_output if self.needs_input_grad[0] else None, grad_output.e(get_unary_op('NEG')) if self.needs_input_grad[1] else None)
        return tuple(out)

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, get_binary_op('MUL'), y)

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        out = (lazybuffer_binary_e(self.y, get_binary_op('MUL'), grad_output) if self.needs_input_grad[0] else None, lazybuffer_binary_e(self.x, get_binary_op('MUL'), grad_output) if self.needs_input_grad[1] else None)
        return tuple(out)

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        self.x = x
        self.y = y
        return LazyBuffer(x._np/y._np)

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        grad_x = None
        grad_y = None

        if self.needs_input_grad[0]:
            grad_x = LazyBuffer(grad_output._np/self.y._np)
        
        if self.needs_input_grad[1]:
            out = grad_output._np * self.x._np/(self.y._np ** 2)
            grad_y = LazyBuffer(-out)
        
        return grad_x, grad_y

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.input_shape = x.shape
        self.axis = axis

        return r(x,get_reduce_op('SUM'),axis)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    g = np.broadcast_to(grad_output._np, self.input_shape)
    g = np.ascontiguousarray(g)

    return LazyBuffer(g)

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.x = x
        self.axis = axis
        self.ret = r(x, get_reduce_op('MAX'), axis)

        return self.ret

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    x_shape = self.x._np.shape
    max_values = expand(self.ret, x_shape)

    ones = LazyBuffer.const(1, x_shape)
    less_than = lazybuffer_binary_e(self.x, get_binary_op('CMPLT'), max_values)
    mask = lazybuffer_binary_e(ones, get_binary_op('SUB'), less_than)

    counts = r(mask, get_reduce_op('SUM'), self.axis)
    counts = expand(counts, x_shape)

    mask = lazybuffer_binary_e(
        mask, get_binary_op('DIV'), counts
    )

    grad = expand(grad_output, x_shape)

    return lazybuffer_binary_e(
        grad, get_binary_op('MUL'), mask
    )


Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return reshape(x, shape)

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        return reshape(grad_output, self.input_shape)

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    new_shape = tuple(int(d) for d in shape)
    return expand(x, new_shape)

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    axes = tuple(
        i for i, (in_dim, out_dim) 
        in enumerate(zip(ctx.input_shape, grad_output.shape))
        if in_dim == 1 and out_dim != 1
    )

    if axes:
        grad_output = r(
            grad_output, get_reduce_op('SUM'), axes
        )
    
    return reshape(grad_output, ctx.input_shape)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x,order)
    
    def backward(ctx, grad_output):
        inv = argsort(ctx.order)
        return permute(grad_output, inv)
        
    return (forward, backward)

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

