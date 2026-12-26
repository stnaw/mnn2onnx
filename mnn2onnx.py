#!/usr/bin/env python3
"""Direct binary FlatBuffer MNN -> ONNX (Opset 17) converter.

Reads .mnn FlatBuffers directly via schemas/generated/MNN/ without needing
MNNConvert or intermediate JSON files, preserving exact FP32/FP16/INT8 weights
and dynamic input dimensions.
"""

from __future__ import annotations

__version__ = "0.1.0"
OPSET_VERSION = 17
IR_VERSION = 8

import argparse
import importlib.util
import math
import os
import pathlib
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Load FlatBuffers schema modules without polluting sys.path or shadowing pymnn (`import MNN`)
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_LOCAL_SCHEMA_DIR = _THIS_DIR / "schemas" / "generated" / "MNN"
_SCHEMA_MNN_DIR = _LOCAL_SCHEMA_DIR if _LOCAL_SCHEMA_DIR.is_dir() else (_THIS_DIR.parent / "schemas" / "generated" / "MNN")
_FB_CACHE: Dict[str, Any] = {}


def _load_fb(name: str) -> Any:
    mod = _FB_CACHE.get(name)
    if mod is not None:
        return mod
    path = _SCHEMA_MNN_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_mnn_fb_{name}", str(path))
    assert spec is not None and spec.loader is not None, f"Missing schema module: {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _FB_CACHE[name] = mod
    return mod


_ArgMax = _load_fb("ArgMax")
_Axis = _load_fb("Axis")
_BinaryOp = _load_fb("BinaryOp")
_Blob = _load_fb("Blob")
_CastParam = _load_fb("CastParam")
_Convolution2D = _load_fb("Convolution2D")
_Convolution2DCommon = _load_fb("Convolution2DCommon")
_DepthSpaceParam = _load_fb("DepthSpaceParam")
_ELU = _load_fb("ELU")
_Flatten = _load_fb("Flatten")
_GridSample = _load_fb("GridSample")
_IDSTQuan = _load_fb("IDSTQuan")
_Input = _load_fb("Input")
_Interp = _load_fb("Interp")
_LayerNorm = _load_fb("LayerNorm")
_MatMul = _load_fb("MatMul")
_Net = _load_fb("Net")
_OneHotParam = _load_fb("OneHotParam")
_Op = _load_fb("Op")
_PRelu = _load_fb("PRelu")
_PackParam = _load_fb("PackParam")
_PadParam = _load_fb("PadParam")
_Permute = _load_fb("Permute")
_Pool = _load_fb("Pool")
_Pool3D = _load_fb("Pool3D")
_QuantizedFloatParam = _load_fb("QuantizedFloatParam")
_ReductionParam = _load_fb("ReductionParam")
_Region = _load_fb("Region")
_Relu = _load_fb("Relu")
_Relu6 = _load_fb("Relu6")
_Reshape = _load_fb("Reshape")
_Scale = _load_fb("Scale")
_Slice = _load_fb("Slice")
_SqueezeParam = _load_fb("SqueezeParam")
_StridedSliceParam = _load_fb("StridedSliceParam")
_TensorConvertInfo = _load_fb("TensorConvertInfo")
_TensorDescribe = _load_fb("TensorDescribe")
_TopKV2 = _load_fb("TopKV2")
_UnaryOp = _load_fb("UnaryOp")
_View = _load_fb("View")

BinaryOpOperation = _load_fb("BinaryOpOperation").BinaryOpOperation
CoordinateTransformationMode = _load_fb("CoordinateTransformationMode").CoordinateTransformationMode
DataType = _load_fb("DataType").DataType
MNN_DATA_FORMAT = _load_fb("MNN_DATA_FORMAT").MNN_DATA_FORMAT
NetSource = _load_fb("NetSource").NetSource
OpParameter = _load_fb("OpParameter").OpParameter
OpType = _load_fb("OpType").OpType
PadMode = _load_fb("PadMode").PadMode
PadValueMode = _load_fb("PadValueMode").PadValueMode
PoolPadType = _load_fb("PoolPadType").PoolPadType
PoolType = _load_fb("PoolType").PoolType
ReductionType = _load_fb("ReductionType").ReductionType
UnaryOpOperation = _load_fb("UnaryOpOperation").UnaryOpOperation
Usage = _load_fb("Usage").Usage

# Patch FlatBuffers cross-module references once
_Net.Op = _Op.Op
_Net.TensorDescribe = _TensorDescribe.TensorDescribe
_TensorDescribe.Region = _Region.Region
_TensorDescribe.Blob = _Blob.Blob
_Region.View = _View.View
_Convolution2D.IDSTQuan = _IDSTQuan.IDSTQuan
_Convolution2D.Convolution2DCommon = _Convolution2DCommon.Convolution2DCommon
_Convolution2D.QuantizedFloatParam = _QuantizedFloatParam.QuantizedFloatParam

OP_INV = {v: k for k, v in OpType.__dict__.items() if not k.startswith("_")}
BIN_INV = {v: k for k, v in BinaryOpOperation.__dict__.items() if not k.startswith("_")}
UNA_INV = {v: k for k, v in UnaryOpOperation.__dict__.items() if not k.startswith("_")}
RED_INV = {v: k for k, v in ReductionType.__dict__.items() if not k.startswith("_")}
FMT_INV = {v: k for k, v in MNN_DATA_FORMAT.__dict__.items() if not k.startswith("_")}

# 1.8 GiB threshold for ONNX protobuf 2 GiB limit
EXTERNAL_DATA_THRESHOLD = int(1.8 * 1024 * 1024 * 1024)


def _mnn_dtype_to_onnx(dt: int) -> int:
    mapping = {
        DataType.DT_FLOAT: TensorProto.FLOAT,
        DataType.DT_DOUBLE: TensorProto.DOUBLE,
        DataType.DT_INT32: TensorProto.INT32,
        DataType.DT_UINT8: TensorProto.UINT8,
        DataType.DT_INT16: TensorProto.INT16,
        DataType.DT_INT8: TensorProto.INT8,
        DataType.DT_INT64: TensorProto.INT64,
        DataType.DT_BOOL: TensorProto.BOOL,
        DataType.DT_HALF: TensorProto.FLOAT16,
        DataType.DT_UINT16: TensorProto.UINT16,
    }
    return mapping.get(dt, TensorProto.FLOAT)


def _mnn_dtype_to_np(dt: int):
    mapping = {
        DataType.DT_FLOAT: np.float32,
        DataType.DT_DOUBLE: np.float64,
        DataType.DT_INT32: np.int32,
        DataType.DT_UINT8: np.uint8,
        DataType.DT_INT16: np.int16,
        DataType.DT_INT8: np.int8,
        DataType.DT_INT64: np.int64,
        DataType.DT_BOOL: np.bool_,
        DataType.DT_HALF: np.float16,
    }
    return mapping.get(dt, np.float32)


def _fb_bytes(table, method_name: str, length_name: str, elem_size: int = 1) -> bytes:
    """Zero-copy slice of a FlatBuffers vector from underlying buffer."""
    n = getattr(table, length_name)()
    if n <= 0:
        return b""
    # Use FlatBuffers vector offset helper when available
    np_fn = getattr(table, method_name + "AsNumpy", None)
    if np_fn is not None:
        arr = np_fn()
        if isinstance(arr, np.ndarray):
            return arr.tobytes()
    return b""


def _fb_numpy(table, method_name: str, length_name: str, dtype) -> np.ndarray:
    n = getattr(table, length_name)()
    if n <= 0:
        return np.empty((0,), dtype=dtype)
    np_fn = getattr(table, method_name + "AsNumpy", None)
    if np_fn is not None:
        arr = np_fn()
        if isinstance(arr, np.ndarray) and arr.size == n:
            return arr.astype(dtype, copy=False)
    getter = getattr(table, method_name)
    return np.array([getter(i) for i in range(n)], dtype=dtype)


def _split_buf_to_array(buf: bytes, arr_len: int, need_bits: int) -> np.ndarray:
    """Exact Python port of MNN IDSTDecoder::SplitBufToArray."""
    if arr_len == 0:
        return np.empty((0,), dtype=np.uint8)
    if need_bits == 8:
        return np.frombuffer(buf[:arr_len], dtype=np.uint8).copy()
    mask = (1 << need_bits) - 1
    out = np.empty(arr_len, dtype=np.uint8)
    # Vectorized bit extraction using unpackbits
    total_bits = arr_len * need_bits
    needed_bytes = (total_bits + 7) // 8
    raw = np.frombuffer(buf[:needed_bytes], dtype=np.uint8)
    bits = np.unpackbits(raw)[:total_bits].reshape(arr_len, need_bits)
    weights = (1 << np.arange(need_bits - 1, -1, -1, dtype=np.uint32))
    out[:] = (bits.astype(np.uint32) * weights).sum(axis=1).astype(np.uint8) & mask
    return out


def _decode_sparse_quan_type2(buf: bytes, alpha: np.ndarray, use_int32: bool) -> np.ndarray:
    """Exact port of MNN IDSTDecoder::ReadSparseQuanData_c (IDSTQuan type=2)."""
    pos = 0
    u_size = buf[pos]
    pos += 1
    if use_int32:
        shape = list(struct.unpack_from(f"<{u_size}I", buf, pos))
        pos += 4 * u_size
    else:
        shape = list(struct.unpack_from(f"<{u_size}H", buf, pos))
        pos += 2 * u_size
    total_size = 1
    for d in shape:
        total_size *= d

    (nnz,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    idx_need_bits = buf[pos]
    pos += 1

    idx_buf_len = int(math.ceil(0.125 * idx_need_bits * nnz))
    arr_idx = _split_buf_to_array(buf[pos : pos + idx_buf_len], nnz, idx_need_bits)
    pos += idx_buf_len

    uc_map_size = buf[pos]
    pos += 1
    if uc_map_size == 0:
        uc_map_size = 256
    val_set = np.frombuffer(buf[pos : pos + uc_map_size], dtype=np.int8).copy()
    pos += uc_map_size
    # SimpleRank(..., 1) sorts unique signed int8 ascending
    uni_sorted = np.unique(val_set)

    data_need_bits = max(1, int(math.ceil(math.log2(uc_map_size))))
    widx_buf_len = int(math.ceil(0.125 * data_need_bits * nnz))
    arr_widx = _split_buf_to_array(buf[pos : pos + widx_buf_len], nnz, data_need_bits)
    pos += widx_buf_len

    blob = np.zeros(total_size, dtype=np.int8)
    if alpha.size == 2 * shape[0]:
        min_value = -(1 << (data_need_bits - 1))
        area = total_size // shape[0]
        for o in range(shape[0]):
            mn = float(alpha[2 * o])
            sc = float(alpha[2 * o + 1])
            zq = min_value
            if sc > 1e-6:
                zq = int(round((0.0 - mn) / sc)) + min_value
            blob[o * area : (o + 1) * area] = np.int8(zq)

    if nnz > 0:
        indices = np.cumsum(arr_idx.astype(np.int64))
        blob[indices] = uni_sorted[arr_widx]
    return blob


def _dequantize_idst_quan(qp: _IDSTQuan.IDSTQuan) -> np.ndarray:
    """Decode MNN IDSTQuan (types 0, 2, 3, 4) to flat FP32 weights."""
    qtype = qp.Type()
    alpha = _fb_numpy(qp, "Alpha", "AlphaLength", np.float32)

    # Type 0 (or any quan with index vector): sparse float weights
    if qp.IndexLength() > 0:
        idx = _fb_numpy(qp, "Index", "IndexLength", np.uint32)
        w = np.zeros(qp.WeightSize(), dtype=np.float32)
        w[idx] = alpha
        return w

    buf_arr = _fb_numpy(qp, "Buffer", "BufferLength", np.int8)
    buf_bytes = buf_arr.tobytes()

    # Type 3: raw FP16
    if qtype == 3:
        return np.frombuffer(buf_bytes, dtype="<f2").astype(np.float32)

    # Type 2: sparse quantized int8
    if qtype == 2:
        raw_i8 = _decode_sparse_quan_type2(buf_bytes, alpha, bool(qp.ShapeInt32()))
    elif qtype == 4:
        raw_i8 = buf_arr.astype(np.int8, copy=False)
    else:
        raise ValueError(f"Unsupported IDSTQuan type={qtype}")

    # Asymmetric vs symmetric dequantization (ConvolutionCommon.cpp:140-200)
    a_min = qp.AMin()
    q_scale = float(qp.QuantScale())
    old_type4 = qtype == 4 and a_min == 0 and abs(q_scale) < 1e-6
    asymmetric = (qp.ReadType() != 0) or old_type4

    alpha_work = alpha.astype(np.float32, copy=True)
    if asymmetric:
        out_cnt = alpha_work.size // 2
        clamp_min = -128.0 if a_min == 0 else float(a_min)
        alpha_work[0::2] = alpha_work[0::2] - clamp_min * alpha_work[1::2]
    else:
        out_cnt = alpha_work.size

    if not qp.HasScaleInt():
        extra = 1.0 if old_type4 else q_scale
        if extra != 1.0:
            alpha_work *= extra

    part = raw_i8.size // out_cnt
    w2d = raw_i8.reshape(out_cnt, part).astype(np.float32)
    if asymmetric:
        mins = alpha_work[0::2].reshape(out_cnt, 1)
        scales = alpha_work[1::2].reshape(out_cnt, 1)
        return (w2d * scales + mins).reshape(-1).astype(np.float32)
    else:
        scales = alpha_work.reshape(out_cnt, 1)
        return (w2d * scales).reshape(-1).astype(np.float32)


def _extract_blob(bl: _Blob.Blob) -> Tuple[np.ndarray, int]:
    """Return (numpy_array, onnx_dtype) for an MNN Blob."""
    dims = [bl.Dims(j) for j in range(bl.DimsLength())]
    dt = bl.DataType()
    if dt == DataType.DT_INT32:
        arr = _fb_numpy(bl, "Int32s", "Int32sLength", np.int32)
        onnx_dt = TensorProto.INT64  # ONNX shape/index ops use INT64
        arr = arr.astype(np.int64)
    elif dt == DataType.DT_FLOAT:
        arr = _fb_numpy(bl, "Float32s", "Float32sLength", np.float32)
        onnx_dt = TensorProto.FLOAT
    elif dt == DataType.DT_HALF:
        u8 = _fb_numpy(bl, "Uint8s", "Uint8sLength", np.uint8)
        arr = np.frombuffer(u8.tobytes(), dtype="<f2").astype(np.float32)
        onnx_dt = TensorProto.FLOAT
    elif dt == DataType.DT_UINT8:
        arr = _fb_numpy(bl, "Uint8s", "Uint8sLength", np.uint8)
        onnx_dt = TensorProto.UINT8
    elif dt == DataType.DT_INT8:
        arr = _fb_numpy(bl, "Int8s", "Int8sLength", np.int8)
        onnx_dt = TensorProto.INT8
    elif dt == DataType.DT_BOOL:
        arr = _fb_numpy(bl, "Int32s", "Int32sLength", np.int32).astype(np.bool_)
        onnx_dt = TensorProto.BOOL
    else:
        arr = _fb_numpy(bl, "Float32s", "Float32sLength", np.float32)
        onnx_dt = TensorProto.FLOAT

    if len(dims) == 0:
        arr = arr.reshape(()) if arr.size == 1 else arr
    else:
        arr = arr.reshape(dims)
    return arr, onnx_dt


class MNN2ONNXConverter:
    def __init__(self, mnn_bytes: bytes, input_shapes: Optional[Dict[str, List[int]]] = None):
        self.net = _Net.Net.GetRootAsNet(mnn_bytes, 0)
        self.usage = self.net.Usage()
        self.extra_desc: Dict[int, Any] = {}
        if self.usage == Usage.INFERENCE_STATIC and self.net.ExtraTensorDescribeLength() > 0:
            for _i in range(self.net.ExtraTensorDescribeLength()):
                _td = self.net.ExtraTensorDescribe(_i)
                self.extra_desc[_td.Index()] = _td
        self.tensor_names: List[str] = [
            self.net.TensorName(i).decode("utf-8", errors="replace")
            for i in range(self.net.TensorNameLength())
        ]
        self.input_shapes = input_shapes or {}

        self.nodes: List[onnx.NodeProto] = []
        self.initializers: List[onnx.TensorProto] = []
        self.init_map: Dict[str, np.ndarray] = {}
        self.graph_inputs: List[onnx.ValueInfoProto] = []
        self.graph_outputs: List[onnx.ValueInfoProto] = []

        # Tensor alias map (for Identity / ConvertTensor)
        self.alias: Dict[str, str] = {}
        # SSA renaming: maps MNN tensor name -> latest ONNX tensor name
        self.ssa_map: Dict[str, str] = {}
        self.defined_names: set = set()
        # Known constant values (numpy arrays) for constant-only folding
        self.consts: Dict[str, np.ndarray] = {}
        # Known shapes (list of Optional[int]; None = dynamic dim)
        self.shapes: Dict[str, List[Optional[int]]] = {}
        # Known ONNX dtypes
        self.dtypes: Dict[str, int] = {}
        self._uid = 0

    def _fresh(self, prefix: str = "v") -> str:
        self._uid += 1
        return f"__m2o_{prefix}_{self._uid}"

    def _resolve(self, name: str) -> str:
        name = self.ssa_map.get(name, name)
        seen = set()
        while name in self.alias and name not in seen:
            seen.add(name)
            name = self.alias[name]
        return name

    def _alloc_out(self, orig_name: str) -> str:
        """Return a unique SSA name for an op output."""
        if orig_name in self.defined_names:
            ssa = self._fresh(f"ssa_{orig_name}")
        else:
            ssa = orig_name
        self.defined_names.add(ssa)
        self.ssa_map[orig_name] = ssa
        return ssa

    def _add_init(self, name: str, arr: np.ndarray, onnx_dt: Optional[int] = None) -> str:
        if onnx_dt is not None:
            np_dt = onnx.helper.tensor_dtype_to_np_dtype(onnx_dt)
            arr = np.asarray(arr, dtype=np_dt)
        else:
            arr = np.asarray(arr)
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        t = numpy_helper.from_array(arr, name=name)
        self.initializers.append(t)
        self.init_map[name] = arr
        self.consts[name] = arr
        self.shapes[name] = list(arr.shape)
        self.dtypes[name] = t.data_type
        return name

    def _const_tensor(self, arr: np.ndarray, prefix: str = "c") -> str:
        return self._add_init(self._fresh(prefix), arr)

    def _ensure_const_in_graph(self, name: str) -> str:
        r = self._resolve(name)
        if r in self.consts and r not in self.init_map:
            self._add_init(r, self.consts[r])
        return r

    def _emit(self, op_type: str, inputs: List[str], outputs: List[str], name: str = "", **attrs):
        resolved_ins = []
        for x in inputs:
            if x == "":
                resolved_ins.append("")
            else:
                resolved_ins.append(self._ensure_const_in_graph(x))
        node = helper.make_node(op_type, resolved_ins, outputs, name=name or self._fresh(op_type.lower()), **attrs)
        self.nodes.append(node)
        return node

    def _cast_if_needed(self, x: str, target_dt: int) -> str:
        rx = self._resolve(x)
        cur_dt = self.dtypes.get(rx)
        if cur_dt == target_dt:
            return rx
        if rx in self.consts:
            np_dt = onnx.helper.tensor_dtype_to_np_dtype(target_dt)
            return self._const_tensor(self.consts[rx].astype(np_dt), "castc")
        out = self._fresh("cast")
        self._emit("Cast", [rx], [out], to=target_dt)
        if rx in self.shapes:
            self.shapes[out] = list(self.shapes[rx])
        self.dtypes[out] = target_dt
        return out

    def _promote_pair(self, a: str, b: str, force_dt: Optional[int] = None) -> Tuple[str, str, int]:
        ra, rb = self._resolve(a), self._resolve(b)
        da = self.dtypes.get(ra, TensorProto.FLOAT)
        db = self.dtypes.get(rb, TensorProto.FLOAT)
        if force_dt is not None:
            dt = force_dt
        elif da == db:
            dt = da
        elif TensorProto.FLOAT in (da, db):
            dt = TensorProto.FLOAT
        elif TensorProto.INT64 in (da, db):
            dt = TensorProto.INT64
        else:
            dt = da
        return self._cast_if_needed(ra, dt), self._cast_if_needed(rb, dt), dt

    def _broadcast_shape(self, s1: Optional[List[Optional[int]]], s2: Optional[List[Optional[int]]]) -> Optional[List[Optional[int]]]:
        if s1 is None or s2 is None:
            return None
        r = max(len(s1), len(s2))
        a = [1] * (r - len(s1)) + list(s1)
        b = [1] * (r - len(s2)) + list(s2)
        out: List[Optional[int]] = []
        for x, y in zip(a, b):
            if x == 1:
                out.append(y)
            elif y == 1:
                out.append(x)
            elif x == y:
                out.append(x)
            else:
                out.append(x if x is not None else y)
        return out

    def _is_static_shape(self, s: Optional[List[Optional[int]]]) -> bool:
        return s is not None and all(d is not None and d > 0 for d in s)

    def _emit_activation(self, x: str, act_type: str, out_name: str):
        if act_type == "relu":
            self._emit("Relu", [x], [out_name])
        elif act_type == "relu6":
            mn = self._const_tensor(np.array(0.0, dtype=np.float32), "zero")
            mx = self._const_tensor(np.array(6.0, dtype=np.float32), "six")
            self._emit("Clip", [x, mn, mx], [out_name])
        self.dtypes[out_name] = self.dtypes.get(self._resolve(x), TensorProto.FLOAT)
        if self._resolve(x) in self.shapes:
            self.shapes[out_name] = list(self.shapes[self._resolve(x)])

    def convert(self) -> onnx.ModelProto:
        n_ops = self.net.OplistsLength()
        # Determine graph outputs: either Net.OutputName or unconsumed produced tensors
        explicit_outs = [
            self.net.OutputName(i).decode("utf-8", errors="replace")
            for i in range(self.net.OutputNameLength())
        ]
        consumed = set()
        produced: List[str] = []
        for i in range(n_ops):
            op = self.net.Oplists(i)
            for j in range(op.InputIndexesLength()):
                consumed.add(self.tensor_names[op.InputIndexes(j)])
            for j in range(op.OutputIndexesLength()):
                produced.append(self.tensor_names[op.OutputIndexes(j)])
        output_names = explicit_outs if explicit_outs else [t for t in produced if t not in consumed]
        output_set = set(output_names)

        for i in range(n_ops):
            op = self.net.Oplists(i)
            tname = OP_INV.get(op.Type(), f"UNKNOWN_{op.Type()}")
            op_name = (op.Name() or b"").decode("utf-8", errors="replace") or f"{tname}_{i}"
            ins = [self._resolve(self.tensor_names[op.InputIndexes(j)]) for j in range(op.InputIndexesLength())]
            raw_outs = [self.tensor_names[op.OutputIndexes(j)] for j in range(op.OutputIndexesLength())]
            outs = [self._alloc_out(o) for o in raw_outs]
            self._handle_op(op, tname, op_name, ins, outs, output_set)

        # Finalize graph outputs (if an output was aliased, SSA-renamed, or constant, emit Identity)
        for oname in output_names:
            r = self._resolve(oname)
            if r != oname:
                if oname in self.defined_names:
                    # Earlier non-output node took oname; rename that earlier node's output and all its uses
                    alt = self._fresh(f"pre_{oname}")
                    for node in self.nodes:
                        for idx, o in enumerate(node.output):
                            if o == oname:
                                node.output[idx] = alt
                        for idx, inp in enumerate(node.input):
                            if inp == oname:
                                node.input[idx] = alt
                    if r == oname:
                        r = alt
                self._emit("Identity", [r], [oname])
                self.dtypes[oname] = self.dtypes.get(r, TensorProto.FLOAT)
                if r in self.shapes:
                    self.shapes[oname] = list(self.shapes[r])
            elif oname in self.consts and oname not in self.init_map:
                self._add_init(oname, self.consts[oname])
                tmp = self._fresh("out_id")
                self.initializers[-1].name = tmp
                self.init_map[tmp] = self.init_map.pop(oname)
                self._emit("Identity", [tmp], [oname])

            dt = self.dtypes.get(oname, TensorProto.FLOAT)
            shp = self.shapes.get(oname)
            if shp is not None:
                # Leave dims dynamic so ONNX Runtime infers exact shapes without false conflicts
                vi = helper.make_tensor_value_info(oname, dt, [None] * len(shp))
            else:
                vi = helper.make_tensor_value_info(oname, dt, None)
                vi.type.tensor_type.shape.SetInParent()
            self.graph_outputs.append(vi)

        # Collapse MNNConvert's InstanceNormalization Reshape/Shape wrappers,
        # redundant Reshapes, and split grouped Convs
        self._collapse_instancenorm_wrappers(output_set)
        self._collapse_redundant_reshapes(output_set)
        self._merge_grouped_convs(output_set)

        # Prune unused initializers to keep file size minimal
        used_names = set(output_names)
        for node in self.nodes:
            used_names.update(node.input)
        self.initializers = [init for init in self.initializers if init.name in used_names]

        graph = helper.make_graph(
            self.nodes,
            "mnn2onnx_graph",
            self.graph_inputs,
            self.graph_outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET_VERSION)])
        model.ir_version = IR_VERSION
        model.producer_name = "mnn2onnx"
        model.producer_version = __version__
        return model

    def _collapse_instancenorm_wrappers(self, output_set: set):
        """Collapse MNNConvert's InstanceNormalization lowering wrapper:
        Reshape(X, [0, 0, -1]) -> InstanceNormalization(r1, ones, zeros) [-> unary*] -> Reshape(out, Shape(X) | static_shape(X))
        back into InstanceNormalization(X, ones, zeros) [-> unary*].
        """
        _UNARY_PASSTHROUGH = {
            "Relu", "LeakyRelu", "Sigmoid", "Tanh", "Elu",
            "HardSigmoid", "HardSwish", "Clip",
            "Abs", "Neg", "Exp", "Log", "Sqrt", "Erf",
        }
        init_shapes: Dict[str, List[int]] = {}
        scalar_inits: set = set()
        for init in self.initializers:
            if init.data_type == TensorProto.INT64 and len(init.dims) == 1 and init.dims[0] <= 8:
                arr = numpy_helper.to_array(init)
                init_shapes[init.name] = [int(v) for v in arr.tolist()]
            if len(init.dims) == 0 or (len(init.dims) == 1 and init.dims[0] == 1):
                scalar_inits.add(init.name)

        prod: Dict[str, int] = {}
        cons_cnt: Dict[str, int] = {}
        for idx, node in enumerate(self.nodes):
            for o in node.output:
                prod[o] = idx
            for inp in node.input:
                cons_cnt[inp] = cons_cnt.get(inp, 0) + 1

        remove_idx = set()
        for idx, node in enumerate(self.nodes):
            if node.op_type != "Reshape" or len(node.input) < 2:
                continue
            cur_t = node.input[0]
            shp_t = node.input[1]

            # Determine how the closing Reshape specifies target shape:
            # either Shape(x_orig) or a static INT64 shape initializer.
            sh_idx = prod.get(shp_t)
            x_orig_from_shape = None
            static_target_dims = None
            if sh_idx is not None and self.nodes[sh_idx].op_type == "Shape":
                sh_node = self.nodes[sh_idx]
                sh_attrs = {a.name: helper.get_attribute_value(a) for a in sh_node.attribute}
                if sh_attrs.get("start", 0) != 0 or "end" in sh_attrs:
                    continue
                x_orig_from_shape = sh_node.input[0]
            elif shp_t in init_shapes:
                static_target_dims = init_shapes[shp_t]
                if len(static_target_dims) < 3 or any(d <= 0 for d in static_target_dims):
                    continue
            else:
                continue

            # Walk backward from closing Reshape's data input through 0+ single-consumer
            # strictly unary elementwise ops until reaching InstanceNormalization.
            chain_idxs: List[int] = []
            in_idx = None
            while True:
                if cur_t in output_set or cons_cnt.get(cur_t, 0) != 1:
                    break
                p_idx = prod.get(cur_t)
                if p_idx is None or p_idx in remove_idx:
                    break
                p_node = self.nodes[p_idx]
                if p_node.op_type == "InstanceNormalization":
                    in_idx = p_idx
                    break
                if p_node.op_type in _UNARY_PASSTHROUGH:
                    # For Clip, require optional min/max inputs to be empty or scalar initializers
                    if p_node.op_type == "Clip":
                        ok_clip = all(
                            (inp == "" or inp in scalar_inits)
                            for inp in p_node.input[1:]
                        )
                        if not ok_clip:
                            break
                    chain_idxs.append(p_idx)
                    cur_t = p_node.input[0]
                    continue
                break

            if in_idx is None:
                continue
            in_node = self.nodes[in_idx]

            r1_out = in_node.input[0]
            if r1_out in output_set or cons_cnt.get(r1_out, 0) != 1:
                continue
            r1_idx = prod.get(r1_out)
            if r1_idx is None or r1_idx in remove_idx:
                continue
            r1_node = self.nodes[r1_idx]
            if r1_node.op_type != "Reshape" or len(r1_node.input) < 2:
                continue
            x_orig = r1_node.input[0]
            r1_dims = init_shapes.get(r1_node.input[1])
            if r1_dims != [0, 0, -1]:
                continue

            x_shp = self.shapes.get(x_orig)
            if x_orig_from_shape is not None:
                if x_orig != x_orig_from_shape:
                    continue
                # Verify X has rank >= 3 so InstanceNormalization(X) normalizes over all spatial dims >= 2
                if x_shp is not None and len(x_shp) < 3:
                    continue
            else:
                # Static target shape must match X's known static shape (rank >= 3) exactly
                if (
                    x_shp is None
                    or len(x_shp) != len(static_target_dims)
                    or any(d is None or d <= 0 for d in x_shp)
                    or list(x_shp) != static_target_dims
                ):
                    continue

            # Collapse: InstanceNormalization takes x_orig directly, and the tail of
            # [in_node] + reversed(chain_idxs) writes directly to node.output[0].
            in_node.input[0] = x_orig
            tail_node = self.nodes[chain_idxs[0]] if chain_idxs else in_node
            tail_node.output[0] = node.output[0]
            if x_shp is not None:
                for c_idx in [in_idx] + list(reversed(chain_idxs)):
                    self.shapes[self.nodes[c_idx].output[0]] = list(x_shp)
            remove_idx.add(r1_idx)
            remove_idx.add(idx)
            if x_orig_from_shape is not None and shp_t not in output_set and cons_cnt.get(shp_t, 0) == 1:
                remove_idx.add(sh_idx)

        if remove_idx:
            self.nodes = [n for i, n in enumerate(self.nodes) if i not in remove_idx]

    def _collapse_redundant_reshapes(self, output_set: set):
        """Collapse ReshapeA(src, shpA) -> ReshapeB(t, shpB) when t has a single consumer
        and shpB is a static initializer containing no 0 dims."""
        init_shapes: Dict[str, List[int]] = {}
        for init in self.initializers:
            if init.data_type == TensorProto.INT64 and len(init.dims) == 1 and init.dims[0] <= 8:
                arr = numpy_helper.to_array(init)
                init_shapes[init.name] = [int(v) for v in arr.tolist()]

        changed = True
        while changed:
            changed = False
            prod: Dict[str, int] = {}
            cons_cnt: Dict[str, int] = {}
            for idx, node in enumerate(self.nodes):
                for o in node.output:
                    prod[o] = idx
                for inp in node.input:
                    cons_cnt[inp] = cons_cnt.get(inp, 0) + 1

            remove_idx = set()
            for idx, node in enumerate(self.nodes):
                if node.op_type != "Reshape" or len(node.input) < 2:
                    continue
                src = node.input[0]
                shp_name = node.input[1]
                if src in output_set or cons_cnt.get(src, 0) != 1:
                    continue
                if shp_name not in init_shapes or 0 in init_shapes[shp_name]:
                    continue
                p_idx = prod.get(src)
                if p_idx is None or p_idx in remove_idx:
                    continue
                p_node = self.nodes[p_idx]
                if p_node.op_type != "Reshape" or len(p_node.input) < 2:
                    continue
                node.input[0] = p_node.input[0]
                remove_idx.add(p_idx)
                changed = True

            if remove_idx:
                self.nodes = [n for i, n in enumerate(self.nodes) if i not in remove_idx]

    def _merge_grouped_convs(self, output_set: set):
        """Merge MNNConvert-split grouped convolutions back into a single grouped Conv:
        Split(axis=1, equal) -> G x Conv(same attrs/weight shape) [+ same Act] -> Concat(axis=1)
        ==> Conv(group=G * g_sub) [+ Act].
        """
        _ALLOWED_ACTS = {"Relu", "Clip", "LeakyRelu", "Sigmoid", "Tanh", "Elu", "HardSigmoid"}

        def _norm_axis(axis: int, tensor_name: str) -> int:
            if axis < 0:
                shp = self.shapes.get(tensor_name)
                if shp is not None:
                    return axis + len(shp)
            return axis

        def _node_attr_key(n: onnx.NodeProto) -> Tuple[Any, ...]:
            items = []
            for a in n.attribute:
                v = helper.get_attribute_value(a)
                if isinstance(v, list):
                    v = tuple(v)
                elif isinstance(v, bytes):
                    v = v.decode("utf-8", errors="replace")
                items.append((a.name, v))
            return tuple(sorted(items))

        def _act_signature(n: onnx.NodeProto) -> Optional[Tuple[Any, ...]]:
            if n.op_type == "Clip":
                vals = []
                for k in (1, 2):
                    if k < len(n.input) and n.input[k] != "":
                        arr = self.init_map.get(n.input[k])
                        if arr is None or arr.size != 1:
                            return None
                        vals.append(float(arr.reshape(-1)[0]))
                    else:
                        vals.append(None)
                return ("Clip", tuple(vals))
            if len(n.input) != 1:
                return None
            return (n.op_type, _node_attr_key(n))

        prod: Dict[str, int] = {}
        cons_cnt: Dict[str, int] = {}
        for idx, node in enumerate(self.nodes):
            for o in node.output:
                prod[o] = idx
            for inp in node.input:
                if inp:
                    cons_cnt[inp] = cons_cnt.get(inp, 0) + 1

        remove_idx: set = set()
        replacements: Dict[int, List[onnx.NodeProto]] = {}

        for idx, node in enumerate(self.nodes):
            if node.op_type != "Concat" or len(node.input) < 2 or idx in remove_idx:
                continue
            k_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            k_axis = _norm_axis(int(k_attrs.get("axis", 0)), node.output[0])
            if k_axis != 1:
                continue

            G = len(node.input)
            conv_idxs: List[int] = []
            act_idxs: List[Optional[int]] = []
            act_sig: Optional[Tuple[Any, ...]] = None
            ok = True

            for b_i, inp_t in enumerate(node.input):
                if inp_t in output_set or cons_cnt.get(inp_t, 0) != 1:
                    ok = False
                    break
                p_idx = prod.get(inp_t)
                if p_idx is None or p_idx in remove_idx:
                    ok = False
                    break
                p_node = self.nodes[p_idx]
                if p_node.op_type == "Conv":
                    if b_i == 0:
                        act_sig = None
                    elif act_sig is not None:
                        ok = False
                        break
                    conv_idxs.append(p_idx)
                    act_idxs.append(None)
                elif p_node.op_type in _ALLOWED_ACTS:
                    sig = _act_signature(p_node)
                    if sig is None:
                        ok = False
                        break
                    if b_i == 0:
                        act_sig = sig
                    elif sig != act_sig:
                        ok = False
                        break
                    c_out = p_node.input[0]
                    if c_out in output_set or cons_cnt.get(c_out, 0) != 1:
                        ok = False
                        break
                    c_idx = prod.get(c_out)
                    if c_idx is None or c_idx in remove_idx or self.nodes[c_idx].op_type != "Conv":
                        ok = False
                        break
                    conv_idxs.append(c_idx)
                    act_idxs.append(p_idx)
                else:
                    ok = False
                    break

            if not ok or len(set(conv_idxs)) != G:
                continue

            # Check Split parent
            sp_idx = prod.get(self.nodes[conv_idxs[0]].input[0])
            if sp_idx is None or sp_idx in remove_idx:
                continue
            sp_node = self.nodes[sp_idx]
            if sp_node.op_type != "Split" or len(sp_node.output) != G:
                continue
            sp_attrs = {a.name: helper.get_attribute_value(a) for a in sp_node.attribute}
            sp_axis = _norm_axis(int(sp_attrs.get("axis", 0)), sp_node.input[0])
            if sp_axis != 1:
                continue
            if [self.nodes[ci].input[0] for ci in conv_idxs] != list(sp_node.output):
                continue
            if any(o in output_set or cons_cnt.get(o, 0) != 1 for o in sp_node.output):
                continue

            split_c: Optional[int] = None
            if len(sp_node.input) >= 2 and sp_node.input[1] != "":
                sp_arr = self.init_map.get(sp_node.input[1])
                if sp_arr is None:
                    continue
                sp_sizes = [int(v) for v in sp_arr.reshape(-1).tolist()]
                if len(sp_sizes) != G or len(set(sp_sizes)) != 1:
                    continue
                split_c = sp_sizes[0]

            # Check Conv attributes, weights, and biases
            ref_conv = self.nodes[conv_idxs[0]]
            ref_key = _node_attr_key(ref_conv)
            if any(_node_attr_key(self.nodes[ci]) != ref_key for ci in conv_idxs[1:]):
                continue

            ref_attrs = {a.name: helper.get_attribute_value(a) for a in ref_conv.attribute}
            g_sub = int(ref_attrs.get("group", 1))

            ws: List[np.ndarray] = []
            w_ok = True
            for ci in conv_idxs:
                cn = self.nodes[ci]
                w = self.init_map.get(cn.input[1]) if len(cn.input) >= 2 else None
                if w is None or w.ndim != 4:
                    w_ok = False
                    break
                if ws and (w.shape != ws[0].shape or w.dtype != ws[0].dtype):
                    w_ok = False
                    break
                ws.append(w)
            if not w_ok:
                continue

            c_out_g, c_in_g = ws[0].shape[0], ws[0].shape[1]
            if split_c is not None and c_in_g * g_sub != split_c:
                continue

            has_any_bias = any(
                len(self.nodes[ci].input) >= 3 and self.nodes[ci].input[2] != ""
                for ci in conv_idxs
            )
            bs: List[np.ndarray] = []
            if has_any_bias:
                b_ok = True
                for ci in conv_idxs:
                    cn = self.nodes[ci]
                    if len(cn.input) >= 3 and cn.input[2] != "":
                        b = self.init_map.get(cn.input[2])
                        if b is None or b.shape != (c_out_g,) or b.dtype != ws[0].dtype:
                            b_ok = False
                            break
                        bs.append(b)
                    else:
                        bs.append(np.zeros((c_out_g,), dtype=ws[0].dtype))
                if not b_ok:
                    continue

            # Build merged Conv (+ optional single Act)
            w_merged = np.concatenate(ws, axis=0)
            w_name = self._add_init(self._fresh("gconv_w"), w_merged)
            conv_ins = [sp_node.input[0], w_name]
            if has_any_bias:
                b_merged = np.concatenate(bs, axis=0)
                b_name = self._add_init(self._fresh("gconv_b"), b_merged)
                conv_ins.append(b_name)

            new_attrs = dict(ref_attrs)
            new_attrs["group"] = G * g_sub

            if act_sig is None:
                merged_conv = helper.make_node(
                    "Conv",
                    conv_ins,
                    [node.output[0]],
                    name=node.name or self._fresh("gconv"),
                    **new_attrs,
                )
                replacements[idx] = [merged_conv]
            else:
                mid = self._fresh("gconv_out")
                merged_conv = helper.make_node(
                    "Conv",
                    conv_ins,
                    [mid],
                    name=self._fresh("gconv"),
                    **new_attrs,
                )
                ref_act = self.nodes[act_idxs[0]]  # type: ignore[index]
                act_ins = [mid] + list(ref_act.input[1:])
                act_attrs = {a.name: helper.get_attribute_value(a) for a in ref_act.attribute}
                merged_act = helper.make_node(
                    ref_act.op_type,
                    act_ins,
                    [node.output[0]],
                    name=node.name or self._fresh("gconv_act"),
                    **act_attrs,
                )
                replacements[idx] = [merged_conv, merged_act]

            remove_idx.add(sp_idx)
            remove_idx.update(conv_idxs)
            for ai in act_idxs:
                if ai is not None:
                    remove_idx.add(ai)
            remove_idx.add(idx)

        if replacements:
            new_nodes: List[onnx.NodeProto] = []
            for i, n in enumerate(self.nodes):
                if i in replacements:
                    new_nodes.extend(replacements[i])
                elif i not in remove_idx:
                    new_nodes.append(n)
            self.nodes = new_nodes

    # ------------------------------------------------------------------
    # Per-op dispatcher
    # ------------------------------------------------------------------
    def _handle_op(self, op, tname: str, op_name: str, ins: List[str], outs: List[str], output_set: set):
        if tname == "Input":
            self._op_input(op, outs[0])
        elif tname in ("Const", "TrainableParam"):
            self._op_const(op, outs[0])
        elif tname in ("Identity", "ConvertTensor"):
            r = self._resolve(ins[0])
            self.alias[outs[0]] = r
            if r in self.consts:
                self.consts[outs[0]] = self.consts[r]
            if r in self.shapes:
                self.shapes[outs[0]] = list(self.shapes[r])
            if r in self.dtypes:
                self.dtypes[outs[0]] = self.dtypes[r]
        elif tname in ("Convolution", "ConvolutionDepthwise"):
            self._op_conv(op, op_name, ins, outs[0], depthwise=(tname == "ConvolutionDepthwise"))
        elif tname == "Deconvolution":
            self._op_deconv(op, op_name, ins, outs[0])
        elif tname == "BinaryOp":
            self._op_binary(op, op_name, ins, outs[0])
        elif tname == "UnaryOp":
            self._op_unary(op, op_name, ins[0], outs[0])
        elif tname == "ReLU":
            self._op_relu(op, op_name, ins[0], outs[0])
        elif tname == "ReLU6":
            self._op_relu6(op, op_name, ins[0], outs[0])
        elif tname == "PReLU":
            self._op_prelu(op, op_name, ins[0], outs[0])
        elif tname == "ELU":
            self._op_elu(op, op_name, ins[0], outs[0])
        elif tname == "GridSample":
            self._op_grid_sample(op, op_name, ins, outs[0])
        elif tname == "Sigmoid":
            self._emit("Sigmoid", [ins[0]], [outs[0]], name=op_name)
            self._copy_meta(ins[0], outs[0], TensorProto.FLOAT)
        elif tname == "TanH":
            self._emit("Tanh", [ins[0]], [outs[0]], name=op_name)
            self._copy_meta(ins[0], outs[0], TensorProto.FLOAT)
        elif tname == "Softmax":
            self._op_softmax(op, op_name, ins[0], outs[0])
        elif tname == "Scale":
            self._op_scale(op, op_name, ins[0], outs[0])
        elif tname == "LayerNorm":
            self._op_layernorm(op, op_name, ins, outs[0])
        elif tname == "Pooling":
            self._op_pooling(op, op_name, ins[0], outs[0])
        elif tname == "Pooling3D":
            self._op_pooling3d(op, op_name, ins[0], outs[0])
        elif tname == "Interp":
            self._op_interp(op, op_name, ins, outs[0])
        elif tname == "Padding":
            self._op_padding(op, op_name, ins, outs[0])
        elif tname == "Raster":
            self._op_raster(op, op_name, ins, outs[0])
        elif tname == "Concat":
            self._op_concat(op, op_name, ins, outs[0])
        elif tname == "Reshape":
            self._op_reshape(op, op_name, ins, outs[0])
        elif tname == "Flatten":
            self._op_flatten(op, op_name, ins[0], outs[0])
        elif tname == "Permute":
            self._op_permute(op, op_name, ins[0], outs[0])
        elif tname == "Transpose":
            self._op_transpose(op, op_name, ins, outs[0])
        elif tname == "Squeeze":
            self._op_squeeze(op, op_name, ins, outs[0])
        elif tname == "Unsqueeze":
            self._op_unsqueeze(op, op_name, ins, outs[0])
        elif tname == "Shape":
            self._op_shape(op, op_name, ins[0], outs[0])
        elif tname == "Rank":
            self._op_rank(op_name, ins[0], outs[0])
        elif tname == "Size":
            self._op_size(op_name, ins[0], outs[0])
        elif tname == "Slice":
            self._op_slice_split(op, op_name, ins, outs)
        elif tname == "SliceTf":
            self._op_slice_tf(op_name, ins, outs[0])
        elif tname == "StridedSlice":
            self._op_strided_slice(op, op_name, ins, outs[0])
        elif tname == "GatherV2":
            self._op_gather(op, op_name, ins, outs[0])
        elif tname == "GatherElements":
            self._op_gather_elements(op, op_name, ins, outs[0])
        elif tname == "ScatterNd":
            self._op_scatter_nd(op, op_name, ins, outs[0])
        elif tname == "MatMul":
            self._op_matmul(op, op_name, ins, outs[0])
        elif tname == "Reduction":
            self._op_reduction(op, op_name, ins, outs[0])
        elif tname == "Cast":
            self._op_cast(op, op_name, ins[0], outs[0])
        elif tname == "Range":
            self._op_range(op_name, ins, outs[0])
        elif tname == "Pack":
            self._op_pack(op, op_name, ins, outs[0])
        elif tname == "Fill":
            self._op_fill(op_name, ins, outs[0])
        elif tname == "BroadcastTo":
            self._op_broadcast_to(op_name, ins, outs[0])
        elif tname == "Tile":
            self._op_tile(op_name, ins, outs[0])
        elif tname == "DepthToSpace":
            self._op_depth_to_space(op, op_name, ins[0], outs[0])
        elif tname == "Select":
            self._op_select(op_name, ins, outs[0])
        elif tname == "TopKV2":
            self._op_topk(op, op_name, ins, outs)
        elif tname == "OneHot":
            self._op_onehot(op, op_name, ins, outs[0])
        elif tname == "ArgMax":
            self._op_argmax(op, op_name, ins[0], outs[0])
        else:
            raise NotImplementedError(f"Unsupported MNN OpType: {tname} ({op_name})")

    def _copy_meta(self, src: str, dst: str, dt: Optional[int] = None):
        r = self._resolve(src)
        if r in self.shapes:
            self.shapes[dst] = list(self.shapes[r])
        self.dtypes[dst] = dt if dt is not None else self.dtypes.get(r, TensorProto.FLOAT)

    # ------------------------------------------------------------------
    # Input / Const
    # ------------------------------------------------------------------
    def _op_input(self, op, out_name: str):
        inp = _Input.Input()
        inp.Init(op.Main().Bytes, op.Main().Pos)
        dims = [inp.Dims(j) for j in range(inp.DimsLength())]
        if out_name in self.input_shapes:
            dims = list(self.input_shapes[out_name])
        onnx_dt = _mnn_dtype_to_onnx(inp.Dtype())
        # Keep INT32 inputs as INT32 in ONNX graph input (cast internally if needed)
        shp: List[Optional[int]] = [d if d > 0 else None for d in dims]
        vi_dims = [d if d is not None else f"dim_{out_name}_{idx}" for idx, d in enumerate(shp)]
        self.graph_inputs.append(helper.make_tensor_value_info(out_name, onnx_dt, vi_dims))
        self.shapes[out_name] = shp
        self.dtypes[out_name] = onnx_dt

    def _op_const(self, op, out_name: str):
        bl = _Blob.Blob()
        bl.Init(op.Main().Bytes, op.Main().Pos)
        arr, onnx_dt = _extract_blob(bl)
        self.consts[out_name] = arr
        self.shapes[out_name] = list(arr.shape)
        self.dtypes[out_name] = onnx_dt

    # ------------------------------------------------------------------
    # Convolution / Deconvolution
    # ------------------------------------------------------------------
    def _load_conv_weights(self, c2: _Convolution2D.Convolution2D, ic: int, oc: int, kh: int, kw: int, group: int, deconv: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        qp = c2.QuanParameter()
        if qp is not None:
            w = _dequantize_idst_quan(qp)
        else:
            w = _fb_numpy(c2, "Weight", "WeightLength", np.float32)

        if deconv:
            # MNN Deconvolution weight layout: [ic, oc // group, kh, kw] (matches ONNX ConvTranspose)
            if ic <= 0:
                ic = w.size // ((oc // group) * kh * kw)
            w = w.reshape(ic, oc // group, kh, kw)
        else:
            if ic <= 0:
                ic = (w.size // (oc * kh * kw)) * group
            w = w.reshape(oc, ic // group, kh, kw)

        bias = None
        if c2.BiasLength() > 0:
            bias = _fb_numpy(c2, "Bias", "BiasLength", np.float32)
        return w, bias

    def _conv_pad_attrs(self, cmn: _Convolution2DCommon.Convolution2DCommon) -> Dict[str, Any]:
        pm = cmn.PadMode()
        if pm == PadMode.SAME:
            return {"auto_pad": "SAME_UPPER"}
        if pm == PadMode.VALID:
            return {"pads": [0, 0, 0, 0]}
        if cmn.PadsLength() == 4:
            # MNN pads: [top, left, bottom, right]
            t, l, b, r = [cmn.Pads(j) for j in range(4)]
            return {"pads": [t, l, b, r]}
        px, py = cmn.PadX(), cmn.PadY()
        return {"pads": [py, px, py, px]}

    def _op_conv(self, op, op_name: str, ins: List[str], out_name: str, depthwise: bool = False):
        c2 = _Convolution2D.Convolution2D()
        c2.Init(op.Main().Bytes, op.Main().Pos)
        cmn = c2.Common()
        kh, kw = cmn.KernelY(), cmn.KernelX()
        sy, sx = cmn.StrideY(), cmn.StrideX()
        dy, dx = cmn.DilateY(), cmn.DilateX()
        oc = cmn.OutputCount()
        ic = cmn.InputCount()
        group = oc if depthwise else max(1, cmn.Group())

        x = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        in_shp = self.shapes.get(self._resolve(x))
        is_1d = in_shp is not None and len(in_shp) == 3
        if is_1d:
            # MNN lowers Conv1D to 2D Convolution/ConvolutionDepthwise on 3D [N, C, L]
            ax3 = self._const_tensor(np.array([3], dtype=np.int64), "c1d_ax")
            x4 = self._fresh("c1d_in")
            self._emit("Unsqueeze", [x, ax3], [x4])
            self.shapes[x4] = [in_shp[0], in_shp[1], in_shp[2], 1]
            self.dtypes[x4] = TensorProto.FLOAT
            x_conv = x4
            in_shp_4 = self.shapes[x4]
        else:
            x_conv = x
            in_shp_4 = in_shp

        pad_attrs = self._conv_pad_attrs(cmn)
        zero_pad = pad_attrs.get("pads") == [0, 0, 0, 0] or pad_attrs.get("auto_pad") == "SAME_UPPER"
        use_gemm = (
            not depthwise
            and not is_1d
            and len(ins) == 1
            and kh == 1
            and kw == 1
            and sy == 1
            and sx == 1
            and dy == 1
            and dx == 1
            and group == 1
            and zero_pad
            and in_shp_4 is not None
            and len(in_shp_4) == 4
            and in_shp_4[2] == 1
            and in_shp_4[3] == 1
            and (ic <= 0 or in_shp_4[1] in (None, ic))
            and (
                (in_shp_4[0] is not None and in_shp_4[0] > 1)
                or (in_shp_4[0] is None and "__matmul_converted" in op_name)
            )
        )

        if use_gemm:
            w, b = self._load_conv_weights(c2, ic, oc, kh, kw, group, deconv=False)
            ic_eff = int(w.shape[1])
            w_2d = np.ascontiguousarray(w.reshape(oc, ic_eff))
            w_name = self._const_tensor(w_2d, "gemm_w")
            s_in = self._const_tensor(np.array([-1, ic_eff], dtype=np.int64), "gemm_in_s")
            a_2d = self._fresh("gemm_in")
            self._emit("Reshape", [x_conv, s_in], [a_2d])
            self.shapes[a_2d] = [in_shp_4[0], ic_eff]
            self.dtypes[a_2d] = TensorProto.FLOAT

            gemm_ins = [a_2d, w_name]
            if b is not None:
                gemm_ins.append(self._const_tensor(b, "gemm_b"))
            gemm_out = self._fresh("gemm")
            self._emit("Gemm", gemm_ins, [gemm_out], name=op_name, transB=1)
            self.shapes[gemm_out] = [in_shp_4[0], oc]
            self.dtypes[gemm_out] = TensorProto.FLOAT

            cur_2d = gemm_out
            if cmn.Relu():
                act_out = self._fresh("gemm_act")
                self._emit_activation(cur_2d, "relu", act_out)
                cur_2d = act_out
            elif cmn.Relu6():
                act_out = self._fresh("gemm_act")
                self._emit_activation(cur_2d, "relu6", act_out)
                cur_2d = act_out

            s_out = self._const_tensor(np.array([-1, oc, 1, 1], dtype=np.int64), "gemm_out_s")
            self._emit("Reshape", [cur_2d, s_out], [out_name])
            self.shapes[out_name] = [in_shp_4[0], oc, 1, 1]
            self.dtypes[out_name] = TensorProto.FLOAT
            return

        if len(ins) >= 2:
            # Dynamic weight input
            w_name = self._cast_if_needed(ins[1], TensorProto.FLOAT)
            conv_ins = [x_conv, w_name]
            if len(ins) >= 3:
                conv_ins.append(self._cast_if_needed(ins[2], TensorProto.FLOAT))
        else:
            w, b = self._load_conv_weights(c2, ic, oc, kh, kw, group, deconv=False)
            w_name = self._const_tensor(w, "conv_w")
            conv_ins = [x_conv, w_name]
            if b is not None:
                conv_ins.append(self._const_tensor(b, "conv_b"))

        attrs: Dict[str, Any] = {
            "kernel_shape": [kh, kw],
            "strides": [sy, sx],
            "dilations": [dy, dx],
            "group": group,
        }
        attrs.update(pad_attrs)

        has_act = cmn.Relu() or cmn.Relu6()
        conv_out = self._fresh("conv") if (has_act or is_1d) else out_name
        self._emit("Conv", conv_ins, [conv_out], name=op_name, **attrs)

        # Infer output shape
        if in_shp_4 is not None and len(in_shp_4) == 4:
            n_dim, _, h_in, w_in = in_shp_4
            h_out = self._conv_out_dim(h_in, kh, sy, dy, cmn, is_h=True)
            w_out = self._conv_out_dim(w_in, kw, sx, dx, cmn, is_h=False)
            self.shapes[conv_out] = [n_dim, oc, h_out, w_out]
        else:
            self.shapes[conv_out] = [None, oc, None, None]
        self.dtypes[conv_out] = TensorProto.FLOAT

        cur = conv_out
        if cmn.Relu():
            act_out = self._fresh("conv_act") if is_1d else out_name
            self._emit_activation(cur, "relu", act_out)
            cur = act_out
        elif cmn.Relu6():
            act_out = self._fresh("conv_act") if is_1d else out_name
            self._emit_activation(cur, "relu6", act_out)
            cur = act_out

        if is_1d:
            ax3 = self._const_tensor(np.array([3], dtype=np.int64), "c1d_ax")
            self._emit("Squeeze", [cur, ax3], [out_name])
            cur_shp = self.shapes.get(cur)
            if cur_shp is not None and len(cur_shp) == 4:
                self.shapes[out_name] = [cur_shp[0], cur_shp[1], cur_shp[2]]
            self.dtypes[out_name] = TensorProto.FLOAT

    def _conv_out_dim(self, dim: Optional[int], k: int, s: int, d: int, cmn, is_h: bool) -> Optional[int]:
        if dim is None or dim <= 0:
            return None
        pm = cmn.PadMode()
        if pm == PadMode.SAME:
            return (dim + s - 1) // s
        if pm == PadMode.VALID:
            p0 = p1 = 0
        elif cmn.PadsLength() == 4:
            p0 = cmn.Pads(0) if is_h else cmn.Pads(1)
            p1 = cmn.Pads(2) if is_h else cmn.Pads(3)
        else:
            p0 = p1 = cmn.PadY() if is_h else cmn.PadX()
        ek = (k - 1) * d + 1
        return (dim + p0 + p1 - ek) // s + 1

    def _op_deconv(self, op, op_name: str, ins: List[str], out_name: str):
        c2 = _Convolution2D.Convolution2D()
        c2.Init(op.Main().Bytes, op.Main().Pos)
        cmn = c2.Common()
        kh, kw = cmn.KernelY(), cmn.KernelX()
        sy, sx = cmn.StrideY(), cmn.StrideX()
        dy, dx = cmn.DilateY(), cmn.DilateX()
        oc = cmn.OutputCount()
        ic = cmn.InputCount()
        group = max(1, cmn.Group())

        x = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        if len(ins) >= 2:
            conv_ins = [x, self._cast_if_needed(ins[1], TensorProto.FLOAT)]
            if len(ins) >= 3:
                conv_ins.append(self._cast_if_needed(ins[2], TensorProto.FLOAT))
        else:
            w, b = self._load_conv_weights(c2, ic, oc, kh, kw, group, deconv=True)
            conv_ins = [x, self._const_tensor(w, "deconv_w")]
            if b is not None:
                conv_ins.append(self._const_tensor(b, "deconv_b"))

        attrs: Dict[str, Any] = {
            "kernel_shape": [kh, kw],
            "strides": [sy, sx],
            "dilations": [dy, dx],
            "group": group,
        }
        attrs.update(self._conv_pad_attrs(cmn))
        if cmn.OutPadsLength() == 2:
            attrs["output_padding"] = [cmn.OutPads(0), cmn.OutPads(1)]

        has_act = cmn.Relu() or cmn.Relu6()
        conv_out = self._fresh("deconv") if has_act else out_name
        self._emit("ConvTranspose", conv_ins, [conv_out], name=op_name, **attrs)
        in_shp = self.shapes.get(self._resolve(x))
        if in_shp is not None and len(in_shp) == 4:
            self.shapes[conv_out] = [in_shp[0], oc, None, None]
        self.dtypes[conv_out] = TensorProto.FLOAT

        if cmn.Relu():
            self._emit_activation(conv_out, "relu", out_name)
        elif cmn.Relu6():
            self._emit_activation(conv_out, "relu6", out_name)

    # ------------------------------------------------------------------
    # BinaryOp / UnaryOp / Activations / Scale / LayerNorm
    # ------------------------------------------------------------------
    def _op_binary(self, op, op_name: str, ins: List[str], out_name: str):
        bo = _BinaryOp.BinaryOp()
        bo.Init(op.Main().Bytes, op.Main().Pos)
        btype = BIN_INV.get(bo.OpType(), str(bo.OpType()))
        act = bo.ActivationType()

        ra, rb = self._resolve(ins[0]), self._resolve(ins[1])

        # Constant fold if both inputs are compile-time constants
        if ra in self.consts and rb in self.consts:
            va, vb = self.consts[ra], self.consts[rb]
            res = self._eval_binary_np(btype, va, vb)
            if res is not None:
                if act == 1:
                    res = np.maximum(res, 0)
                self.consts[out_name] = res
                self.shapes[out_name] = list(res.shape)
                self.dtypes[out_name] = numpy_helper.from_array(np.ascontiguousarray(res)).data_type
                return

        # Promote types (MNN BinaryOp REALDIV on integer tensors performs integer division in CPUBinary.cpp)
        a, b, dt = self._promote_pair(ra, rb)

        dst = self._fresh("bin") if act == 1 else out_name
        out_dt = dt

        if btype == "ADD":
            self._emit("Add", [a, b], [dst], name=op_name)
        elif btype == "SUB":
            self._emit("Sub", [a, b], [dst], name=op_name)
        elif btype == "MUL":
            self._emit("Mul", [a, b], [dst], name=op_name)
        elif btype in ("DIV", "REALDIV"):
            self._emit("Div", [a, b], [dst], name=op_name)
        elif btype == "FLOORDIV":
            d = self._fresh("fdiv")
            self._emit("Div", [self._cast_if_needed(a, TensorProto.FLOAT), self._cast_if_needed(b, TensorProto.FLOAT)], [d])
            self._emit("Floor", [d], [dst], name=op_name)
            out_dt = TensorProto.FLOAT
        elif btype == "MOD":
            fmod = 1 if dt == TensorProto.FLOAT else 0
            self._emit("Mod", [a, b], [dst], name=op_name, fmod=fmod)
        elif btype == "POW":
            self._emit("Pow", [a, b], [dst], name=op_name)
        elif btype == "MAXIMUM":
            self._emit("Max", [a, b], [dst], name=op_name)
        elif btype == "MINIMUM":
            self._emit("Min", [a, b], [dst], name=op_name)
        elif btype == "SquaredDifference":
            diff = self._fresh("sqdiff")
            self._emit("Sub", [a, b], [diff])
            self._emit("Mul", [diff, diff], [dst], name=op_name)
        elif btype == "EQUAL":
            cmp_out = self._fresh("eq")
            self._emit("Equal", [a, b], [cmp_out], name=op_name)
            self._emit("Cast", [cmp_out], [dst], to=TensorProto.INT64)
            out_dt = TensorProto.INT64
        elif btype == "GREATER":
            cmp_out = self._fresh("gt")
            self._emit("Greater", [a, b], [cmp_out], name=op_name)
            self._emit("Cast", [cmp_out], [dst], to=TensorProto.INT64)
            out_dt = TensorProto.INT64
        elif btype == "LESS":
            cmp_out = self._fresh("lt")
            self._emit("Less", [a, b], [cmp_out], name=op_name)
            self._emit("Cast", [cmp_out], [dst], to=TensorProto.INT64)
            out_dt = TensorProto.INT64
        elif btype == "GREATER_EQUAL":
            cmp_out = self._fresh("ge")
            self._emit("GreaterOrEqual", [a, b], [cmp_out], name=op_name)
            self._emit("Cast", [cmp_out], [dst], to=TensorProto.INT64)
            out_dt = TensorProto.INT64
        elif btype == "LESS_EQUAL":
            cmp_out = self._fresh("le")
            self._emit("LessOrEqual", [a, b], [cmp_out], name=op_name)
            self._emit("Cast", [cmp_out], [dst], to=TensorProto.INT64)
            out_dt = TensorProto.INT64
        else:
            raise NotImplementedError(f"Unsupported BinaryOp subtype: {btype}")

        shp = self._broadcast_shape(self.shapes.get(a), self.shapes.get(b))
        if shp is not None:
            self.shapes[dst] = shp
        self.dtypes[dst] = out_dt

        if act == 1:
            self._emit_activation(dst, "relu", out_name)

    def _eval_binary_np(self, btype: str, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
        res = None
        if btype == "ADD":
            res = a + b
        elif btype == "SUB":
            res = a - b
        elif btype == "MUL":
            res = a * b
        elif btype in ("DIV", "REALDIV"):
            if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
                res = np.trunc(a / b).astype(np.int64)
            else:
                res = a.astype(np.float32) / b.astype(np.float32)
        elif btype == "FLOORDIV":
            res = a // b
        elif btype == "MOD":
            res = np.mod(a, b)
        elif btype == "MAXIMUM":
            res = np.maximum(a, b)
        elif btype == "MINIMUM":
            res = np.minimum(a, b)
        elif btype == "SquaredDifference":
            d = a - b
            res = d * d
        elif btype == "EQUAL":
            res = (a == b).astype(np.int64)
        elif btype == "GREATER":
            res = (a > b).astype(np.int64)
        elif btype == "LESS":
            res = (a < b).astype(np.int64)
        return np.asarray(res) if res is not None else None

    def _op_unary(self, op, op_name: str, in_name: str, out_name: str):
        uo = _UnaryOp.UnaryOp()
        uo.Init(op.Main().Bytes, op.Main().Pos)
        utype = UNA_INV.get(uo.OpType(), str(uo.OpType()))
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)

        if x in self.consts:
            v = self.consts[x].astype(np.float32)
            res = None
            if utype == "NEG": res = -v
            elif utype == "ABS": res = np.abs(v)
            elif utype == "SQRT": res = np.sqrt(v)
            elif utype == "RSQRT": res = 1.0 / np.sqrt(v)
            elif utype == "SQUARE": res = v * v
            elif utype == "RECIPROCAL": res = 1.0 / v
            elif utype == "FLOOR": res = np.floor(v)
            elif utype == "ROUND": res = np.round(v)
            elif utype == "SIN": res = np.sin(v)
            elif utype == "COS": res = np.cos(v)
            if res is not None:
                self.consts[out_name] = res.astype(np.float32)
                self.shapes[out_name] = list(res.shape)
                self.dtypes[out_name] = TensorProto.FLOAT
                return

        simple = {
            "ABS": "Abs",
            "NEG": "Neg",
            "FLOOR": "Floor",
            "CEIL": "Ceil",
            "ROUND": "Round",
            "SQRT": "Sqrt",
            "EXP": "Exp",
            "LOG": "Log",
            "SIN": "Sin",
            "COS": "Cos",
            "TAN": "Tan",
            "SIGMOID": "Sigmoid",
            "TANH": "Tanh",
            "RECIPROCAL": "Reciprocal",
            "HARDSWISH": "HardSwish",
            "ERF": "Erf",
        }
        if utype in simple:
            self._emit(simple[utype], [x], [out_name], name=op_name)
        elif utype == "SQUARE":
            self._emit("Mul", [x, x], [out_name], name=op_name)
        elif utype == "RSQRT":
            sq = self._fresh("sqrt")
            self._emit("Sqrt", [x], [sq])
            self._emit("Reciprocal", [sq], [out_name], name=op_name)
        elif utype == "GELU_STANDARD":
            # 0.5 * x * (1 + erf(x / sqrt(2)))
            inv_s2 = self._const_tensor(np.array(1.0 / math.sqrt(2.0), dtype=np.float32), "invs2")
            half = self._const_tensor(np.array(0.5, dtype=np.float32), "half")
            one = self._const_tensor(np.array(1.0, dtype=np.float32), "one")
            t1, t2, t3, t4 = self._fresh("g1"), self._fresh("g2"), self._fresh("g3"), self._fresh("g4")
            self._emit("Mul", [x, inv_s2], [t1])
            self._emit("Erf", [t1], [t2])
            self._emit("Add", [t2, one], [t3])
            self._emit("Mul", [x, half], [t4])
            self._emit("Mul", [t4, t3], [out_name], name=op_name)
        elif utype == "GELU":
            # MNN MNNGeluCommon: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            # Emit Pow(x, 3.0) so pnnx fuses back to native NCNN GELU.
            three = self._const_tensor(np.array(3.0, dtype=np.float32), "g3")
            c0 = self._const_tensor(np.array(0.044715, dtype=np.float32), "gc0")
            c1 = self._const_tensor(np.array(math.sqrt(2.0 / math.pi), dtype=np.float32), "gc1")
            half = self._const_tensor(np.array(0.5, dtype=np.float32), "half")
            one = self._const_tensor(np.array(1.0, dtype=np.float32), "one")
            x3, t1, t2, t3, t4, t5, t6 = [self._fresh("gt") for _ in range(7)]
            self._emit("Pow", [x, three], [x3])
            self._emit("Mul", [x3, c0], [t1])
            self._emit("Add", [x, t1], [t2])
            self._emit("Mul", [t2, c1], [t3])
            self._emit("Tanh", [t3], [t4])
            self._emit("Add", [t4, one], [t5])
            self._emit("Mul", [x, half], [t6])
            self._emit("Mul", [t6, t5], [out_name], name=op_name)
        elif utype in ("SILU", "34", 34):
            sig = self._fresh("silu_sig")
            self._emit("Sigmoid", [x], [sig])
            self._emit("Mul", [x, sig], [out_name], name=op_name)
        else:
            raise NotImplementedError(f"Unsupported UnaryOp subtype: {utype}")

        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_elu(self, op, op_name: str, in_name: str, out_name: str):
        alpha = 1.0
        if op.MainType() == OpParameter.ELU:
            el = _ELU.ELU()
            el.Init(op.Main().Bytes, op.Main().Pos)
            alpha = float(el.Alpha())
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        self._emit("Elu", [x], [out_name], name=op_name, alpha=alpha)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_grid_sample(self, op, op_name: str, ins: List[str], out_name: str):
        mode = "bilinear"
        padding_mode = "zeros"
        align_corners = 0
        if op.MainType() == OpParameter.GridSample:
            gs = _GridSample.GridSample()
            gs.Init(op.Main().Bytes, op.Main().Pos)
            mode = {0: "bilinear", 1: "nearest"}.get(gs.Mode(), "bilinear")
            padding_mode = {0: "zeros", 1: "border", 2: "reflection"}.get(gs.PaddingMode(), "zeros")
            align_corners = 1 if gs.AlignCorners() else 0
        x = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        grid = self._cast_if_needed(ins[1], TensorProto.FLOAT)
        self._emit(
            "GridSample",
            [x, grid],
            [out_name],
            name=op_name,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        x_shp = self.shapes.get(self._resolve(x))
        g_shp = self.shapes.get(self._resolve(grid))
        if x_shp is not None and g_shp is not None and len(x_shp) == 4 and len(g_shp) == 4:
            self.shapes[out_name] = [x_shp[0], x_shp[1], g_shp[1], g_shp[2]]
        elif x_shp is not None:
            self.shapes[out_name] = [None] * len(x_shp)
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_relu(self, op, op_name: str, in_name: str, out_name: str):
        slope = 0.0
        if op.MainType() == OpParameter.Relu:
            r = _Relu.Relu()
            r.Init(op.Main().Bytes, op.Main().Pos)
            slope = float(r.Slope())
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        if abs(slope) > 1e-12:
            self._emit("LeakyRelu", [x], [out_name], name=op_name, alpha=slope)
        else:
            self._emit("Relu", [x], [out_name], name=op_name)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_relu6(self, op, op_name: str, in_name: str, out_name: str):
        mn_v, mx_v = 0.0, 6.0
        if op.MainType() == OpParameter.Relu6:
            r6 = _Relu6.Relu6()
            r6.Init(op.Main().Bytes, op.Main().Pos)
            mn_v, mx_v = float(r6.MinValue()), float(r6.MaxValue())
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        mn = self._const_tensor(np.array(mn_v, dtype=np.float32), "cmin")
        mx = self._const_tensor(np.array(mx_v, dtype=np.float32), "cmax")
        self._emit("Clip", [x, mn, mx], [out_name], name=op_name)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_prelu(self, op, op_name: str, in_name: str, out_name: str):
        pr = _PRelu.PRelu()
        pr.Init(op.Main().Bytes, op.Main().Pos)
        slope = _fb_numpy(pr, "Slope", "SlopeLength", np.float32)
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        in_shp = self.shapes.get(self._resolve(x))
        rank = len(in_shp) if in_shp is not None else 4
        if slope.size == 1:
            s_arr = slope.reshape(1)
        elif rank == 4:
            s_arr = slope.reshape(slope.size, 1, 1)
        elif rank == 3:
            s_arr = slope.reshape(slope.size, 1)
        else:
            s_arr = slope
        s_name = self._const_tensor(s_arr, "prelu_s")
        self._emit("PRelu", [x, s_name], [out_name], name=op_name)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_softmax(self, op, op_name: str, in_name: str, out_name: str):
        axis = 1
        if op.MainType() == OpParameter.Axis:
            ax = _Axis.Axis()
            ax.Init(op.Main().Bytes, op.Main().Pos)
            axis = ax.Axis()
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        self._emit("Softmax", [x], [out_name], name=op_name, axis=axis)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_scale(self, op, op_name: str, in_name: str, out_name: str):
        sc = _Scale.Scale()
        sc.Init(op.Main().Bytes, op.Main().Pos)
        scale = _fb_numpy(sc, "ScaleData", "ScaleDataLength", np.float32)
        bias = _fb_numpy(sc, "BiasData", "BiasDataLength", np.float32) if sc.BiasDataLength() > 0 else None
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        in_shp = self.shapes.get(self._resolve(x))
        rank = len(in_shp) if in_shp is not None else 4
        bshape = [1, scale.size] + [1] * max(0, rank - 2) if rank >= 2 else [scale.size]
        s_name = self._const_tensor(scale.reshape(bshape), "scale_w")
        if bias is not None and bias.size > 0:
            t = self._fresh("scale_mul")
            self._emit("Mul", [x, s_name], [t])
            b_name = self._const_tensor(bias.reshape(bshape), "scale_b")
            self._emit("Add", [t, b_name], [out_name], name=op_name)
        else:
            self._emit("Mul", [x, s_name], [out_name], name=op_name)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    def _op_layernorm(self, op, op_name: str, ins: List[str], out_name: str):
        ln = _LayerNorm.LayerNorm()
        ln.Init(op.Main().Bytes, op.Main().Pos)
        axes = [ln.Axis(j) for j in range(ln.AxisLength())] or [-1]
        eps = float(ln.Epsilon())
        group = int(ln.Group()) if hasattr(ln, "Group") else 1
        gamma = _fb_numpy(ln, "Gamma", "GammaLength", np.float32) if ln.GammaLength() > 0 else None
        beta = _fb_numpy(ln, "Beta", "BetaLength", np.float32) if ln.BetaLength() > 0 else None

        x = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        in_shp = self.shapes.get(self._resolve(x))

        # When MNN LayerNorm normalizes over all trailing spatial dims (>= 2) without
        # per-element gamma/beta on a rank>=3 tensor with known C=shape[1], it is
        # mathematically identical to ONNX opset-17 InstanceNormalization(x, ones[C], zeros[C], eps).
        # Emitting InstanceNormalization allows pnnx to fuse GroupNorm back to NCNN GroupNorm
        # instead of crashing on 600+ decomposed Reduction layers on NCNN Vulkan.
        if (
            group <= 1
            and gamma is None
            and beta is None
            and in_shp is not None
            and len(in_shp) >= 3
            and isinstance(in_shp[1], int)
            and in_shp[1] > 0
        ):
            rank = len(in_shp)
            norm_axes = sorted({a % rank for a in axes})
            if norm_axes == list(range(2, rank)):
                c = in_shp[1]
                s_name = self._const_tensor(np.ones((c,), dtype=np.float32), "in_s")
                b_name = self._const_tensor(np.zeros((c,), dtype=np.float32), "in_b")
                self._emit("InstanceNormalization", [x, s_name, b_name], [out_name], name=op_name, epsilon=eps)
                self._copy_meta(x, out_name, TensorProto.FLOAT)
                return

        # Emit opset-17 LayerNormalization when normalizing over a contiguous trailing suffix
        # of dimensions (most commonly axes=[-1]) with group<=1, so pnnx lowers to native NCNN
        # LayerNorm and MNNConvert restores native MNN LayerNorm.
        if group <= 1:
            neg_axis: Optional[int] = None
            norm_shape: Optional[Tuple[int, ...]] = None
            if axes == [-1]:
                neg_axis = -1
                if in_shp is not None and len(in_shp) >= 1 and isinstance(in_shp[-1], int) and in_shp[-1] > 0:
                    norm_shape = (in_shp[-1],)
                elif gamma is not None:
                    norm_shape = (int(gamma.size),)
                elif beta is not None:
                    norm_shape = (int(beta.size),)
            elif in_shp is not None and len(in_shp) >= 1:
                rank = len(in_shp)
                norm_axes = sorted({a % rank for a in axes})
                if norm_axes and norm_axes == list(range(norm_axes[0], rank)):
                    k = norm_axes[0]
                    tail = in_shp[k:]
                    if all(isinstance(d, int) and d > 0 for d in tail):
                        neg_axis = k - rank
                        norm_shape = tuple(int(d) for d in tail)

            if neg_axis is not None and norm_shape is not None:
                expected_sz = int(np.prod(norm_shape))
                g_ok = gamma is None or int(gamma.size) == expected_sz
                b_ok = beta is None or int(beta.size) == expected_sz
                if g_ok and b_ok:
                    g_arr = (
                        gamma.reshape(norm_shape).astype(np.float32)
                        if gamma is not None
                        else np.ones(norm_shape, dtype=np.float32)
                    )
                    b_arr = (
                        beta.reshape(norm_shape).astype(np.float32)
                        if beta is not None
                        else np.zeros(norm_shape, dtype=np.float32)
                    )
                    g_name = self._const_tensor(g_arr, "ln_g")
                    b_name = self._const_tensor(b_arr, "ln_b")
                    self._emit(
                        "LayerNormalization",
                        [x, g_name, b_name],
                        [out_name],
                        name=op_name,
                        axis=neg_axis,
                        epsilon=eps,
                    )
                    self._copy_meta(x, out_name, TensorProto.FLOAT)
                    return

        # Decompose explicitly so arbitrary axis (e.g. (1,), (2,), (-1,)) and optional gamma/beta all match MNN GeometryLayerNorm
        mean = self._fresh("ln_mean")
        diff = self._fresh("ln_diff")
        sq = self._fresh("ln_sq")
        var = self._fresh("ln_var")
        veps = self._fresh("ln_veps")
        std = self._fresh("ln_std")
        norm = self._fresh("ln_norm") if (gamma is not None or beta is not None) else out_name

        self._emit("ReduceMean", [x], [mean], axes=axes, keepdims=1)
        self._emit("Sub", [x, mean], [diff])
        self._emit("Mul", [diff, diff], [sq])
        self._emit("ReduceMean", [sq], [var], axes=axes, keepdims=1)
        eps_c = self._const_tensor(np.array(eps, dtype=np.float32), "ln_eps")
        self._emit("Add", [var, eps_c], [veps])
        self._emit("Sqrt", [veps], [std])
        self._emit("Div", [diff, std], [norm], name=op_name if norm == out_name else "")

        cur = norm
        if gamma is not None:
            g_name = self._const_tensor(gamma, "ln_g")
            nxt = self._fresh("ln_gmul") if beta is not None else out_name
            self._emit("Mul", [cur, g_name], [nxt])
            cur = nxt
        if beta is not None:
            b_name = self._const_tensor(beta, "ln_b")
            self._emit("Add", [cur, b_name], [out_name], name=op_name)
        self._copy_meta(x, out_name, TensorProto.FLOAT)

    # ------------------------------------------------------------------
    # Pooling / Pooling3D / Interp / Padding
    # ------------------------------------------------------------------
    def _op_pooling(self, op, op_name: str, in_name: str, out_name: str):
        pl = _Pool.Pool()
        pl.Init(op.Main().Bytes, op.Main().Pos)
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        is_avg = pl.Type() == PoolType.AVEPOOL

        if pl.IsGlobal():
            self._emit("GlobalAveragePool" if is_avg else "GlobalMaxPool", [x], [out_name], name=op_name)
            in_shp = self.shapes.get(self._resolve(x))
            if in_shp is not None and len(in_shp) == 4:
                self.shapes[out_name] = [in_shp[0], in_shp[1], 1, 1]
            self.dtypes[out_name] = TensorProto.FLOAT
            return

        kh, kw = pl.KernelY(), pl.KernelX()
        sy, sx = pl.StrideY(), pl.StrideX()
        attrs: Dict[str, Any] = {
            "kernel_shape": [kh, kw],
            "strides": [sy, sx],
            "ceil_mode": 1 if pl.CeilModel() else 0,
        }
        pt = pl.PadType()
        if pt == PoolPadType.SAME:
            attrs["auto_pad"] = "SAME_UPPER"
        elif pt == PoolPadType.VALID:
            attrs["pads"] = [0, 0, 0, 0]
        else:
            if pl.PadsLength() == 4:
                attrs["pads"] = [pl.Pads(0), pl.Pads(1), pl.Pads(2), pl.Pads(3)]
            else:
                py, px = pl.PadY(), pl.PadX()
                attrs["pads"] = [py, px, py, px]

        if is_avg:
            # MNN CPUPool.hpp:239-243 & VulkanPool.cpp:98-121:
            # AvgPoolCountType: DEFAULT=0, INCLUDE_PADDING=1, EXCLUDE_PADDING=2.
            # DEFAULT resolves to INCLUDE_PADDING under CAFFE (when explicit pads[] is empty), else EXCLUDE_PADDING.
            ct = pl.CountType()
            if (
                ct == 1
                or (ct == 0 and pt == PoolPadType.CAFFE and pl.PadsLength() == 0)
                or (ct == 0 and attrs.get("pads") == [0, 0, 0, 0])
            ):
                attrs["count_include_pad"] = 1
            else:
                attrs["count_include_pad"] = 0
            self._emit("AveragePool", [x], [out_name], name=op_name, **attrs)
        else:
            self._emit("MaxPool", [x], [out_name], name=op_name, **attrs)

        in_shp = self.shapes.get(self._resolve(x))
        if in_shp is not None and len(in_shp) == 4:
            self.shapes[out_name] = [in_shp[0], in_shp[1], None, None]
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_pooling3d(self, op, op_name: str, in_name: str, out_name: str):
        pl = _Pool3D.Pool3D()
        pl.Init(op.Main().Bytes, op.Main().Pos)
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        is_avg = pl.Type() == PoolType.AVEPOOL
        if pl.IsGlobal():
            self._emit("GlobalAveragePool" if is_avg else "GlobalMaxPool", [x], [out_name], name=op_name)
            self.dtypes[out_name] = TensorProto.FLOAT
            return
        kernels = [pl.Kernels(j) for j in range(pl.KernelsLength())]
        strides = [pl.Strides(j) for j in range(pl.StridesLength())]
        pads = [pl.Pads(j) for j in range(pl.PadsLength())]
        attrs: Dict[str, Any] = {"kernel_shape": kernels, "strides": strides}
        pt = pl.PadType()
        if pt == PoolPadType.SAME:
            attrs["auto_pad"] = "SAME_UPPER"
        elif pt == PoolPadType.VALID:
            attrs["pads"] = [0] * (2 * len(kernels))
        elif len(pads) == len(kernels):
            attrs["pads"] = pads + pads
        elif len(pads) == 2 * len(kernels):
            attrs["pads"] = pads
        self._emit("AveragePool" if is_avg else "MaxPool", [x], [out_name], name=op_name, **attrs)
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_interp(self, op, op_name: str, ins: List[str], out_name: str):
        it = _Interp.Interp()
        it.Init(op.Main().Bytes, op.Main().Pos)
        x = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        rt = it.ResizeType()
        mode_map = {1: "nearest", 2: "linear", 3: "cubic", 4: "nearest"}
        mode = mode_map.get(rt, "linear")

        ctm = it.Ctm()
        ctm_map = {
            CoordinateTransformationMode.NotSet: None,
            CoordinateTransformationMode.AlignCorners: "align_corners",
            CoordinateTransformationMode.HalfPixels: "half_pixel",
            CoordinateTransformationMode.PytorchHalfPixels: "pytorch_half_pixel",
            CoordinateTransformationMode.Asymmetric: "asymmetric",
            getattr(CoordinateTransformationMode, "TensorflowHalfPixels", 5): "half_pixel",
            getattr(CoordinateTransformationMode, "TensorflowCropAndResize", 6): "tf_crop_and_resize",
        }
        coord_mode = ctm_map.get(ctm)
        if coord_mode is None:
            if it.AlignCorners():
                coord_mode = "align_corners"
            elif it.HalfPixelCenters():
                coord_mode = "half_pixel"
            else:
                coord_mode = "asymmetric"

        attrs: Dict[str, Any] = {"mode": mode, "coordinate_transformation_mode": coord_mode}
        if mode == "nearest":
            attrs["nearest_mode"] = "round_prefer_floor" if rt == 4 else "floor"
        if mode == "cubic":
            attrs["cubic_coeff_a"] = float(it.CubicCoeffA())

        static_oh, static_ow = 0, 0
        if self.usage == Usage.INFERENCE_STATIC and len(ins) == 1 and it.OutputHeight() == 0 and it.OutputWidth() == 0:
            td = self.extra_desc.get(op.OutputIndexes(0))
            if td is not None and td.Blob() is not None and td.Blob().DimsLength() == 4:
                static_oh = int(td.Blob().Dims(2))
                static_ow = int(td.Blob().Dims(3))

        if len(ins) >= 2:
            sz_r = self._resolve(ins[1])
            sz_dt = self.dtypes.get(sz_r, TensorProto.INT64)
            if sz_dt == TensorProto.FLOAT:
                # 2nd input is float scales [sN, sC, sH, sW] (ShapeInterp.cpp:50)
                self._emit("Resize", [x, "", sz_r], [out_name], name=op_name, **attrs)
            else:
                # Dynamic target size tensor (1D int: [N, C, H, W] or [H, W])
                sz_in = self._ensure_1d(sz_r, TensorProto.INT64)
                sz_shp = self.shapes.get(sz_in)
                if sz_shp is not None and len(sz_shp) == 1 and sz_shp[0] == 2:
                    # Prepend [N, C] from Shape(x)[0:2]
                    x_shp = self._fresh("ishp")
                    self._emit("Shape", [x], [x_shp])
                    nc = self._fresh("inc")
                    s0 = self._const_tensor(np.array([0], dtype=np.int64), "s0")
                    e2 = self._const_tensor(np.array([2], dtype=np.int64), "e2")
                    self._emit("Slice", [x_shp, s0, e2], [nc])
                    full_sz = self._fresh("ifullsz")
                    self._emit("Concat", [nc, sz_in], [full_sz], axis=0)
                    self._emit("Resize", [x, "", "", full_sz], [out_name], name=op_name, **attrs)
                else:
                    self._emit("Resize", [x, "", "", sz_in], [out_name], name=op_name, **attrs)
        elif (it.OutputHeight() > 0 and it.OutputWidth() > 0) or (static_oh > 0 and static_ow > 0):
            target_h = it.OutputHeight() if it.OutputHeight() > 0 else static_oh
            target_w = it.OutputWidth() if it.OutputWidth() > 0 else static_ow
            x_shp = self._fresh("ishp")
            self._emit("Shape", [x], [x_shp])
            nc = self._fresh("inc")
            s0 = self._const_tensor(np.array([0], dtype=np.int64), "s0")
            e2 = self._const_tensor(np.array([2], dtype=np.int64), "e2")
            self._emit("Slice", [x_shp, s0, e2], [nc])
            hw = self._const_tensor(np.array([target_h, target_w], dtype=np.int64), "ihw")
            full_sz = self._fresh("ifullsz")
            self._emit("Concat", [nc, hw], [full_sz], axis=0)
            self._emit("Resize", [x, "", "", full_sz], [out_name], name=op_name, **attrs)
        else:
            sh = float(it.HeightScale()) if it.HeightScale() > 0 else 1.0
            sw = float(it.WidthScale()) if it.WidthScale() > 0 else 1.0
            scales = self._const_tensor(np.array([1.0, 1.0, sh, sw], dtype=np.float32), "iscales")
            self._emit("Resize", [x, "", scales], [out_name], name=op_name, **attrs)

        in_shp = self.shapes.get(self._resolve(x))
        if in_shp is not None and len(in_shp) == 4:
            if it.OutputHeight() > 0 and it.OutputWidth() > 0:
                oh, ow = it.OutputHeight(), it.OutputWidth()
            elif static_oh > 0 and static_ow > 0:
                oh, ow = static_oh, static_ow
            else:
                oh = int(in_shp[2] * it.HeightScale()) if in_shp[2] and it.HeightScale() > 0 else None
                ow = int(in_shp[3] * it.WidthScale()) if in_shp[3] and it.WidthScale() > 0 else None
            self.shapes[out_name] = [in_shp[0], in_shp[1], oh, ow]
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_raster(self, op, op_name: str, ins: List[str], out_name: str):
        """Support simple single-region 4D zero-pad Raster ops from INFERENCE_STATIC models."""
        out_idx = op.OutputIndexes(0)
        td = self.extra_desc.get(out_idx)
        if td is None or td.Blob() is None or td.RegionsLength() != 1 or len(ins) != 1:
            raise NotImplementedError(f"Unsupported Raster op '{op_name}' (regions={td.RegionsLength() if td else 0}, ins={len(ins)})")
        ob = td.Blob()
        odims = [int(ob.Dims(k)) for k in range(ob.DimsLength())]
        in_idx = op.InputIndexes(0)
        itd = self.extra_desc.get(in_idx)
        idims = [int(itd.Blob().Dims(k)) for k in range(itd.Blob().DimsLength())] if (itd is not None and itd.Blob() is not None) else self.shapes.get(self._resolve(ins[0]))
        if idims is None or len(idims) != 4 or len(odims) != 4 or idims[0] != 1 or odims[0] != 1 or idims[1] != odims[1]:
            raise NotImplementedError(f"Unsupported Raster op '{op_name}' shapes {idims} -> {odims}")
        _, C, iH, iW = idims
        _, _, oH, oW = odims
        reg = td.Regions(0)
        sz = [int(reg.Size(k)) for k in range(3)]
        sv, dv = reg.Src(), reg.Dst()
        s_off, d_off = int(sv.Offset()), int(dv.Offset())
        s_st = [int(sv.Stride(k)) for k in range(3)]
        d_st = [int(dv.Stride(k)) for k in range(3)]
        if (
            reg.Origin() != 0
            or sz != [C, iH, iW]
            or s_off != 0
            or s_st != [iH * iW, iW, 1]
            or d_st != [oH * oW, oW, 1]
        ):
            raise NotImplementedError(
                f"Unsupported Raster op '{op_name}' region origin={reg.Origin()} sz={sz} src=({s_off},{s_st}) dst=({d_off},{d_st})"
            )
        pad_top = d_off // oW
        pad_left = d_off % oW
        pad_bottom = oH - iH - pad_top
        pad_right = oW - iW - pad_left
        if min(pad_top, pad_left, pad_bottom, pad_right) < 0:
            raise NotImplementedError(f"Unsupported Raster op '{op_name}' negative pads {(pad_top, pad_left, pad_bottom, pad_right)}")
        pads = self._const_tensor(
            np.array([0, 0, pad_top, pad_left, 0, 0, pad_bottom, pad_right], dtype=np.int64),
            "rpad",
        )
        x = self._resolve(ins[0])
        self._emit("Pad", [x, pads], [out_name], name=op_name, mode="constant")
        self.shapes[out_name] = list(odims)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _op_padding(self, op, op_name: str, ins: List[str], out_name: str):
        mode = "constant"
        if op.MainType() == OpParameter.PadParam:
            pp = _PadParam.PadParam()
            pp.Init(op.Main().Bytes, op.Main().Pos)
            pm = pp.Mode()
            if pm == PadValueMode.REFLECT:
                mode = "reflect"
            elif pm == PadValueMode.SYMMETRIC:
                mode = "reflect"  # ONNX Pad lacks symmetric in opset 17; edge/reflect
            elif pm == PadValueMode.EDGE:
                mode = "edge"

        x = ins[0]
        p_in = self._resolve(ins[1])
        # MNN pad tensor is [b0, e0, b1, e1, ...] (or [rank, 2]); ONNX wants [b0, b1, ..., e0, e1, ...]
        if p_in in self.consts:
            p_arr = self.consts[p_in].astype(np.int64).reshape(-1, 2)
            onnx_pads = np.concatenate([p_arr[:, 0], p_arr[:, 1]]).astype(np.int64)
            pads_name = self._const_tensor(onnx_pads, "pads")
        else:
            p64 = self._cast_if_needed(p_in, TensorProto.INT64)
            p2d = self._fresh("pad2d")
            s2 = self._const_tensor(np.array([-1, 2], dtype=np.int64), "p2s")
            self._emit("Reshape", [p64, s2], [p2d])
            pt = self._fresh("padt")
            self._emit("Transpose", [p2d], [pt], perm=[1, 0])
            pads_name = self._fresh("pads")
            s1 = self._const_tensor(np.array([-1], dtype=np.int64), "p1s")
            self._emit("Reshape", [pt, s1], [pads_name])

        pad_ins = [x, pads_name]
        if len(ins) >= 3 and mode == "constant":
            pad_ins.append(self._cast_if_needed(ins[2], self.dtypes.get(self._resolve(x), TensorProto.FLOAT)))
        self._emit("Pad", pad_ins, [out_name], name=op_name, mode=mode)
        self.dtypes[out_name] = self.dtypes.get(self._resolve(x), TensorProto.FLOAT)
        in_shp = self.shapes.get(self._resolve(x))
        if in_shp is not None:
            self.shapes[out_name] = [None] * len(in_shp)

    # ------------------------------------------------------------------
    # Shape / Tensor manipulation
    # ------------------------------------------------------------------
    def _op_concat(self, op, op_name: str, ins: List[str], out_name: str):
        axis = 0
        if op.MainType() == OpParameter.Axis:
            ax = _Axis.Axis()
            ax.Init(op.Main().Bytes, op.Main().Pos)
            axis = ax.Axis()

        resolved = [self._resolve(x) for x in ins]
        if all(r in self.consts for r in resolved):
            arrs = [np.atleast_1d(self.consts[r]) if self.consts[r].ndim == 0 else self.consts[r] for r in resolved]
            # Promote dtype
            dt = np.result_type(*[a.dtype for a in arrs])
            res = np.concatenate([a.astype(dt) for a in arrs], axis=axis)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = numpy_helper.from_array(np.ascontiguousarray(res)).data_type
            return

        dts = {self.dtypes.get(r, TensorProto.FLOAT) for r in resolved}
        target_dt = TensorProto.FLOAT if TensorProto.FLOAT in dts else next(iter(dts))
        cast_ins = []
        for r in resolved:
            c = self._cast_if_needed(r, target_dt)
            if self.shapes.get(c) == []:
                u = self._fresh("cat_u")
                ax0 = self._const_tensor(np.array([0], dtype=np.int64), "ax0")
                self._emit("Unsqueeze", [c, ax0], [u])
                self.shapes[u] = [1]
                self.dtypes[u] = target_dt
                c = u
            cast_ins.append(c)
        self._emit("Concat", cast_ins, [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = target_dt
        # Infer shape if all ranks match
        shps = [self.shapes.get(r) for r in resolved]
        if all(s is not None for s in shps):
            rank = len(shps[0])
            ax_pos = axis if axis >= 0 else rank + axis
            out_s = list(shps[0])
            if 0 <= ax_pos < rank:
                if all(s[ax_pos] is not None for s in shps):
                    out_s[ax_pos] = sum(s[ax_pos] for s in shps)
                else:
                    out_s[ax_pos] = None
            self.shapes[out_name] = out_s
        elif any(s is not None for s in shps):
            first = next(s for s in shps if s is not None)
            self.shapes[out_name] = [None] * len(first)

    def _op_reshape(self, op, op_name: str, ins: List[str], out_name: str):
        x = self._resolve(ins[0])
        if len(ins) >= 2:
            shape_in = self._resolve(ins[1])
            if x in self.consts and shape_in in self.consts:
                s = [int(v) for v in self.consts[shape_in].reshape(-1)]
                res = self.consts[x].reshape(s)
                self.consts[out_name] = res
                self.shapes[out_name] = list(res.shape)
                self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
                return
            shape_t = self._cast_if_needed(shape_in, TensorProto.INT64)
            # Ensure shape_t is 1D
            st_shp = self.shapes.get(shape_t)
            if st_shp is not None and len(st_shp) != 1:
                flat = self._fresh("rshp1d")
                m1 = self._const_tensor(np.array([-1], dtype=np.int64), "m1")
                self._emit("Reshape", [shape_t, m1], [flat])
                shape_t = flat
            self._emit("Reshape", [x, shape_t], [out_name], name=op_name)
            if shape_in in self.consts:
                self._infer_reshape_shape(x, [int(v) for v in self.consts[shape_in].reshape(-1)], out_name)
            else:
                st_shp2 = self.shapes.get(shape_t)
                if st_shp2 is not None and len(st_shp2) == 1 and st_shp2[0] is not None:
                    self.shapes[out_name] = [None] * st_shp2[0]
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        else:
            rs = _Reshape.Reshape()
            rs.Init(op.Main().Bytes, op.Main().Pos)
            dims = [rs.Dims(j) for j in range(rs.DimsLength())]
            if x in self.consts:
                # Handle 0 dims (copy from input)
                s = [self.consts[x].shape[j] if d == 0 else d for j, d in enumerate(dims)]
                res = self.consts[x].reshape(s)
                self.consts[out_name] = res
                self.shapes[out_name] = list(res.shape)
                self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
                return
            s_name = self._const_tensor(np.array(dims, dtype=np.int64), "rshp")
            self._emit("Reshape", [x, s_name], [out_name], name=op_name)
            self._infer_reshape_shape(x, dims, out_name)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _infer_reshape_shape(self, x: str, dims: List[int], out_name: str):
        in_shp = self.shapes.get(self._resolve(x))
        out_s: List[Optional[int]] = []
        for idx, d in enumerate(dims):
            if d == 0 and in_shp is not None and idx < len(in_shp):
                out_s.append(in_shp[idx])
            elif d > 0:
                out_s.append(d)
            else:
                out_s.append(None)
        if out_s.count(None) == 1 and self._is_static_shape(in_shp):
            tot = 1
            for v in in_shp:
                tot *= v
            known = 1
            for v in out_s:
                if v is not None:
                    known *= v
            if known > 0 and tot % known == 0:
                out_s[out_s.index(None)] = tot // known
        self.shapes[out_name] = out_s

    def _op_flatten(self, op, op_name: str, in_name: str, out_name: str):
        axis = 1
        if op.MainType() == OpParameter.Flatten:
            fl = _Flatten.Flatten()
            fl.Init(op.Main().Bytes, op.Main().Pos)
            axis = fl.Axis()
        self._emit("Flatten", [in_name], [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = self.dtypes.get(self._resolve(in_name), TensorProto.FLOAT)
        self.shapes[out_name] = [None, None]

    def _op_permute(self, op, op_name: str, in_name: str, out_name: str):
        pm = _Permute.Permute()
        pm.Init(op.Main().Bytes, op.Main().Pos)
        perm = [pm.Dims(j) for j in range(pm.DimsLength())]
        x = self._resolve(in_name)
        if x in self.consts:
            res = np.transpose(self.consts[x], perm)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        self._emit("Transpose", [x], [out_name], name=op_name, perm=perm)
        if x in self.shapes and len(self.shapes[x]) == len(perm):
            self.shapes[out_name] = [self.shapes[x][p] for p in perm]
        else:
            self.shapes[out_name] = [None] * len(perm)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _op_transpose(self, op, op_name: str, ins: List[str], out_name: str):
        x = self._resolve(ins[0])
        p_in = self._resolve(ins[1])
        if p_in not in self.consts:
            raise ValueError(f"Transpose {op_name} requires constant perm")
        perm = [int(v) for v in self.consts[p_in].reshape(-1)]
        if x in self.consts:
            res = np.transpose(self.consts[x], perm)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        self._emit("Transpose", [x], [out_name], name=op_name, perm=perm)
        if x in self.shapes and len(self.shapes[x]) == len(perm):
            self.shapes[out_name] = [self.shapes[x][p] for p in perm]
        else:
            self.shapes[out_name] = [None] * len(perm)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _op_squeeze(self, op, op_name: str, ins: List[str], out_name: str):
        axes: List[int] = []
        axes_in: Optional[str] = None
        if len(ins) >= 2:
            ax_r = self._resolve(ins[1])
            if ax_r in self.consts:
                axes = [int(v) for v in self.consts[ax_r].reshape(-1)]
            else:
                axes_in = self._ensure_1d(ax_r, TensorProto.INT64)
        elif op.MainType() == OpParameter.SqueezeParam:
            sp = _SqueezeParam.SqueezeParam()
            sp.Init(op.Main().Bytes, op.Main().Pos)
            axes = [sp.SqueezeDims(j) for j in range(sp.SqueezeDimsLength())]
        x = self._resolve(ins[0])
        if x in self.consts and axes_in is None:
            res = np.squeeze(self.consts[x], axis=tuple(axes) if axes else None)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        if axes_in is not None:
            self._emit("Squeeze", [x, axes_in], [out_name], name=op_name)
        elif axes:
            ax_c = self._const_tensor(np.array(axes, dtype=np.int64), "sq_ax")
            self._emit("Squeeze", [x, ax_c], [out_name], name=op_name)
        else:
            self._emit("Squeeze", [x], [out_name], name=op_name)
        if x in self.shapes:
            s = self.shapes[x]
            if axes:
                norm_ax = {a if a >= 0 else len(s) + a for a in axes}
                self.shapes[out_name] = [d for idx, d in enumerate(s) if idx not in norm_ax]
            elif axes_in is None and all(d is not None for d in s):
                self.shapes[out_name] = [d for d in s if d != 1]
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _op_unsqueeze(self, op, op_name: str, ins: List[str], out_name: str):
        axes: List[int] = []
        axes_in: Optional[str] = None
        if len(ins) >= 2:
            ax_r = self._resolve(ins[1])
            if ax_r in self.consts:
                axes = [int(v) for v in self.consts[ax_r].reshape(-1)]
            else:
                axes_in = self._ensure_1d(ax_r, TensorProto.INT64)
        elif op.MainType() == OpParameter.SqueezeParam:
            sp = _SqueezeParam.SqueezeParam()
            sp.Init(op.Main().Bytes, op.Main().Pos)
            axes = [sp.SqueezeDims(j) for j in range(sp.SqueezeDimsLength())]
        x = self._resolve(ins[0])
        if x in self.consts and axes_in is None:
            res = self.consts[x]
            out_rank = res.ndim + len(axes)
            norm = sorted(a if a >= 0 else out_rank + a for a in axes)
            for a in norm:
                res = np.expand_dims(res, axis=a)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        if axes_in is not None:
            self._emit("Unsqueeze", [x, axes_in], [out_name], name=op_name)
        else:
            ax_c = self._const_tensor(np.array(axes, dtype=np.int64), "usq_ax")
            self._emit("Unsqueeze", [x, ax_c], [out_name], name=op_name)
        if x in self.shapes and axes_in is None:
            s = list(self.shapes[x])
            out_rank = len(s) + len(axes)
            norm = sorted(a if a >= 0 else out_rank + a for a in axes)
            for a in norm:
                s.insert(a, 1)
            self.shapes[out_name] = s
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)

    def _op_shape(self, op, op_name: str, in_name: str, out_name: str):
        x = self._resolve(in_name)
        in_shp = self.shapes.get(x)
        attrs: Dict[str, Any] = {}
        has_start = False
        start_val = 0
        has_end = False
        end_val = 0
        # MNN 3.x OpParameter[101] = ShapeParam { hasStart:bool(4), start:int(6), hasEnd:bool(8), end:int(10) }
        if op.MainType() == 101 and op.Main() is not None:
            import flatbuffers
            tab = flatbuffers.table.Table(op.Main().Bytes, op.Main().Pos)
            o = tab.Offset(4)
            if o != 0:
                has_start = bool(tab.Get(flatbuffers.number_types.BoolFlags, o + tab.Pos))
            o = tab.Offset(6)
            if o != 0:
                start_val = int(tab.Get(flatbuffers.number_types.Int32Flags, o + tab.Pos))
            o = tab.Offset(8)
            if o != 0:
                has_end = bool(tab.Get(flatbuffers.number_types.BoolFlags, o + tab.Pos))
            o = tab.Offset(10)
            if o != 0:
                end_val = int(tab.Get(flatbuffers.number_types.Int32Flags, o + tab.Pos))
            if has_start:
                attrs["start"] = start_val
            if has_end:
                attrs["end"] = end_val

        def _slice_shp(shp: List[Optional[int]]) -> List[Optional[int]]:
            r = len(shp)
            s = start_val if has_start else 0
            e = end_val if has_end else r
            if s < 0:
                s += r
            if e < 0:
                e += r
            s = max(0, min(r, s))
            e = max(0, min(r, e))
            return shp[s:e]

        if in_shp is not None:
            sliced = _slice_shp(in_shp)
            if self._is_static_shape(sliced):
                arr = np.array(sliced, dtype=np.int64)
                self.consts[out_name] = arr
                self.shapes[out_name] = [len(sliced)]
                self.dtypes[out_name] = TensorProto.INT64
                return
            self._emit("Shape", [x], [out_name], name=op_name, **attrs)
            self.shapes[out_name] = [len(sliced)]
        else:
            self._emit("Shape", [x], [out_name], name=op_name, **attrs)
        self.dtypes[out_name] = TensorProto.INT64

    def _op_rank(self, op_name: str, in_name: str, out_name: str):
        x = self._resolve(in_name)
        in_shp = self.shapes.get(x)
        if in_shp is not None:
            arr = np.array(len(in_shp), dtype=np.int64)
            self.consts[out_name] = arr
            self.shapes[out_name] = []
            self.dtypes[out_name] = TensorProto.INT64
            return
        s = self._fresh("rk_shp")
        self._emit("Shape", [x], [s])
        sz = self._fresh("rk_sz")
        self._emit("Size", [s], [sz])
        self._emit("Identity", [sz], [out_name], name=op_name)
        self.shapes[out_name] = []
        self.dtypes[out_name] = TensorProto.INT64

    def _op_size(self, op_name: str, in_name: str, out_name: str):
        x = self._resolve(in_name)
        in_shp = self.shapes.get(x)
        if self._is_static_shape(in_shp):
            tot = 1
            for d in in_shp:
                tot *= d
            self.consts[out_name] = np.array(tot, dtype=np.int64)
            self.shapes[out_name] = []
            self.dtypes[out_name] = TensorProto.INT64
            return
        self._emit("Size", [x], [out_name], name=op_name)
        self.shapes[out_name] = []
        self.dtypes[out_name] = TensorProto.INT64

    def _op_slice_split(self, op, op_name: str, ins: List[str], outs: List[str]):
        sl = _Slice.Slice()
        sl.Init(op.Main().Bytes, op.Main().Pos)
        axis = sl.Axis()
        pts = [sl.SlicePoints(j) for j in range(sl.SlicePointsLength())]
        x = self._resolve(ins[0])
        src_type = sl.SourceType()

        if len(ins) >= 2:
            sp_in = self._cast_if_needed(ins[1], TensorProto.INT64)
            self._emit("Split", [x, sp_in], outs, name=op_name, axis=axis)
        elif len(pts) > 0:
            if src_type == NetSource.CAFFE and len(pts) == len(outs) - 1:
                # Caffe slicePoints are cumulative split indices
                in_shp = self.shapes.get(x)
                ax_pos = axis if axis >= 0 else (len(in_shp) + axis if in_shp else axis)
                if in_shp is not None and in_shp[ax_pos] is not None:
                    sizes = []
                    prev = 0
                    for p in pts:
                        sizes.append(p - prev)
                        prev = p
                    sizes.append(in_shp[ax_pos] - prev)
                    sp_c = self._const_tensor(np.array(sizes, dtype=np.int64), "split_sz")
                    self._emit("Split", [x, sp_c], outs, name=op_name, axis=axis)
                else:
                    # Compute final chunk dynamically: [p0, p1-p0, ..., Shape(x)[axis] - p_last]
                    prefix_sizes = []
                    prev = 0
                    for p in pts:
                        prefix_sizes.append(p - prev)
                        prev = p
                    x_shp = self._fresh("sp_shp")
                    self._emit("Shape", [x], [x_shp])
                    ax_idx = self._const_tensor(np.array([axis], dtype=np.int64), "sp_ax")
                    dim_t = self._fresh("sp_dim")
                    self._emit("Gather", [x_shp, ax_idx], [dim_t], axis=0)
                    prev_c = self._const_tensor(np.array([prev], dtype=np.int64), "sp_prev")
                    last_sz = self._fresh("sp_last")
                    self._emit("Sub", [dim_t, prev_c], [last_sz])
                    pref_c = self._const_tensor(np.array(prefix_sizes, dtype=np.int64), "sp_pref")
                    sp_dyn = self._fresh("sp_sz")
                    self._emit("Concat", [pref_c, last_sz], [sp_dyn], axis=0)
                    self._emit("Split", [x, sp_dyn], outs, name=op_name, axis=axis)
            elif len(pts) == 1 and len(outs) > 1:
                # Single point = equal chunk size or number of splits
                in_shp = self.shapes.get(x)
                ax_pos = axis if axis >= 0 else (len(in_shp) + axis if in_shp else axis)
                if in_shp is not None and in_shp[ax_pos] is not None and pts[0] * len(outs) == in_shp[ax_pos]:
                    sp_c = self._const_tensor(np.array([pts[0]] * len(outs), dtype=np.int64), "split_sz")
                    self._emit("Split", [x, sp_c], outs, name=op_name, axis=axis)
                else:
                    self._emit("Split", [x], outs, name=op_name, axis=axis)
            else:
                # Torch/ONNX: slicePoints are split sizes
                sp_c = self._const_tensor(np.array(pts, dtype=np.int64), "split_sz")
                self._emit("Split", [x, sp_c], outs, name=op_name, axis=axis)
        else:
            in_shp = self.shapes.get(x)
            ax_pos = axis if axis >= 0 else (len(in_shp) + axis if in_shp else axis)
            if (
                in_shp is not None
                and 0 <= ax_pos < len(in_shp)
                and isinstance(in_shp[ax_pos], int)
                and in_shp[ax_pos] > 0
                and len(outs) > 0
                and in_shp[ax_pos] % len(outs) == 0
            ):
                chunk = in_shp[ax_pos] // len(outs)
                sp_c = self._const_tensor(np.array([chunk] * len(outs), dtype=np.int64), "split_sz")
                self._emit("Split", [x, sp_c], outs, name=op_name, axis=axis)
            else:
                self._emit("Split", [x], outs, name=op_name, axis=axis)

        dt = self.dtypes.get(x, TensorProto.FLOAT)
        in_shp = self.shapes.get(x)
        split_sizes: Optional[List[int]] = None
        if in_shp is not None:
            ax_pos = axis if axis >= 0 else len(in_shp) + axis
            if 0 <= ax_pos < len(in_shp):
                if len(ins) >= 2:
                    sp_res = self._resolve(ins[1])
                    if sp_res in self.consts:
                        arr = [int(v) for v in self.consts[sp_res].reshape(-1).tolist()]
                        if len(arr) == len(outs):
                            split_sizes = arr
                elif len(pts) > 0:
                    if src_type == NetSource.CAFFE and len(pts) == len(outs) - 1:
                        if isinstance(in_shp[ax_pos], int):
                            sizes, prev = [], 0
                            for p in pts:
                                sizes.append(int(p) - prev)
                                prev = int(p)
                            sizes.append(in_shp[ax_pos] - prev)
                            split_sizes = sizes
                    elif len(pts) == 1 and len(outs) > 1:
                        if isinstance(in_shp[ax_pos], int) and pts[0] * len(outs) == in_shp[ax_pos]:
                            split_sizes = [int(pts[0])] * len(outs)
                    elif len(pts) == len(outs):
                        split_sizes = [int(p) for p in pts]
                elif isinstance(in_shp[ax_pos], int) and len(outs) > 0 and in_shp[ax_pos] % len(outs) == 0:
                    split_sizes = [in_shp[ax_pos] // len(outs)] * len(outs)
        for idx_o, o in enumerate(outs):
            self.dtypes[o] = dt
            if in_shp is not None:
                o_shp = list(in_shp)
                ax_pos = axis if axis >= 0 else len(in_shp) + axis
                if 0 <= ax_pos < len(o_shp):
                    o_shp[ax_pos] = split_sizes[idx_o] if split_sizes is not None else None
                self.shapes[o] = o_shp

    def _ensure_1d(self, x: str, target_dt: Optional[int] = None) -> str:
        rx = self._cast_if_needed(x, target_dt) if target_dt is not None else self._resolve(x)
        if rx in self.consts:
            arr = self.consts[rx]
            if arr.ndim == 1:
                return rx
            return self._const_tensor(arr.reshape(-1), "c1d")
        shp = self.shapes.get(rx)
        if shp is not None and len(shp) == 1:
            return rx
        out = self._fresh("r1d")
        m1 = self._const_tensor(np.array([-1], dtype=np.int64), "m1")
        self._emit("Reshape", [rx, m1], [out])
        if shp is not None:
            tot = 1
            for d in shp:
                if d is None:
                    tot = None
                    break
                tot *= d
            self.shapes[out] = [tot]
        else:
            self.shapes[out] = [None]
        self.dtypes[out] = self.dtypes.get(rx, target_dt or TensorProto.INT64)
        return out

    def _op_slice_tf(self, op_name: str, ins: List[str], out_name: str):
        # MNN SliceTf: [x, begin, size] where size[i] == -1 means to end
        x = self._resolve(ins[0])
        b_in = self._resolve(ins[1])
        s_in = self._resolve(ins[2])

        if x in self.consts and b_in in self.consts and s_in in self.consts:
            vx = self.consts[x]
            beg = self.consts[b_in].astype(np.int64).reshape(-1)
            sz = self.consts[s_in].astype(np.int64).reshape(-1)
            slices = []
            for d, b, s in zip(vx.shape, beg, sz):
                e = d if s < 0 else b + s
                slices.append(slice(int(b), int(e)))
            res = vx[tuple(slices)]
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return

        beg_t = self._ensure_1d(b_in, TensorProto.INT64)
        sz_t = self._ensure_1d(s_in, TensorProto.INT64)
        if b_in in self.consts and s_in in self.consts:
            beg = self.consts[b_in].astype(np.int64).reshape(-1)
            sz = self.consts[s_in].astype(np.int64).reshape(-1)
            ends_arr = np.where(sz < 0, np.int64(2**31 - 1), beg + sz).astype(np.int64)
            ends = self._const_tensor(ends_arr, "sl_ends")
        else:
            # ends = where(sz < 0, INT64_MAX, beg + sz)
            zero = self._const_tensor(np.array(0, dtype=np.int64), "z0")
            big = self._const_tensor(np.array(2**31 - 1, dtype=np.int64), "big")
            is_neg = self._fresh("sl_neg")
            b_plus_s = self._fresh("sl_end0")
            ends = self._fresh("sl_ends")
            self._emit("Less", [sz_t, zero], [is_neg])
            self._emit("Add", [beg_t, sz_t], [b_plus_s])
            self._emit("Where", [is_neg, big, b_plus_s], [ends])
        self._emit("Slice", [x, beg_t, ends], [out_name], name=op_name)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if b_in in self.consts and s_in in self.consts:
            beg = self.consts[b_in].astype(np.int64).reshape(-1)
            sz = self.consts[s_in].astype(np.int64).reshape(-1)
            in_shp = self.shapes.get(x)
            out_s = []
            for idx, (b, s) in enumerate(zip(beg, sz)):
                if s >= 0:
                    out_s.append(int(s))
                elif in_shp is not None and idx < len(in_shp) and in_shp[idx] is not None:
                    out_s.append(int(in_shp[idx] - b))
                else:
                    out_s.append(None)
            self.shapes[out_name] = out_s
        elif x in self.shapes:
            self.shapes[out_name] = [None] * len(self.shapes[x])

    def _op_strided_slice(self, op, op_name: str, ins: List[str], out_name: str):
        sp = _StridedSliceParam.StridedSliceParam()
        sp.Init(op.Main().Bytes, op.Main().Pos)
        from_type = sp.FromType()
        x = self._resolve(ins[0])

        if from_type == 1:
            # ONNX-style: [x, starts, ends, axes, (steps)]
            starts_r = self._resolve(ins[1])
            ends_r = self._resolve(ins[2])
            axes_r = self._resolve(ins[3]) if len(ins) >= 4 else None
            steps_r = self._resolve(ins[4]) if len(ins) >= 5 else None

            if (
                x in self.consts
                and starts_r in self.consts
                and ends_r in self.consts
                and (axes_r is None or axes_r in self.consts)
                and (steps_r is None or steps_r in self.consts)
            ):
                vx = self.consts[x]
                st = self.consts[starts_r].astype(np.int64).reshape(-1)
                en = self.consts[ends_r].astype(np.int64).reshape(-1)
                ax = self.consts[axes_r].astype(np.int64).reshape(-1) if axes_r else np.arange(st.size, dtype=np.int64)
                stp = self.consts[steps_r].astype(np.int64).reshape(-1) if steps_r else np.ones(st.size, dtype=np.int64)
                sl = [slice(None)] * vx.ndim
                for s, e, a, p in zip(st, en, ax, stp):
                    a = int(a) if a >= 0 else vx.ndim + int(a)
                    sl[a] = slice(int(s), int(e), int(p))
                res = vx[tuple(sl)]
                self.consts[out_name] = res
                self.shapes[out_name] = list(res.shape)
                self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
                return

            s_ins = [x, self._ensure_1d(starts_r, TensorProto.INT64), self._ensure_1d(ends_r, TensorProto.INT64)]
            if axes_r is not None:
                s_ins.append(self._ensure_1d(axes_r, TensorProto.INT64))
            if steps_r is not None:
                s_ins.append(self._ensure_1d(steps_r, TensorProto.INT64))
            self._emit("Slice", s_ins, [out_name], name=op_name)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            if x in self.shapes:
                out_s = list(self.shapes[x])
                if starts_r in self.consts and ends_r in self.consts and (axes_r is None or axes_r in self.consts) and (steps_r is None or steps_r in self.consts):
                    st = self.consts[starts_r].astype(np.int64).reshape(-1)
                    en = self.consts[ends_r].astype(np.int64).reshape(-1)
                    ax = self.consts[axes_r].astype(np.int64).reshape(-1) if axes_r else np.arange(st.size, dtype=np.int64)
                    stp = self.consts[steps_r].astype(np.int64).reshape(-1) if steps_r else np.ones(st.size, dtype=np.int64)
                    for s, e, a, p in zip(st, en, ax, stp):
                        a_i = int(a) if a >= 0 else len(out_s) + int(a)
                        if 0 <= a_i < len(out_s):
                            d = out_s[a_i]
                            if d is not None:
                                s_i = max(0, min(d, int(s) if s >= 0 else d + int(s)))
                                e_i = max(0, min(d, int(e) if e >= 0 else d + int(e)))
                                p_i = int(p)
                                if p_i > 0:
                                    out_s[a_i] = max(0, (e_i - s_i + p_i - 1) // p_i)
                                else:
                                    out_s[a_i] = None
                            else:
                                out_s[a_i] = None
                else:
                    out_s = [None] * len(out_s)
                self.shapes[out_name] = out_s
            return

        # TF-style (fromType == 0): [x, begin, end, strides] with bitmasks
        bmask = sp.BeginMask()
        emask = sp.EndMask()
        smask = sp.ShrinkAxisMask()
        nmask = sp.NewAxisMask()
        b_r, e_r, s_r = self._resolve(ins[1]), self._resolve(ins[2]), self._resolve(ins[3])

        if x in self.consts and b_r in self.consts and e_r in self.consts and s_r in self.consts:
            vx = self.consts[x]
            beg = self.consts[b_r].astype(np.int64).reshape(-1)
            end = self.consts[e_r].astype(np.int64).reshape(-1)
            stp = self.consts[s_r].astype(np.int64).reshape(-1)
            idx_list = []
            for k in range(beg.size):
                if (nmask >> k) & 1:
                    idx_list.append(np.newaxis)
                elif (smask >> k) & 1:
                    idx_list.append(int(beg[k]))
                else:
                    b = None if ((bmask >> k) & 1) else int(beg[k])
                    e = None if ((emask >> k) & 1) else int(end[k])
                    idx_list.append(slice(b, e, int(stp[k])))
            res = np.asarray(vx[tuple(idx_list)])
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return

        # Dynamic TF StridedSlice -> ONNX Slice (+ optional Squeeze for shrinkAxisMask)
        if b_r in self.consts and e_r in self.consts and s_r in self.consts:
            beg = self.consts[b_r].astype(np.int64).reshape(-1)
            end = self.consts[e_r].astype(np.int64).reshape(-1)
            stp = self.consts[s_r].astype(np.int64).reshape(-1)
            starts_l, ends_l, axes_l, steps_l, shrink_axes = [], [], [], [], []
            for k in range(beg.size):
                if (smask >> k) & 1:
                    starts_l.append(int(beg[k]))
                    ends_l.append(int(beg[k]) + 1 if int(beg[k]) != -1 else 2**31 - 1)
                    axes_l.append(k)
                    steps_l.append(1)
                    shrink_axes.append(k)
                else:
                    b = 0 if ((bmask >> k) & 1) else int(beg[k])
                    e = (2**31 - 1 if int(stp[k]) > 0 else -(2**31)) if ((emask >> k) & 1) else int(end[k])
                    starts_l.append(b)
                    ends_l.append(e)
                    axes_l.append(k)
                    steps_l.append(int(stp[k]))
            sl_out = self._fresh("ssl") if shrink_axes else out_name
            self._emit(
                "Slice",
                [
                    x,
                    self._const_tensor(np.array(starts_l, dtype=np.int64), "ss_b"),
                    self._const_tensor(np.array(ends_l, dtype=np.int64), "ss_e"),
                    self._const_tensor(np.array(axes_l, dtype=np.int64), "ss_a"),
                    self._const_tensor(np.array(steps_l, dtype=np.int64), "ss_s"),
                ],
                [sl_out],
                name=op_name if not shrink_axes else "",
            )
            if shrink_axes:
                sq_ax = self._const_tensor(np.array(shrink_axes, dtype=np.int64), "ss_sq")
                self._emit("Squeeze", [sl_out, sq_ax], [out_name], name=op_name)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            if x in self.shapes:
                xs = list(self.shapes[x])
                out_s = []
                for k, d in enumerate(xs):
                    if k < beg.size and ((smask >> k) & 1):
                        continue
                    if k < beg.size and d is not None:
                        s_val = 0 if ((bmask >> k) & 1) else int(beg[k])
                        p_val = int(stp[k])
                        e_val = (d if p_val > 0 else -1) if ((emask >> k) & 1) else int(end[k])
                        if p_val > 0:
                            s_i = max(0, min(d, s_val if s_val >= 0 else d + s_val))
                            e_i = max(0, min(d, e_val if e_val >= 0 else d + e_val))
                            out_s.append(max(0, (e_i - s_i + p_val - 1) // p_val))
                        else:
                            out_s.append(None)
                    else:
                        out_s.append(d if k >= beg.size else None)
                self.shapes[out_name] = out_s
        else:
            # Fully dynamic begin/end/strides
            beg_t = self._ensure_1d(b_r, TensorProto.INT64)
            end_t = self._ensure_1d(e_r, TensorProto.INT64)
            stp_t = self._ensure_1d(s_r, TensorProto.INT64)
            beg_shp = self.shapes.get(beg_t)
            if beg_shp is not None and len(beg_shp) == 1 and beg_shp[0] is not None:
                axes_t = self._const_tensor(np.arange(beg_shp[0], dtype=np.int64), "ss_ax")
            else:
                # Dynamic axes = Range(0, Size(beg_t), 1)
                sz_b = self._fresh("ss_szb")
                self._emit("Size", [beg_t], [sz_b])
                z0 = self._const_tensor(np.array(0, dtype=np.int64), "ss_z0")
                o1 = self._const_tensor(np.array(1, dtype=np.int64), "ss_o1")
                axes_t = self._fresh("ss_ax")
                self._emit("Range", [z0, sz_b, o1], [axes_t])
            self._emit("Slice", [x, beg_t, end_t, axes_t, stp_t], [out_name], name=op_name)

        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if x in self.shapes:
            n_shrink = bin(smask).count("1")
            self.shapes[out_name] = [None] * max(0, len(self.shapes[x]) - n_shrink)

    def _op_gather(self, op, op_name: str, ins: List[str], out_name: str):
        x = self._resolve(ins[0])
        idx_r = self._resolve(ins[1])
        axis = 0
        if len(ins) >= 3:
            ax_r = self._resolve(ins[2])
            if ax_r in self.consts:
                axis = int(self.consts[ax_r].reshape(-1)[0])
        elif op.MainType() == OpParameter.Axis:
            ax = _Axis.Axis()
            ax.Init(op.Main().Bytes, op.Main().Pos)
            axis = ax.Axis()

        if x in self.consts and idx_r in self.consts:
            res = np.take(self.consts[x], self.consts[idx_r].astype(np.int64), axis=axis)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return

        idx_t = self._cast_if_needed(idx_r, TensorProto.INT64)
        self._emit("Gather", [x, idx_t], [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if x in self.shapes and idx_r in self.shapes:
            xs, ishp = self.shapes[x], self.shapes[idx_r]
            ax_p = axis if axis >= 0 else len(xs) + axis
            self.shapes[out_name] = xs[:ax_p] + list(ishp) + xs[ax_p + 1 :]

    def _op_gather_elements(self, op, op_name: str, ins: List[str], out_name: str):
        axis = 0
        if len(ins) >= 3:
            ax_r = self._resolve(ins[2])
            if ax_r in self.consts:
                axis = int(self.consts[ax_r].reshape(-1)[0])
        elif op.MainType() == OpParameter.Axis:
            ax = _Axis.Axis()
            ax.Init(op.Main().Bytes, op.Main().Pos)
            axis = ax.Axis()
        x = self._resolve(ins[0])
        idx_t = self._cast_if_needed(ins[1], TensorProto.INT64)
        self._emit("GatherElements", [x, idx_t], [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if self._resolve(ins[1]) in self.shapes:
            self.shapes[out_name] = list(self.shapes[self._resolve(ins[1])])

    def _op_scatter_nd(self, op, op_name: str, ins: List[str], out_name: str):
        # MNN ScatterNd: 3 inputs [indices, updates, shape] or 4 inputs [indices, updates, shape, data]
        idx_t = self._cast_if_needed(ins[0], TensorProto.INT64)
        upd_t = self._resolve(ins[1])
        upd_dt = self.dtypes.get(upd_t, TensorProto.FLOAT)
        if len(ins) >= 4:
            data_t = self._cast_if_needed(ins[3], upd_dt)
        else:
            shp_t = self._cast_if_needed(ins[2], TensorProto.INT64)
            data_t = self._fresh("sc_zero")
            val0 = helper.make_tensor("value", upd_dt, [1], [0])
            self._emit("ConstantOfShape", [shp_t], [data_t], value=val0)
        self._emit("ScatterND", [data_t, idx_t, upd_t], [out_name], name=op_name)
        self.dtypes[out_name] = upd_dt
        if len(ins) >= 4 and self._resolve(ins[3]) in self.shapes:
            self.shapes[out_name] = list(self.shapes[self._resolve(ins[3])])
        elif len(ins) >= 3:
            s_r = self._resolve(ins[2])
            if s_r in self.consts:
                self.shapes[out_name] = [int(v) for v in self.consts[s_r].reshape(-1)]
            elif s_r in self.shapes and len(self.shapes[s_r]) == 1 and self.shapes[s_r][0] is not None:
                self.shapes[out_name] = [None] * self.shapes[s_r][0]

    def _op_matmul(self, op, op_name: str, ins: List[str], out_name: str):
        ta, tb = False, False
        if op.MainType() == OpParameter.MatMul:
            mm = _MatMul.MatMul()
            mm.Init(op.Main().Bytes, op.Main().Pos)
            ta, tb = bool(mm.TransposeA()), bool(mm.TransposeB())
        a = self._cast_if_needed(ins[0], TensorProto.FLOAT)
        b = self._cast_if_needed(ins[1], TensorProto.FLOAT)
        a_s, b_s = self.shapes.get(self._resolve(ins[0])), self.shapes.get(self._resolve(ins[1]))
        if ta:
            a_t = self._fresh("mma_t")
            perm = list(range(len(a_s))) if (a_s and len(a_s) >= 2) else [0, 1]
            perm[-2], perm[-1] = perm[-1], perm[-2]
            self._emit("Transpose", [a], [a_t], perm=perm)
            a = a_t
        if tb:
            b_t = self._fresh("mmb_t")
            perm = list(range(len(b_s))) if (b_s and len(b_s) >= 2) else [0, 1]
            perm[-2], perm[-1] = perm[-1], perm[-2]
            self._emit("Transpose", [b], [b_t], perm=perm)
            b = b_t
        mm_out = self._fresh("mm") if len(ins) >= 3 else out_name
        self._emit("MatMul", [a, b], [mm_out], name=op_name if len(ins) < 3 else "")
        if len(ins) >= 3:
            bias = self._cast_if_needed(ins[2], TensorProto.FLOAT)
            self._emit("Add", [mm_out, bias], [out_name], name=op_name)
        self.dtypes[out_name] = TensorProto.FLOAT
        a_s, b_s = self.shapes.get(self._resolve(ins[0])), self.shapes.get(self._resolve(ins[1]))
        if a_s is not None and b_s is not None and len(a_s) >= 2 and len(b_s) >= 2:
            m = a_s[-1] if ta else a_s[-2]
            n = b_s[-2] if tb else b_s[-1]
            batch = self._broadcast_shape(a_s[:-2], b_s[:-2]) or []
            self.shapes[out_name] = batch + [m, n]

    def _op_reduction(self, op, op_name: str, ins: List[str], out_name: str):
        rp = _ReductionParam.ReductionParam()
        rp.Init(op.Main().Bytes, op.Main().Pos)
        rtype = RED_INV.get(rp.Operation(), str(rp.Operation()))
        keepdims = 1 if rp.KeepDims() else 0
        axes = [rp.Dim(j) for j in range(rp.DimLength())]
        if len(ins) >= 2:
            ax_r = self._resolve(ins[1])
            if ax_r in self.consts:
                axes = [int(v) for v in self.consts[ax_r].reshape(-1)]

        x = self._resolve(ins[0])
        if x in self.consts:
            v = self.consts[x]
            ax_t = tuple(axes) if axes else None
            if rtype == "MEAN": res = np.mean(v, axis=ax_t, keepdims=bool(keepdims))
            elif rtype == "SUM": res = np.sum(v, axis=ax_t, keepdims=bool(keepdims))
            elif rtype == "PROD": res = np.prod(v, axis=ax_t, keepdims=bool(keepdims))
            elif rtype == "MAXIMUM": res = np.max(v, axis=ax_t, keepdims=bool(keepdims))
            elif rtype == "MINIMUM": res = np.min(v, axis=ax_t, keepdims=bool(keepdims))
            else: raise NotImplementedError(f"Reduction {rtype}")
            res = np.asarray(res, dtype=v.dtype)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return

        rmap = {
            "MEAN": "ReduceMean",
            "SUM": "ReduceSum",
            "PROD": "ReduceProd",
            "MAXIMUM": "ReduceMax",
            "MINIMUM": "ReduceMin",
        }
        if rtype not in rmap:
            raise NotImplementedError(f"Unsupported Reduction subtype: {rtype}")
        onnx_op = rmap[rtype]
        if onnx_op == "ReduceSum":
            # In opset 17 ReduceSum takes axes as second input
            if axes:
                ax_c = self._const_tensor(np.array(axes, dtype=np.int64), "rsum_ax")
                self._emit("ReduceSum", [x, ax_c], [out_name], name=op_name, keepdims=keepdims)
            elif len(ins) >= 2:
                self._emit("ReduceSum", [x, self._cast_if_needed(ins[1], TensorProto.INT64)], [out_name], name=op_name, keepdims=keepdims)
            else:
                self._emit("ReduceSum", [x], [out_name], name=op_name, keepdims=keepdims)
        else:
            attrs: Dict[str, Any] = {"keepdims": keepdims}
            if axes:
                attrs["axes"] = axes
            self._emit(onnx_op, [x], [out_name], name=op_name, **attrs)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if x in self.shapes:
            xs = list(self.shapes[x])
            norm = {a if a >= 0 else len(xs) + a for a in axes} if axes else set(range(len(xs)))
            if keepdims:
                self.shapes[out_name] = [1 if i in norm else d for i, d in enumerate(xs)]
            else:
                self.shapes[out_name] = [d for i, d in enumerate(xs) if i not in norm]

    def _op_cast(self, op, op_name: str, in_name: str, out_name: str):
        cp = _CastParam.CastParam()
        cp.Init(op.Main().Bytes, op.Main().Pos)
        dst_dt = _mnn_dtype_to_onnx(cp.DstT())
        if dst_dt == TensorProto.INT32:
            dst_dt = TensorProto.INT64
        x = self._resolve(in_name)
        if x in self.consts:
            np_dt = onnx.helper.tensor_dtype_to_np_dtype(dst_dt)
            res = self.consts[x].astype(np_dt)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = dst_dt
            return
        self._emit("Cast", [x], [out_name], name=op_name, to=dst_dt)
        self._copy_meta(x, out_name, dst_dt)

    def _op_range(self, op_name: str, ins: List[str], out_name: str):
        s_r, l_r, d_r = self._resolve(ins[0]), self._resolve(ins[1]), self._resolve(ins[2])
        if s_r in self.consts and l_r in self.consts and d_r in self.consts:
            s = self.consts[s_r].reshape(-1)[0]
            l = self.consts[l_r].reshape(-1)[0]
            d = self.consts[d_r].reshape(-1)[0]
            dt = np.float32 if any(np.issubdtype(self.consts[k].dtype, np.floating) for k in (s_r, l_r, d_r)) else np.int64
            res = np.arange(s, l, d, dtype=dt)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = TensorProto.FLOAT if dt == np.float32 else TensorProto.INT64
            return
        dts = {self.dtypes.get(k, TensorProto.INT64) for k in (s_r, l_r, d_r)}
        dt = TensorProto.FLOAT if TensorProto.FLOAT in dts else TensorProto.INT64
        args = []
        for k in (s_r, l_r, d_r):
            c = self._cast_if_needed(k, dt)
            # ONNX Range requires scalar (0D) inputs
            shp = self.shapes.get(c)
            if shp is None or len(shp) > 0:
                sc = self._fresh("rng_sc")
                empty_s = self._const_tensor(np.array([], dtype=np.int64), "sc_shp")
                self._emit("Reshape", [c, empty_s], [sc])
                self.shapes[sc] = []
                self.dtypes[sc] = dt
                c = sc
            args.append(c)
        self._emit("Range", args, [out_name], name=op_name)
        self.shapes[out_name] = [None]
        self.dtypes[out_name] = dt

    def _op_pack(self, op, op_name: str, ins: List[str], out_name: str):
        axis = 0
        if op.MainType() == OpParameter.PackParam:
            pp = _PackParam.PackParam()
            pp.Init(op.Main().Bytes, op.Main().Pos)
            axis = pp.Axis()
        resolved = [self._resolve(x) for x in ins]
        if all(r in self.consts for r in resolved):
            arrs = [self.consts[r] for r in resolved]
            dt = np.result_type(*[a.dtype for a in arrs])
            res = np.stack([a.astype(dt) for a in arrs], axis=axis)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = numpy_helper.from_array(np.ascontiguousarray(res)).data_type
            return
        dts = {self.dtypes.get(r, TensorProto.FLOAT) for r in resolved}
        dt = TensorProto.FLOAT if TensorProto.FLOAT in dts else next(iter(dts))
        ax_c = self._const_tensor(np.array([axis], dtype=np.int64), "pk_ax")
        usq_ins = []
        for r in resolved:
            u = self._fresh("pk_u")
            self._emit("Unsqueeze", [self._cast_if_needed(r, dt), ax_c], [u])
            usq_ins.append(u)
        self._emit("Concat", usq_ins, [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = dt
        if resolved[0] in self.shapes:
            s = list(self.shapes[resolved[0]])
            ax_p = axis if axis >= 0 else len(s) + 1 + axis
            s.insert(ax_p, len(resolved))
            self.shapes[out_name] = s

    def _op_fill(self, op_name: str, ins: List[str], out_name: str):
        shp_r, val_r = self._resolve(ins[0]), self._resolve(ins[1])
        if shp_r in self.consts and val_r in self.consts:
            shp = [int(v) for v in self.consts[shp_r].reshape(-1)]
            val = self.consts[val_r].reshape(-1)[0]
            res = np.full(shp, val, dtype=self.consts[val_r].dtype)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(val_r, TensorProto.FLOAT)
            return
        shp_t = self._cast_if_needed(shp_r, TensorProto.INT64)
        dt = self.dtypes.get(val_r, TensorProto.FLOAT)
        if val_r in self.consts:
            v0 = self.consts[val_r].reshape(-1)[0]
            vt = helper.make_tensor("value", dt, [1], [v0.item()])
            self._emit("ConstantOfShape", [shp_t], [out_name], name=op_name, value=vt)
        else:
            self._emit("Expand", [val_r, shp_t], [out_name], name=op_name)
        self.dtypes[out_name] = dt
        if shp_r in self.consts:
            self.shapes[out_name] = [int(v) for v in self.consts[shp_r].reshape(-1)]
        elif shp_r in self.shapes and len(self.shapes[shp_r]) == 1 and self.shapes[shp_r][0] is not None:
            self.shapes[out_name] = [None] * int(self.shapes[shp_r][0])

    def _op_broadcast_to(self, op_name: str, ins: List[str], out_name: str):
        x, shp_r = self._resolve(ins[0]), self._resolve(ins[1])
        if x in self.consts and shp_r in self.consts:
            shp = [int(v) for v in self.consts[shp_r].reshape(-1)]
            res = np.broadcast_to(self.consts[x], shp).copy()
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        shp_t = self._cast_if_needed(shp_r, TensorProto.INT64)
        self._emit("Expand", [x, shp_t], [out_name], name=op_name)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if shp_r in self.consts:
            self.shapes[out_name] = [int(v) for v in self.consts[shp_r].reshape(-1)]
        elif shp_r in self.shapes and len(self.shapes[shp_r]) == 1 and self.shapes[shp_r][0] is not None:
            self.shapes[out_name] = [None] * int(self.shapes[shp_r][0])

    def _op_tile(self, op_name: str, ins: List[str], out_name: str):
        x, rep_r = self._resolve(ins[0]), self._resolve(ins[1])
        if x in self.consts and rep_r in self.consts:
            rep = [int(v) for v in self.consts[rep_r].reshape(-1)]
            res = np.tile(self.consts[x], rep)
            self.consts[out_name] = res
            self.shapes[out_name] = list(res.shape)
            self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
            return
        rep_t = self._cast_if_needed(rep_r, TensorProto.INT64)
        self._emit("Tile", [x, rep_t], [out_name], name=op_name)
        self.dtypes[out_name] = self.dtypes.get(x, TensorProto.FLOAT)
        if x in self.shapes:
            if rep_r in self.consts:
                rep = [int(v) for v in self.consts[rep_r].reshape(-1)]
                self.shapes[out_name] = [d * r if d is not None else None for d, r in zip(self.shapes[x], rep)]
            else:
                self.shapes[out_name] = [None] * len(self.shapes[x])

    def _op_depth_to_space(self, op, op_name: str, in_name: str, out_name: str):
        ds = _DepthSpaceParam.DepthSpaceParam()
        ds.Init(op.Main().Bytes, op.Main().Pos)
        bs = ds.BlockSize()
        mode = "CRD" if ds.Mode() == 1 else "DCR"
        x = self._cast_if_needed(in_name, TensorProto.FLOAT)
        self._emit("DepthToSpace", [x], [out_name], name=op_name, blocksize=bs, mode=mode)
        in_shp = self.shapes.get(self._resolve(x))
        if in_shp is not None and len(in_shp) == 4:
            self.shapes[out_name] = [
                in_shp[0],
                in_shp[1] // (bs * bs) if in_shp[1] else None,
                in_shp[2] * bs if in_shp[2] else None,
                in_shp[3] * bs if in_shp[3] else None,
            ]
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_select(self, op_name: str, ins: List[str], out_name: str):
        cond = self._cast_if_needed(ins[0], TensorProto.BOOL)
        a, b, dt = self._promote_pair(ins[1], ins[2])
        self._emit("Where", [cond, a, b], [out_name], name=op_name)
        self.dtypes[out_name] = dt
        shp = self._broadcast_shape(self.shapes.get(a), self.shapes.get(b))
        if shp is not None:
            self.shapes[out_name] = shp

    def _op_topk(self, op, op_name: str, ins: List[str], outs: List[str]):
        tk = _TopKV2.TopKV2()
        tk.Init(op.Main().Bytes, op.Main().Pos)
        largest = 1 if tk.Largest() else 0
        axis = -1
        if len(ins) >= 3:
            ax_r = self._resolve(ins[2])
            if ax_r in self.consts:
                axis = int(self.consts[ax_r].reshape(-1)[0])
        x = self._resolve(ins[0])
        k_t = self._cast_if_needed(ins[1], TensorProto.INT64)
        # ONNX TopK requires k to be 1D tensor of length 1
        k_shp = self.shapes.get(k_t)
        if k_shp is None or len(k_shp) != 1:
            k1d = self._fresh("topk_k")
            s1 = self._const_tensor(np.array([1], dtype=np.int64), "s1")
            self._emit("Reshape", [k_t, s1], [k1d])
            k_t = k1d
        self._emit("TopK", [x, k_t], outs, name=op_name, axis=axis, largest=largest, sorted=1)
        self.dtypes[outs[0]] = self.dtypes.get(x, TensorProto.FLOAT)
        if len(outs) > 1:
            self.dtypes[outs[1]] = TensorProto.INT64
        x_shp = self.shapes.get(x)
        if x_shp is not None:
            for o in outs:
                self.shapes[o] = [None] * len(x_shp)

    def _op_onehot(self, op, op_name: str, ins: List[str], out_name: str):
        oh = _OneHotParam.OneHotParam()
        oh.Init(op.Main().Bytes, op.Main().Pos)
        axis = oh.Axis()
        indices = self._cast_if_needed(ins[0], TensorProto.INT64)
        depth = self._cast_if_needed(ins[1], TensorProto.INT64)
        on_val = self._cast_if_needed(ins[2], TensorProto.FLOAT)
        off_val = self._cast_if_needed(ins[3], TensorProto.FLOAT)
        # ONNX OneHot values = [off_value, on_value] as 1D tensor of length 2
        s1 = self._const_tensor(np.array([1], dtype=np.int64), "oh_s1")
        off1, on1, vals = self._fresh("oh_off"), self._fresh("oh_on"), self._fresh("oh_vals")
        self._emit("Reshape", [off_val, s1], [off1])
        self._emit("Reshape", [on_val, s1], [on1])
        self._emit("Concat", [off1, on1], [vals], axis=0)
        self._emit("OneHot", [indices, depth, vals], [out_name], name=op_name, axis=axis)
        self.dtypes[out_name] = TensorProto.FLOAT

    def _op_argmax(self, op, op_name: str, x_name: str, out_name: str):
        am = _ArgMax.ArgMax()
        am.Init(op.Main().Bytes, op.Main().Pos)
        axis = am.Axis()
        top_k = am.TopK()
        out_max_val = am.OutMaxVal()
        if out_max_val != 0 or top_k > 1:
            raise NotImplementedError(f"ArgMax with outMaxVal={out_max_val}, topK={top_k} ({op_name})")
        x = self._resolve(x_name)
        self._emit("ArgMax", [x], [out_name], name=op_name, axis=axis, keepdims=0)
        self.dtypes[out_name] = TensorProto.INT64
        x_shp = self.shapes.get(x)
        if x_shp is not None:
            ax = axis if axis >= 0 else len(x_shp) + axis
            if 0 <= ax < len(x_shp):
                self.shapes[out_name] = [d for i, d in enumerate(x_shp) if i != ax]


def convert_mnn_to_onnx(
    mnn_path: str | pathlib.Path,
    onnx_path: str | pathlib.Path,
    input_shapes: Optional[Dict[str, List[int]]] = None,
    check: bool = True,
) -> onnx.ModelProto:
    mnn_bytes = pathlib.Path(mnn_path).read_bytes()
    conv = MNN2ONNXConverter(mnn_bytes, input_shapes=input_shapes)
    model = conv.convert()

    onnx_path = pathlib.Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    byte_size = model.ByteSize()
    if byte_size > EXTERNAL_DATA_THRESHOLD:
        onnx.save_model(
            model,
            str(onnx_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=onnx_path.name + ".data",
            size_threshold=1024,
        )
        if check:
            onnx.checker.check_model(str(onnx_path))
    else:
        onnx.save_model(model, str(onnx_path))
        if check:
            onnx.checker.check_model(model)
    return model


def _parse_input_shapes(specs: Optional[Sequence[str]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    if not specs:
        return out
    for s in specs:
        name, dims_s = s.split("=", 1)
        out[name] = [int(x) for x in dims_s.split(",") if x.strip()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert MNN .mnn model directly to ONNX (opset 17).")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("mnn", help="Input .mnn file")
    ap.add_argument("onnx", help="Output .onnx file")
    ap.add_argument(
        "--input-shape",
        action="append",
        help="Optional override input shape, e.g. --input-shape input=1,3,448,640",
    )
    ap.add_argument("--no-check", action="store_true", help="Skip onnx.checker.check_model")
    args = ap.parse_args()

    convert_mnn_to_onnx(
        args.mnn,
        args.onnx,
        input_shapes=_parse_input_shapes(args.input_shape),
        check=not args.no_check,
    )
    print(f"OK: {args.mnn} -> {args.onnx} ({os.path.getsize(args.onnx)} bytes)")


if __name__ == "__main__":
    main()
