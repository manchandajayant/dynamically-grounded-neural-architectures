"""Fused GPU recurrence. Loaded on demand so the CPU path needs no CUDA tools."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver status {status}")


def compile_ptx():
    """Compile the two kernels for the active device using CUDA 12 NVRTC."""
    rtc = ct.CDLL("libnvrtc.so.12")
    source = Path(__file__).with_name("oscillators.cu").read_bytes()
    program = ct.c_void_p()
    check(
        rtc.nvrtcCreateProgram(
            ct.byref(program), source, b"oscillators.cu", 0, None, None
        )
    )
    try:
        major, minor = torch.cuda.get_device_capability()
        arch = f"compute_{major}{minor}"
        options = (ct.c_char_p * 2)(
            b"--std=c++17", f"--gpu-architecture={arch}".encode()
        )
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(program, len(options), options):
            check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        check(rtc.nvrtcGetPTXSize(program, ct.byref(size)))
        code = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(program, code))
        return code
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(program))


class Kernels:
    def __init__(self):
        self.driver = ct.CDLL("libcuda.so.1")
        self.module = ct.c_void_p()
        check(self.driver.cuModuleLoadData(ct.byref(self.module), compile_ptx()))
        self.functions = {}
        for name in ("forward64", "backward64"):
            fn = ct.c_void_p()
            check(
                self.driver.cuModuleGetFunction(
                    ct.byref(fn), self.module, name.encode()
                )
            )
            self.functions[name] = fn

    def launch(self, name, batch, *args):
        """One block per sequence, one thread per oscillator."""
        values = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if (
                    not arg.is_cuda
                    or arg.device.index != torch.cuda.current_device()
                    or not arg.is_contiguous()
                    or arg.dtype != torch.float32
                ):
                    raise ValueError(
                        "Expected contiguous float32 tensors on the current GPU"
                    )
                values.append(ct.c_void_p(arg.data_ptr()))
            elif isinstance(arg, int):
                values.append(ct.c_int(arg))
            else:
                values.append(ct.c_float(arg))
        pointers = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(
            self.driver.cuLaunchKernel(
                self.functions[name], batch, 1, 1, 64, 1, 1, 0, stream, pointers, None
            )
        )


@cache
def kernels(device):
    with torch.cuda.device(device):
        return Kernels()


class Oscillators(torch.autograd.Function):
    """Backpropagate through the RK4 states and the slow drive independently."""

    @staticmethod
    def forward(ctx, clicks, wi, wr, ui, ur, bias, beta):
        batch, steps = clicks.shape
        if (
            wi.shape != (64,)
            or ui.shape != (64,)
            or bias.shape != (64,)
            or wr.shape != (64, 64)
            or ur.shape != (64, 64)
        ):
            raise ValueError("The fused implementation requires 64 oscillators")
        output = clicks.new_empty(batch, steps, 192)
        tape = clicks.new_empty(batch, steps, 7, 64)
        with torch.cuda.device(clicks.device):
            kernels(clicks.device).launch(
                "forward64",
                batch,
                steps,
                beta,
                clicks,
                wi,
                wr.T.contiguous(),
                ui,
                ur.T.contiguous(),
                bias,
                tape,
                output,
            )
        ctx.save_for_backward(clicks, wr, ur, tape)
        ctx.beta = beta
        ctx.set_materialize_grads(False)
        return output, tape[:, :, 3, :]

    @staticmethod
    def backward(ctx, grad, drive_grad):
        clicks, wr, ur, tape = ctx.saved_tensors
        batch, steps = clicks.shape
        da = clicks.new_empty(batch, steps, 64)
        dq = torch.empty_like(da)
        if grad is None:
            grad = clicks.new_zeros(batch, steps, 192)
        if drive_grad is None:
            drive_grad = torch.zeros_like(da)
        with torch.cuda.device(clicks.device):
            kernels(clicks.device).launch(
                "backward64",
                batch,
                steps,
                ctx.beta,
                wr,
                ur,
                tape,
                grad.contiguous(),
                drive_grad.contiguous(),
                da,
                dq,
            )
        # Reduce gradients over batch and time with matrix products.
        a = da.flatten(0, 1).T
        q = dq.flatten(0, 1).T
        states = tape.flatten(0, 1)
        return (
            None,
            a @ clicks.flatten(),
            a @ states[:, 6, :],
            q @ clicks.flatten(),
            q @ states[:, 0, :],
            q.sum(1),
            None,
        )
