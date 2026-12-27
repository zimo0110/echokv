# CPU-only image that compiles EchoKV's Triton kernels for an H100 (sm_90)
# without a GPU, using the Triton release vLLM 0.32 / torch 2.13 installs:
#
#   docker build -t echokv-triton-compile docker/triton-compile
#   docker run --rm -v "$PWD":/work echokv-triton-compile python scripts/echokv_compile_check.py
FROM echokv-triton-interp
RUN pip install --no-cache-dir "triton==3.7.1" nvidia-cuda-nvdisasm
ENV TRITON_INTERPRET=0
WORKDIR /work
